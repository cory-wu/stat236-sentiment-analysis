"""Run gpu/pod_job.py on one RunPod pod (DESIGN.md 6).

Runs locally with the runpod package installed. API key from ~/.runpod/config.toml
(never printed); SSH key ~/.ssh/id_ed25519. Billing: the pod is terminated by `watch` or `down`.

  up                      create the pod (A100 80GB, else L40S), push code + data, start the smoke run
  run   -- ARGS           start pod_job.py with ARGS on the live pod (output to out/)
  status                  last log lines of every run on the pod
  pull  OUTDIR            copy the pod's OUTDIR back to $STAT236_DATA/pod/<OUTDIR>
  watch                   wait for "all done" in out/remote_run.log, pull out/, terminate; stops at --cap-usd
  down                    terminate the pod
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import runpod

HERE = Path(__file__).resolve().parent
LOCAL = Path(os.environ.get("STAT236_DATA", Path.home() / "data" / "stat236")) / "pod"  # same root as config.py
STATE = LOCAL / "pod_state.json"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
GPUS = ["NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB", "NVIDIA L40S"]
NAME = "stat236-grid"
REMOTE = "/workspace/job"
SSH_KEY = os.path.expanduser("~/.ssh/id_ed25519")
SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
            "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", "-i", SSH_KEY]
SMOKE_ARGS = "--limit 1000"


def auth() -> None:
    with open(os.path.expanduser("~/.runpod/config.toml"), "rb") as f:
        runpod.api_key = tomllib.load(f)["default"]["api_key"]


def load() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(p: dict) -> None:
    STATE.write_text(json.dumps(p, indent=2))


def ssh(p: dict, cmd: str, check: bool = True, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", *SSH_OPTS, "-p", str(p["port"]), f"root@{p['host']}", cmd],
                          capture_output=True, text=True, check=check, **kw)


def endpoint(pod_id: str) -> tuple[str, int] | None:
    d = ((runpod.get_pod(pod_id) or {}).get("ssh") or {}).get("direct")
    return (d["host"], int(d["port"])) if d else None


def push(p: dict) -> None:
    """Code files and the data folder, tar over ssh."""
    for src_dir, items in ((HERE, ["pod_job.py", "pod_setup.sh"]), (LOCAL, ["data"])):
        tar = subprocess.Popen(["tar", "--no-xattrs", "-cf", "-", *items], cwd=src_dir, stdout=subprocess.PIPE,
                               env={**os.environ, "COPYFILE_DISABLE": "1"})
        subprocess.run(["ssh", *SSH_OPTS, "-p", str(p["port"]), f"root@{p['host']}",
                        f"mkdir -p {REMOTE} && cd {REMOTE} && tar -xf - 2>/dev/null"], stdin=tar.stdout, check=True)
        tar.wait()


def start(p: dict, out: str, args: str) -> None:
    ssh(p, f"cd {REMOTE} && nohup bash pod_setup.sh {out} {args} > {out}.setup.log 2>&1 &")
    print(f"started pod_job {args!r} -> {out}", flush=True)


def up() -> None:
    if load().get("id") and not load().get("terminated"):
        sys.exit("a pod is already live; run down first")
    pub = open(SSH_KEY + ".pub").read().strip()
    pod, err = None, []
    for gpu in GPUS:
        try:
            pod = runpod.create_pod(name=NAME, image_name=IMAGE, gpu_type_id=gpu, cloud_type="ALL", gpu_count=1,
                                    container_disk_in_gb=60, volume_in_gb=0, ports="22/tcp", min_vcpu_count=8,
                                    min_memory_in_gb=32, start_ssh=True, env={"PUBLIC_KEY": pub})
            break
        except Exception as e:  # no capacity for this GPU type: try the next
            err.append(f"{gpu}: {e}")
    if pod is None:
        sys.exit("no GPU available:\n" + "\n".join(err))
    p = {"id": pod["id"], "gpu": gpu, "cost_per_hr": pod.get("costPerHr"), "created": time.time()}
    save(p)
    print(f"created {p['id']} on {gpu} at ${p['cost_per_hr']}/h; tried: {err}", flush=True)
    for _ in range(60):
        ep = endpoint(p["id"])
        if ep:
            p.update(host=ep[0], port=ep[1])
            if ssh(p, "true", check=False).returncode == 0:
                break
        time.sleep(10)
    else:
        print("pod never became reachable over SSH; run down", flush=True)
        return
    save(p)
    push(p)
    start(p, "smoke", SMOKE_ARGS)


def status() -> None:
    p = load()
    r = ssh(p, f"cd {REMOTE} && for f in smoke out; do echo == $f; tail -n 2 $f.setup.log 2>/dev/null; "
               f"grep -v HTTP $f/remote_run.log 2>/dev/null | tail -n 12; done; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader",
            check=False)
    hours = (time.time() - p["created"]) / 3600
    print(r.stdout, r.stderr, f"\npod {p['id']} {p['gpu']} up {hours:.2f} h, ~${hours * (p['cost_per_hr'] or 0):.2f}")


def pull(outdir: str) -> None:
    p = load()
    dest = LOCAL / outdir
    dest.mkdir(parents=True, exist_ok=True)
    src = subprocess.Popen(["ssh", *SSH_OPTS, "-p", str(p["port"]), f"root@{p['host']}",
                            f"cd {REMOTE}/{outdir} && tar -cf - ."], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-xf", "-", "-C", str(dest)], stdin=src.stdout, check=False)
    src.wait()
    print(f"pulled {outdir} -> {dest}: {len(list(dest.iterdir()))} files", flush=True)


def down() -> None:
    p = load()
    runpod.terminate_pod(p["id"])
    p["terminated"] = time.time()
    save(p)
    hours = (p["terminated"] - p["created"]) / 3600
    left = [x["id"] for x in runpod.get_pods() if x.get("name", "") == NAME]
    print(f"terminated {p['id']} after {hours:.2f} h, ~${hours * (p['cost_per_hr'] or 0):.2f}; "
          f"pods left with this name: {left or 'none'}", flush=True)


def watch(cap_usd: float, every: int) -> None:
    p = load()
    while True:
        hours = (time.time() - p["created"]) / 3600
        cost = hours * (p["cost_per_hr"] or 0)
        r = ssh(p, f"tail -n 1 {REMOTE}/out/remote_run.log 2>/dev/null; tail -n 3 {REMOTE}/out.setup.log", check=False)
        tail = r.stdout.strip()
        print(f"[{hours * 60:.0f} min, ~${cost:.2f}] {tail.splitlines()[-1] if tail else '(no log)'}", flush=True)
        if "all done" in tail or "Traceback" in tail:
            pull("out")
            down()
            return
        if cost > cap_usd:
            print(f"COST CAP ${cap_usd} reached: pulling partial output and terminating", flush=True)
            pull("out")
            down()
            return
        time.sleep(every)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["up", "run", "status", "pull", "watch", "down"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--cap-usd", type=float, default=10.0)
    ap.add_argument("--every", type=int, default=120)
    a = ap.parse_args()
    auth()
    if a.cmd == "up":
        up()
    elif a.cmd == "run":
        start(load(), "out", " ".join(a.rest))
    elif a.cmd == "status":
        status()
    elif a.cmd == "pull":
        pull(a.rest[0] if a.rest else "out")
    elif a.cmd == "watch":
        watch(a.cap_usd, a.every)
    else:
        down()


if __name__ == "__main__":
    main()
