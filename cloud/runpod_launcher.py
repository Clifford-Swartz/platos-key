"""
RunPod automated GPU launcher & lifecycle manager for Plato's Key Cloud Ablations.
Uses RUNPOD_API_KEY from environment (or ~/.runpod/config.toml) + ~/.ssh/muse_runpod.

Commands:
  python runpod_launcher.py status
  python runpod_launcher.py launch --gpu "NVIDIA H100 80GB HBM3" --name platos-key-ablation
  python runpod_launcher.py ssh-info --pod-id <id>
  python runpod_launcher.py terminate --pod-id <id>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


def get_api_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"].strip()
    cfg = Path.home() / ".runpod" / "config.toml"
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            if "apikey" in line.lower() and "=" in line:
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("RUNPOD_API_KEY not found in env or ~/.runpod/config.toml")


def gql(query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    key = get_api_key()
    payload: dict[str, Any] = {"query": query}
    if variables:
        payload["variables"] = variables
    req = urllib.request.Request(
        f"https://api.runpod.io/graphql?api_key={key}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "platos-key/1.0"},
    )
    raw = urllib.request.urlopen(req, timeout=25).read().decode("utf-8")
    resp = json.loads(raw)
    if "errors" in resp and resp["errors"]:
        raise RuntimeError(f"RunPod GraphQL error: {resp['errors']}")
    return resp["data"]


def cmd_status():
    q = """
    query {
      myself {
        clientBalance
        currentSpendPerHr
        pods {
          id name desiredStatus costPerHr
          machine { gpuDisplayName }
          runtime {
            uptimeInSeconds
            ports { ip isIpPublic privatePort publicPort type }
          }
        }
      }
      gpuTypes {
        id displayName memoryInGb communityPrice securePrice
        lowestPrice(input: { gpuCount: 1 }) { minimumBidPrice uninterruptablePrice stockStatus }
      }
    }
    """
    data = gql(q)
    me = data["myself"]
    print(f"RunPod Balance: ${me['clientBalance']:.2f} | Current spend: ${me.get('currentSpendPerHr', 0):.2f}/hr")
    print(f"Active Pods ({len(me['pods'])}):")
    for p in me["pods"]:
        gpu = (p.get("machine") or {}).get("gpuDisplayName", "?")
        print(f"  - {p['id']} | {p['name']} | {p['desiredStatus']} | {gpu} | ${p.get('costPerHr', 0):.2f}/hr")

    print("\n80GB+ GPUs (1x GPU pricing):")
    gpus = [g for g in data["gpuTypes"] if (g.get("memoryInGb") or 0) >= 80]
    gpus.sort(key=lambda g: (g.get("lowestPrice") or {}).get("uninterruptablePrice") or 999.0)
    for g in gpus:
        lp = g.get("lowestPrice") or {}
        od = lp.get("uninterruptablePrice")
        if od:
            sp = lp.get("minimumBidPrice") or 0.0
            st = lp.get("stockStatus") or "?"
            print(f"  {g['id']:<38s} {g['memoryInGb']:>3d}GB | on-demand=${od:.2f}/hr | spot=${sp:.2f}/hr | stock={st}")


def find_ssh_pubkey() -> str:
    for name in ["muse_runpod.pub", "id_ed25519.pub", "id_rsa.pub"]:
        p = Path.home() / ".ssh" / name
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()
    return ""


def get_pod_ssh(pod_id: str) -> tuple[str, int] | None:
    q = """
    query($id: String!) {
      pod(input: { podId: $id }) {
        id name desiredStatus
        runtime {
          uptimeInSeconds
          ports { ip isIpPublic privatePort publicPort type }
        }
      }
    }
    """
    pod = gql(q, {"id": pod_id}).get("pod")
    if not pod or not pod.get("runtime"):
        return None
    for port in pod["runtime"].get("ports") or []:
        if port.get("privatePort") == 22 and port.get("isIpPublic"):
            return str(port["ip"]), int(port["publicPort"])
    return None


def cmd_launch(
    gpu_id: str,
    name: str,
    cloud_type: str,
    disk_gb: int,
    vol_gb: int,
    image: str,
    gpu_count: int = 1,
    min_vcpu: int = 8,
    min_ram_gb: int = 64,
    allowed_cuda: list[str] | None = None,
) -> str:
    pub = find_ssh_pubkey()
    env_list = [{"key": "PUBLIC_KEY", "value": pub}] if pub else []
    q = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus costPerHr imageName
        machine { gpuDisplayName }
      }
    }
    """
    inp = {
        "cloudType": cloud_type,
        "gpuCount": gpu_count,
        "volumeInGb": vol_gb,
        "containerDiskInGb": disk_gb,
        "minVcpuCount": min_vcpu,
        "minMemoryInGb": min_ram_gb,
        "gpuTypeId": gpu_id,
        "name": name,
        "imageName": image,
        "ports": "22/tcp",
        "volumeMountPath": "/workspace",
        "startSsh": True,
        "env": env_list,
    }
    if allowed_cuda:
        inp["allowedCudaVersions"] = allowed_cuda
    pod = gql(q, {"input": inp})["podFindAndDeployOnDemand"]
    print(
        f"DEPLOYED POD: {pod['id']} | {pod['name']} | {gpu_count}x "
        f"{(pod.get('machine') or {}).get('gpuDisplayName', gpu_id)} | ${pod.get('costPerHr', 0):.2f}/hr"
    )
    return str(pod["id"])


def cmd_wait_ssh(pod_id: str, timeout_s: int = 240) -> tuple[str, int]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        info = get_pod_ssh(pod_id)
        if info:
            ip, port = info
            print(f"SSH READY: root@{ip} -p {port}")
            return ip, port
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for SSH on pod {pod_id}")


def cmd_terminate(pod_id: str):
    q = """
    mutation($input: PodTerminateInput!) {
      podTerminate(input: $input)
    }
    """
    gql(q, {"input": {"podId": pod_id}})
    print(f"TERMINATED POD: {pod_id}")


def main():
    ap = argparse.ArgumentParser(description="RunPod launcher for Plato's Key")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")

    p_l = sub.add_parser("launch")
    p_l.add_argument("--gpu", default="NVIDIA H100 80GB HBM3")
    p_l.add_argument("--name", default="platos-key-ablation")
    p_l.add_argument("--cloud", default="ALL", choices=["ALL", "SECURE", "COMMUNITY"])
    p_l.add_argument("--disk", type=int, default=60)
    p_l.add_argument("--vol", type=int, default=150)
    p_l.add_argument("--image", default="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")
    p_l.add_argument("--wait", action="store_true")

    p_s = sub.add_parser("ssh-info")
    p_s.add_argument("--pod-id", required=True)

    p_t = sub.add_parser("terminate")
    p_t.add_argument("--pod-id", required=True)

    sub.add_parser("multi-status")

    args = ap.parse_args()
    if args.cmd == "status":
        cmd_status()
    elif args.cmd == "multi-status":
        q = """
        query {
          myself { clientBalance }
          gpuTypes {
            id memoryInGb
            p2: lowestPrice(input: { gpuCount: 2 }) { uninterruptablePrice stockStatus }
            p4: lowestPrice(input: { gpuCount: 4 }) { uninterruptablePrice stockStatus }
            p8: lowestPrice(input: { gpuCount: 8 }) { uninterruptablePrice stockStatus }
          }
        }
        """
        data = gql(q)
        print(f"RunPod Balance: ${data['myself']['clientBalance']:.2f}")
        rows = []
        for g in data["gpuTypes"]:
            mem = g.get("memoryInGb") or 0
            if mem >= 80:
                for cnt, k in [(2, "p2"), (4, "p4"), (8, "p8")]:
                    lp = g.get(k) or {}
                    pr = lp.get("uninterruptablePrice")
                    if pr and cnt * mem >= 300:
                        rows.append((pr * cnt, cnt, g["id"], cnt * mem, pr, lp.get("stockStatus") or "?"))
        rows.sort()
        for tot, cnt, gid, vram, per, st in rows:
            print(f"  {cnt}x {gid:<38s} ({vram:>4d}GB) | ${tot:>6.2f}/hr (${per:.2f}/gpu) | stock={st}")
    elif args.cmd == "launch":
        pid = cmd_launch(args.gpu, args.name, args.cloud, args.disk, args.vol, args.image)
        if args.wait:
            cmd_wait_ssh(pid)
    elif args.cmd == "ssh-info":
        info = get_pod_ssh(args.pod_id)
        print(json.dumps({"ip": info[0], "port": info[1]} if info else None))
    elif args.cmd == "terminate":
        cmd_terminate(args.pod_id)


if __name__ == "__main__":
    main()
