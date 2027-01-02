#!/usr/bin/env python3
"""Stage a Kaggle kernel and push it, then wait for the run to finish and fetch its output.

This is the automation companion for notebooks/Strata_Kaggle_Launcher.ipynb.
It resolves the Kaggle username from KAGGLE_API_TOKEN (so the placeholder in
kernel-metadata.json does not have to be edited), stages a clean push directory,
runs `kaggle kernels push`, streams the live log, polls the session status, and
downloads the output files on success.

Requirements:
  - Python 3.11+
  - `kaggle` CLI 2.2.6+ on PATH (or pip-installable)
  - KAGGLE_API_TOKEN environment variable (a KGAT_ token) OR legacy
    KAGGLE_USERNAME + KAGGLE_KEY
  - The KAGGLE_API_TOKEN secret attached to the kernel in the Kaggle editor
    (Add-ons -> Secrets) -- this cannot be done through the API.

Usage:
  KAGGLE_API_TOKEN=... python scripts/kaggle_push.py \\
      --slug strata-kaggle-smoke \\
      --dataset-source your-username/strata-model-gyro-gyro-s \\
      --dataset-source your-username/strata-runtime-cache \\
      --timeout 3600
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO_ROOT / "notebooks" / "Strata_Kaggle_Launcher.ipynb"
METADATA_TEMPLATE = REPO_ROOT / "notebooks" / "kernel-metadata.json"
CPU_SMOKE_DIR = REPO_ROOT / "kaggle-cpu-smoke"
INTROSPECT_URL = "https://api.kaggle.com/v1/security.OAuthService/IntrospectToken"


def _run(cmd, *, env=None, check=True, capture=True):
    result = subprocess.run(
        cmd, text=True, stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None, env=env,
    )
    if capture and result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n", flush=True)
    if check and result.returncode != 0:
        raise RuntimeError(
            "Command failed (" + str(result.returncode) + "): " + " ".join(cmd)
            + ("\n" + (result.stdout or "")[-4000:] if capture else "")
        )
    return result


def _resolve_username(token):
    import requests
    try:
        response = requests.post(
            INTROSPECT_URL,
            headers={"Authorization": "Bearer " + token},
            json={"token": token},
            timeout=30,
        )
        if response.ok:
            body = response.json()
            if isinstance(body, dict) and body.get("active") and body.get("username"):
                return str(body["username"]).strip()
    except Exception:
        pass
    return None


def _ensure_cli():
    if shutil.which("kaggle"):
        return
    print("kaggle CLI not found; attempting pip install...", flush=True)
    _run([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "kaggle"], check=True)
    if not shutil.which("kaggle"):
        raise RuntimeError("kaggle CLI is still not on PATH after install.")


def _resolve_credentials():
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        username = os.environ.get("KAGGLE_USERNAME") or _resolve_username(token)
        if not username:
            raise RuntimeError(
                "Could not resolve the Kaggle username from KAGGLE_API_TOKEN. "
                "Set KAGGLE_USERNAME explicitly."
            )
        return username, {"KAGGLE_API_TOKEN": token}
    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if username and key:
        return username, {"KAGGLE_USERNAME": username, "KAGGLE_KEY": key}
    raise RuntimeError(
        "Set KAGGLE_API_TOKEN (recommended) or KAGGLE_USERNAME + KAGGLE_KEY."
    )


def _stage(username, slug, dataset_sources, staging, mode="notebook"):
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    if mode == "cpu-smoke":
        metadata_template = CPU_SMOKE_DIR / "kernel-metadata.json"
        code_file = "run_tests.py"
        shutil.copy2(CPU_SMOKE_DIR / code_file, staging / code_file)
    else:
        metadata_template = METADATA_TEMPLATE
        code_file = "Strata_Kaggle_Launcher.ipynb"
        shutil.copy2(NOTEBOOK, staging / code_file)
    metadata = json.loads(metadata_template.read_text(encoding="utf-8"))
    metadata["id"] = username + "/" + slug
    # Title must slugify to the id slug, otherwise Kaggle warns and the
    # returned kernel slug differs from the one we poll.
    metadata["title"] = slug.replace("-", " ").title()
    metadata["dataset_sources"] = list(dataset_sources)
    metadata["code_file"] = code_file
    (staging / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return staging


def _kernel_ref(username, slug):
    return username + "/" + slug


def _poll_status(kernel_ref, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = subprocess.run(
            ["kaggle", "kernels", "status", kernel_ref],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        output = result.stdout or ""
        print(output, end="" if output.endswith("\n") else "\n", flush=True)
        lowered = output.lower()
        if "complete" in lowered:
            return "COMPLETE"
        if "error" in lowered or "cancel" in lowered:
            return "ERROR"
        time.sleep(15)
    return "TIMEOUT"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", help="Kaggle username (auto-resolved from token if omitted)")
    parser.add_argument("--mode", choices=["notebook", "cpu-smoke"], default="notebook",
                        help="what to push: full notebook or CPU-only helper unit tests")
    parser.add_argument("--slug", default=None, help="kernel slug (default depends on --mode)")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4", help="accelerator id")
    parser.add_argument("--timeout", type=int, default=3600, help="max run time in seconds")
    parser.add_argument("--dataset-source", action="append", default=[], help="dataset to attach (repeatable)")
    parser.add_argument("--staging", default="/tmp/strata-kaggle-push", help="staging directory")
    args = parser.parse_args()
    if not args.slug:
        args.slug = "strata-kaggle-cpu-smoke" if args.mode == "cpu-smoke" else "strata-kaggle-smoke"

    _ensure_cli()
    username, extra_env = _resolve_credentials()
    if args.username:
        username = args.username
    env = os.environ.copy()
    env.update(extra_env)

    staging = Path(args.staging)
    _stage(username, args.slug, args.dataset_source, staging, mode=args.mode)
    kernel_ref = _kernel_ref(username, args.slug)
    # (may be overridden from the push output URL above)
    print("Staged kernel at", staging, flush=True)
    print("Kernel ref:", kernel_ref, flush=True)

    push = subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(staging),
         "--accelerator", args.accelerator, "-t", str(args.timeout)],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
    )
    print(push.stdout or "", end="" if (push.stdout or "").endswith("\n") else "\n", flush=True)
    if push.returncode != 0:
        raise SystemExit("kaggle kernels push failed (exit " + str(push.returncode) + ")")

    # Kaggle derives the kernel slug from the title; use the slug from the
    # returned URL so polling/logs match the real kernel.
    import re as _re
    match = _re.search(r"kaggle\.com/code/([^/\s]+)/(\S+)", push.stdout or "")
    if match:
        username = match.group(1)
        kernel_ref = username + "/" + match.group(2).rstrip()

    # Stream logs in the background while polling status.
    log_proc = subprocess.Popen(
        ["kaggle", "kernels", "logs", kernel_ref, "-f"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
    )

    def pump_logs():
        try:
            for line in log_proc.stdout:
                print(line, end="", flush=True)
        except Exception:
            pass

    threading.Thread(target=pump_logs, daemon=True).start()

    status = _poll_status(kernel_ref, args.timeout + 300)
    try:
        log_proc.terminate()
        log_proc.wait(timeout=10)
    except Exception:
        log_proc.kill()

    print("Final status:", status, flush=True)
    if status != "COMPLETE":
        # Print the saved log tail for diagnosis.
        result = subprocess.run(
            ["kaggle", "kernels", "logs", kernel_ref],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
        )
        print((result.stdout or "")[-8000:], flush=True)
        raise SystemExit("Kernel did not complete successfully: " + status)

    out_dir = REPO_ROOT / "kaggle-output"
    out_dir.mkdir(exist_ok=True)
    _run(["kaggle", "kernels", "output", kernel_ref, "-p", str(out_dir), "-o"], env=env, check=False)
    print("Output downloaded to", out_dir, flush=True)


if __name__ == "__main__":
    main()
