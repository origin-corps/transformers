#!/usr/bin/env python3
"""Smoke checks for fusion-model-server in router (no-model) mode.

Standalone script (not a pytest suite): starts the server on a free port,
waits for /health, then checks the HTTP surface that needs no model
runtime: /health, /props, /models, the UI-severed GET / JSON error, and
the service-worker cleanup route. Exits non-zero on the first failure.

Usage: python tests/model_server_smoke.py [--exe PATH] [--timeout SECONDS]
"""

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(port: int, method: str, path: str, body: bytes | None = None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            return res.status, res.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", "replace")


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name} {detail}".rstrip())
    if not condition:
        raise SystemExit(1)


def main() -> int:
    parser = argparse.ArgumentParser()
    repo = Path(__file__).resolve().parent.parent
    parser.add_argument("--exe", default=str(repo / "build-l3" / "fusion-model-server.exe"))
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()

    exe = Path(args.exe)
    if not exe.exists():
        print(f"server executable not found: {exe}")
        return 2

    port = free_port()
    proc = subprocess.Popen(
        [str(exe), "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.time() + args.timeout
        health = None
        while time.time() < deadline:
            if proc.poll() is not None:
                output = proc.stdout.read() if proc.stdout else ""
                print("server exited early:\n" + output)
                return 1
            try:
                health = request(port, "GET", "/health")
                if health[0] == 200:
                    break
            except Exception:
                pass
            time.sleep(0.25)
        check("/health responds 200 in router mode", health is not None and health[0] == 200, f"-> {health}")
        health_json = json.loads(health[1])
        check("/health JSON status is ok", health_json.get("status") == "ok", f"-> {health_json}")

        status, body = request(port, "GET", "/props")
        check("/props responds 200", status == 200, f"-> HTTP {status}")
        props = json.loads(body)
        check("/props is a JSON object", isinstance(props, dict))
        check("/props carries cors_proxy_enabled=false by default", props.get("cors_proxy_enabled") is False)

        status, body = request(port, "GET", "/models")
        check("/models responds 200 in router mode (empty list)", status == 200, f"-> HTTP {status}: {body[:120]}")

        status, body = request(port, "GET", "/")
        root_json = json.loads(body) if body else {}
        check("GET / is the UI-severed JSON error (404)", status == 404 and "No frontend is bundled" in json.dumps(root_json),
              f"-> HTTP {status}: {body[:160]}")

        status, body = request(port, "GET", "/sw.js")
        check("service-worker cleanup route kept (unregister worker)", status == 200 and "unregister" in body,
              f"-> HTTP {status}")

        status, body = request(port, "POST", "/tokenize", b'{"content":"hello"}')
        check("POST /tokenize without models is a JSON error, not a crash", status >= 400, f"-> HTTP {status}: {body[:160]}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    print("smoke: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
