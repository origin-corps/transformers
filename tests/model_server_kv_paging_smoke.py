#!/usr/bin/env python3
"""Endpoint smoke for the paged-KV block accounting layer.

Reuses the FTINY001 tiny-model harness from
tests/model_server_generation_smoke.py, starts fusion-model-server in
single-model mode, and proves:

  GET /props carries a "kv_paging" object (enabled, pool sized to the
  total context at 16 tokens/block, block partition frees+active+cached
  == total), a real /completion round-trip still returns "fusion!", and
  after completion the slot's tracked sequence is released again
  (active_sequences/tracked_tokens back to 0). A second identical
  completion also works (prefix-cache reuse path stays healthy).

Standalone script (not a pytest suite), mirroring the existing
tests/model_server_*smoke.py conventions. Exits non-zero on first failure.

Usage: python tests/model_server_kv_paging_smoke.py [--exe PATH]
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_server_generation_smoke import EXPECTED, check, free_port, request, write_tiny_model


def kv_paging(props: dict) -> dict:
    kp = props.get("kv_paging")
    check("/props carries a kv_paging object", isinstance(kp, dict), f"-> {kp}")
    return kp


def check_partition(kp: dict) -> None:
    total = kp.get("total_blocks")
    parts = kp.get("free_blocks", -1) + kp.get("active_blocks", -1) + kp.get("cached_blocks", -1)
    check("kv_paging block partition sums to total_blocks", total is not None and parts == total,
          f"-> free+active+cached={parts} total={total}")


def main() -> int:
    parser = argparse.ArgumentParser()
    repo = Path(__file__).resolve().parent.parent
    parser.add_argument("--exe", default=str(repo / ".ztmp" / "build-srvgen" / "fusion-model-server.exe"))
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    exe = Path(args.exe)
    if not exe.exists():
        print(f"server executable not found: {exe}")
        return 2

    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="fusion-tiny-kv-") as td:
        model_path = Path(td) / "tiny.ftiny"
        write_tiny_model(model_path)

        port = free_port()
        proc = subprocess.Popen(
            [
                str(exe),
                "--host", "127.0.0.1",
                "--port", str(port),
                "--model", str(model_path),
                "--parallel", "1",
                "--ctx-size", "512",
                "--batch-size", "32",
                "--ubatch-size", "32",
                "--cache-ram", "0",
            ],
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
                    print("server exited early:\n" + output[-4000:])
                    return 1
                try:
                    health = request(port, "GET", "/health")
                    if health[0] == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.25)
            check("/health responds 200 in single-model mode",
                  health is not None and health[0] == 200, f"-> {health}")

            status, body = request(port, "GET", "/props")
            check("GET /props responds 200", status == 200, f"-> HTTP {status}")
            kp = kv_paging(json.loads(body))
            check("kv_paging is enabled in single-model mode", kp.get("enabled") is True, f"-> {kp}")
            check("kv_paging tokens_per_block is 16", kp.get("tokens_per_block") == 16, f"-> {kp}")
            # ctx-size 512 over a single slot: pool = ceil(512/16) = 32 blocks.
            check("kv_paging total_blocks == ceil(512/16) == 32", kp.get("total_blocks") == 32, f"-> {kp}")
            check_partition(kp)

            for round_no in (1, 2):
                status, body = request(
                    port, "POST", "/completion",
                    json.dumps({"prompt": "say:", "n_predict": 16, "temperature": 0.0}).encode(),
                )
                check(f"POST /completion round {round_no} responds 200", status == 200, f"-> HTTP {status}")
                cmpl = json.loads(body)
                content = cmpl.get("content", cmpl.get("text", ""))
                check(f"POST /completion round {round_no} returns 'fusion!'",
                      content == EXPECTED, f"-> content={content!r}")

                status, body = request(port, "GET", "/props")
                check(f"GET /props after round {round_no} responds 200", status == 200, f"-> HTTP {status}")
                kp = kv_paging(json.loads(body))
                check(f"round {round_no}: tracked sequence released (active_sequences==0)",
                      kp.get("active_sequences") == 0, f"-> {kp}")
                check(f"round {round_no}: tracked_tokens back to 0",
                      kp.get("tracked_tokens") == 0, f"-> {kp}")
                check_partition(kp)

            # A prompt longer than one block (16 tokens) must leave a
            # cached prefix block behind after release: only possible if
            # launch-time tracking really recorded the prompt tokens.
            status, body = request(
                port, "POST", "/completion",
                json.dumps({"prompt": "a" * 40, "n_predict": 1, "temperature": 0.0}).encode(),
            )
            check("POST /completion long-prompt responds 200", status == 200, f"-> HTTP {status}: {body[:200]}")
            status, body = request(port, "GET", "/props")
            kp = kv_paging(json.loads(body))
            check("long prompt: sequence released again (active_sequences==0)",
                  kp.get("active_sequences") == 0, f"-> {kp}")
            check("long prompt: full prompt blocks retained in prefix cache (cached_blocks>=1)",
                  (kp.get("cached_blocks") or 0) >= 1, f"-> {kp}")
            check_partition(kp)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    print("kv_paging smoke: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
