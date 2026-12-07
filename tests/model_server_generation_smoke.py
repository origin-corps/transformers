#!/usr/bin/env python3
"""Generation smoke checks for fusion-model-server in single-model mode.

Generates an FTINY001 tiny test model (byte vocab, identity token
embeddings, bigram transition output weights) in a temp directory,
starts the server with it, and proves one real completion round-trip
per endpoint:

  POST /completion            prompt "say:"  -> content "fusion!"
  POST /v1/chat/completions   user "hi"      -> message    "fusion!"
  POST /tokenize              "hi"           -> byte token ids for h,i

The tiny graph executed by the server is
  logits = scale(silu(rms_norm(out_w @ tok_embd[last_token])))
with out_w encoding the bigram transitions ':'->f, f->u, u->s, s->i,
i->o, o->n, n->!, !->EOS, so greedy sampling must produce exactly
"fusion!" then stop. (A pure bigram cannot emit a repeated letter
twice in a row from the same state, hence letters stay distinct.)

Standalone script (not a pytest suite), mirroring
tests/model_server_smoke.py conventions. Exits non-zero on first failure.

Usage: python tests/model_server_generation_smoke.py [--exe PATH]
"""

import argparse
import json
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

MAGIC = b"FTINY001"
UNK, BOS, EOS = 0, 1, 2
BYTE0 = 3  # token id of byte 0x00; byte b -> BYTE0 + b
N_VOCAB = BYTE0 + 256
N_EMBD = N_VOCAB
N_CTX_TRAIN = 512
ATTR_UNKNOWN = 1 << 0
ATTR_CONTROL = 1 << 3
ATTR_BYTE = 1 << 5

# Bigram transitions (byte values; -1 means the EOS token).
TRANSITIONS = {
    ord(":"): ord("f"),
    ord("\n"): ord("f"),
    ord(">"): ord("f"),
    0x81: ord("f"),  # last byte of the metaspace escape for " "
    ord("f"): ord("u"),
    ord("u"): ord("s"),
    ord("s"): ord("i"),
    ord("i"): ord("o"),
    ord("o"): ord("n"),
    ord("n"): ord("!"),
    ord("!"): -1,
}
EXPECTED = "fusion!"


def write_tiny_model(path: Path) -> None:
    tokens = [("<unk>", ATTR_UNKNOWN), ("<bos>", ATTR_CONTROL), ("<eos>", ATTR_CONTROL)]
    tokens += [(f"<0x{b:02X}>", ATTR_BYTE) for b in range(256)]

    tok_embd = [0.0] * (N_VOCAB * N_EMBD)
    for t in range(N_VOCAB):
        tok_embd[t * N_EMBD + t] = 1.0  # identity embeddings

    out_w = [0.0] * (N_VOCAB * N_EMBD)
    for t in range(N_VOCAB):
        if t == BOS:
            nxt = BYTE0 + ord("f")
        elif t >= BYTE0 and (t - BYTE0) in TRANSITIONS:
            target = TRANSITIONS[t - BYTE0]
            nxt = EOS if target < 0 else BYTE0 + target
        else:
            nxt = EOS
        out_w[nxt * N_EMBD + t] = 8.0

    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<6I", N_VOCAB, N_EMBD, N_CTX_TRAIN, BOS, EOS, 0xFFFFFFFF))
        f.write(struct.pack("<2f", 1e-5, 2.0))
        for text, attr in tokens:
            raw = text.encode("ascii")
            f.write(struct.pack("<I", len(raw)))
            f.write(raw)
            f.write(struct.pack("<I", attr))
        f.write(struct.pack(f"<{len(tok_embd)}f", *tok_embd))
        f.write(struct.pack(f"<{len(out_w)}f", *out_w))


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
        with urllib.request.urlopen(req, timeout=30) as res:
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
    parser.add_argument("--exe", default=str(repo / ".ztmp" / "build-srvgen" / "fusion-model-server.exe"))
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    exe = Path(args.exe)
    if not exe.exists():
        print(f"server executable not found: {exe}")
        return 2

    with tempfile.TemporaryDirectory(prefix="fusion-tiny-") as td:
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

            status, body = request(port, "GET", "/")
            root = json.loads(body) if body else {}
            check("GET / is still the UI-severed JSON error (404)",
                  status == 404 and "No frontend is bundled" in json.dumps(root),
                  f"-> HTTP {status}")

            status, body = request(port, "POST", "/tokenize", b'{"content":"hi"}')
            check("POST /tokenize responds 200", status == 200, f"-> HTTP {status}: {body[:200]}")
            tok_json = json.loads(body)
            toks = tok_json.get("tokens") or []
            expect_hi = [BYTE0 + ord("h"), BYTE0 + ord("i")]
            check("POST /tokenize maps 'hi' to byte tokens h,i (BOS prefix optional)",
                  toks[-2:] == expect_hi, f"-> tokens={toks}")

            status, body = request(
                port, "POST", "/completion",
                json.dumps({"prompt": "say:", "n_predict": 16, "temperature": 0.0}).encode(),
            )
            check("POST /completion responds 200", status == 200, f"-> HTTP {status}: {body[:300]}")
            cmpl = json.loads(body)
            content = cmpl.get("content", cmpl.get("text", ""))
            check("POST /completion returns real generated content 'fusion!'",
                  content == EXPECTED, f"-> content={content!r} full={body[:400]}")

            status, body = request(
                port, "POST", "/v1/chat/completions",
                json.dumps({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                }).encode(),
            )
            check("POST /v1/chat/completions responds 200", status == 200, f"-> HTTP {status}: {body[:300]}")
            chat = json.loads(body)
            choices = chat.get("choices") or []
            message = (choices[0].get("message") or {}) if choices else {}
            chat_content = message.get("content", "")
            check("POST /v1/chat/completions returns real generated content 'fusion!'",
                  chat_content == EXPECTED, f"-> content={chat_content!r} full={body[:400]}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    print("generation smoke: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
