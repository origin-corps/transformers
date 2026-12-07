#!/usr/bin/env python3
"""GGUF generation smoke checks for fusion-model-server (single-model mode).

Builds a tiny synthetic GGUF *text* model in a temp directory (dense
single-layer arch, byte SPM vocab, deterministic weights), starts the
server with it, and proves real generation through the general GGUF
loader (slice/server-loader):

  POST /completion            prompt "say:"  -> content "fusion!"
  POST /v1/chat/completions   user "hi"      -> message    "fusion!"
  POST /tokenize              "hi"           -> byte token ids for h,i
  GET  /                                   -> UI-severed 404 (unchanged)

A second model with the same weights Q8_0-encoded (block-exact for
these integer weights) proves the loader's dequantize path, and a
third Q4_K-encoded model proves the shared K-super-block path.

Weights are chosen so the executed single-position graph is exact:
attention output and FFN down projections are zero, so each layer is
the identity on the residual stream and the logits are
``output_w @ rms_norm(tok_embd[token])`` with ``output_w`` encoding
the same bigram transitions as the FTINY001 smoke model
(``:``->f, f->u, u->s, s->i, i->o, o->n, n->!, !->EOS). Greedy
sampling must therefore produce exactly "fusion!" then stop.

A second variant (``nonzero_history=True``) has NONZERO identity
attention (q/k/v/output) and FFN (gate/up/down) weights and needs
real cross-position attention: the first generated token 'f' is
keyed (weight 16) to prompt token 'y' in the attention-averaged
history, not to the current prompt-final ':' — a single-position
decode that never folds prompt K/V cannot produce it. The remaining
steps follow bigram rows keyed by the current token (weight 8,
dominant via residual + self-attention + FFN), and ':' carries only a
tiny EOS fallback (0.01). Control prompt "a:" (no 'y' in history)
must therefore stop immediately with empty content. Expected
sequences were verified against an independent Python simulation of
the graph math (margins: first step 2x over the runner-up, later
steps >100, control EOS uniquely positive).

Negative paths prove unsupported containers/archs/tokenizer models
fail loudly by name at startup (no fake generation):
  - tokenizer.ggml.model = "bogus-tokenizer-xyz"
  - general.architecture = "bogus-arch-xyz"
  - a file with neither FTINY001 nor GGUF magic

Standalone script (not a pytest suite), mirroring
tests/model_server_generation_smoke.py conventions. Exits non-zero on
first failure.

Usage: python tests/model_server_gguf_generation_smoke.py [--exe PATH]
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

UNK, BOS, EOS = 0, 1, 2
BYTE0 = 3  # token id of byte 0x00; byte b -> BYTE0 + b
N_VOCAB = BYTE0 + 256
N_EMBD = 260
N_HEAD = 5
N_HEAD_KV = 5
HEAD_DIM = N_EMBD // N_HEAD  # 52, multiple of 4 (flash-attn alignment)
N_FF = 64
N_LAYER = 1
N_CTX_TRAIN = 512

# GGUF wire token_type integers (unknown/control/byte).
TOK_UNKNOWN, TOK_CONTROL, TOK_BYTE = 1, 4, 6

# Bigram transitions (byte values; -1 means the EOS token) — same map
# as the FTINY001 smoke model.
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

# GGUF metadata wire type codes.
MT_U32, MT_I32, MT_F32, MT_BOOL, MT_STR, MT_ARRAY = 4, 5, 6, 7, 8, 9


def _wire_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, wire_type: int, payload: bytes) -> bytes:
    return _wire_str(key) + struct.pack("<I", wire_type) + payload


def _kv_u32(key: str, value: int) -> bytes:
    return _kv(key, MT_U32, struct.pack("<I", value))


def _kv_f32(key: str, value: float) -> bytes:
    return _kv(key, MT_F32, struct.pack("<f", value))


def _kv_str(key: str, value: str) -> bytes:
    return _kv(key, MT_STR, _wire_str(value))


def _kv_str_array(key: str, values: list) -> bytes:
    payload = struct.pack("<IQ", MT_STR, len(values))
    payload += b"".join(_wire_str(v) for v in values)
    return _kv(key, MT_ARRAY, payload)


def _kv_f32_array(key: str, values: list) -> bytes:
    payload = struct.pack("<IQ", MT_F32, len(values))
    payload += struct.pack(f"<{len(values)}f", *values)
    return _kv(key, MT_ARRAY, payload)


def _kv_i32_array(key: str, values: list) -> bytes:
    payload = struct.pack("<IQ", MT_I32, len(values))
    payload += struct.pack(f"<{len(values)}i", *values)
    return _kv(key, MT_ARRAY, payload)


def align32(n: int) -> int:
    return (n + 31) & ~31


def encode_payload(data: list, tensor_wire_type: int) -> bytes:
    if tensor_wire_type == 0:  # F32
        return struct.pack(f"<{len(data)}f", *data)
    if tensor_wire_type == 8:  # Q8_0: f16 scale 1.0 + int8 quants, exact
        # for the integer-valued weights used here (0, 1, 8).
        assert len(data) % 32 == 0, "Q8_0 needs element count divisible by 32"
        out = bytearray()
        for base in range(0, len(data), 32):
            block = data[base:base + 32]
            for v in block:
                assert v == round(v) and -128 <= v <= 127, f"Q8_0 exactness: {v}"
            out += struct.pack("<H", 0x3C00)  # f16 1.0
            out += struct.pack("<32b", *[round(v) for v in block])
        return bytes(out)
    if tensor_wire_type == 12:  # Q4_K: exact for integer weights 0..15
        # Super-block scale d=1.0, dmin=0.0, every 32-element sub-block
        # scale code 1 / min code 0, so dequantized value == code.
        # Scales packing (12 bytes): sub 0..3 in bytes 0..3, mins 0..3
        # in bytes 4..7, subs 4..7 packed in bytes 8..11 (low nibble =
        # scale low 4 bits, high bits of bytes 0..3 hold scale bits 4-5).
        assert len(data) % 256 == 0, "Q4_K needs element count divisible by 256"
        out = bytearray()
        scales = bytes([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
        for base in range(0, len(data), 256):
            block = data[base:base + 256]
            for v in block:
                assert v == round(v) and 0 <= v <= 15, f"Q4_K exactness: {v}"
            out += struct.pack("<H", 0x3C00)  # f16 d = 1.0
            out += struct.pack("<H", 0x0000)  # f16 dmin = 0.0
            out += scales
            for g in range(4):
                for l in range(32):
                    lo = round(block[g * 64 + l])
                    hi = round(block[g * 64 + l + 32])
                    out.append(lo | (hi << 4))
        return bytes(out)
    raise ValueError(f"unsupported tensor wire type {tensor_wire_type}")


def write_gguf_model(path: Path, arch_wire: str = "llama",
                     tokenizer_model: str = "llama",
                     n_embd: int = N_EMBD, n_head: int = N_HEAD, n_ff: int = N_FF,
                     tensor_wire_type: int = 0,
                     nonzero_history: bool = False) -> None:
    head_dim = n_embd // n_head
    assert n_embd % n_head == 0 and head_dim % 4 == 0
    tokens = [("<unk>", TOK_UNKNOWN), ("<bos>", TOK_CONTROL), ("<eos>", TOK_CONTROL)]
    tokens += [(f"<0x{b:02X}>", TOK_BYTE) for b in range(256)]
    token_texts = [t for t, _ in tokens]
    token_types = [ty for _, ty in tokens]
    token_scores = [float(len(t.encode("utf-8"))) for t in token_texts]

    a = arch_wire
    kv = b"".join([
        _kv_str("general.architecture", a),
        _kv_str("general.name", "fusion-synthetic-gguf"),
        _kv_u32(f"{a}.context_length", N_CTX_TRAIN),
        _kv_u32(f"{a}.embedding_length", n_embd),
        _kv_u32(f"{a}.block_count", N_LAYER),
        _kv_u32(f"{a}.feed_forward_length", n_ff),
        _kv_u32(f"{a}.attention.head_count", n_head),
        _kv_u32(f"{a}.attention.head_count_kv", n_head),
        _kv_u32(f"{a}.attention.key_length", head_dim),
        _kv_u32(f"{a}.attention.value_length", head_dim),
        _kv_u32(f"{a}.rope.dimension_count", head_dim),
        _kv_f32(f"{a}.rope.freq_base", 10000.0),
        _kv_f32(f"{a}.attention.layer_norm_rms_epsilon", 1e-5),
        _kv_u32(f"{a}.vocab_size", N_VOCAB),
        _kv_str("tokenizer.ggml.model", tokenizer_model),
        _kv_str_array("tokenizer.ggml.tokens", token_texts),
        _kv_f32_array("tokenizer.ggml.scores", token_scores),
        _kv_i32_array("tokenizer.ggml.token_type", token_types),
        _kv_u32("tokenizer.ggml.bos_token_id", BOS),
        _kv_u32("tokenizer.ggml.eos_token_id", EOS),
        _kv_u32("tokenizer.ggml.unknown_token_id", UNK),
        _kv("tokenizer.ggml.add_bos_token", MT_BOOL, struct.pack("<B", 1)),
    ])

    def zeros(n):
        return [0.0] * n

    def ones(n):
        return [1.0] * n

    tok_embd = zeros(N_VOCAB * n_embd)
    for t in range(N_VOCAB):
        if t < n_embd:
            tok_embd[t * n_embd + t] = 1.0  # identity embeddings (padded width)

    out_w = zeros(N_VOCAB * n_embd)
    if nonzero_history:
        # History-keyed first token + current-token bigram chain + tiny
        # ':'->EOS fallback (see module docstring). Row = target token,
        # column = source coordinate (token id of the keying token).
        def keyed(row_token: int, coord_token: int, weight: float) -> None:
            out_w[row_token * n_embd + coord_token] = weight

        keyed(BYTE0 + ord("f"), BYTE0 + ord("y"), 16.0)
        for src, dst in [("f", "u"), ("u", "s"), ("s", "i"), ("i", "o"), ("o", "n")]:
            keyed(BYTE0 + ord(dst), BYTE0 + ord(src), 8.0)
        keyed(BYTE0 + ord("!"), BYTE0 + ord("n"), 8.0)
        keyed(EOS, BYTE0 + ord("!"), 8.0)
        keyed(EOS, BYTE0 + ord(":"), 0.01)
    else:
        for t in range(N_VOCAB):
            if t == BOS:
                nxt = BYTE0 + ord("f")
            elif t >= BYTE0 and (t - BYTE0) in TRANSITIONS:
                target = TRANSITIONS[t - BYTE0]
                nxt = EOS if target < 0 else BYTE0 + target
            else:
                nxt = EOS
            out_w[nxt * n_embd + t] = 8.0

    def identity(n: int) -> list:
        data = zeros(n * n)
        for i in range(n):
            data[i * n + i] = 1.0
        return data

    if nonzero_history:
        assert head_dim * n_head == n_embd and n_ff == n_embd
        attn_q = attn_k = attn_v = attn_o = identity(n_embd)
        ffn_gate = ffn_up = ffn_down = identity(n_embd)
    else:
        attn_q = attn_k = attn_v = zeros(n_embd * head_dim * n_head)
        attn_o = zeros(head_dim * n_head * n_embd)
        ffn_gate = ffn_up = zeros(n_embd * n_ff)
        ffn_down = zeros(n_ff * n_embd)

    # (name, fusion dims {ne0, ne1}, flat data in fusion order)
    tensors = [
        ("token_embd.weight", [n_embd, N_VOCAB], tok_embd),
        ("output_norm.weight", [n_embd], ones(n_embd)),
        ("output.weight", [n_embd, N_VOCAB], out_w),
        ("blk.0.attn_norm.weight", [n_embd], ones(n_embd)),
        ("blk.0.attn_q.weight", [n_embd, head_dim * n_head], attn_q),
        ("blk.0.attn_k.weight", [n_embd, head_dim * n_head], attn_k),
        ("blk.0.attn_v.weight", [n_embd, head_dim * n_head], attn_v),
        ("blk.0.attn_output.weight", [head_dim * n_head, n_embd], attn_o),
        ("blk.0.ffn_norm.weight", [n_embd], ones(n_embd)),
        ("blk.0.ffn_gate.weight", [n_embd, n_ff], ffn_gate),
        ("blk.0.ffn_up.weight", [n_embd, n_ff], ffn_up),
        ("blk.0.ffn_down.weight", [n_ff, n_embd], ffn_down),
    ]
    payloads = [encode_payload(data, tensor_wire_type) for _n, _d, data in tensors]

    n_kv = 22  # number of entries in the kv list above
    offsets = []
    running = 0
    for payload in payloads:
        offsets.append(running)
        running = align32(running + len(payload))

    tensor_infos = b""
    for (name, dims, _data), offset in zip(tensors, offsets):
        wire_dims = list(reversed(dims))  # GGUF wire order (innermost first)
        tensor_infos += _wire_str(name)
        tensor_infos += struct.pack("<I", len(wire_dims))
        for d in wire_dims:
            tensor_infos += struct.pack("<Q", d)
        tensor_infos += struct.pack("<IQ", tensor_wire_type, offset)

    # The header size depends on tensor infos; recompute alignment with
    # the full header (offsets are relative to the aligned data start,
    # so the tensor-info bytes themselves do not shift payloads).
    full_header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), n_kv) + kv + tensor_infos
    data_start = align32(len(full_header))

    out = bytearray(full_header)
    out += b"\x00" * (data_start - len(out))
    for payload, offset in zip(payloads, offsets):
        target = data_start + offset
        if len(out) < target:
            out += b"\x00" * (target - len(out))
        out += payload
    path.write_bytes(bytes(out))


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


def server_args(exe: Path, port: int, model_path: Path) -> list:
    return [
        str(exe),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model", str(model_path),
        "--parallel", "1",
        "--ctx-size", "512",
        "--batch-size", "32",
        "--ubatch-size", "32",
        "--cache-ram", "0",
    ]


def check_loud_failure(exe: Path, model_path: Path, expect_text: str, label: str) -> None:
    port = free_port()
    proc = subprocess.Popen(
        server_args(exe, port, model_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.time() + 20.0
        while time.time() < deadline and proc.poll() is None:
            time.sleep(0.25)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            check(label, False, "server kept running instead of failing loudly")
        output = proc.stdout.read() if proc.stdout else ""
        check(label, expect_text in output,
              f"-> exit={proc.returncode}, output tail={output[-300:]!r}")
    finally:
        if proc.poll() is None:
            proc.terminate()


def check_greedy_completion(exe: Path, model_path: Path, timeout: float, label: str,
                            prompt: str = "say:", expected: str = EXPECTED) -> None:
    port = free_port()
    proc = subprocess.Popen(
        server_args(exe, port, model_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.time() + timeout
        health = None
        while time.time() < deadline:
            if proc.poll() is not None:
                output = proc.stdout.read() if proc.stdout else ""
                check(label, False, f"server exited early: {output[-2000:]!r}")
            try:
                health = request(port, "GET", "/health")
                if health[0] == 200:
                    break
            except Exception:
                pass
            time.sleep(0.25)
        check(f"{label}: /health 200", health is not None and health[0] == 200, f"-> {health}")
        status, body = request(
            port, "POST", "/completion",
            json.dumps({"prompt": prompt, "n_predict": 16, "temperature": 0.0}).encode(),
        )
        check(f"{label}: /completion 200", status == 200, f"-> HTTP {status}: {body[:200]}")
        content = json.loads(body).get("content", "")
        check(f"{label}: greedy content is exactly {expected!r}", content == expected,
              f"-> content={content!r}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser()
    repo = Path(__file__).resolve().parent.parent
    parser.add_argument("--exe", default=str(repo / ".ztmp" / "build-srvload" / "fusion-model-server.exe"))
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    exe = Path(args.exe)
    if not exe.exists():
        print(f"server executable not found: {exe}")
        return 2

    with tempfile.TemporaryDirectory(prefix="fusion-gguf-") as td:
        td_path = Path(td)
        model_path = td_path / "tiny.gguf"
        write_gguf_model(model_path)

        port = free_port()
        proc = subprocess.Popen(
            server_args(exe, port, model_path),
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
            check("/health responds 200 in GGUF single-model mode",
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
            check("POST /completion returns real GGUF-generated content 'fusion!'",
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
            check("POST /v1/chat/completions returns real GGUF-generated content 'fusion!'",
                  chat_content == EXPECTED, f"-> content={chat_content!r} full={body[:400]}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

        # Quantized variant: same exact weights Q8_0-encoded (dims are
        # multiples of 32 here), proving the loader's dequantize-to-F32
        # path end-to-end through the executor.
        q8_model_path = td_path / "tiny_q8_0.gguf"
        write_gguf_model(q8_model_path, n_embd=288, n_head=6, n_ff=96,
                         tensor_wire_type=8)
        check_greedy_completion(exe, q8_model_path, args.timeout, "Q8_0 GGUF")

        # Q4_K variant: same exact integer weights K-encoded (dims are
        # multiples of 256 here), proving the shared dequantizer's
        # Q4_K path end-to-end through the executor.
        q4k_model_path = td_path / "tiny_q4_k.gguf"
        write_gguf_model(q4k_model_path, n_embd=256, n_head=4, n_ff=256,
                         tensor_wire_type=12)
        check_greedy_completion(exe, q4k_model_path, args.timeout, "Q4_K GGUF")

        # Nonzero attention/FFN variant: prompt ingestion must fold
        # every prompt position into KV/state, or the history-keyed
        # first token 'f' cannot be produced. Prompt "say:" (length
        # > 1 incl. prefix bytes), then multi-step greedy generation.
        nz_model_path = td_path / "tiny_nonzero.gguf"
        write_gguf_model(nz_model_path, n_embd=260, n_head=5, n_ff=260,
                         nonzero_history=True)
        check_greedy_completion(exe, nz_model_path, args.timeout,
                                "nonzero-attention GGUF")
        # Control: without 'y' in the prompt history the trigger row
        # scores zero and only the tiny ':'->EOS fallback fires.
        check_greedy_completion(exe, nz_model_path, args.timeout,
                                "nonzero-attention GGUF control (no history trigger)",
                                prompt="a:", expected="")

        # Negative paths: unsupported tokenizer model / arch / container
        # must fail loudly by name at startup, never fake generation.
        bad_tok_path = td_path / "bad_tokenizer.gguf"
        write_gguf_model(bad_tok_path, tokenizer_model="bogus-tokenizer-xyz")
        check_loud_failure(
            exe, bad_tok_path,
            "unsupported tokenizer model 'bogus-tokenizer-xyz'",
            "unsupported tokenizer model fails loudly by name")

        bad_arch_path = td_path / "bad_arch.gguf"
        write_gguf_model(bad_arch_path, arch_wire="bogus-arch-xyz")
        check_loud_failure(
            exe, bad_arch_path,
            "unknown architecture wire name",
            "unknown arch wire name fails loudly by name")

        bad_magic_path = td_path / "not_a_model.bin"
        bad_magic_path.write_bytes(b"NOPE" + b"\x00" * 64)
        check_loud_failure(
            exe, bad_magic_path,
            "unsupported model container",
            "bad container magic fails loudly by name")

    print("gguf generation smoke: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
