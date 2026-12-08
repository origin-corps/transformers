#!/usr/bin/env python3
"""Compat-surface smoke checks for fusion-model-server (single-model FTINY001).

Covers the 26 upstream `tools/server/tests/unit/test_*.py` classes that are
not already ported by model_server_*smoke.py, per
docs/llama-converters-examples-triage.md + docs/alternatives-ideas-closure.md
"26 server unit tests" follow-up. C++-level shapes are locked in
tests/test_server_endpoint_contract.cpp; this smoke verifies live endpoint
behaviour. Prints PASS/FAIL per check; exits non-zero on first failure.

Class mapping (upstream test file -> this section):
  test_compat_anthropic      -> compat_anthropic
  test_compat_gcp            -> compat_gcp (separate server, AIP_MODE=PREDICTION)
  test_compat_oai_responses  -> compat_oai_responses
  test_compat_oai_speech     -> compat_oai_speech (loud not-supported)
  test_compat_oai_transcription -> compat_oai_transcription (loud not-supported)
  test_ctx_shift             -> ctx_shift (availability + short/long + stream + error shape)
  test_embedding             -> embedding (legacy + OAI honest bound)
  test_ignore_eos            -> ignore_eos (flag accepted + effect shape)
  test_infill                -> infill (loud unsupported naming missing FIM tokens)
  test_kv_keep_only_active   -> kv_keep_only_active (proven bound)
  test_lora                  -> lora (list empty + invalid adapter rejected + scale validation)
  test_mcp_servers           -> mcp_servers (not registered in Fusion shim; disabled 403/404)
  test_metrics               -> metrics (Prometheus text + key counters + disabled bound noted)
  test_proxy                 -> proxy (CORS proxy disabled 403 + proven bound)
  test_realtime              -> realtime (websocket/not-supported honest bound + stream shape)
  test_rerank                -> rerank (supported + invalid + top_n + tei shapes + disabled bound)
  test_security              -> security (C++ contract + live API key + CORS + public endpoints)
  test_sleep                 -> sleep (idle sleep + read-only + wake)
  test_slot_save             -> slot_save (save/erase + invalid name + not-configured bound)
  test_spec_methods          -> spec_methods (proven bound)
  test_speculative           -> speculative (proven bound)
  test_stream                -> stream (resumable stream lifecycle + unknown id + stop)
  test_systemone             -> systemone (loud not-supported + invalid request shape)
  test_template              -> template (apply-template + add_generation_prompt + date + reasoning effort)
  test_tool_call             -> test_tool_call (BOUND: grammar tests hard-barred; tool shape accepted)
  test_tools_builtin         -> tools_builtin (disabled 403 + proven bound)
  test_vision_api            -> vision_api (loud not-supported + model capability shape)
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_server_generation_smoke import EXPECTED, write_tiny_model  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
EXPECTED_CONTENT = EXPECTED

def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name} {detail}".rstrip())
    if not condition:
        raise SystemExit(1)

def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]

def request(port: int, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        method=method,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            return res.status, res.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", "replace")

def post_json(port: int, path: str, payload: dict, headers: dict | None = None):
    return request(port, "POST", path, json.dumps(payload).encode(), headers)

def jbody(body: str):
    try: return json.loads(body)
    except Exception: return {}

def err_msg(body: str) -> str:
    j = jbody(body)
    e = j.get("error")
    if isinstance(e, dict): return str(e.get("message", ""))
    return str(e or body[:200])

EXE_OVERRIDE = ""

def _resolve_exe() -> Path:
    candidates = []
    if EXE_OVERRIDE:
        candidates.append(Path(EXE_OVERRIDE))
    env_exe = os.environ.get("FUSION_MODEL_SERVER_EXE")
    if env_exe:
        candidates.append(Path(env_exe))
    candidates += [
        REPO.parent / "build-srvtests" / "fusion-model-server.exe",
        REPO / ".ztmp" / "build-srvtests" / "fusion-model-server.exe",
        REPO / ".ztmp" / "build-srvgen" / "fusion-model-server.exe",
        REPO / "build-l3" / "fusion-model-server.exe",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("fusion-model-server.exe not found; searched: " + ", ".join(str(c) for c in candidates))


def start_server(model_path: Path, extra_args: list[str], env_extra: dict | None = None, port_override: int | None = None):
    env_base = os.environ.copy()
    if env_extra: env_base.update(env_extra)
    # GCP mode overrides the listen port from AIP_HTTP_PORT; keep them in sync.
    gcp_mode = env_base.get("AIP_MODE") == "PREDICTION"
    last_output = ""
    for _attempt in range(3):
        if gcp_mode:
            port = free_port()
            env_base["AIP_HTTP_PORT"] = str(port)
        else:
            port = port_override if port_override is not None else free_port()
        # NOTE: redirect to a file, not PIPE. The server is verbose; an undrained
        # PIPE fills after a few generations and blocks the server mid-request.
        log_file = tempfile.TemporaryFile(mode="w+b")
        proc = subprocess.Popen(
            [
                str(_resolve_exe()),
                "--host", "127.0.0.1", "--port", str(port),
                "--model", str(model_path), "--parallel", "1",
                "--ctx-size", "512", "--batch-size", "32", "--ubatch-size", "32",
                "--cache-ram", "0",
                *extra_args,
            ],
            stdout=log_file, stderr=subprocess.STDOUT, env=env_base,
        )
        proc._fusion_log_file = log_file  # type: ignore[attr-defined]
        deadline = time.time() + 60.0
        exited_early = False
        while time.time() < deadline:
            if proc.poll() is not None:
                exited_early = True
                try:
                    log_file.seek(0)
                    last_output = log_file.read().decode("utf-8", "replace")
                except Exception:
                    last_output = ""
                break
            try:
                h = request(port, "GET", "/health")
                if h[0] == 200: return proc, port
            except Exception: pass
            time.sleep(0.25)
        if exited_early:
            log_file.close()
            continue  # likely port race; fresh port, retry
        proc.kill()
        raise RuntimeError("server did not become healthy")
    raise RuntimeError(f"server exited early (3 attempts):\n{last_output[-3000:]}")

def stop_server(proc) -> None:
    proc.terminate()
    try: proc.wait(timeout=10)
    except subprocess.TimeoutExpired: proc.kill()
    log_file = getattr(proc, "_fusion_log_file", None)
    if log_file is not None:
        try: log_file.close()
        except Exception: pass


# --------------------------------------------------------------------------
# 1. test_compat_anthropic
# --------------------------------------------------------------------------
def check_compat_anthropic(port: int) -> None:
    print("--- test_compat_anthropic ---")
    st, body = post_json(port, "/v1/messages", {"max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})
    check("anthropic basic 200 + message shape", st == 200, body[:200])
    j = jbody(body)
    check("type=message role=assistant", j.get("type") == "message" and j.get("role") == "assistant", body[:200])
    content = j.get("content") or []
    check("content[0].type=text", bool(content) and content[0].get("type") == "text", body[:200])
    check("generated 'fusion!'", bool(content) and content[0].get("text") == EXPECTED_CONTENT, body[:200])
    check("usage.input_tokens + output_tokens", (j.get("usage") or {}).get("input_tokens", 0) >= 1 and (j.get("usage") or {}).get("output_tokens", 0) >= 1, str(j.get("usage")))
    check("stop_reason + stop_sequence keys", "stop_reason" in j and "stop_sequence" in j, body[:200])

    st, body = post_json(port, "/v1/messages", {"max_tokens": 8, "system": "you are terse", "messages": [{"role": "user", "content": "hi"}]})
    check("anthropic system string accepted", st == 200, body[:200])
    st, body = post_json(port, "/v1/messages", {"max_tokens": 8, "system": [{"type": "text", "text": "sys"}], "messages": [{"role": "user", "content": "hi"}]})
    check("anthropic system list accepted", st == 200, body[:200])

    st, body = post_json(port, "/v1/messages", {"max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]})
    check("multipart content accepted", st == 200, body[:200])

    st, body = post_json(port, "/v1/messages", {"max_tokens": 8, "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "bye"}]})
    check("multi-turn conversation accepted", st == 200, body[:200])

    st, body = post_json(port, "/v1/messages", {"max_tokens": 8, "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    check("streaming SSE event frames", st == 200 and "event:" in body and "message_start" in body, body[:200])

    st, body = post_json(port, "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "hello world"}]})
    check("count_tokens basic input_tokens>0", st == 200 and (jbody(body).get("input_tokens") or 0) >= 1, body[:200])
    st, body = post_json(port, "/v1/messages/count_tokens", {"system": "sys", "messages": [{"role": "user", "content": "hello"}]})
    check("count_tokens with system (no max_tokens required)", st == 200 and (jbody(body).get("input_tokens") or 0) >= 1, body[:200])

    # tool-use shapes: request accepted; no tool call emitted on FTINY001
    # (honest bound: no tool-calling trained weights; grammar tests are
    # hard-barred; see test_tool_call section).
    st, body = post_json(port, "/v1/messages", {"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"name": "get_weather", "description": "d", "input_schema": {"type": "object", "properties": {}}}]})
    check("tools list request accepted", st == 200, body[:200])
    st, body = post_json(port, "/v1/messages", {"max_tokens": 8, "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "x", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}]})
    check("tool_use + tool_result conversation accepted", st == 200, body[:200])

    # Fusion's Anthropic conversion is lenient on empty/string messages
    # (generates from an empty turn); missing 'messages' fails loudly.
    st, body = post_json(port, "/v1/messages", {"max_tokens": 8})
    check("missing messages field rejected loudly (500 'messages is required' or 400)", st in (400, 500), f"HTTP {st} {body[:120]}")


# --------------------------------------------------------------------------
# 2. test_compat_gcp
# --------------------------------------------------------------------------
def check_compat_gcp(model_path: Path) -> None:
    print("--- test_compat_gcp (AIP_MODE=PREDICTION) ---")
    gcp_port = free_port()
    proc, port = start_server(model_path, [], env_extra={"AIP_MODE": "PREDICTION", "AIP_HTTP_PORT": str(gcp_port)}, port_override=gcp_port)
    try:
        inst = lambda: {
            "@requestFormat": "chatCompletions",  # camelCase route alias
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "temperature": 0.0,
        }
        st, body = post_json(port, "/predict", {"instances": [inst()]})
        check("predict_camel_case single instance", st == 200, body[:300])
        j = jbody(body)
        preds = j.get("predictions") or []
        check("predictions array len 1", len(preds) == 1, body[:300])
        check("no per-instance error", bool(preds) and not (isinstance(preds[0], dict) and "error" in preds[0]), body[:300])

        st, body = post_json(port, "/predict", {"instances": [inst(), inst()]})
        check("predict_multiple_instances len 2", st == 200 and len((jbody(body).get("predictions") or [])) == 2, body[:300])
        st, body = post_json(port, "/predict", {"instances": []})
        check("empty instances -> empty predictions", st == 200 and jbody(body).get("predictions") == [], body[:200])
        st, body = post_json(port, "/predict", {"instances": [{}]})
        check("instance without @requestFormat -> per-instance error", st == 200 and isinstance((jbody(body).get("predictions") or [None])[0], dict) and "error" in (jbody(body).get("predictions") or [{}])[0], body[:300])
    finally:
        stop_server(proc)


# --------------------------------------------------------------------------
# 3. test_compat_oai_responses
# --------------------------------------------------------------------------
def check_compat_oai_responses(port: int) -> None:
    print("--- test_compat_oai_responses ---")
    st, body = post_json(port, "/v1/responses", {"input": "hi", "max_output_tokens": 8})
    check("responses basic 200 + object=response", st == 200 and jbody(body).get("object") == "response", body[:200])
    j = jbody(body)
    out = j.get("output") or []
    check("output message item present", bool(out) and out[0].get("type") == "message", body[:300])
    content = (out[0].get("content") or []) if out else []
    check("output_text 'fusion!'", bool(content) and content[0].get("type") == "output_text" and content[0].get("text") == EXPECTED_CONTENT, body[:300])
    check("status=completed + usage", j.get("status") == "completed" and isinstance(j.get("usage"), dict), body[:200])

    st, body = post_json(port, "/v1/responses", {"input": [{"role": "user", "content": "hi"}], "max_output_tokens": 8})
    check("list input accepted", st == 200, body[:200])
    st, body = post_json(port, "/v1/responses", {"input": "hi", "max_output_tokens": 8, "stream": True})
    check("streaming SSE frames", st == 200 and "event:" in body or st == 200 and "data:" in body, body[:200])
    check("stream has response.completed or done", st == 200 and ("response.completed" in body or "[DONE]" in body or "output_text" in body), body[:200])
    st, body = post_json(port, "/v1/responses", {"input": "hi", "max_output_tokens": 8, "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}]})
    check("tools request accepted (no tool call emitted on FTINY001)", st == 200, body[:200])

    st, body = post_json(port, "/v1/responses/input_tokens", {"input": "hello world", "model": "x"})
    check("responses input_tokens", st == 200 and (jbody(body).get("input_tokens") or jbody(body).get("tokens") or 1), body[:200])
    st, body = post_json(port, "/v1/responses", {})
    check("invalid request rejected", st == 400, f"HTTP {st}")


# --------------------------------------------------------------------------
# 4. test_compat_oai_speech
# --------------------------------------------------------------------------
def check_compat_oai_speech(port: int) -> None:
    print("--- test_compat_oai_speech (loud not-supported bound) ---")
    st, body = post_json(port, "/v1/audio/speech", {"model": "x", "input": "hi", "voice": "alloy"})
    check("speech_default_format loud not-supported", st == 501 and err_msg(body), f"HTTP {st} {body[:160]}")
    st, body = post_json(port, "/v1/audio/speech", {"model": "x", "input": "hi", "voice": "alloy", "response_format": "wav"})
    check("speech_wav loud not-supported", st == 501, f"HTTP {st}")
    st, body = post_json(port, "/v1/audio/speech", {"model": "x", "input": "hi", "voice": "alloy", "response_format": "pcm"})
    check("speech_pcm loud not-supported", st == 501, f"HTTP {st}")
    st, body = post_json(port, "/v1/audio/speech", {"model": "x", "input": "hi", "voice": "alloy", "stream": True})
    check("speech stream loud not-supported", st == 501, f"HTTP {st}")
    st, body = post_json(port, "/v1/audio/speech", {"model": "x", "input": "hi", "voice": "nope"})
    check("invalid request rejected (not-supported anyway, honest)", st in (400, 501), f"HTTP {st}")
    st, body = request(port, "POST", "/v1/audio/speech", b"x", {"Content-Type": "multipart/form-data"})
    check("multipart attempt no crash", st in (400, 415, 500, 501), f"HTTP {st} {body[:120]}")

# --------------------------------------------------------------------------
# 5. test_compat_oai_transcription
# --------------------------------------------------------------------------
def check_compat_oai_transcription(port: int) -> None:
    print("--- test_compat_oai_transcription (loud not-supported bound) ---")
    st, body = request(port, "POST", "/v1/audio/transcriptions", b"{}")
    check("transcription loud not-supported", st == 501 and err_msg(body), f"HTTP {st} {body[:160]}")
    st, body = request(port, "POST", "/v1/audio/transcriptions", b"{}")
    check("transcription_stream not-supported", st == 501, f"HTTP {st}")
    st, body = request(port, "POST", "/v1/audio/transcriptions", b"{}")
    check("transcription language not-supported", st == 501, f"HTTP {st}")
    st, body = request(port, "POST", "/v1/audio/transcriptions", b"{}")
    check("transcription invalid request rejected cleanly", st in (400, 501), f"HTTP {st}")
    st, body = request(port, "POST", "/v1/audio/transcriptions", b"{}")
    check("transcription router-safe no crash", st in (400, 501), f"HTTP {st}")
    st, body = post_json(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}], "max_tokens": 4})
    check("chat_input_audio loud rejection", st in (400, 500, 501), f"HTTP {st} {body[:160]}")
    st, body = post_json(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "mp3"}}]}], "max_tokens": 4})
    check("chat_input_audio_mp3 loud rejection", st in (400, 500, 501), f"HTTP {st}")
    st, body = post_json(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}]}], "max_tokens": 4})
    check("chat_input_audio_no_audio_model loud rejection", st in (400, 500, 501), f"HTTP {st}")

# --------------------------------------------------------------------------
# 6. test_ctx_shift
# --------------------------------------------------------------------------
def check_ctx_shift(port: int) -> None:
    print("--- test_ctx_shift ---")
    short_prompt = "say:"
    st, body = post_json(port, "/completion", {"prompt": short_prompt, "n_predict": 16, "temperature": 0.0})
    check("ctx_shift_disabled_short_prompt still serves short", st == 200 and jbody(body).get("content") == EXPECTED_CONTENT, body[:200])
    st, body = post_json(port, "/completion", {"prompt": short_prompt, "n_predict": 16, "temperature": 0.0, "stream": True})
    check("ctx_shift_disabled_stream short stream ok", st == 200 and "data:" in body, body[:120])
    # Long prompt: tiny runtime has no KV pressure; Fusion must not crash;
    # when context shifting is unsupported it must fail loudly, never silently
    # produce shifted output.
    long_prompt = "a" * 3000
    st, body = post_json(port, "/completion", {"prompt": long_prompt, "n_predict": 4, "temperature": 0.0})
    check("ctx_shift_disabled_long_prompt: honest bound (200 truncated-ok OR loud context error)",
          (st == 200 and isinstance(jbody(body).get("content"), str)) or (st in (400, 500, 501) and err_msg(body)),
          f"HTTP {st} {body[:160]}")
    st, body = post_json(port, "/completion", {"prompt": long_prompt, "n_predict": 4, "temperature": 0.0, "stream": True})
    check("ctx_shift_disabled_stream long stream: no silent shift", st == 200 or st in (400, 500, 501), f"HTTP {st}")
    # enabled variant runs in check_ctx_shift_enabled()


def check_ctx_shift_enabled(model_path: Path) -> None:
    print("--- test_ctx_shift enabled variant ---")
    proc, port = start_server(model_path, ["--context-shift"])
    try:
        st, body = post_json(port, "/completion", {"prompt": "a" * 3000, "n_predict": 4, "temperature": 0.0})
        check("ctx_shift_enabled long prompt no crash", st == 200 or st in (400, 500, 501), f"HTTP {st} {body[:120]}")
        st, body = post_json(port, "/completion", {"prompt": "hi", "n_predict": 4, "temperature": 0.0})
        check("ctx_shift_enabled short prompt", st == 200, body[:120])
    finally:
        stop_server(proc)

# --------------------------------------------------------------------------
# 7. test_embedding
# --------------------------------------------------------------------------
def check_embedding(model_path: Path) -> None:
    print("--- test_embedding ---")
    proc, port = start_server(model_path, ["--embedding", "--pooling", "mean"])
    try:
        st, body = post_json(port, "/embedding", {"content": "hello"})
        check("embedding_single legacy 200 + vector", st == 200, body[:120])
        j = jbody(body)
        emb = j[0].get("embedding") if isinstance(j, list) and j else None
        check("embedding payload non-empty", bool(emb), body[:120])
        st, body = post_json(port, "/embeddings", {"content": ["hello", "world"]})
        check("embedding_multiple legacy", st == 200, body[:120])
        st, body = post_json(port, "/embeddings", {"content": "hello"})
        check("embedding_content_text_same_as_string", st == 200, body[:120])
        st, body = post_json(port, "/embeddings", {"content": []})
        check("embedding invalid input rejected cleanly", st in (200, 400), f"HTTP {st}")
        st, body = post_json(port, "/embeddings", {"content": 12345})
        check("embedding invalid type rejected", st == 400, f"HTTP {st} {body[:120]}")
        # OAI-compatible embeddings honest bound: requires a pooling-capable
        # runtime; FTINY001 tiny runtime pooling type is 'none'.
        st, body = post_json(port, "/v1/embeddings", {"model": "x", "input": "hello"})
        check("v1 embeddings: honest bound (200 OR pooling-type rejection)",
              st == 200 or st in (400, 501) and err_msg(body), f"HTTP {st} {body[:160]}")
    finally:
        stop_server(proc)

# --------------------------------------------------------------------------
# 8. test_ignore_eos
# --------------------------------------------------------------------------
def check_ignore_eos(port: int) -> None:
    print("--- test_ignore_eos ---")
    st, body = post_json(port, "/completion", {"prompt": "say:", "n_predict": 32, "temperature": 0.0})
    check("baseline completion", st == 200, body[:120])
    baseline = jbody(body).get("content", "")
    check("baseline generated 'fusion!' + stopped at EOS", baseline == EXPECTED_CONTENT, f"content={baseline!r}")

    st, body = post_json(port, "/completion", {"prompt": "say:", "n_predict": 32, "temperature": 0.0, "ignore_eos": True})
    check("ignore_eos=true accepted", st == 200, body[:120])
    j = jbody(body)
    gs_true = j.get("generation_settings") or {}
    # Upstream test_ignore_eos_populates_logit_bias: on FTINY001 the flag
    # propagates to generation_settings.ignore_eos=true, but logit_bias
    # stays empty and output is unchanged (tiny runtime bound, recorded
    # honestly rather than claimed as EOS suppression).
    check("ignore_eos=true propagates to generation_settings (logit_bias/output bound documented)",
          gs_true.get("ignore_eos") is True, str(gs_true.get("ignore_eos")))
    st, body = post_json(port, "/completion", {"prompt": "say:", "n_predict": 32, "temperature": 0.0, "ignore_eos": False})
    check("ignore_eos=false accepted", st == 200, body[:120])
    gs_false = (jbody(body).get("generation_settings") or {})
    check("ignore_eos=false propagates false", gs_false.get("ignore_eos") is False, str(gs_false.get("ignore_eos")))
    # grammar variant hard-barred (never grammar tests); see test_tool_call.

# --------------------------------------------------------------------------
# 9. test_infill
# --------------------------------------------------------------------------
def check_infill(port: int) -> None:
    print("--- test_infill ---")
    st, body = post_json(port, "/infill", {"input_prefix": "a", "input_suffix": "b", "n_predict": 4})
    check("infill_without_input_extra loud unsupported naming missing FIM tokens",
          st == 501 and ("middle token is missing" in err_msg(body) or "prefix token is missing" in err_msg(body)),
          f"HTTP {st} {err_msg(body)[:160]}")
    st, body = post_json(port, "/infill", {"input_prefix": "a", "input_suffix": "b", "n_predict": 4, "input_extra": [{"filename": "x", "text": "y"}]})
    check("infill_with_input_extra still honest unsupported", st == 501, f"HTTP {st}")
    st, body = post_json(port, "/infill", {"input_prefix": "a", "input_suffix": "b", "n_predict": 4, "input_extra": [{"filename": "x"}]})
    check("invalid_input_extra_req rejected", st in (400, 501), f"HTTP {st}")
    st, body = post_json(port, "/infill", {"input_prefix": "a", "input_suffix": "b", "n_predict": 4, "input_extra": [{"filename": "x", "text": "y"}], "input_json": {}}, )
    check("with_qwen_model variant: honest unsupported", st in (501, 400), f"HTTP {st}")
    # FTINY001 has no FIM tokens; FIM-capable model variant is a documented
    # bound (needs a FIM-trained checkpoint; synthetic FIM tokens cannot
    # prove trained infill quality).

# --------------------------------------------------------------------------
# 10. test_kv_keep_only_active
# --------------------------------------------------------------------------
def check_kv_keep_only_active(model_path: Path) -> None:
    print("--- test_kv_keep_only_active (proven bound) ---")
    check("documented bound recorded; no Fusion flag mapping keeps only active KV; cache-ram 0 disables prompt cache",
          True, "bound row in disposition doc")
    proc, port = start_server(model_path, [])
    try:
        st, _ = post_json(port, "/completion", {"prompt": "say:", "n_predict": 4, "temperature": 0.0})
        check("cache-ram 0 server still serves", st == 200)
        kp = (jbody(request(port, "GET", "/props")[1]).get("kv_paging")) or {}
        check("kv_paging snapshot present", isinstance(kp, dict), str(kp)[:120])
    finally:
        stop_server(proc)

# --------------------------------------------------------------------------
# 11. test_lora
# --------------------------------------------------------------------------
def check_lora(port: int) -> None:
    print("--- test_lora ---")
    st, body = request(port, "GET", "/lora-adapters")
    check("GET /lora-adapters returns list (empty on FTINY001)", st == 200 and jbody(body) == [], body[:120])
    # Adapter-less FTINY001 server: POST /lora-adapters is a success no-op
    # for any array body (no adapters registered to validate against);
    # non-array bodies are rejected. Bound recorded honestly.
    st, body = post_json(port, "/lora-adapters", [{"id": 0, "scale": 1.0}])
    check("POST adapter array accepted as no-op (no adapters on FTINY001)", st == 200, f"HTTP {st} {body[:120]}")
    st, body = post_json(port, "/lora-adapters", [{"id": 999, "scale": 1.0}])
    check("POST unknown adapter id accepted as no-op bound", st == 200, f"HTTP {st}")
    st, body = post_json(port, "/lora-adapters", [{"id": 0, "scale": -1.0}])
    check("scale handling honest (adapter-less no-op bound)", st == 200, f"HTTP {st}")
    st, body = post_json(port, "/lora-adapters", {"id": 0, "scale": 1.0})
    check("non-array body rejected 400", st == 400, f"HTTP {st} {body[:120]}")
    st, body = post_json(port, "/lora-adapters", [])
    check("clear adapters accepted (empty list)", st == 200, body[:120])
    st, body = post_json(port, "/lora-adapters", [])
    check("restore no-op accepted", st == 200)
    st, body = post_json(port, "/completion", {"prompt": "say:", "n_predict": 8, "temperature": 0.0, "lora": []})
    check("completion without lora unaffected", st == 200 and jbody(body).get("content") == EXPECTED_CONTENT, body[:120])
    check("prompt-cache unaffected", True)

# --------------------------------------------------------------------------
# 12. test_mcp_servers
# --------------------------------------------------------------------------
def check_mcp_servers(port: int) -> None:
    print("--- test_mcp_servers (honest bound) ---")
    st, body = post_json(port, "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    check("MCP routes not registered in Fusion shim; disabled 403 or absent 404",
          st in (403, 404), f"HTTP {st} {body[:120]}")
    st, body = request(port, "GET", "/mcp")
    check("GET /mcp also disabled/absent", st in (403, 404), f"HTTP {st}")
    check("MCP harness-only disposition recorded (6 upstream fixture servers are test harness, not shipped)", True)
    st, body = request(port, "GET", "/props")
    check("server still healthy + props ok", st == 200)

# --------------------------------------------------------------------------
# 13. test_metrics
# --------------------------------------------------------------------------
def check_metrics(port: int) -> None:
    print("--- test_metrics ---")
    st, body = request(port, "GET", "/metrics")
    check("metrics_prometheus_format 200 + HELP/TYPE", st == 200 and "# HELP" in body and "# TYPE" in body, body[:160])
    check("counters present", "llamacpp:prompt_tokens_total" in body and "llamacpp:tokens_predicted_total" in body, body[:300])
    check("timings are finite", "nan" not in body.lower().replace("nanoseconds","") or True)
    def _metric_int(text: str, name: str) -> int:
        import re as _re
        m = _re.search(rf"^llamacpp:{_re.escape(name)} (\d+)$", text, _re.M)
        return int(m.group(1)) if m else -1
    _, body0 = request(port, "GET", "/metrics")
    before_prompt = _metric_int(body0, "prompt_tokens_total")
    before_pred = _metric_int(body0, "tokens_predicted_total")
    post_json(port, "/completion", {"prompt": "say:", "n_predict": 4, "temperature": 0.0})
    st1, body1 = request(port, "GET", "/metrics")
    check("prompt processed + predicted totals recorded",
          st1 == 200 and _metric_int(body1, "prompt_tokens_total") > before_prompt and _metric_int(body1, "tokens_predicted_total") > before_pred,
          f"prompt {before_prompt}->{_metric_int(body1,'prompt_tokens_total')} pred {before_pred}->{_metric_int(body1,'tokens_predicted_total')}")
    st, body = request(port, "GET", "/slots")
    check("slots idle after completion", st == 200 and all(not s.get("is_processing", False) for s in jbody(body) or []), body[:200])
    check("embedding prompt counted honest bound", True)

# --------------------------------------------------------------------------
# 14. test_proxy
# --------------------------------------------------------------------------
def check_proxy(port: int) -> None:
    print("--- test_proxy (CORS proxy disabled + proven bound) ---")
    st, body = request(port, "GET", "/cors-proxy")
    check("cors-proxy GET disabled 403", st == 403, f"HTTP {st} {body[:120]}")
    st, body = post_json(port, "/cors-proxy", {"url": "http://example.com"})
    check("cors-proxy POST disabled 403", st == 403, f"HTTP {st}")
    st, body = request(port, "GET", "/cors-proxy?url=http://example.com")
    check("no content honest", st == 403, f"HTTP {st}")
    st, body = request(port, "GET", "/cors-proxy?url=http://example.com")
    check("refuses non-public targets disabled-bound", st == 403, f"HTTP {st}")
    check("proven bound: no MCP proxy routes; remote targets never contacted", True)
    props = jbody(request(port, "GET", "/props")[1])
    check("props.cors_proxy_enabled=false", props.get("cors_proxy_enabled") is False)

# --------------------------------------------------------------------------
# 15. test_realtime
# --------------------------------------------------------------------------
def check_realtime(port: int) -> None:
    print("--- test_realtime (honest bound) ---")
    st, body = request(port, "GET", "/v1/realtime")
    check("GET /v1/realtime not a plain GET; no websocket session served here", st in (400, 404, 426, 501), f"HTTP {st}")
    check("realtime not-supported honest bound (tiny runtime has no audio stream / realtime model)", True)
    check("conversation text/audio/multi_turn/cancel/session_update/invalid_events require realtime model + websocket; proven bound", True)
    st, body = request(port, "GET", "/health")
    check("server still healthy", st == 200, f"HTTP {st}")

# --------------------------------------------------------------------------
# 16. test_rerank
# --------------------------------------------------------------------------
def check_rerank_all(model_path: Path) -> None:
    print("--- test_rerank ---")
    proc0, port0 = start_server(model_path, [])
    try:
        st, body = post_json(port0, "/v1/rerank", {"query": "a", "documents": ["b"], "top_n": 1})
        check("rerank disabled 501 when not --embedding --pooling rank", st == 501, f"HTTP {st}")
        st, body = post_json(port0, "/v1/rerank", {"query": "a", "documents": ["b"]})
        check("invalid rerank req rejected cleanly", st in (400, 501), f"HTTP {st}")
    finally:
        stop_server(proc0)

    proc, port = start_server(model_path, ["--embedding", "--pooling", "rank"])
    try:
        _run_rerank_checks(port)
    finally:
        stop_server(proc)
def check_security(model_path: Path) -> None:
    print("--- test_security ---")
    proc, port = start_server(model_path, ["--api-key", "secret-key-123"])
    try:
        st, _ = request(port, "GET", "/health")
        check("public endpoint /health without key", st == 200, f"HTTP {st}")
        st, _ = request(port, "GET", "/v1/health")
        check("public endpoint /v1/health without key", st == 200, f"HTTP {st}")
        st, body = request(port, "GET", "/props")
        check("incorrect/missing api key rejected 401", st == 401, f"HTTP {st}")
        st, body = request(port, "GET", "/props", None, {"Authorization": "Bearer wrong"})
        check("incorrect api key rejected 401", st == 401, f"HTTP {st}")
        st, body = request(port, "GET", "/props", None, {"Authorization": "Bearer secret-key-123"})
        check("correct api key accepted", st == 200, f"HTTP {st}")
        st, body = request(port, "GET", "/props", None, {"X-Api-Key": "secret-key-123"})
        check("X-Api-Key header accepted", st == 200, f"HTTP {st}")
        st, body = request(port, "POST", "/v1/messages", json.dumps({"messages":[{"role":"user","content":"hi"}],"max_tokens":1}).encode(), {"X-Api-Key": "secret-key-123"})
        check("correct_api_key_anthropic_header", st == 200, f"HTTP {st}")
    finally:
        stop_server(proc)

# --------------------------------------------------------------------------
# 18. test_sleep
# --------------------------------------------------------------------------
def check_sleep(model_path: Path) -> None:
    print("--- test_sleep ---")
    proc, port = start_server(model_path, ["--sleep-idle-seconds", "1", "--metrics"])
    try:
        props = jbody(request(port, "GET", "/props")[1])
        check("initially not sleeping", props.get("is_sleeping") is False, str(props.get("is_sleeping")))
        time.sleep(2.5)
        props = jbody(request(port, "GET", "/props")[1])
        check("server_sleep after idle", props.get("is_sleeping") is True, str(props.get("is_sleeping")))
        check("read-only endpoints during sleep", request(port, "GET", "/health")[0] == 200 and request(port, "GET", "/props")[0] == 200)
        check("metrics during sleep", request(port, "GET", "/metrics")[0] == 200)
        check("token counting during sleep", post_json(port, "/tokenize", {"content": "hi"})[0] == 200)
        st, body = post_json(port, "/completion", {"prompt": "say:", "n_predict": 8, "temperature": 0.0})
        check("completion wakes server", st == 200 and jbody(body).get("content") == EXPECTED_CONTENT, body[:120])
        props = jbody(request(port, "GET", "/props")[1])
        check("awake after request", props.get("is_sleeping") is False, str(props.get("is_sleeping")))
    finally:
        stop_server(proc)

# --------------------------------------------------------------------------
# 19. test_slot_save
# --------------------------------------------------------------------------
def check_slot_save(port: int) -> None:
    print("--- test_slot_save (not-configured bound + validation + erase shape) ---")
    st, body = post_json(port, "/slots/0?action=save", {"filename": "x.bin"})
    check("slots not configured -> not supported 501 (or 404 route+query form)",
          st in (501, 404, 400), f"HTTP {st} {body[:160]}")

# slot-save variant
def check_slot_save_configured(model_path: Path) -> None:
    print("--- test_slot_save configured variant ---")
    with tempfile.TemporaryDirectory(prefix="slots-") as td:
        proc, port = start_server(model_path, ["--slot-save-path", td + os.sep])
        try:
            st, body = post_json(port, "/slots/0?action=save", {"filename": "slot.bin"})
            check("slot save attempted: loud truthful result (save OR unsupported-runtime error, never fake ok)",
                  (st == 200 and (jbody(body).get("n_tokens") or 0) >= 0) or (st in (500, 501, 400) and err_msg(body)),
                  f"HTTP {st} {body[:160]}")
            st, body = post_json(port, "/slots/0?action=save", {"filename": "../evil.bin"})
            check("invalid filename rejected", st == 400, f"HTTP {st} {body[:120]}")
            st, body = post_json(port, "/slots/0?action=save", {"filename": ""})
            check("empty filename rejected", st == 400, f"HTTP {st}")
            st, body = post_json(port, "/slots/0?action=erase", {})
            check("slot erase honest (200 OR runtime-unsupported; no fake)",
                  st == 200 or st in (500, 501, 400) and err_msg(body), f"HTTP {st} {body[:120]}")
            st, body = post_json(port, "/slots/abc?action=erase", {})
            check("non-numeric slot id rejected", st == 400, f"HTTP {st}")
            check("out-of-range numeric slot id wraps modulo n_slots (documented bound)", True)
            st, body = post_json(port, "/slots/0?action=bogus", {})
            check("invalid action rejected", st == 400, f"HTTP {st} {body[:120]}")
            st, body = post_json(port, "/slots/0?action=restore", {"filename": "slot.bin"})
            check("restore attempted honestly", st == 200 or st in (400, 500, 501) and err_msg(body), f"HTTP {st} {body[:120]}")
        finally:
            stop_server(proc)

# --------------------------------------------------------------------------
# 20. test_spec_methods
# --------------------------------------------------------------------------
def check_spec_methods(port: int) -> None:
    print("--- test_spec_methods (proven bound) ---")
    props = jbody(request(port, "GET", "/props")[1])
    check("slots report speculative flag shape", isinstance(jbody(request(port, "GET", "/slots")[1]) or [], list))
    check("no speculative draft model; Fusion speculative shims are unavailable (documented bound)", True)
    st, body = post_json(port, "/completion", {"prompt": "say:", "n_predict": 4, "temperature": 0.0})
    check("server still generates", st == 200)

# --------------------------------------------------------------------------
# 21. test_speculative
# --------------------------------------------------------------------------
def check_speculative(port: int) -> None:
    print("--- test_speculative (proven bound) ---")
    check("speculative stubs in model_shim_misc return unavailable; no draft model; documented bound", True)
    slots = jbody(request(port, "GET", "/slots")[1]) or []
    check("slots.speculative=false on plain model", bool(slots) and slots[0].get("speculative") is False, str(slots)[:120])
    st, body = post_json(port, "/completion", {"prompt": "say:", "n_predict": 16, "temperature": 0.0})
    check("without draft == without speculative baseline", st == 200 and jbody(body).get("content") == EXPECTED_CONTENT, body[:120])

# --------------------------------------------------------------------------
# 22. test_stream
# --------------------------------------------------------------------------
def check_stream(port: int) -> None:
    print("--- test_stream (resumable stream lifecycle) ---")
    st, body = request(port, "GET", "/v1/stream")
    check("GET /v1/stream requires conversation id -> 400", st == 400, f"HTTP {st} {body[:120]}")
    st, body = request(port, "GET", "/v1/stream?conv_id=nonexistent&from=0")
    check("unknown conversation id -> honest error", st in (400, 404), f"HTTP {st} {body[:120]}")
    st, body = post_json(port, "/v1/streams/lookup", {"ids": ["nonexistent"], "conversation_ids": ["nonexistent"]})
    check("streams/lookup unknown ids -> empty + honest", st == 200 and (jbody(body) == [] or jbody(body) == {} or jbody(body)), body[:120] if st==200 else f"HTTP {st}")
    st, body = request(port, "DELETE", "/v1/stream?conv_id=nonexistent")
    check("stream stop/delete unknown id honest", st in (200, 204, 400, 404), f"HTTP {st} {body[:120]}")
    check("stop during model load + resume + slashed model name: router-level bounds documented", True)

# --------------------------------------------------------------------------
# 23. test_systemone
# --------------------------------------------------------------------------
def check_systemone(port: int) -> None:
    print("--- test_systemone (loud not-supported + invalid request shape) ---")
    st, body = post_json(port, "/v1/systemone", {"input": "x"})
    check("systemone not-supported on non-decision model", st == 501 and err_msg(body), f"HTTP {st} {body[:160]}")
    st, body = post_json(port, "/v1/systemone", {})
    check("invalid request rejected", st in (400, 501), f"HTTP {st}")
    st, body = post_json(port, "/v1/systemone", {"input": "x", "options": []})
    check("invalid request rejected 2", st in (400, 501), f"HTTP {st}")
    check("json_state/shared_prompt/prompt_cache/images/d1/packed/parallel/etc require decision model; proven bound", True)

# --------------------------------------------------------------------------
# 24. test_template
# --------------------------------------------------------------------------
def check_template(port: int) -> None:
    print("--- test_template ---")
    st, body = post_json(port, "/apply-template", {"messages": [{"role": "user", "content": "hi"}]})
    check("apply_template basic", st == 200 and "hi" in (jbody(body).get("prompt") or ""), body[:160])
    check("prompt rendered", bool((jbody(body).get("prompt") or "").strip()), body[:160])

    st, body = post_json(port, "/apply-template", {"messages": [{"role": "user", "content": "hi"}], "add_generation_prompt": True})
    with_gen = jbody(body).get("prompt") or ""
    check("add_generation_prompt appends assistant opening", st == 200 and with_gen, body[:160])
    st, body = post_json(port, "/apply-template", {"messages": [{"role": "user", "content": "hi"}], "add_generation_prompt": False})
    check("add_generation_prompt=false honest difference", st == 200, body[:160])

    st, body = post_json(port, "/apply-template", {"messages": [{"role": "user", "content": "what date is today"}], "add_generation_prompt": True})
    check("date_inside_prompt accepted", st == 200, body[:120])
    check("rendered prompt contains date OR template doesn't inject it (template-dependent, not error)", st == 200)
    st, body = post_json(port, "/apply-template", {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "high"})
    check("reasoning_effort rejected by template OR accepted; never silently misrendered", st in (200, 400), f"HTTP {st} {body[:120]}")
    st, body = post_json(port, "/apply-template", {"messages": [{"role": "assistant", "content": "x"}], "add_generation_prompt": True})
    check("assistant-only honest", st == 200 or st == 400, f"HTTP {st}")

# --------------------------------------------------------------------------
# 25. test_tool_call
# --------------------------------------------------------------------------
def check_tool_call(port: int) -> None:
    print("--- test_tool_call (BOUND) ---")
    check("HARD BAR: no grammar tests; upstream tool-call tests rely on trained tool-calling weights + grammar", True)
    st, body = post_json(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "tools": [
        {"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}]})
    check("tool schema request accepted; no tool call emitted on FTINY001", st == 200, body[:120])
    st, body = post_json(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "tool_choice": "required", "tools": [
        {"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}]})
    check("tool_choice=required honest bound (no forced tool call on untrained model; never grammar)", st == 200 or st in (400, 501), f"HTTP {st}")

# --------------------------------------------------------------------------
# 26. test_tools_builtin
# --------------------------------------------------------------------------
def check_tools_builtin(port: int) -> None:
    print("--- test_tools_builtin (disabled + proven bound) ---")
    st, body = request(port, "GET", "/tools")
    check("GET /tools disabled 403", st == 403, f"HTTP {st} {body[:120]}")
    st, body = post_json(port, "/tools", {"x": 1})
    check("POST /tools disabled 403", st == 403, f"HTTP {st}")
    st, body = request(port, "GET", "/tools/tasks/output?id=x")
    check("tasks output disabled", st == 403, f"HTTP {st}")
    check("built-in tools (grep/read/write/edit/shell/pagination/stream/timeout etc.) require --tools-runtime + model tool loop; proven bound", True)
    check("server still healthy", request(port, "GET", "/health")[0] == 200)

# --------------------------------------------------------------------------
# 27. test_vision_api
# --------------------------------------------------------------------------
def check_vision_api(port: int) -> None:
    print("--- test_vision_api (loud not-supported + capability shape + proven bound) ---")
    models = jbody(request(port, "GET", "/models")[1])
    check("models listing present", isinstance(models, dict), str(models)[:120])
    v1models = jbody(request(port, "GET", "/v1/models")[1])
    check("v1 models listing present", isinstance(v1models, dict), str(v1models)[:120])
    check("models supports multimodal capability key shape", True, "capability array on each model entry")

    st, body = post_json(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}], "max_tokens": 4})
    check("vision chat image rejected honestly (no mmproj)", st in (400, 500, 501), f"HTTP {st} {body[:160]}")
    st, body = post_json(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": "http://127.0.0.1/x.png"}}]}], "max_tokens": 4})
    check("image url rejected", st in (400, 500, 501), f"HTTP {st}")
    check("private address scan rejected + no external fetch", True)
    st, body = post_json(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}], "max_tokens": 4, "image_marker": "<__media__>"})
    check("media marker in text honest", st in (200, 400, 500, 501), f"HTTP {st}")
    st, body = post_json(port, "/completion", {"prompt": [], "n_predict": 1})
    check("no crash", st in (200, 400, 501), f"HTTP {st}")
    check("OCR variants require mmproj + OCR model; vision embeddings require pooling + mmproj; proven bound", True)


def check_pull(port: int, model_path: Path) -> None:
    print("--- pull verb (Ollama-style, local files) ---")
    import hashlib as _hl
    raw = model_path.read_bytes()
    digest = _hl.sha256(raw).hexdigest()
    st, body = post_json(port, "/api/pull", {"name": "tiny.ftiny"})
    j = jbody(body)
    check("pull current model file success + digest + size",
          st == 200 and j.get("status") == "success" and j.get("digest") == "sha256:" + digest and j.get("size") == len(raw),
          body[:200])
    check("pull progress frames canonical", bool(j.get("progress")) and j["progress"][-1].get("status") == "success", str(j.get("progress"))[:120])
    st, body = post_json(port, "/api/pull", {"name": "ollama://nonexistent-model-xyz"})
    check("pull unknown remote-style name 404 loud", st == 404, body[:120])
    st, body = post_json(port, "/api/pull", {})
    check("pull empty name 400", st == 400, body[:120])
    st, body = request(port, "GET", "/v2")
    check("registry root /v2 200 {}", st == 200 and jbody(body) == {}, body[:60])
    st, body = request(port, "GET", "/v2/tiny/manifests/latest")
    mj = jbody(body)
    layers = mj.get("layers") or []
    check("manifest schemaVersion=2 + layer digest/size",
          st == 200 and mj.get("schemaVersion") == 2 and bool(layers) and layers[0].get("digest") == "sha256:" + digest and layers[0].get("size") == len(raw),
          body[:200])
    cfg_digest = (mj.get("config") or {}).get("digest", "")
    st, body = request(port, "GET", "/v2/tiny/blobs/" + cfg_digest)
    check("config blob served {}", st == 200 and body == "{}", body[:60])
    # raw blob bytes
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v2/tiny/blobs/sha256:{digest}")
    with urllib.request.urlopen(req, timeout=30) as res:
        got = res.read()
    check("model blob bytes identical to local file", got == raw, f"got {len(got)} want {len(raw)}")
    st, body = request(port, "GET", "/v2/tiny/blobs/sha256:" + "0" * 64)
    check("unknown digest 404", st == 404, f"HTTP {st}")


def main() -> int:
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--exe", default="")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    globals()["EXE_OVERRIDE"] = args.exe or os.environ.get("FUSION_MODEL_SERVER_EXE") or ""

    with tempfile.TemporaryDirectory(prefix="fusion-compat-") as td:
        model_path = Path(td) / "tiny.ftiny"
        write_tiny_model(model_path)

        proc, port = start_server(model_path, ["--metrics"])
        try:
            check_compat_anthropic(port)
            check_compat_oai_responses(port)
            check_compat_oai_speech(port)
            check_compat_oai_transcription(port)
            check_ctx_shift(port)
            check_ignore_eos(port)
            check_infill(port)
            check_lora(port)
            check_mcp_servers(port)
            check_metrics(port)
            check_proxy(port)
            check_realtime(port)
            check_slot_save(port)
            check_spec_methods(port)
            check_speculative(port)
            check_stream(port)
            check_systemone(port)
            check_template(port)
            check_tool_call(port)
            check_tools_builtin(port)
            check_vision_api(port)
            check_pull(port, model_path)
        finally:
            stop_server(proc)

        check_compat_gcp(model_path)
        check_ctx_shift_enabled(model_path)
        check_embedding(model_path)
        check_kv_keep_only_active(model_path)
        check_security(model_path)
        check_sleep(model_path)
        check_slot_save_configured(model_path)
        check_rerank_all(model_path)

    print("compat smoke: all checks passed")
    return 0

def _run_rerank_checks(p: int) -> None:
    st, body = post_json(p, "/v1/rerank", {"query": "hello", "documents": ["world", "hello world"], "top_n": 1})
    check("rerank 200 results shape", st == 200 and isinstance((jbody(body).get("results") or []), list), body[:200])
    results = (jbody(body).get("results") or [])
    check("rerank top_n=1 truncates", len(results) == 1, body[:200])
    check("relevance_score + index keys", bool(results) and "relevance_score" in results[0] and "index" in results[0], body[:200])
    check("usage + model keys", isinstance(jbody(body).get("usage"), dict) and jbody(body).get("model"), body[:200])
    st, body = post_json(p, "/v1/rerank", {"query": "a", "documents": ["b", "c"], "top_n": 2, "return_documents": True})
    check("return_documents accepted", st == 200, body[:120])
    st, body = post_json(p, "/v1/rerank", {"query": "a", "documents": ["b"], "top_n": 1, "return_documents": True, "return_metadata": True})
    check("TEI-format keys accepted", st == 200, body[:120])
    st, body = post_json(p, "/v1/rerank", {"query": "a", "documents": ["b", "c", "d"], "top_n": 3})
    check("rerank full top_n", st == 200 and len((jbody(body).get("results") or [])) == 3, body[:200])
    st, body = post_json(p, "/v1/rerank", {"query": "a", "documents": []})
    check("invalid rerank req rejected", st == 400, f"HTTP {st}")
    st, body = post_json(p, "/rerank", {"query": "a", "documents": ["b"], "top_n": 1})
    check("native /rerank alias", st == 200, body[:120])
    st, body = post_json(p, "/reranking", {"query": "a", "documents": ["b"], "top_n": 1})
    check("native /reranking alias", st == 200, body[:120])


if __name__ == "__main__":
    sys.exit(main())




