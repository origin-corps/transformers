# Security Policy

Transformers-Fusion is a C++20 quantization engine. Security reports should stay private until a fix is available.

## Reporting a vulnerability

If you discover a security vulnerability in Transformers-Fusion, report it privately. **Do not disclose it as a public issue.**

Use GitHub private security advisories for this repository:

- `https://github.com/origin-labs-ai/transformers/security/advisories/new`

Do not send secrets, model weights, private datasets, or proprietary prompts in a report. Include a working proof-of-concept script or attached files that reproduces the issue. State whether you used any AI assistance; AI is not a substitute for a working reproducer.

Maintainers work on a reasonable-effort basis. Please allow at least 90 days for a fix before public exposure. Do not disclose earlier if a patch is available.

## Requirements

- Read this policy before reporting.
- Search existing issues/advisories for duplicates.
- Include exact version/commit, build command, platform, backend, and output.
- Include a minimal proof-of-concept.
- Do not include secrets, tokens, private keys, model credentials, or private model weights.
- No silent resolve: reconciliation comments must record evidence, scope, duplicate/stale/already-fixed status, and closure. No silent dismiss.

## Covered topics

Only vulnerabilities in this repository are considered valid. Report issues outside this list as normal issues.

- `src/**/*`
- `include/**/*`
- `engines/**/*`
- `tools/quant_server.cpp`, `tools/serve.cpp`, `tools/quantize.cpp`, `tools/infer.cpp`
- `cmake/**/*`
- `CMakeLists.txt`

Experimental backends and features marked experimental are covered only when the issue is in this repository. Bugs that require no attacker-controlled input are not automatically vulnerabilities. Denial-of-service bugs are reviewed case-by-case. Build-system issues that require untrusted local build inputs are not considered security vulnerabilities unless they cross a trust boundary.

## Using Transformers-Fusion securely

### Untrusted models

Run untrusted models in a sandboxed environment. Unknown developers or unknown datasets are untrusted. The trustworthiness of a model is not binary; choose caution based on use case and risk tolerance. Transformers-Fusion has SHA-256 weight verification where implemented, but hash verification is not a substitute for sandboxing.

### Untrusted inputs

Isolate inference. Sanitize and validate inputs before feeding them to tokenizer, codec, model loader, or server. Use fuzzing for parser/input handling. Keep Transformers-Fusion and dependencies updated.

### Data privacy

Sandbox model execution. Do not run tenants sharing memory without strong isolation. Do not expose private model weights or private datasets in logs.

### Untrusted environments or networks

- Do not expose `quant_server`, `quant_serve`, RPC, or distributed backends on untrusted networks without additional hardening.
- Do not use `RPC`, `DISTRIBUTED`, `IGPU_SHARED`, `RAM_SWAP`, or experimental backends in untrusted environments without review.
- Confirm hashes of downloaded artifacts match known-good values.
- Encrypt data in transit. Treat downloaded models as untrusted input.

### Multi-tenant environments

Provide tenant isolation, resource allocation, safeguards like rate limits, access controls, health monitoring, model sharing controls, and hardware isolation. Models can carry malicious data; sandbox untrusted model execution.
