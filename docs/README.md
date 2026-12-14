# Transformers-Fusion

**Transformers-Fusion** is the C++20 quantization and inference engine of the Fusion superproject. It provides quantized wire formats, a codec, SIMD math, the Inferno training engine, GGUF and `.quant` runtime loading, model conversion, and server tools. `.quant` (magic `QUA1`) is the canonical hub format: external containers are converted into `.quant` by adapters under `third_party/quant-format-adapters/`, and the engine always runs the native `.quant` representation.

## Documentation in this repository

| Document | Purpose |
|---|---|
| `docs/FORMAT_MASTER_TABLE.md` | Measured format registry: live format count, slots, caps, and proven status |
| `docs/SPEC_APPENDIX3.md` | Quantization specification appendix |
| `docs/MODEL_MANIFEST.md` | Model container manifest format |
| `docs/GOOD_FIRST_ISSUES.md` | Starter tasks suitable for new contributors |
| `README.md` | Project overview, build commands, and feature summary |
| `INFERNO.md` | Inferno training engine reference |
| `PROGRESS.md` | Engineering progress record |

## Build and test

```powershell
cmake -B build-norm -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-norm
ctest --test-dir build-norm -C Release --output-on-failure
```

## Inference with GGUF and `.quant`

The engine loads both containers through a single runtime path. `.gguf` input is read by the GGUF bridge; `.quant` input is read by the native `QuantReader`. Example commands:

```powershell
./build-norm/tools/quant_chat.exe models\model.gguf --raw --temp 0
./build-norm/tools/quant_chat.exe models\model.quant --raw --temp 0
./build-norm/tools/quantize.exe model.safetensors out.quant --format Q_4
```

## Honest status

- Live formats on `main`: see `docs/FORMAT_MASTER_TABLE.md` (measured values only).
- Verified behavior is limited to executed tests. Compile-only components are described as implemented-but-unverified in measured tables.
- The telemetry gate is expected to remain red until the measured staircase sweep (real weights plus WikiText-2) is executed on suitable GPU/TPU hardware.
