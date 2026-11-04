# TransFormers-Fusion

A C++20 engine for experimenting with language-model training, fine-tuning, quantization and inference. The project is organized around a native `.quant` format and hand-written compute kernels.

> **Project status:** Active development. Supported models, formats and hardware paths should be checked against the current implementation and CI results. Treat performance figures as unverified unless they include reproducible measurements.

## What lives here

- **Core and math:** tensors, memory, math primitives and SIMD-oriented kernels.
- **Quantization:** block codecs, codebooks, format planning and quantization kernels.
- **Models and inference:** model components, tokenization, sampling and inference paths.
- **Training:** optimizer, trainer, fine-tuning and related components.
- **Backends:** CPU and optional hardware/backend integrations.
- **Tests and tools:** CMake-based tests, command-line tools and benchmarks.

The repository's stated design target is a zero-dependency C++20 engine. The exact availability of optional backends and features depends on the platform and current implementation.

## Build

### Requirements

- CMake 3.20 or newer.
- A C++20 compiler.
- Windows CI uses MSVC with Ninja. Linux CI exercises GCC 13 and Clang 18.

### Windows (MSVC + Ninja)

From a Developer PowerShell or a shell with the MSVC environment configured:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQUANT_BUILD_TESTS=ON -DQUANT_BUILD_BENCHMARKS=OFF -DQUANT_BUILD_TOOLS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure --timeout 300
```

### Linux (GCC or Clang)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DQUANT_BUILD_TESTS=ON -DQUANT_BUILD_BENCHMARKS=OFF -DQUANT_BUILD_TOOLS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure --timeout 300
```

CI may exclude long-running or hardware-specific tests from its pull-request test set. See [the build workflow](.github/workflows/build.yml) and [the test registration](tests/CMakeLists.txt) for the authoritative matrix, labels and exclusions.

## Contributing

Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the [good first issues board](docs/GOOD_FIRST_ISSUES.md). Small, test-backed changes are especially welcome.

Before opening a pull request:

1. Keep changes focused and preserve the C++20 requirement.
2. Add or update tests for behavior changes.
3. Include exact commands and relevant output when reporting a failure.
4. Include hardware, compiler, flags, workload and repeatable measurements for performance claims.

## Project links

- [Source tree](src/)
- [Public headers](include/)
- [Tests](tests/)
- [Build and CI workflow](.github/workflows/build.yml)
- [License](LICENSE)

## License

This repository includes an [Apache-2.0 license](LICENSE). Third-party components, optional SDKs and model assets may have separate terms; check their own notices before redistributing them.
