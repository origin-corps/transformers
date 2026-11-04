# Contributing to TransFormers-Fusion

Thanks for considering a contribution. Focused changes with reproducible tests are the easiest to review.

## Before starting

1. Read the project [README](README.md) and check the [good first issues board](docs/GOOD_FIRST_ISSUES.md).
2. For a listed task, comment on its linked issue with `taking GF-XX` before beginning. Please do not claim several tasks at once.
3. For work that is not listed, open an issue first so the expected behavior and scope can be agreed.

## Engineering constraints

- Keep the project on **C++20**.
- Preserve the project's zero-external-dependency design unless a maintainer explicitly approves an exception.
- Avoid unrelated formatting or refactoring in a focused bug fix.
- Do not silently change file formats, serialized layouts or public APIs.
- Performance claims must include the CPU/GPU model, OS, compiler and version, build flags, workload, command and repeatable measurements.
- Do not commit model weights, credentials, API keys, private datasets or large generated build artifacts.

## Build and test

The primary build is CMake-based:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DQUANT_BUILD_TESTS=ON -DQUANT_BUILD_BENCHMARKS=OFF -DQUANT_BUILD_TOOLS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure --timeout 300
```

Use the platform-specific commands and test exclusions in [the CI workflow](.github/workflows/build.yml) when reproducing CI. Hardware-specific and long-running tests may need a suitable machine.

## Pull requests

- Use a descriptive title and explain the problem being solved.
- Link the issue or task ID.
- Describe the approach and any compatibility implications.
- List the exact build/test commands and their results.
- Include a regression test for bug fixes where practical.
- Mark platform or backend limitations clearly; do not report a skipped test as a pass.

A maintainer may request changes or additional evidence before merging. Thank you for helping improve the project.
