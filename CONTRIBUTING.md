# Contributing to TransFormers-Fusion

Thanks for considering a contribution. Focused changes with reproducible tests are the easiest to review.

## Before starting

1. Read the project [README](README.md) and check the [good first issues board](docs/GOOD_FIRST_ISSUES.md).
2. Read the Fusion Superproject context in this order: [Dashboard](https://github.com/origin-labs-ai/fusion/blob/main/.plan/telemetry/DASHBOARD.md) → [Grind To-Do Tree](https://github.com/origin-labs-ai/fusion/blob/main/.plan/telemetry/TODO-TREE.md) → [Decision Log](https://github.com/origin-labs-ai/fusion/blob/main/.plan/docs/operation-clean/DECISIONS.md) → the OPERATOR REMINDER and relevant sections in the [Architecture Master Plan](https://github.com/origin-labs-ai/fusion/blob/main/.plan/pasted-content-id-43ed-ye-aur-melodic-puddle.md). Use the [Development Blueprint](https://github.com/origin-labs-ai/fusion/blob/main/.plan/BLUEPRINT.md) for the broader workflow.
3. For a listed starter task, inspect the issue discussion and linked pull requests, then comment **taking GF-XX**. This is a coordination signal, not a permission request. Once you have checked that nobody is already actively implementing the same task, start work immediately; **no maintainer acknowledgment or approval is required to begin**.
4. Work on one starter task at a time. If another contributor already has an active implementation, coordinate in the issue thread to avoid duplicate work.
5. For work outside the listed tasks, open a focused issue first so the expected behavior and scope are clear. Ask in the issue when requirements conflict or a proposed change would alter a public API, file format, or serialized layout.

## Engineering constraints

- Keep the project on **C++20**.
- Preserve the project’s zero-external-dependency design unless an exception is discussed and approved by the maintainers.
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

Maintainers review pull requests and may request changes or additional evidence before merging. Thank you for helping improve the project.
