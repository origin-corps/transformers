# Snapdragon setup guide (Linux arm64 + Android arm64)

This guide covers the two Snapdragon release assets:

- `transformers-<TAG>-bin-linux-arm64-snapdragon.tar.gz` — Linux aarch64
- `transformers-<TAG>-bin-android-arm64-snapdragon.tar.gz` — Android arm64

Both are built in CI from this repository with the Hexagon and OpenCL backends
enabled (`-DQUANT_HEXAGON=ON -DQUANT_OPENCL=ON`) inside the public toolchain
containers `ghcr.io/snapdragon-toolchain/arm64-linux:v0.8` (Linux) and
`ghcr.io/snapdragon-toolchain/arm64-android:v0.8` (Android). The archives
contain the `quant_*` executables and the shared libraries built from this
tree; they do not bundle a vendor SDK or runtime.

## Requirements

- **Linux:** an aarch64 Linux system (Snapdragon laptop/board or arm64 VM).
  For Adreno GPU acceleration the device must expose an OpenCL ICD for the
  Adreno GPU (normally provided by the device vendor's graphics driver).
- **Android:** an arm64 Android device. GPU acceleration likewise uses the
  device's built-in OpenCL driver. Pushing files with `adb` is the intended
  deployment path.

The CPU paths run on any aarch64 core. The GPU/NPU paths are selected at
runtime only when the matching device support is present; otherwise the
engine falls back to CPU execution.

## Run a release asset

Linux:

```bash
tar -xzf transformers-<TAG>-bin-linux-arm64-snapdragon.tar.gz
cd transformers-<TAG>
./quant_infer --help
```

Android:

```bash
adb push transformers-<TAG> /data/local/tmp/transformers
adb shell chmod -R +x /data/local/tmp/transformers
adb shell /data/local/tmp/transformers/quant_infer --help
```

Use the exact `<TAG>` of the release you downloaded (for example `b13`).

## Build from source (same toolchains as CI)

Linux (cross-compile in the CI container):

```bash
docker run --rm -it -v "$PWD":/src -w /src ghcr.io/snapdragon-toolchain/arm64-linux:v0.8
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQUANT_HEXAGON=ON -DQUANT_OPENCL=ON
cmake --build build --parallel
```

Android (cross-compile in the CI container):

```bash
docker run --rm -it -v "$PWD":/src -w /src ghcr.io/snapdragon-toolchain/arm64-android:v0.8
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQUANT_HEXAGON=ON -DQUANT_OPENCL=ON -DQUANT_AVX2=OFF -DQUANT_AVX512=OFF
cmake --build build --parallel
```

The container images set up the cross toolchain environment; inspect it with
`env | grep -i -E 'sdk|toolchain|ndk|qnn|hexagon'` (this is also what the CI
jobs print). Native builds on an aarch64 host use the same `-D` options
without the container.

## Backend notes

- **CPU:** always available on aarch64.
- **Adreno GPU:** reached through the OpenCL backend (`QUANT_OPENCL=ON`); it
  requires a working Adreno OpenCL ICD on the device.
- **Hexagon NPU:** enabled at build time with `QUANT_HEXAGON=ON`; at runtime
  it is used only when the Hexagon runtime present on the device accepts the
  workload, otherwise execution falls back instead of failing.

If a device lacks the GPU/NPU runtime pieces, use the plain
`Ubuntu arm64 (CPU)` / `Android arm64 (CPU)` assets instead.
