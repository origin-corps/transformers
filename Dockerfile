FROM ubuntu:24.04 AS builder

# Use the same regional Ubuntu archive mirror as the GitHub-hosted runner.
# Public archive.ubuntu.com/security.ubuntu.com endpoints are not reachable
# reliably from Docker build containers on this runner network.
ARG UBUNTU_MIRROR=http://archive.ubuntu.com/ubuntu
RUN set -eux; \
    sed -i -E "s#https?://(archive|security)\.ubuntu\.com/ubuntu/?#${UBUNTU_MIRROR%/}/#g" /etc/apt/sources.list.d/ubuntu.sources; \
    grep -n "^URIs:" /etc/apt/sources.list.d/ubuntu.sources; \
    for attempt in 1 2 3; do \
      if apt-get -o APT::Update::Error-Mode=any -o Acquire::Retries=2 -o Acquire::http::Timeout=15 -o Acquire::https::Timeout=15 update \
        && DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=2 -o Acquire::http::Timeout=15 -o Acquire::https::Timeout=15 install -y --no-install-recommends \
          cmake g++-13 gcc-13 ninja-build git; then \
        break; \
      fi; \
      if [ "$attempt" -eq 3 ]; then echo "Ubuntu regional mirror update/install failed after 3 attempts"; exit 1; fi; \
      echo "Ubuntu regional mirror attempt $attempt failed; retrying"; \
      rm -rf /var/lib/apt/lists/*; \
      sleep "$((attempt * 10))"; \
    done; \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

# CMake sets no RUNTIME_OUTPUT_DIRECTORY, so binaries land at the build root
# and build/tests/ — NOT build/tools/ or build/bench/. Gate AVX2 on amd64 only.
ARG TARGETARCH=amd64
RUN cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=g++-13 \
    -DCMAKE_C_COMPILER=gcc-13 \
    $([ "$TARGETARCH" = "amd64" ] && echo -DQUANT_AVX2=ON || echo -DQUANT_AVX2=OFF) \
    -DQUANT_BUILD_TESTS=ON \
    -DQUANT_BUILD_BENCHMARKS=ON \
    -DQUANT_BUILD_TOOLS=ON \
    -DQUANT_BUILD_ADAPTERS=ON \
    -DCMAKE_CXX_STANDARD=20 \
    && cmake --build build --parallel $(nproc)

# D7 W5: exclusion kept intentionally for docker build speed (PR-speed set, aligned with ci_full.yml Quick/ASAN/Coverage).
# - test_protected: heavy integrity/monolith test, too slow for image build.
# - test_gpu: requires GPU/CUDA hardware; not present in docker build.
# - test_training: long training loop (600s TIMEOUT), nightly-full-asan only.
# - test_native_quant: long training-linked quant test, ASAN-heavy/slow.
# - test_moe_training: distributed MoE training test, heavy/flaky, nightly only.
# - test_paged_kv_4m: large-memory 256MiB cache test, slow in image build.
# - test_fuzz_codec: 1.05M-roundtrip fuzz (900s TIMEOUT in Debug), nightly only.
# - test_grammar_integration: operator execution ban (RAM exhaustion, see
#   tests/CMakeLists.txt); times out at the 300s limit in image builds.
# - tc-labelled units (-LE tc): they exercise the real FusionExecutor, and
#   this image configures QUANT_TENSOR_CORE=OFF; they run in ci-tc.yml.
# NOTE: the union of the nightly-full-asan shards in .github/workflows/ci_full.yml
# covers the full suite with NO excludes (shard-union gate fails loudly on orphans).
RUN ctest --test-dir build --output-on-failure --timeout 300 -LE tc \
    --exclude-regex "test_protected|test_gpu|test_training|test_native_quant|test_moe_training|test_paged_kv_4m|test_fuzz_codec|test_grammar_integration"

# Ubuntu 24.04 already includes libstdc++6; do not run apt in the runtime stage.
FROM ubuntu:24.04 AS runtime

RUN useradd -m -s /bin/false appuser
WORKDIR /app

COPY --from=builder /app/build/quant_infer .
COPY --from=builder /app/build/quant_convert .
COPY --from=builder /app/build/quant_bench .
COPY --from=builder /app/build/bench_kernels .
COPY --from=builder /app/build/bench_inference .
COPY --from=builder /app/build/bench_quality .

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

# Binary-presence probe: no-arg run prints Usage to stderr and exits 1.
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD ./quant_infer 2>&1 | grep -q Usage

ENTRYPOINT ["./quant_infer"]

# fusion-server package image: same runtime, server binary as entrypoint.
# Published by .github/workflows/publish-release.yml to
# ghcr.io/origin-corps/fusion-server:<tag> (Packages tab).
# --host 0.0.0.0 is explicit: the binary defaults to loopback, and a
# container is only reachable on all interfaces. Set QUANT_AUTH_TOKEN in
# the runtime environment to require bearer auth.
FROM runtime AS server
COPY --chown=appuser:appuser --from=builder /app/build/quant_server .
ENTRYPOINT ["./quant_server", "--host", "0.0.0.0"]
