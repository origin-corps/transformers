# Transformers-Fusion CPU image adapted from llama.cpp .devops template.
# no-skip: full ctest suite; no test weakening. Not claimed verified.
FROM ubuntu:24.04 AS builder

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    cmake \
    g++-13 \
    gcc-13 \
    ninja-build \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

ARG TARGETARCH=amd64
RUN cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=g++-13 \
    -DCMAKE_C_COMPILER=gcc-13 \
    -DQUANT_AVX2=OFF \
    -DQUANT_BUILD_TESTS=ON \
    -DQUANT_BUILD_BENCHMARKS=ON \
    -DQUANT_BUILD_TOOLS=ON \
    -DCMAKE_CXX_STANDARD=20 \
    && cmake --build build --parallel $(nproc) \
    && ctest --test-dir build --output-on-failure --timeout 600

FROM ubuntu:24.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -s /bin/false appuser

WORKDIR /app
COPY --from=builder /app/build/quant_infer ./
COPY --from=builder /app/build/quant_convert ./
COPY --from=builder /app/build/quant_bench ./
COPY --from=builder /app/build/quant_server ./

RUN chown -R appuser:appuser /app
USER appuser
EXPOSE 8080

ENTRYPOINT ["./quant_infer"]
