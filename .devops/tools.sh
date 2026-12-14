#!/usr/bin/env bash
# Transformers-Fusion helper. Not a no-skip test substitute. No llama.cpp migration/transfer.
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Unknown command: (none)"
    echo "Available commands:"
    echo "  --quantize (-q): Run quant_quantize"
    echo "  --run (-r): Run quant_infer"
    echo "  --bench (-b): Run quant_bench"
    echo "  --server (-s): Run quant_server"
    echo "  --serve: Run quant_serve"
    exit 1
fi

arg1="$1"
shift || true

case "$arg1" in
    --quantize|-q)
        exec ./quant_quantize "$@"
        ;;
    --run|-r)
        exec ./quant_infer "$@"
        ;;
    --bench|-b)
        exec ./quant_bench "$@"
        ;;
    --server|-s)
        exec ./quant_server "$@"
        ;;
    --serve)
        exec ./quant_serve "$@"
        ;;
    *)
        echo "Unknown command: $arg1"
        echo "Available commands: --quantize (-q), --run (-r), --bench (-b), --server (-s), --serve"
        exit 1
        ;;
esac
