# SHA256 Hash Indexing Test Log

## Results

| Test | Status |
|------|--------|
| QuantIDX write and read | PASSED |
| SHA256 corrupt detection (one byte) | PASSED |
| Transformers-FusionIDX magic header | PASSED |
| Legacy pre-D-28 magic readable | PASSED |
| TransCenderIDX alias readable; SolIDX/InNovaIDX rejected | PASSED |
| Truncated idx file detection | PASSED |
| Quant writer SHA256 dedup | PASSED |

## Summary

- Total tests: 28
- Passed: 28
- Failed: 0
- Verdict: PASSED

## Proof

- SHA256 hash indexing implemented in src/quant_format.cpp:105-112
- Transformers-FusionIDX magic header in QuantIDXWriter::write_idx() src/codec/quant_format.cpp
- Fail-fast corrupt detection with tensor name in QuantIDXReader::read_idx() src/quant_format.cpp:594
- Content-addressed dedup via SHA256 in QUANTWriter::write_dedup() src/quant_format.cpp:237

File: tests/test_sha256_corrupt.cpp
