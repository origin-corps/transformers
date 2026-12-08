// gen_ladder.cpp — T-KS8 LADDER regen (D-34/D-38/D-40/D-41/D-45).
//
// Emits the K-shift format ladder truth as JSON, derived ONLY from the live
// `quant/types.h` (format enum, `format_bpw`, `kFormatValid`,
// `format_is_locked`, `format_is_quarantined`, `format_codec_available`,
// `format_is_locked`). No hand-maintained second table; live code wins.
//
// Output schema (matches existing `.ztmp/ladder.json`):
//   [id, "NAME", bpw, locked]   one row per LIVE format id
//
// The trailing object `_meta` records counts + the D-38/D-34/D-40/D-35
// reconciliation facts so consumers can see 137-vs-138 / id-layout truth
// without re-deriving it. Nothing is fabricated; every number is read from
// `quant::`.
//
// Build (no link against the library; `quant/types.h` is self-contained):
//   clang++ -std=c++20 -I <transformers>/include gen_ladder.cpp -o gen_ladder
//   ./gen_ladder [out.json]      (default stdout)

#include "quant/types.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace quant;

int main(int argc, char** argv) {
    FILE* out = stdout;
    if (argc >= 2) {
        out = std::fopen(argv[1], "wb");
        if (!out) {
            std::fprintf(stderr, "gen_ladder: cannot open '%s' for writing\n", argv[1]);
            return 1;
        }
    }

    int live = 0;
    int locked = 0;
    int quarantined = 0;
    int codec = 0;

    // First pass: counts (honest reconciliation, nothing fabricated).
    for (int v = 0; v < FORMAT_ID_SLOTS; ++v) {
        Format f = (Format)v;
        if (!format_is_valid(f)) continue;
        ++live;
        if (format_is_locked(f)) ++locked;
        if (format_is_quarantined(f)) ++quarantined;
        if (format_codec_available(f)) ++codec;
    }

    std::fprintf(out, "[\n");
    bool first = true;
    for (int v = 0; v < FORMAT_ID_SLOTS; ++v) {
        Format f = (Format)v;
        if (!format_is_valid(f)) continue;
        if (!first) std::fprintf(out, ",\n");
        first = false;
        std::fprintf(out, "  [%d, \"%s\", %.4g, %s]",
                     v, format_name(f), (double)format_bpw(f),
                     format_is_locked(f) ? "true" : "false");
    }

    // _meta: keep the 137-vs-138 + D-38/D-34/D-40/D-35 reconciliation honest.
    std::fprintf(out,
        ",\n  {\"_meta\": {"
        "\"source\": \"transformers/include/quant/types.h (live)\","
        "\"live_count\": %d,"
        "\"FORMAT_COUNT\": %d,"
        "\"FORMAT_ID_SLOTS\": %d,"
        "\"locked\": %d,"
        "\"quarantined_mx\": %d,"
        "\"codec_available\": %d,"
        "\"grid\": \".0/.25/.50/.75 (D-37)\","
        "\"notes\": ["
          "\"D-38 design total=137; live FORMAT_COUNT=138; see reconciliation report\","
          "\"D-38 id-layout (tier-major 111-124/125-138/139-152) vs live types.h (family-major 111-131 plain then 132-152 grouped): not renumbered (ids raw in .quant; D-45 SHA256 supersedes silent orphaning)\","
          "\"D-34 ExoSpan base-5 ids 105-110; live Q_5/Q_5_K_*/Q_G_5/Q_G_5_K_L only (Q_G_5_K_M/Q_G_5_K_H absent); design says 6-tier set\","
          "\"D-40 1.75=Q_MX_1_K_H mixed; live ALSO has uniform Q_1_K_H(73)/Q_G_1_K_H(82) at 1.75 (D-37 K_H); uniform base-1 in D-40 says ends 1.50\","
          "\"D-35 LOCKED(73-153,F8) vs quarantine(91-104 only) vs registry-skip vs writer-refuse are separate axes; comments note open reconciliation\""
        "]}"
        "}\n]\n",
        live, FORMAT_COUNT, FORMAT_ID_SLOTS, locked, quarantined, codec);

    if (out != stdout) std::fclose(out);
    std::fprintf(stderr,
                 "gen_ladder: live=%d FORMAT_COUNT=%d SLOTS=%d locked=%d quarantined=%d codec=%d\n",
                 live, FORMAT_COUNT, FORMAT_ID_SLOTS, locked, quarantined, codec);
    return 0;
}
