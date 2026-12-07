// Synthetic tests for the remaining Vocab sessions: WPM ("bert"),
// UGM ("t5"), RWKV, PLaMo2/3, HybridDNA and Whitespace (BPE-family
// sessions selected by tokenizer_model). Each section builds a small
// hand-made token table and verifies tokenize ids, detokenize
// round-trips, bos/eos/sep handling, and metadata defaults. No grammar
// tests are run from here (operator ban: grammar phase is final).
#include "quant/vocab.h"
#include "quant/text_unicode.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace quant;

static int failures = 0;
static void check(bool cond, const char * what) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
static void check_ids(const std::vector<TokenId> & got, const std::vector<TokenId> & want,
                      const char * what) {
    if (got != want) {
        fprintf(stderr, "FAIL: %s (got %zu ids:", what, got.size());
        for (TokenId id : got) fprintf(stderr, " %d", id);
        fprintf(stderr, " ; want:");
        for (TokenId id : want) fprintf(stderr, " %d", id);
        fprintf(stderr, ")\n");
        ++failures;
    }
}
static void check_str(const std::string & got, const std::string & want, const char * what) {
    if (got != want) {
        fprintf(stderr, "FAIL: %s (got '%s', want '%s')\n", what, got.c_str(), want.c_str());
        ++failures;
    }
}

static const std::string kSpace = "\xE2\x96\x81"; // U+2581 metaspace marker
static const std::string kDnaMarker = "\xEE\x80\x80"; // U+E000 k-mer suffix

// ---------------------------------------------------------------- WPM ---
static Vocab make_wpm() {
    VocabConfig cfg;
    cfg.type = VocabType::Wpm;
    cfg.tokenizer_model = "bert";
    cfg.bos_id = 2;
    cfg.eos_id = kNoToken;
    cfg.unk_id = 1;
    cfg.sep_id = 3;
    cfg.pad_id = 0;
    cfg.add_space_prefix = false;
    cfg.add_bos = true;
    cfg.add_eos = false;
    cfg.add_sep = true;
    cfg.clean_spaces = true;
    auto T = [&](const std::string & text, TokenAttr attr) {
        cfg.tokens.push_back(TokenData{ text, 0.0f, attr });
    };
    T("<pad>", TokenAttr::Control);   // 0
    T("[UNK]", TokenAttr::Unknown);   // 1
    T("[CLS]", TokenAttr::Control);   // 2
    T("[SEP]", TokenAttr::Control);   // 3
    T(kSpace + "hello", TokenAttr::Normal); // 4
    T(kSpace + "hell", TokenAttr::Normal);  // 5
    T("o", TokenAttr::Normal);              // 6
    T(kSpace + "world", TokenAttr::Normal); // 7
    T(kSpace + "!", TokenAttr::Normal);     // 8
    T(kSpace + "cafe", TokenAttr::Normal);  // 9
    return Vocab(cfg);
}

static void test_wpm() {
    Vocab v = make_wpm();
    check(v.type() == VocabType::Wpm, "wpm type");
    check(v.token_bos() == 2 && v.token_sep() == 3 && v.token_unk() == 1 && v.token_pad() == 0,
          "wpm special ids");
    check_ids(v.tokenize("Hello world", false), { 4, 7 }, "wpm lowercase longest match");
    check_ids(v.tokenize("Hello world", true), { 2, 4, 7, 3 }, "wpm add_special bos+sep");
    check_ids(v.tokenize("HELLO", false), { 4 }, "wpm uppercase lowered");
    // Accent strip: decomposed e + combining acute loses the accent mark,
    // and the word lowers to "cafe".
    check_ids(v.tokenize("Cafe\xCC\x81", false), { 9 }, "wpm strip accents");
    // Punctuation becomes a single-character word (with phantom space).
    check_ids(v.tokenize("hello!", false), { 4, 8 }, "wpm punctuation word");
    // Any unmatched position discards the whole word to one unk.
    check_ids(v.tokenize("helloz", false), { 1 }, "wpm partial match discarded to unk");
    check_ids(v.tokenize("zzq", false), { 1 }, "wpm unknown word is single unk");
    // Detokenize: the phantom marker detokenizes to a leading space;
    // add_space_prefix=false keeps it (upstream piece concatenation).
    check_str(v.token_to_piece(4), " hello", "wpm piece unescapes marker");
    check_str(v.detokenize({ 4, 7 }, false), " hello world", "wpm detokenize round-trip");
    check_str(v.detokenize(v.tokenize("hello world", false), false), " hello world",
              "wpm tokenize/detokenize round-trip");

    // Metadata defaults for "bert".
    MetadataCapture md;
    md.set_string(gguf_keys::kTokenizerModel, "bert");
    md.set_string_array(gguf_keys::kTokenizerTokens, { "<pad>", "[UNK]", kSpace + "hello" });
    Vocab mv = Vocab::from_metadata(md);
    check(mv.type() == VocabType::Wpm, "bert metadata type");
    check(mv.token_bos() == 101 && mv.token_unk() == 100 && mv.token_sep() == 102 &&
              mv.token_pad() == 0 && mv.token_mask() == 103,
          "bert metadata default specials");
    check(mv.get_add_bos() && mv.get_add_sep() && !mv.get_add_eos(), "bert metadata add flags");
    check_ids(mv.tokenize("hello", false), { 2 }, "bert metadata tokenize");
}

// ---------------------------------------------------------------- UGM ---
static Vocab make_ugm(bool merge_spaces) {
    VocabConfig cfg;
    cfg.type = VocabType::Ugm;
    cfg.tokenizer_model = "t5";
    cfg.bos_id = kNoToken;
    cfg.eos_id = 1;
    cfg.unk_id = 2;
    cfg.pad_id = 0;
    cfg.add_space_prefix = true;
    cfg.add_bos = false;
    cfg.add_eos = true;
    cfg.remove_extra_whitespaces = merge_spaces;
    auto T = [&](const std::string & text, float score, TokenAttr attr) {
        cfg.tokens.push_back(TokenData{ text, score, attr });
    };
    T("<pad>", 0.0f, TokenAttr::Control);              // 0
    T("</s>", 0.0f, TokenAttr::Control);               // 1
    T("<unk>", 0.0f, TokenAttr::Unknown);              // 2
    T(kSpace + "hello", -1.0f, TokenAttr::Normal);     // 3
    T(kSpace + "hell", -5.0f, TokenAttr::Normal);      // 4
    T("o", -5.0f, TokenAttr::Normal);                  // 5
    T(kSpace + "world", -1.5f, TokenAttr::Normal);     // 6
    T(kSpace, -10.0f, TokenAttr::Normal);              // 7
    T("h", -9.0f, TokenAttr::Normal);                  // 8
    T("e", -9.0f, TokenAttr::Normal);                  // 9
    T("l", -9.0f, TokenAttr::Normal);                  // 10
    T("<user>", -100.0f, TokenAttr::UserDefined);      // 11 (score forced to 0 in Viterbi)
    T(kSpace + "caf\xC3\xA9", -1.0f, TokenAttr::Normal); // 12 composed café
    return Vocab(cfg);
}

static void test_ugm() {
    Vocab v = make_ugm(false);
    check(v.type() == VocabType::Ugm, "ugm type");
    check(v.token_eos() == 1 && v.token_unk() == 2 && v.token_pad() == 0, "ugm special ids");
    // Viterbi picks the higher total score: "▁hello" (-1) beats
    // "▁hell"+"o" (-10).
    check_ids(v.tokenize("hello world", false), { 3, 6 }, "ugm viterbi best path");
    check_ids(v.tokenize("hello world", true), { 3, 6, 1 }, "ugm add_special appends eos, no bos");
    check_str(v.detokenize({ 3, 6 }, false), "hello world", "ugm detokenize round-trip");
    check_str(v.token_to_piece(3), " hello", "ugm piece unescapes marker");
    // User-defined token: kept verbatim by normalization, score 0 in DP.
    check_ids(v.tokenize("hello<user>", false), { 3, 11 }, "ugm user-defined token");
    // Unknowns: prepended space token, then consecutive unknown code
    // points merged into a single unk.
    check_ids(v.tokenize("zz", false), { 7, 2 }, "ugm unknowns merged");
    check_str(v.detokenize({ 7, 2 }, false), "<unk>", "ugm unk detokenize");
    // Each space becomes a marker token when spaces are not merged.
    check_ids(v.tokenize("hello   world", false), { 3, 7, 7, 6 }, "ugm unmerged spaces");

    Vocab merged = make_ugm(true);
    check_ids(merged.tokenize("hello   world", false), { 3, 6 }, "ugm merged spaces");

    // NFC normalization: decomposed cafe + combining acute composes.
    VocabConfig nfc_cfg = v.config();
    nfc_cfg.normalizer.nfc = true;
    Vocab nfc_vocab(nfc_cfg);
    check_ids(nfc_vocab.tokenize("cafe\xCC\x81", false), { 12 }, "ugm nfc compose");

    // Precompiled charmap (XCDA): hand-built 3-entry blob mapping "a"->"A".
    {
        VocabConfig cfg;
        cfg.type = VocabType::Ugm;
        cfg.tokenizer_model = "t5";
        cfg.eos_id = 1;
        cfg.unk_id = 0;
        cfg.tokens = {
            TokenData{ "<unk>", 0.0f, TokenAttr::Unknown }, // 0
            TokenData{ "</s>", 0.0f, TokenAttr::Control },  // 1
            TokenData{ "A", -1.0f, TokenAttr::Normal },     // 2
            TokenData{ "a", -100.0f, TokenAttr::Normal },   // 3
        };
        const auto push_le32 = [&](uint32_t x) {
            for (int i = 0; i < 4; ++i) cfg.precompiled_charsmap.push_back(static_cast<char>((x >> (8 * i)) & 0xff));
        };
        push_le32(12);     // blob size: 3 entries
        push_le32(98304);  // root: base 96 (96 ^ 'a' = node 1)
        push_le32(3425);   // node 1: lcheck 'a', leaf, base 3 (3 ^ 1 = node 2)
        push_le32(0);      // node 2: replacement offset 0
        cfg.precompiled_charsmap.push_back('A');
        cfg.precompiled_charsmap.push_back('\0');
        Vocab xcda_vocab(cfg);
        check_ids(xcda_vocab.tokenize("a", false), { 2 }, "ugm xcda charmap replacement");

        // Malformed (too short) charmap must fail loudly at construction.
        VocabConfig bad = cfg;
        bad.precompiled_charsmap.assign({ static_cast<char>(1), static_cast<char>(2) });
        bool threw = false;
        try {
            Vocab bad_vocab(bad);
            (void)bad_vocab;
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "ugm malformed charmap throws");
    }

    // Metadata defaults for "t5".
    MetadataCapture md;
    md.set_string(gguf_keys::kTokenizerModel, "t5");
    md.set_string_array(gguf_keys::kTokenizerTokens, { "<pad>", "</s>", "<unk>", kSpace + "hello" });
    Vocab mv = Vocab::from_metadata(md);
    check(mv.type() == VocabType::Ugm, "t5 metadata type");
    check(mv.token_eos() == 1 && mv.token_unk() == 2 && mv.token_pad() == 0, "t5 metadata specials");
    check(mv.get_add_eos() && !mv.get_add_bos(), "t5 metadata add flags");
}

// --------------------------------------------------------------- RWKV ---
static Vocab make_rwkv() {
    VocabConfig cfg;
    cfg.type = VocabType::Rwkv;
    cfg.tokenizer_model = "rwkv";
    cfg.unk_id = 0;
    auto T = [&](const std::string & text, TokenAttr attr = TokenAttr::Normal) {
        cfg.tokens.push_back(TokenData{ text, 0.0f, attr });
    };
    T("<unk>", TokenAttr::Unknown); // 0
    T("a");                         // 1
    T("b");                         // 2
    T("ab");                        // 3
    T("\\n");                       // 4 -> "\n"
    T("\\x41");                     // 5 -> "A"
    T("abc");                       // 6
    T("\\thi");                     // 7 -> "\thi"
    T("\xC3\xA9");                  // 8 -> é bytes as-is
    return Vocab(cfg);
}

static void test_rwkv() {
    Vocab v = make_rwkv();
    check(v.type() == VocabType::Rwkv, "rwkv type");
    check_ids(v.tokenize("abcab", false), { 6, 3 }, "rwkv longest match");
    check_ids(v.tokenize("a\nb", false), { 1, 4, 2 }, "rwkv escaped newline token");
    check_ids(v.tokenize("A", false), { 5 }, "rwkv hex-escaped token");
    check_ids(v.tokenize("\thi", false), { 7 }, "rwkv escaped tab token");
    check_ids(v.tokenize("\xC3\xA9", false), { 8 }, "rwkv raw utf8 bytes token");
    check_ids(v.tokenize("z", false), { 0 }, "rwkv unknown byte is unk");
    check_ids(v.tokenize("ab", true), { 3 }, "rwkv add_special adds nothing (cfg defaults)");
    check_str(v.token_to_piece(4), "\n", "rwkv piece unescapes newline");
    check_str(v.token_to_piece(5), "A", "rwkv piece unescapes hex");
    check_str(v.detokenize(v.tokenize("abcab\nA", false), false), "abcab\nA",
              "rwkv detokenize round-trip");
    check_str(v.detokenize({ 8 }, false), "\xC3\xA9", "rwkv utf8 piece round-trip");

    MetadataCapture md;
    md.set_string(gguf_keys::kTokenizerModel, "rwkv");
    md.set_string_array(gguf_keys::kTokenizerTokens, { "<unk>", "ab", "a", "b" });
    Vocab mv = Vocab::from_metadata(md);
    check(mv.type() == VocabType::Rwkv, "rwkv metadata type");
    check(mv.token_bos() == kNoToken && mv.token_eos() == kNoToken && mv.token_unk() == kNoToken,
          "rwkv metadata default specials are null");
    check_ids(mv.tokenize("ab", true), { 1 }, "rwkv metadata tokenize");
}

// --------------------------------------------------------------- PLaMo ---
static VocabConfig plamo_config(VocabType type) {
    VocabConfig cfg;
    cfg.type = type;
    cfg.tokenizer_model = (type == VocabType::Plamo3) ? "plamo3" : "plamo2";
    cfg.bos_id = 1;
    cfg.eos_id = 2;
    cfg.unk_id = 0;
    cfg.pad_id = 3;
    cfg.add_bos = true;
    cfg.add_eos = true;
    auto T = [&](const std::string & text, float score, TokenAttr attr) {
        cfg.tokens.push_back(TokenData{ text, score, attr });
    };
    T("<|plamo:unk|>", 0.0f, TokenAttr::Control); // 0
    T("<|plamo:bos|>", 0.0f, TokenAttr::Control); // 1
    T("<|plamo:eos|>", 0.0f, TokenAttr::Control); // 2
    T("<|plamo:pad|>", 0.0f, TokenAttr::Control); // 3
    char buf[16];
    for (int b = 0; b < 256; ++b) { // ids 4..259
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        T(buf, 0.0f, TokenAttr::Byte);
    }
    T("hello", -1.0f, TokenAttr::Normal);  // 260
    T("hell", -5.0f, TokenAttr::Normal);   // 261
    T("o", -5.0f, TokenAttr::Normal);      // 262
    T("he", -3.0f, TokenAttr::Normal);     // 263
    T("llo", -4.0f, TokenAttr::Normal);    // 264
    T("world", -1.5f, TokenAttr::Normal);  // 265
    T(" ", -2.0f, TokenAttr::Normal);      // 266
    T("aaaa", -1.0f, TokenAttr::Normal);   // 267
    return cfg;
}

static void test_plamo() {
    Vocab v2(plamo_config(VocabType::Plamo2));
    check(v2.type() == VocabType::Plamo2, "plamo2 type");
    // DP picks "hello" (-1) over "hell"+"o" (-10) and "he"+"llo" (-7).
    check_ids(v2.tokenize("hello world", false), { 260, 266, 265 }, "plamo2 DP best path");
    check_ids(v2.tokenize("hello world", true), { 1, 260, 266, 265, 2 },
              "plamo2 add_special bos+eos (cfg)");
    check_str(v2.detokenize({ 260, 266, 265 }, false), "hello world", "plamo2 detokenize");
    check_ids(v2.tokenize("aaaa", false), { 267 }, "plamo2 whole-token run");
    // Unknown code point falls back to its UTF-8 byte tokens.
    check_ids(v2.tokenize("\xC3\xA9", false), { 4 + 0xC3, 4 + 0xA9 }, "plamo2 byte fallback");
    check_str(v2.detokenize({ 4 + 0xC3, 4 + 0xA9 }, false), "\xC3\xA9",
              "plamo2 byte fallback round-trip");
    // PLaMo2 strips a leading U+FEFF.
    check_ids(v2.tokenize("\xEF\xBB\xBFhello", false), { 260 }, "plamo2 strips leading FEFF");

    Vocab v3(plamo_config(VocabType::Plamo3));
    check(v3.type() == VocabType::Plamo3, "plamo3 type");
    // Tag span is segmented and encoded as the bos token.
    check_ids(v3.tokenize("<|plamo:bos|>hello", false), { 1, 260 }, "plamo3 tag segmentation");
    // U+EE00 boundary marker splits segments and is dropped.
    const std::string boundary = "hell" + text::codepoint_to_utf8(0xEE00) + "o";
    check_ids(v3.tokenize(boundary, false), { 261, 262 }, "plamo3 EE00 boundary dropped");
    // Space runs form their own segment.
    check_ids(v3.tokenize("hello  world", false), { 260, 266, 266, 265 },
              "plamo3 space run segment");

    // A missing byte token must fail loudly at construction.
    {
        VocabConfig cfg = plamo_config(VocabType::Plamo2);
        cfg.tokens.erase(cfg.tokens.begin() + 4 + 65);
        bool threw = false;
        try {
            Vocab bad(cfg);
            (void)bad;
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "plamo missing byte token throws");
    }

    // Metadata defaults for "plamo2" (add_bos stays false without keys).
    {
        MetadataCapture md;
        md.set_string(gguf_keys::kTokenizerModel, "plamo2");
        std::vector<std::string> toks = { "<|plamo:unk|>", "<|plamo:bos|>", "<|plamo:eos|>",
                                          "<|plamo:pad|>" };
        char buf[16];
        for (int b = 0; b < 256; ++b) {
            std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
            toks.push_back(buf);
        }
        toks.push_back("hello");
        md.set_string_array(gguf_keys::kTokenizerTokens, toks);
        std::vector<int32_t> types(toks.size(), 3);
        for (int b = 0; b < 256; ++b) types[4 + b] = 6; // byte
        md.set_i32_array(gguf_keys::kTokenizerTokenType, types);
        Vocab mv = Vocab::from_metadata(md);
        check(mv.type() == VocabType::Plamo2, "plamo2 metadata type");
        check(mv.token_bos() == 1 && mv.token_eos() == 2 && mv.token_unk() == 0 && mv.token_pad() == 3,
              "plamo2 metadata default specials");
        check(!mv.get_add_bos() && !mv.get_add_eos(), "plamo2 metadata add flags default false");
        check_ids(mv.tokenize("hello", true), { 260 }, "plamo2 metadata tokenize");
    }
}

// ----------------------------------------------------------- HybridDNA ---
static Vocab make_hybriddna(bool pad_n, bool auto_tags, bool with_oov = true) {
    VocabConfig cfg;
    cfg.type = VocabType::Bpe;
    cfg.tokenizer_model = "hybriddna";
    cfg.tokenizer_pre = "whitespace";
    cfg.pre_type = PreType::Whitespace;
    cfg.byte_encode = false;
    cfg.dna_auto_tags = auto_tags;
    char buf[16];
    for (int b = 0; b < 256; ++b) { // ids 0..255
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        cfg.tokens.push_back(TokenData{ buf, 0.0f, TokenAttr::Byte });
    }
    auto T = [&](const std::string & text) {
        cfg.tokens.push_back(TokenData{ text, 0.0f, TokenAttr::UserDefined });
    };
    auto N = [&](const std::string & text) {
        cfg.tokens.push_back(TokenData{ text, 0.0f, TokenAttr::Normal });
    };
    T("<dna>");                                     // 256
    T("</dna>");                                    // 257
    T(with_oov ? "<oov>" : "<oovx>");               // 258
    N("h");                                         // 259
    N("i");                                         // 260
    N("hi");                                        // 261
    N("AAAAAA" + kDnaMarker);                       // 262
    N("ACGTAC" + kDnaMarker);                       // 263
    N("ACGTAC");                                    // 264 (base BPE twin, no marker)
    N("ACGTAA" + kDnaMarker);                       // 265 (A-padded tail of ACGT)
    if (pad_n) {
        N("ANNNNN" + kDnaMarker);                   // 266 (pad_n detector token)
        N("CTNNNN" + kDnaMarker);                   // 267
    } else {
        N("CTAAAA" + kDnaMarker);                   // 266 (A-padded tail of CT)
    }
    N("GTACGT" + kDnaMarker);                       // next id (second 6-mer of ACGTACGTACGT)
    cfg.merges = { "h i" };
    return Vocab(cfg);
}

static void test_hybriddna() {
    Vocab v = make_hybriddna(false, false);
    check(v.type() == VocabType::Bpe && v.tokenizer_model() == "hybriddna", "hybriddna shape");
    check_ids(v.tokenize("<dna>ACGTAC</dna>hi", false), { 256, 263, 257, 261 },
              "hybriddna tagged 6-mer + bpe text");
    check_str(v.detokenize({ 256, 263, 257, 261 }, false), "<dna>ACGTAC</dna>hi",
              "hybriddna detokenize round-trip (marker stripped)");
    check_str(v.token_to_piece(263), "ACGTAC", "hybriddna kmer piece strips marker");
    // Trailing partial k-mer is A-padded in this vocab. Upstream only
    // trims N padding on detokenize, so the A pad stays visible.
    check_ids(v.tokenize("<dna>ACGT</dna>", false), { 256, 265, 257 }, "hybriddna A-pad tail");
    check_str(v.detokenize({ 256, 265, 257 }, false), "<dna>ACGTAA</dna>",
              "hybriddna A-pad detokenize keeps pad");
    // A k-mer with a non-ACGT base is <oov>.
    check_ids(v.tokenize("<dna>ACGTACNNN</dna>", false), { 256, 263, 258, 257 },
              "hybriddna non-ACGT chunk is oov");
    // Unterminated tag runs to end of text; stray close tag has no begin.
    check_ids(v.tokenize("<dna>ACGTAC", false), { 256, 263 }, "hybriddna unterminated tag");
    check_ids(v.tokenize("ACGTAC</dna>", false), { 263, 257 }, "hybriddna stray close tag");
    check_ids(v.tokenize("hi<dna>ACGTAC</dna>", false), { 261, 256, 263, 257 },
              "hybriddna text before tag");

    Vocab padn = make_hybriddna(true, false);
    check_ids(padn.tokenize("<dna>CT</dna>", false), { 256, 267, 257 }, "hybriddna N-pad tail");
    // N-padded tail detokenizes to its real bases only.
    check_str(padn.detokenize({ 256, 267, 257 }, false), "<dna>CT</dna>",
              "hybriddna N-pad detokenize trims Ns");

    Vocab auto_v = make_hybriddna(false, true);
    // The BPE text piece "hi " also emits its space gap piece, which
    // resolves to the synthetic <0x20> byte token (id 32).
    check_ids(auto_v.tokenize("hi ACGTACGTAC", false), { 261, 32, 256, 263, 258, 257 },
              "hybriddna auto-tag dna run (tail GTAC has no token -> oov)");
    // Spaced DNA joins to ACGTACGTACGT, cut as ACGTAC | GTACGT (id 267 here).
    check_ids(auto_v.tokenize("hi AC GT AC GT AC GT", false), { 261, 32, 256, 263, 267, 257 },
              "hybriddna auto-tag spaced dna joined");

    // Without <oov> in the vocab, fall back to plain BPE for everything.
    Vocab fb = make_hybriddna(false, false, false);
    const auto fb_ids = fb.tokenize("<dna>ACGTAC</dna>", false);
    check(fb_ids.size() == 17 && fb_ids.front() == 0x3C && fb_ids.back() == 0x3E,
          "hybriddna missing-dna-pieces falls back to bpe byte tokens");
    check_str(fb.detokenize(fb_ids, false), "<dna>ACGTAC</dna>",
              "hybriddna fallback detokenize round-trip");

    // Metadata: "hybriddna" is a BPE-family model.
    MetadataCapture md;
    md.set_string(gguf_keys::kTokenizerModel, "hybriddna");
    md.set_string(gguf_keys::kTokenizerPre, "whitespace");
    md.set_string_array(gguf_keys::kTokenizerTokens, { "h", "i", "hi" });
    md.set_string_array(gguf_keys::kTokenizerMerges, { "h i" });
    Vocab mv = Vocab::from_metadata(md);
    check(mv.type() == VocabType::Bpe && mv.tokenizer_model() == "hybriddna",
          "hybriddna metadata is bpe family");
    check(mv.pre_type() == PreType::Whitespace && !mv.config().byte_encode,
          "hybriddna metadata whitespace pre disables byte encode");
}

// ----------------------------------------------------------- Whitespace ---
static Vocab make_whitespace() {
    VocabConfig cfg;
    cfg.type = VocabType::Bpe;
    cfg.tokenizer_model = "whitespace";
    cfg.tokenizer_pre = "whitespace";
    cfg.pre_type = PreType::Whitespace;
    cfg.byte_encode = false;
    auto N = [&](const std::string & text) {
        cfg.tokens.push_back(TokenData{ text, 0.0f, TokenAttr::Normal });
    };
    N("h"); N("e"); N("l"); N("o");       // 0..3
    N("he"); N("hel"); N("hell"); N("hello"); // 4..7
    N("w"); N("r"); N("d");               // 8..10
    N("wo"); N("wor"); N("worl"); N("world"); // 11..14
    N("Hello");                           // 15
    N("H");                               // 16
    cfg.merges = { "h e", "he l", "hel l", "hell o", "w o", "wo r", "wor l", "worl d",
                   "H e", "He l", "Hel l", "Hell o" };
    return Vocab(cfg);
}

static void test_whitespace() {
    Vocab v = make_whitespace();
    check(v.type() == VocabType::Bpe && v.tokenizer_model() == "whitespace", "whitespace shape");
    // Whitespace is dropped and text lowercased (normalizer default).
    check_ids(v.tokenize("Hello   WORLD", false), { 7, 14 }, "whitespace drops ws + lowercases");
    check_str(v.detokenize({ 7, 14 }, false), "helloworld",
              "whitespace detokenize concatenates segments");
    check_ids(v.tokenize("  hello\tworld\n", false), { 7, 14 }, "whitespace trims edges");

    VocabConfig cfg = v.config();
    cfg.normalizer.lowercase = false;
    Vocab no_lower(cfg);
    check_ids(no_lower.tokenize("Hello hello", false), { 15, 7 },
              "whitespace preserves case when lowercase off");

    MetadataCapture md;
    md.set_string(gguf_keys::kTokenizerModel, "whitespace");
    md.set_string(gguf_keys::kTokenizerPre, "whitespace");
    md.set_string_array(gguf_keys::kTokenizerTokens, { "h", "i", "hi" });
    md.set_string_array(gguf_keys::kTokenizerMerges, { "h i" });
    Vocab mv = Vocab::from_metadata(md);
    check(mv.type() == VocabType::Bpe && mv.pre_type() == PreType::Whitespace &&
              !mv.config().byte_encode,
          "whitespace metadata pre/byte_encode");
    check_ids(mv.tokenize("hi", false), { 2 }, "whitespace metadata tokenize (merge)");
}

int main() {
    test_wpm();
    test_ugm();
    test_rwkv();
    test_plamo();
    test_hybriddna();
    test_whitespace();
    if (failures == 0) fprintf(stderr, "test_vocab_sessions: all checks passed\n");
    return failures ? 1 : 0;
}
