// New synthetic tests for the Vocab core: SPM + BPE sessions, byte
// fallback, detokenize, and the GGUF metadata DTO (from_metadata).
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
static void check_ids(const std::vector<TokenId> & got, const std::vector<TokenId> & want, const char * what) {
    if (got != want) {
        fprintf(stderr, "FAIL: %s (got %zu ids:", what, got.size());
        for (TokenId id : got) fprintf(stderr, " %d", id);
        fprintf(stderr, " ; want:");
        for (TokenId id : want) fprintf(stderr, " %d", id);
        fprintf(stderr, ")\n");
        ++failures;
    }
}

static Vocab make_spm() {
    VocabConfig cfg;
    cfg.type = VocabType::Spm;
    cfg.tokenizer_model = "llama";
    cfg.add_space_prefix = true;
    cfg.add_bos = true;
    cfg.bos_id = 1;
    cfg.eos_id = 2;
    cfg.unk_id = 0;
    const std::string sp = "\xE2\x96\x81"; // U+2581 marker
    auto T = [&](const std::string & text, float score, TokenAttr attr) {
        cfg.tokens.push_back(TokenData{ text, score, attr });
    };
    T("<unk>", 0.0f, TokenAttr::Unknown);        // 0
    T("<s>", 0.0f, TokenAttr::Control);          // 1
    T("</s>", 0.0f, TokenAttr::Control);         // 2
    T(sp, -10.0f, TokenAttr::Normal);            // 3
    T(sp + "h", -5.0f, TokenAttr::Normal);       // 4
    T(sp + "he", -4.0f, TokenAttr::Normal);      // 5
    T(sp + "hel", -3.0f, TokenAttr::Normal);     // 6
    T(sp + "hell", -2.5f, TokenAttr::Normal);    // 7
    T(sp + "hello", -1.0f, TokenAttr::Normal);   // 8
    T(sp + "w", -5.0f, TokenAttr::Normal);       // 9
    T(sp + "wo", -4.0f, TokenAttr::Normal);      // 10
    T(sp + "wor", -3.0f, TokenAttr::Normal);     // 11
    T(sp + "worl", -2.5f, TokenAttr::Normal);    // 12
    T(sp + "world", -1.5f, TokenAttr::Normal);   // 13
    T("h", -20.0f, TokenAttr::Normal);           // 14
    T("e", -20.0f, TokenAttr::Normal);           // 15
    T("l", -20.0f, TokenAttr::Normal);           // 16
    T("o", -20.0f, TokenAttr::Normal);           // 17
    T("Z", -20.0f, TokenAttr::Normal);           // 18 (unused; byte fallback target is 19)
    cfg.tokens[18].text = "unused-z";            // keep 'Z' itself out of the map
    T("<0x5A>", 0.0f, TokenAttr::Byte);          // 19
    return Vocab(cfg);
}

static Vocab make_bpe() {
    VocabConfig cfg;
    cfg.type = VocabType::Bpe;
    cfg.pre_type = PreType::Gpt2;
    cfg.tokenizer_model = "gpt2";
    cfg.tokenizer_pre = "gpt-2";
    cfg.byte_encode = true;
    cfg.bos_id = 11;
    cfg.eos_id = 11;
    auto B = [&](uint8_t b) { return text::byte_to_utf8(b); };
    auto T = [&](const std::string & text, TokenAttr attr = TokenAttr::Normal) {
        cfg.tokens.push_back(TokenData{ text, 0.0f, attr });
    };
    T(B('a'));                 // 0
    T(B('b'));                 // 1
    T(B('c'));                 // 2
    T(B(' '));                 // 3
    T("ab");                   // 4
    T("abc");                  // 5
    T(B(' ') + "a");           // 6
    for (int b = 0; b < 256; ++b) {
        // Extra byte tokens so fallback bytes exist (ids 7..).
        if (text::byte_to_utf8(static_cast<uint8_t>(b)) == B('a') ||
            text::byte_to_utf8(static_cast<uint8_t>(b)) == B('b') ||
            text::byte_to_utf8(static_cast<uint8_t>(b)) == B('c') ||
            text::byte_to_utf8(static_cast<uint8_t>(b)) == B(' ')) {
            continue;
        }
        T(text::byte_to_utf8(static_cast<uint8_t>(b)));
    }
    cfg.merges = { "a b", "ab c" };
    return Vocab(cfg);
}

int main() {
    // ---- SPM session ----
    {
        Vocab v = make_spm();
        check(v.type() == VocabType::Spm && v.n_tokens() == 20, "spm shape");
        check(v.is_control(1) && v.is_unknown(0) && v.is_eog(2), "spm attrs/eog");
        check(v.text_to_token("hello") == kNoToken, "spm hello alone is not a token (only marked form)");
        check_ids(v.tokenize("hello world", false), { 8, 13 }, "spm merges hello+world");
        check_ids(v.tokenize("hello world", true), { 1, 8, 13 }, "spm add_special prepends bos");
        check(v.detokenize({ 8, 13 }, false) == "hello world", "spm detokenize");
        check(v.token_to_piece(8) == " hello", "spm piece unescapes marker");
        // Byte fallback: 'Z' has no token; its <0x5A> byte token is used.
        auto ids = v.tokenize("hZ", false);
        check(!ids.empty() && ids.back() == 19, "spm byte fallback for unknown char");
        check(v.byte_to_token(0x5A) == 19 && v.token_to_byte(19) == 0x5A, "spm byte token round trip");
        // metaspace_prepend_scheme: with a special-token fragment in the
        // middle, First prepends the marker only on the first text
        // fragment (trailing "world" stays unmarked -> plain token 23),
        // while Never prepends after the special too (-> marked 13).
        {
            VocabConfig cfg = v.config();
            // Plain (unmarked) merge chain so "world" is reachable by
            // bigram merges without the metaspace marker (20..23).
            cfg.tokens.push_back(TokenData{ "wo", -4.0f, TokenAttr::Normal });           // 20
            cfg.tokens.push_back(TokenData{ "wor", -3.0f, TokenAttr::Normal });          // 21
            cfg.tokens.push_back(TokenData{ "worl", -2.5f, TokenAttr::Normal });         // 22
            cfg.tokens.push_back(TokenData{ "world", -1.0f, TokenAttr::Normal });        // 23 plain
            cfg.tokens.push_back(TokenData{ "<spec>", 0.0f, TokenAttr::Control });       // 24
            cfg.metaspace_prepend_scheme = MetaspacePrependScheme::First;
            Vocab vf(cfg);
            check_ids(vf.tokenize("hello<spec>world", false, true), { 8, 24, 23 },
                      "spm metaspace First: no prepend after special");
            cfg.metaspace_prepend_scheme = MetaspacePrependScheme::Never;
            Vocab vn(cfg);
            check_ids(vn.tokenize("hello<spec>world", false, true), { 8, 24, 13 },
                      "spm metaspace Never: prepend after special");
            // Detokenize (L8-0564): scheme First still strips the first
            // rendered piece's leading space when a BOS was skipped;
            // Never keeps it. Token 1 is <s> (bos, skipped: !special).
            check(vf.detokenize({ 1, 8 }, false) == "hello",
                  "spm detokenize First: BOS-skipped first space removed");
            check(vn.detokenize({ 1, 8 }, false) == " hello",
                  "spm detokenize Never: BOS-skipped first space kept");
            check(vf.detokenize({ 8, 13 }, false) == "hello world",
                  "spm detokenize First: plain first space removed");
        }
    }

    // ---- BPE session ----
    {
        Vocab v = make_bpe();
        check(v.type() == VocabType::Bpe && v.pre_type() == PreType::Gpt2, "bpe shape");
        check(v.find_bpe_rank("a", "b") == 0 && v.find_bpe_rank("ab", "c") == 1, "bpe ranks");
        check(v.find_bpe_rank("x", "y") == -1, "bpe rank miss");
        check_ids(v.tokenize("abc ab", false), { 5, 3, 4 }, "bpe merges abc + space + ab");
        check(v.detokenize({ 5, 3, 4 }, false) == "abc ab", "bpe detokenize byte-decodes");
        check(v.token_to_piece(5) == "abc", "bpe piece decode");
        check(v.byte_to_token(static_cast<uint8_t>('a')) == 0, "bpe byte_to_token");
        // parse_special splits control/user tokens out of raw text.
        VocabConfig cfg = v.config();
        cfg.tokens.push_back(TokenData{ "<special>", 0.0f, TokenAttr::Control });
        const TokenId sp = static_cast<TokenId>(cfg.tokens.size()) - 1;
        Vocab v2(cfg);
        auto ids = v2.tokenize("ab<special>c", false, true);
        check(!ids.empty() && ids.size() >= 2 && ids[1] == sp, "bpe parse_special fragment");
    }

    // ---- Metadata DTO ----
    {
        MetadataCapture md;
        md.set_string(gguf_keys::kTokenizerModel, "gpt2");
        md.set_string(gguf_keys::kTokenizerPre, "gpt-2");
        auto B = [](uint8_t b) { return text::byte_to_utf8(b); };
        std::vector<std::string> toks = { B('a'), B('b'), B('c'), B(' '), "ab", "abc", B(' ') + "a" };
        for (int b = 0; b < 256; ++b) {
            const std::string s = text::byte_to_utf8(static_cast<uint8_t>(b));
            bool dup = false;
            for (auto & t : toks) if (t == s) { dup = true; break; }
            if (!dup) toks.push_back(s);
        }
        md.set_string_array(gguf_keys::kTokenizerTokens, toks);
        md.set_f32_array(gguf_keys::kTokenizerScores, std::vector<float>(toks.size(), 0.25f));
        std::vector<int32_t> types(toks.size(), 3); // 3 = normal
        md.set_i32_array(gguf_keys::kTokenizerTokenType, types);
        md.set_string_array(gguf_keys::kTokenizerMerges, { "a b", "ab c" });
        md.set_bool(gguf_keys::kTokenizerAddBos, true);
        md.set_bool(gguf_keys::kTokenizerAddSpacePrefix, false);
        md.set_i32(gguf_keys::kTokenizerBosId, 0);
        md.set_i64(gguf_keys::kTokenizerEosId, 1);
        md.set_i32_array(gguf_keys::kTokenizerSuppressTokens, { 42, 43 });
        md.set_i32_array(gguf_keys::kTokenizerPrecompiledCharsmap, {});
        md.set_u8_array(gguf_keys::kTokenizerPrecompiledCharsmap, { 1, 2, 3 });
        Vocab v = Vocab::from_metadata(md);
        check(v.type() == VocabType::Bpe && v.pre_type() == PreType::Gpt2, "metadata bpe type/pre");
        check(v.token_bos() == 0 && v.token_eos() == 1, "metadata signed ids");
        check(v.get_suppress_tokens() == std::vector<TokenId>({ 42, 43 }), "metadata suppress tokens");
        check(v.get_precompiled_charsmap().size() == 3, "metadata charmap captured");
        check(v.token_score(0) == 0.25f, "metadata scores");
        check_ids(v.tokenize("abc ab", false), { 5, 3, 4 }, "metadata bpe tokenize");
        check_ids(v.tokenize("abc ab", true), { 0, 5, 3, 4 }, "metadata bpe add_special bos");
    }
    {
        // Unsupported model family must fail loudly, not silently tokenize.
        // ("bert" is supported since the WPM session landed; see
        // test_vocab_sessions.cpp.)
        MetadataCapture md;
        md.set_string(gguf_keys::kTokenizerModel, "bogus-model-xyz");
        md.set_string_array(gguf_keys::kTokenizerTokens, { "a" });
        bool threw = false;
        try { (void)Vocab::from_metadata(md); } catch (const std::runtime_error &) { threw = true; }
        check(threw, "unsupported model throws");
    }
    {
        // Short scores array must be rejected.
        MetadataCapture md;
        md.set_string(gguf_keys::kTokenizerModel, "gpt2");
        md.set_string_array(gguf_keys::kTokenizerTokens, { "a", "b" });
        md.set_f32_array(gguf_keys::kTokenizerScores, { 1.0f });
        md.set_string_array(gguf_keys::kTokenizerMerges, {});
        bool threw = false;
        try { (void)Vocab::from_metadata(md); } catch (const std::runtime_error &) { threw = true; }
        check(threw, "short scores rejected");
    }

    if (failures == 0) fprintf(stderr, "test_vocab_synthetic: all checks passed\n");
    return failures ? 1 : 0;
}
