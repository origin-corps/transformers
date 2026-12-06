// Media smoke test for fusion_mtmd (L4 slice).
//
// Generates its own tiny BMP image and WAV audio buffers in memory and
// proves the vendored decoder paths wired into the library:
//   - image: stb_image decode through fusion_mtmd_helper_bitmap_init_from_buf
//     (plus the SHA-256 bitmap id from the vendored hash wrapper);
//   - audio: miniaudio header decode through
//     fusion_mtmd_helper_get_media_meta (the ctx-free path; full PCM decode
//     into a bitmap needs a projector context that supports audio, which
//     the magic-gate check below documents);
//   - magic gate parity: only RIFF/WAVE, MP3 (ID3/MPEG sync) and fLaC
//     buffers are treated as audio -- a RIFX buffer is not;
//   - video: covered by gate evidence only (synthetic buffer is not a
//     real stream; whether ffmpeg/ffprobe exist in PATH is reported by
//     the library's own failure, never faked as a pass).
//
// Exit code 0 iff every hard check passed. Prints FUSION_MTMD_SMOKE_OK
// on success.

#include "quant/fusion_mtmd.h"
#include "quant/fusion_mtmd_helper.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char * what) {
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) {
        g_failures++;
    }
}

void put_u16(std::vector<unsigned char> & b, size_t off, uint16_t v) {
    b[off] = (unsigned char) (v & 0xff);
    b[off + 1] = (unsigned char) ((v >> 8) & 0xff);
}
void put_u32(std::vector<unsigned char> & b, size_t off, uint32_t v) {
    b[off] = (unsigned char) (v & 0xff);
    b[off + 1] = (unsigned char) ((v >> 8) & 0xff);
    b[off + 2] = (unsigned char) ((v >> 16) & 0xff);
    b[off + 3] = (unsigned char) ((v >> 24) & 0xff);
}
void put_i32(std::vector<unsigned char> & b, size_t off, int32_t v) {
    put_u32(b, off, (uint32_t) v);
}

// Minimal 24-bit uncompressed BMP, 4x3, bottom-up rows.
std::vector<unsigned char> make_bmp() {
    const int32_t w = 4, h = 3;
    const uint32_t row = ((uint32_t) w * 3u + 3u) & ~3u;
    const uint32_t pixels = row * (uint32_t) h;
    std::vector<unsigned char> b(54 + pixels, 0);
    b[0] = 'B'; b[1] = 'M';
    put_u32(b, 2, (uint32_t) b.size());
    put_u32(b, 10, 54);          // pixel data offset
    put_u32(b, 14, 40);          // BITMAPINFOHEADER size
    put_i32(b, 18, w);
    put_i32(b, 22, h);           // positive: bottom-up
    put_u16(b, 26, 1);           // planes
    put_u16(b, 28, 24);          // bpp
    put_u32(b, 30, 0);           // compression: BI_RGB
    put_u32(b, 34, pixels);
    put_i32(b, 38, 2835);
    put_i32(b, 42, 2835);
    for (uint32_t y = 0; y < (uint32_t) h; y++) {
        for (uint32_t x = 0; x < (uint32_t) w; x++) {
            const size_t o = 54 + y * row + x * 3; // B,G,R
            b[o + 0] = (unsigned char) (40 + x * 50 + y * 10);
            b[o + 1] = (unsigned char) (80 + y * 60);
            b[o + 2] = (unsigned char) (120 + x * 20);
        }
    }
    return b;
}

// Minimal PCM16 mono WAV, 16000 Hz, 1600 samples (0.1 s).
std::vector<unsigned char> make_wav() {
    const uint32_t rate = 16000;
    const uint32_t n = 1600;
    const uint32_t data_bytes = n * 2;
    std::vector<unsigned char> b(44 + data_bytes, 0);
    std::memcpy(b.data() + 0, "RIFF", 4);
    put_u32(b, 4, 36 + data_bytes);
    std::memcpy(b.data() + 8, "WAVE", 4);
    std::memcpy(b.data() + 12, "fmt ", 4);
    put_u32(b, 16, 16);
    put_u16(b, 20, 1);           // PCM
    put_u16(b, 22, 1);           // mono
    put_u32(b, 24, rate);
    put_u32(b, 28, rate * 2);    // byte rate
    put_u16(b, 32, 2);           // block align
    put_u16(b, 34, 16);          // bits
    std::memcpy(b.data() + 36, "data", 4);
    put_u32(b, 40, data_bytes);
    for (uint32_t i = 0; i < n; i++) {
        const int16_t v = (int16_t) std::lround(12000.0 * std::sin((double) i * 0.05));
        put_u16(b, 44 + (size_t) i * 2, (uint16_t) v);
    }
    return b;
}

bool is_hex64(const char * s) {
    if (!s) return false;
    if (std::strlen(s) != 64) return false;
    for (int i = 0; i < 64; i++) {
        const char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    fusion_mtmd_helper_log_set(nullptr, nullptr);
    auto opt = fusion_mtmd_helper_init_opt_default();

    std::printf("image (BMP -> stb_image via bitmap_init_from_buf):\n");
    const auto bmp = make_bmp();
    auto res = fusion_mtmd_helper_bitmap_init_from_buf(nullptr, bmp.data(), bmp.size(), false, opt);
    check(res.bitmap != nullptr, "bitmap decoded from generated BMP");
    std::string bmp_id;
    if (res.bitmap) {
        check(fusion_mtmd_bitmap_get_nx(res.bitmap) == 4, "nx == 4");
        check(fusion_mtmd_bitmap_get_ny(res.bitmap) == 3, "ny == 3");
        check(!fusion_mtmd_bitmap_is_audio(res.bitmap), "not audio");
        bmp_id = fusion_mtmd_bitmap_get_id(res.bitmap) ? fusion_mtmd_bitmap_get_id(res.bitmap) : "";
        check(is_hex64(bmp_id.c_str()), "id is 64-char lowercase hex (vendored SHA-256 wrapper)");
        std::printf("  id: %s\n", bmp_id.c_str());
        fusion_mtmd_bitmap_free(res.bitmap);
    }
    // determinism: same buffer -> same id (cache key stability)
    auto res2 = fusion_mtmd_helper_bitmap_init_from_buf(nullptr, bmp.data(), bmp.size(), false, opt);
    check(res2.bitmap != nullptr, "BMP decoded again");
    if (res2.bitmap) {
        check(bmp_id == (fusion_mtmd_bitmap_get_id(res2.bitmap) ? fusion_mtmd_bitmap_get_id(res2.bitmap) : ""),
              "id stable for identical buffer");
        fusion_mtmd_bitmap_free(res2.bitmap);
    }

    std::printf("image meta (stb_image info path):\n");
    fusion_mtmd_helper_media_meta meta{};
    int32_t mres = fusion_mtmd_helper_get_media_meta(bmp.data(), bmp.size(), opt, &meta);
    check(mres == 0 && meta.type == FUSION_MTMD_HELPER_MEDIA_TYPE_IMAGE && meta.width == 4 && meta.height == 3,
          "media_meta reports IMAGE 4x3");

    std::printf("audio (WAV -> miniaudio via media_meta):\n");
    const auto wav = make_wav();
    mres = fusion_mtmd_helper_get_media_meta(wav.data(), wav.size(), opt, &meta);
    check(mres == 0 && meta.type == FUSION_MTMD_HELPER_MEDIA_TYPE_AUDIO, "media_meta reports AUDIO");
    check(meta.sample_rate == 16000, "sample_rate == 16000");
    check(meta.duration > 0.09f && meta.duration < 0.11f, "duration ~0.1 s");
    std::printf("  sample_rate=%d duration=%.3f\n", (int) meta.sample_rate, (double) meta.duration);

    std::printf("audio magic gate parity:\n");
    auto rifx = wav;
    std::memcpy(rifx.data(), "RIFX", 4); // not RIFF: must not be treated as audio
    mres = fusion_mtmd_helper_get_media_meta(rifx.data(), rifx.size(), opt, &meta);
    check(mres != 0, "RIFX buffer is not accepted as audio (gate unchanged)");
    // Full PCM bitmap decode needs a projector ctx with audio support;
    // with no ctx the library refuses before running miniaudio. That is
    // the documented upstream behavior and is asserted here so a silent
    // widening of the gate would be caught.
    auto ares = fusion_mtmd_helper_bitmap_init_from_buf(nullptr, wav.data(), wav.size(), false, opt);
    check(ares.bitmap == nullptr, "audio bitmap decode without a ctx is refused (ctx required)");
    if (ares.bitmap) {
        fusion_mtmd_bitmap_free(ares.bitmap);
    }
    if (ares.video_ctx) {
        fusion_mtmd_helper_video_free(ares.video_ctx);
    }

    std::printf("video gate evidence (not a decode pass):\n");
    std::vector<unsigned char> garbage = {'n', 'o', 't', ' ', 'a', ' ', 'm', 'e', 'd', 'i', 'a', '!'};
    mres = fusion_mtmd_helper_get_media_meta(garbage.data(), garbage.size(), opt, &meta);
    check(mres != 0, "garbage buffer is rejected by media_meta");
    auto caps = fusion_mtmd_helper_get_capabilities(nullptr, nullptr);
    check(caps.chat && caps.text_gen && !caps.vision && !caps.audio,
          "capabilities without any model: text-only defaults");
    std::printf("  note: real video decode needs ffmpeg/ffprobe in PATH and a projector\n"
                "        context; presence is probed at runtime by the library (unverified here)\n");

    // Optional real-video evidence: when FUSION_MTMD_TEST_VIDEO_MP4 points
    // at a real .mp4 file, media_meta must report VIDEO dimensions via
    // ffprobe. Skipped (not failed) when unset.
    if (const char * mp4_path = std::getenv("FUSION_MTMD_TEST_VIDEO_MP4")) {
        std::printf("video meta (real file via ffprobe): %s\n", mp4_path);
        FILE * f = std::fopen(mp4_path, "rb");
        check(f != nullptr, "video file readable");
        if (f) {
            std::vector<unsigned char> buf;
            unsigned char chunk[65536];
            size_t n = 0;
            while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) {
                buf.insert(buf.end(), chunk, chunk + n);
            }
            std::fclose(f);
            mres = fusion_mtmd_helper_get_media_meta(buf.data(), buf.size(), opt, &meta);
            check(mres == 0 && meta.type == FUSION_MTMD_HELPER_MEDIA_TYPE_VIDEO && meta.width > 0 && meta.height > 0,
                  "media_meta reports VIDEO with dimensions");
            std::printf("  width=%u height=%u n_frames=%d duration=%.2f\n",
                        meta.width, meta.height, (int) meta.n_frames, (double) meta.duration);
        }
    } else {
        std::printf("  (set FUSION_MTMD_TEST_VIDEO_MP4=<file> for real ffprobe evidence)\n");
    }

    if (g_failures) {
        std::printf("FUSION_MTMD_SMOKE_FAIL (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("FUSION_MTMD_SMOKE_OK\n");
    return 0;
}
