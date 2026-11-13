#include "audio.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace quant {
namespace multimodal_dense {

float hz_to_mel(float hz) {
    return 2595.0f * std::log10(1.0f + hz / 700.0f);
}
float mel_to_hz(float mel) {
    return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f);
}

std::vector<float> hann_window(int64_t win_length) {
    std::vector<float> w((size_t)win_length, 1.0f);
    for (int64_t i = 0; i < win_length; i++)
        w[(size_t)i] = 0.5f - 0.5f * std::cos(2.0f * 3.14159265358979323846f *
                                              (float)i / (float)(win_length - 1));
    return w;
}

Tensor stft_magnitude(const Tensor& waveform, const MelSpec& spec) {
    if (waveform.rank() != 1)
        throw std::runtime_error("[audio] stft_magnitude needs 1-D waveform");
    int64_t n = waveform.numel();
    int64_t n_fft = spec.n_fft, hop = spec.hop_length;
    int64_t frames = n < n_fft ? 1 : 1 + (n - n_fft) / hop;
    int64_t bins = n_fft / 2 + 1;
    const float* w = waveform.data<float>();
    std::vector<float> win = hann_window(spec.win_length);
    Tensor out = Tensor::zeros({frames, bins});
    float* o = out.data<float>();
    std::vector<float> re((size_t)n_fft), im((size_t)n_fft);
    for (int64_t f = 0; f < frames; f++) {
        int64_t off = f * hop;
        for (int64_t i = 0; i < n_fft; i++) {
            float s = (off + i < n) ? w[off + i] : 0.0f;
            float wnd = i < spec.win_length ? win[(size_t)i] : 0.0f;
            re[(size_t)i] = s * wnd;
            im[(size_t)i] = 0.0f;
        }
        for (int64_t k = 0; k < bins; k++) {
            double acc_re = 0.0, acc_im = 0.0;
            for (int64_t t = 0; t < n_fft; t++) {
                double ang = -2.0 * 3.14159265358979323846 * (double)k * (double)t /
                             (double)n_fft;
                acc_re += (double)re[(size_t)t] * std::cos(ang);
                acc_im += (double)re[(size_t)t] * std::sin(ang);
            }
            o[f * bins + k] = (float)std::sqrt(acc_re * acc_re + acc_im * acc_im);
        }
    }
    return out;
}

Tensor mel_filterbank(const MelSpec& spec) {
    int64_t bins = spec.n_fft / 2 + 1;
    float nyq = (float)spec.sample_rate * 0.5f;
    float fmax = spec.fmax > 0.0f ? std::min(spec.fmax, nyq) : nyq;
    float mel_lo = hz_to_mel(spec.fmin);
    float mel_hi = hz_to_mel(fmax);
    std::vector<float> centers((size_t)(spec.n_mels + 2));
    for (int64_t i = 0; i < spec.n_mels + 2; i++) {
        float mel = mel_lo + (mel_hi - mel_lo) * (float)i /
                             (float)(spec.n_mels + 1);
        centers[(size_t)i] = mel_to_hz(mel);
    }
    std::vector<float> bin_hz((size_t)bins);
    for (int64_t k = 0; k < bins; k++)
        bin_hz[(size_t)k] = (float)k * (float)spec.sample_rate / (float)spec.n_fft;

    Tensor fb = Tensor::zeros({spec.n_mels, bins});
    float* d = fb.data<float>();
    for (int64_t m = 0; m < spec.n_mels; m++) {
        float lo = centers[(size_t)m], mid = centers[(size_t)m + 1],
              hi = centers[(size_t)m + 2];
        for (int64_t k = 0; k < bins; k++) {
            float f = bin_hz[(size_t)k];
            float v = 0.0f;
            if (f > lo && f < mid)
                v = (f - lo) / (mid - lo + 1e-9f);
            else if (f >= mid && f < hi)
                v = (hi - f) / (hi - mid + 1e-9f);
            d[m * bins + k] = v < 0.0f ? 0.0f : v;
        }
    }
    return fb;
}

Tensor log_mel_spectrogram(const Tensor& waveform, const MelSpec& spec) {
    Tensor mag = stft_magnitude(waveform, spec);
    Tensor fb = mel_filterbank(spec);
    int64_t frames = mag.dim(0), bins = mag.dim(1);
    int64_t n_mels = spec.n_mels;
    Tensor out = Tensor::zeros({frames, n_mels});
    const float* m = mag.data<float>();
    const float* f = fb.data<float>();
    float* o = out.data<float>();
    for (int64_t fr = 0; fr < frames; fr++)
        for (int64_t mm = 0; mm < n_mels; mm++) {
            double acc = 0.0;
            for (int64_t k = 0; k < bins; k++)
                acc += (double)m[fr * bins + k] * (double)f[mm * bins + k];
            float v = (float)acc;
            o[fr * n_mels + mm] = spec.log_scale
                                      ? std::log(v + spec.log_offset)
                                      : v;
        }
    return out;
}

Tensor compute_mfcc(const Tensor& waveform, const MelSpec& spec) {
    Tensor logmel = log_mel_spectrogram(waveform, spec);
    int64_t frames = logmel.dim(0), n_mels = logmel.dim(1);
    int64_t n_mfcc = spec.n_mfcc;
    Tensor out = Tensor::zeros({frames, n_mfcc});
    const float* lm = logmel.data<float>();
    float* o = out.data<float>();
    for (int64_t fr = 0; fr < frames; fr++)
        for (int64_t c = 0; c < n_mfcc; c++) {
            double acc = 0.0;
            for (int64_t m = 0; m < n_mels; m++) {
                double w = std::cos(3.14159265358979323846 * (double)(c + 1) *
                                    ((double)m + 0.5) / (double)n_mels);
                acc += (double)lm[fr * n_mels + m] * w;
            }
            o[fr * n_mfcc + c] = (float)acc;
        }
    return out;
}

FrameStats frame_energy(const Tensor& frames) {
    FrameStats s;
    if (frames.rank() != 2) return s;
    s.num_frames = frames.dim(0);
    s.frame_size = frames.dim(1);
    const float* d = frames.data<float>();
    double sum = 0.0;
    int64_t n = frames.numel();
    for (int64_t i = 0; i < n; i++) sum += (double)d[i] * (double)d[i];
    s.mean_energy = n > 0 ? sum / (double)n : 0.0;
    s.rms = std::sqrt(s.mean_energy);
    return s;
}

AudioFrameEncoder::AudioFrameEncoder(const MelSpec& spec) : spec_(spec) {
    proj_ = Tensor::zeros({spec_.n_mels, spec_.n_mels});
    float* d = proj_.data<float>();
    double scale = 1.0 / std::sqrt((double)spec_.n_mels);
    uint64_t s = 0xA0D10ull;
    for (int64_t i = 0; i < spec_.n_mels * spec_.n_mels; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float u = (float)((s >> 11) & 0x1FFFFF) / (float)0x1FFFFF - 0.5f;
        d[i] = (float)(u * 2.0 * scale);
    }
}

Tensor AudioFrameEncoder::forward(const Tensor& waveform) {
    Tensor logmel = log_mel_spectrogram(waveform, spec_);
    int64_t frames = logmel.dim(0), n_mels = spec_.n_mels;
    Tensor out = Tensor::zeros({frames, n_mels});
    const float* lm = logmel.data<float>();
    const float* pr = proj_.data<float>();
    float* o = out.data<float>();
    for (int64_t fr = 0; fr < frames; fr++)
        for (int64_t j = 0; j < n_mels; j++) {
            double acc = 0.0;
            for (int64_t i = 0; i < n_mels; i++)
                acc += (double)lm[fr * n_mels + i] * (double)pr[j * n_mels + i];
            o[fr * n_mels + j] = (float)acc;
        }
    return out;
}

int64_t AudioFrameEncoder::param_count() const {
    return spec_.n_mels * spec_.n_mels;
}

} // namespace multimodal_dense
} // namespace quant
