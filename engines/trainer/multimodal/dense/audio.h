#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace multimodal_dense {

struct MelSpec {
    int64_t sample_rate = 16000;
    int64_t n_fft = 1024;
    int64_t hop_length = 160;
    int64_t win_length = 1024;
    int64_t n_mels = 80;
    int64_t n_mfcc = 13;
    float fmin = 0.0f;
    float fmax = 8000.0f;
    bool log_scale = true;
    float log_offset = 1e-6f;
};

std::vector<float> hann_window(int64_t win_length);
Tensor stft_magnitude(const Tensor& waveform, const MelSpec& spec);
Tensor mel_filterbank(const MelSpec& spec);
Tensor log_mel_spectrogram(const Tensor& waveform, const MelSpec& spec);
Tensor compute_mfcc(const Tensor& waveform, const MelSpec& spec);
float hz_to_mel(float hz);
float mel_to_hz(float mel);

struct FrameStats {
    int64_t num_frames = 0;
    int64_t frame_size = 0;
    double mean_energy = 0.0;
    double rms = 0.0;
};

FrameStats frame_energy(const Tensor& frames);

class AudioFrameEncoder {
public:
    explicit AudioFrameEncoder(const MelSpec& spec);
    Tensor forward(const Tensor& waveform);
    int64_t param_count() const;
    const MelSpec& spec() const { return spec_; }
private:
    MelSpec spec_;
    Tensor proj_;
};

} // namespace multimodal_dense
} // namespace quant
