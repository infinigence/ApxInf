#pragma once

#include <array>
#include <memory>

namespace apxinf {
using Volume = std::array<int, 5>;
using Stride = std::array<int, 3>;

struct Conv1dSpec {
    int batch, length, inputs, outputs, kernel, stride, padding, dilation, result_length;
    bool transpose, with_bias;
};

struct MpsStatus;
std::shared_ptr<MpsStatus> make_mps_status();
void check_mps(const std::shared_ptr<MpsStatus> &status, bool drain);

struct MpsPlan {
    virtual ~MpsPlan() = default;
    virtual void encode(std::shared_ptr<MpsStatus> status, void *command,
                        const void *input, const void *weight,
                        const void *bias, const void *output) const = 0;
};

std::unique_ptr<MpsPlan> make_linear(int rows, int width, int outputs, bool with_bias, bool bf16);
std::unique_ptr<MpsPlan> make_attention(int tokens, int heads, int width, bool bf16);
std::unique_ptr<MpsPlan> make_conv1d(const Conv1dSpec &spec);
std::unique_ptr<MpsPlan> make_conv3d(const Volume &input, const Volume &weight,
                                     const Volume &output, const Stride &stride);
}
