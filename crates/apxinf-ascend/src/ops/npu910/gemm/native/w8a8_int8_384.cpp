#include "w8a8_int8_384.h"

extern "C" __global__ __aicore__ void apxinf_w8a8_384x2048x6144_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR rowScales, GM_ADDR channelScales,
    GM_ADDR staging, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
    using Tile = W8a8Tile<384, 2048, 6144, 6144, 192, 128, false>;
#if defined(__DAV_C220_CUBE__)
    Tile::Cube(input, weight, staging);
#else
    Tile::Vec(rowScales, channelScales, staging, output);
#endif
#endif
}

extern "C" __global__ __aicore__ void apxinf_w8a8_384x2048x2048_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR rowScales, GM_ADDR channelScales,
    GM_ADDR staging, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
    using Tile = W8a8Tile<384, 2048, 2048, 2048, 192, 128, false>;
#if defined(__DAV_C220_CUBE__)
    Tile::Cube(input, weight, staging);
#else
    Tile::Vec(rowScales, channelScales, staging, output);
#endif
#endif
}

extern "C" __global__ __aicore__ void apxinf_w8a8_384x2048x5120_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR rowScales, GM_ADDR channelScales,
    GM_ADDR staging, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
    using Tile = W8a8Tile<384, 2048, 5120, 5120, 192, 128, false>;
#if defined(__DAV_C220_CUBE__)
    Tile::Cube(input, weight, staging);
#else
    Tile::Vec(rowScales, channelScales, staging, output);
#endif
#endif
}

extern "C" __global__ __aicore__ void apxinf_w8a8_384x6144x2048_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR rowScales, GM_ADDR channelScales,
    GM_ADDR staging, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
    using Tile = W8a8Tile<384, 6144, 2048, 2048, 192, 128, false>;
#if defined(__DAV_C220_CUBE__)
    Tile::Cube(input, weight, staging);
#else
    Tile::Vec(rowScales, channelScales, staging, output);
#endif
#endif
}

extern "C" __global__ __aicore__ void apxinf_w8a8_384x2048x512_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR rowScales, GM_ADDR channelScales,
    GM_ADDR staging, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
    using Tile = W8a8Tile<384, 2048, 512, 512, 192, 128, false>;
#if defined(__DAV_C220_CUBE__)
    Tile::Cube(input, weight, staging);
#else
    Tile::Vec(rowScales, channelScales, staging, output);
#endif
#endif
}

extern "C" __global__ __aicore__ void apxinf_gate_up_swiglu_384_int8_910b(
    GM_ADDR input, GM_ADDR weight, GM_ADDR rowScales, GM_ADDR channelScales,
    GM_ADDR staging, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
    using Tile = W8a8Tile<384, 2048, 6144, 12288, 192, 128, true>;
#if defined(__DAV_C220_CUBE__)
    Tile::Cube(input, weight, staging);
#else
    Tile::Vec(rowScales, channelScales, staging, output);
#endif
#endif
}
