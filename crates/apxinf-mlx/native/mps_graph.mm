#include "mps_graph.h"
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <stdexcept>
#include <cmath>
#include <mutex>
#include <string>

namespace apxinf {
struct MpsStatus {
    dispatch_group_t pending = dispatch_group_create();
    std::mutex mutex;
    NSError *failure = nil;

    void record(NSError *error) {
        if (!error) return;
        std::lock_guard lock(mutex);
        if (!failure) failure = error;
    }
};

std::shared_ptr<MpsStatus> make_mps_status() {
    return std::make_shared<MpsStatus>();
}

void check_mps(const std::shared_ptr<MpsStatus> &status, bool drain) {
    if (!status) return;
    if (drain) dispatch_group_wait(status->pending, DISPATCH_TIME_FOREVER);
    std::lock_guard lock(status->mutex);
    if (status->failure) {
        @autoreleasepool {
            auto message = status->failure.localizedDescription.UTF8String;
            throw std::runtime_error(std::string("MPSGraph execution failed: ") +
                                     (message ?: "unknown Metal error"));
        }
    }
}

namespace {
MPSShape *shape(const Volume &dims) {
    return @[@(dims[0]), @(dims[1]), @(dims[2]), @(dims[3]), @(dims[4])];
}

MPSGraphTensorData *binding(const void *buffer, MPSShape *dims, MPSDataType dtype) {
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)buffer
                                                  shape:dims dataType:dtype];
}

class Graph final : public MpsPlan {
    MPSGraph *graph;
    MPSGraphTensor *source, *filter, *bias = nil, *result;
    MPSShape *input_shape, *weight_shape, *bias_shape, *output_shape;
    MPSDataType dtype;

public:
    explicit Graph(const Conv1dSpec &spec) : dtype(MPSDataTypeFloat32) {
        graph = [[MPSGraph alloc] init];
        input_shape = @[@(spec.batch), @1, @(spec.length), @(spec.inputs)];
        weight_shape = spec.transpose ?
            @[@(spec.inputs), @(spec.outputs), @1, @(spec.kernel)] :
            @[@(spec.outputs), @(spec.inputs), @1, @(spec.kernel)];
        output_shape = @[@(spec.batch), @1, @(spec.result_length), @(spec.outputs)];
        source = [graph placeholderWithShape:input_shape dataType:dtype name:nil];
        filter = [graph placeholderWithShape:weight_shape dataType:dtype name:nil];
        auto descriptor = [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:spec.stride strideInY:1
            dilationRateInX:spec.dilation dilationRateInY:1 groups:1
            paddingLeft:spec.padding paddingRight:spec.padding paddingTop:0 paddingBottom:0
            paddingStyle:MPSGraphPaddingStyleExplicit
            dataLayout:MPSGraphTensorNamedDataLayoutNHWC
            weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        result = spec.transpose ?
            [graph convolutionTranspose2DWithSourceTensor:source weightsTensor:filter
                outputShape:output_shape descriptor:descriptor name:nil] :
            [graph convolution2DWithSourceTensor:source weightsTensor:filter descriptor:descriptor name:nil];
        if (spec.with_bias) {
            bias_shape = @[@1, @1, @1, @(spec.outputs)];
            bias = [graph placeholderWithShape:bias_shape dataType:dtype name:nil];
            result = [graph additionWithPrimaryTensor:result secondaryTensor:bias name:nil];
        }
        if (!result) throw std::runtime_error("failed to construct Metal Conv1D");
    }

    Graph(int tokens, int heads, int width, bool bf16)
        : dtype(bf16 ? MPSDataTypeBFloat16 : MPSDataTypeFloat32) {
        graph = [[MPSGraph alloc] init];
        input_shape = @[@1, @(tokens), @(heads), @(width)];
        weight_shape = bias_shape = output_shape = input_shape;
        source = [graph placeholderWithShape:input_shape dataType:dtype name:nil];
        filter = [graph placeholderWithShape:input_shape dataType:dtype name:nil];
        bias = [graph placeholderWithShape:input_shape dataType:dtype name:nil];
        auto query = [graph transposeTensor:source dimension:1 withDimension:2 name:nil];
        auto key = [graph transposeTensor:filter dimension:1 withDimension:2 name:nil];
        auto value = [graph transposeTensor:bias dimension:1 withDimension:2 name:nil];
        auto attention = [graph scaledDotProductAttentionWithQueryTensor:query
            keyTensor:key valueTensor:value scale:1.0f / std::sqrt(float(width)) name:nil];
        result = [graph transposeTensor:attention dimension:1 withDimension:2 name:nil];
        if (!result) throw std::runtime_error("failed to construct Metal self-attention");
    }

    Graph(int rows, int width, int outputs, bool with_bias, bool bf16)
        : dtype(bf16 ? MPSDataTypeBFloat16 : MPSDataTypeFloat32) {
        graph = [[MPSGraph alloc] init];
        input_shape = @[@1, @(rows), @(width)];
        weight_shape = @[@1, @(outputs), @(width)];
        bias_shape = @[@1, @1, @(outputs)];
        output_shape = @[@1, @(rows), @(outputs)];
        source = [graph placeholderWithShape:input_shape dataType:dtype name:nil];
        filter = [graph placeholderWithShape:weight_shape dataType:dtype name:nil];
        auto transposed = [graph transposeTensor:filter dimension:1 withDimension:2 name:nil];
        auto projection = [graph matrixMultiplicationWithPrimaryTensor:source
                                                      secondaryTensor:transposed name:nil];
        if (with_bias) {
            bias = [graph placeholderWithShape:bias_shape dataType:dtype name:nil];
            projection = [graph additionWithPrimaryTensor:projection secondaryTensor:bias name:nil];
        }
        result = [graph castTensor:projection toType:dtype name:nil];
        if (!result) throw std::runtime_error("failed to construct Metal linear projection");
    }

    Graph(const Volume &input, const Volume &weight, const Volume &output,
          const Stride &stride) : dtype(MPSDataTypeFloat32) {
        graph = [[MPSGraph alloc] init];
        input_shape = shape(input);
        weight_shape = shape(weight);
        bias_shape = @[@1, @1, @1, @1, @(weight[0])];
        output_shape = shape(output);
        source = [graph placeholderWithShape:input_shape dataType:MPSDataTypeFloat32 name:nil];
        filter = [graph placeholderWithShape:weight_shape dataType:MPSDataTypeFloat32 name:nil];
        auto descriptor = [MPSGraphConvolution3DOpDescriptor
            descriptorWithStrideInX:stride[2] strideInY:stride[1] strideInZ:stride[0]
            dilationRateInX:1 dilationRateInY:1 dilationRateInZ:1 groups:1
            paddingLeft:0 paddingRight:0 paddingTop:0 paddingBottom:0 paddingFront:0 paddingBack:0
            paddingStyle:MPSGraphPaddingStyleExplicit
            dataLayout:MPSGraphTensorNamedDataLayoutNDHWC
            weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
        auto conv = [graph convolution3DWithSourceTensor:source weightsTensor:filter
                                              descriptor:descriptor name:nil];
        bias = [graph placeholderWithShape:bias_shape dataType:MPSDataTypeFloat32 name:nil];
        result = [graph additionWithPrimaryTensor:conv secondaryTensor:bias name:nil];
        if (!result) throw std::runtime_error("failed to construct Metal Conv3D");
    }

    void encode(std::shared_ptr<MpsStatus> status, void *command,
                const void *input, const void *weights,
                const void *offset, const void *output) const override {
        @autoreleasepool {
            @try {
                id<MTLCommandBuffer> producer = (__bridge id<MTLCommandBuffer>)command;
                id<MTLSharedEvent> boundary = [producer.device newSharedEvent];
                if (!boundary) throw std::runtime_error("MPSGraph cannot allocate a GPU event");
                [producer encodeSignalEvent:boundary value:1];
                [producer addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                    if (completed.status == MTLCommandBufferStatusError) {
                        status->record(completed.error);
                        if (boundary.signaledValue < 1) boundary.signaledValue = 1;
                    }
                }];
                NSMutableDictionary *storage = [NSThread currentThread].threadDictionary;
                NSString *key = @"apxinf.mlx.mpsGraphQueue";
                id<MTLCommandQueue> queue = storage[key];
                if (!queue || queue.device != producer.device) {
                    queue = [producer.device newCommandQueueWithMaxCommandBufferCount:512];
                    if (!queue) throw std::runtime_error("cannot allocate MPSGraph queue");
                    storage[key] = queue;
                }
                id<MTLCommandBuffer> work = [queue commandBuffer];
                if (!work) throw std::runtime_error("MPSGraph cannot allocate a command buffer");
                [work encodeWaitForEvent:boundary value:1];
                auto buffer = [MPSCommandBuffer commandBufferWithCommandBuffer:work];
                NSMutableDictionary *feeds = [@{source:binding(input, input_shape, dtype),
                                                filter:binding(weights, weight_shape, dtype)} mutableCopy];
                if (bias) feeds[bias] = binding(offset, bias_shape, dtype);
                NSDictionary *results = @{result:binding(output, output_shape, dtype)};
                NSArray *bindings = @[graph, feeds, results, buffer, boundary];
                auto descriptor = [[MPSGraphExecutionDescriptor alloc] init];
                descriptor.completionHandler = ^(MPSGraphTensorDataDictionary *, NSError *error) {
                    status->record(error);
                };
                [graph encodeToCommandBuffer:buffer feeds:feeds targetOperations:nil
                           resultsDictionary:results executionDescriptor:descriptor];
                id<MTLCommandBuffer> tail = buffer.rootCommandBuffer;
                [tail encodeSignalEvent:boundary value:2];
                dispatch_group_enter(status->pending);
                [tail addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                    if (completed.status == MTLCommandBufferStatusError) {
                        status->record(completed.error);
                        if (boundary.signaledValue < 2) boundary.signaledValue = 2;
                    }
                    dispatch_group_leave(status->pending);
                }];
                @try {
                    [tail commit];
                } @catch (NSException *exception) {
                    dispatch_group_leave(status->pending);
                    @throw;
                }
                [producer encodeWaitForEvent:boundary value:2];
                [producer addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                    (void)bindings.count;
                }];
            } @catch (NSException *exception) {
                throw std::runtime_error(exception.reason.UTF8String ?: "MPSGraph encoding failed");
            }
        }
    }
};
}

std::unique_ptr<MpsPlan> make_conv1d(const Conv1dSpec &spec) {
    @autoreleasepool {
        @try {
            return std::make_unique<Graph>(spec);
        } @catch (NSException *exception) {
            throw std::runtime_error(exception.reason.UTF8String ?: "Metal Conv1D setup failed");
        }
    }
}

std::unique_ptr<MpsPlan> make_attention(int tokens, int heads, int width, bool bf16) {
    @autoreleasepool {
        @try {
            return std::make_unique<Graph>(tokens, heads, width, bf16);
        } @catch (NSException *exception) {
            throw std::runtime_error(exception.reason.UTF8String ?: "Metal attention setup failed");
        }
    }
}

std::unique_ptr<MpsPlan> make_linear(int rows, int width, int outputs, bool with_bias, bool bf16) {
    @autoreleasepool {
        @try {
            return std::make_unique<Graph>(rows, width, outputs, with_bias, bf16);
        } @catch (NSException *exception) {
            throw std::runtime_error(exception.reason.UTF8String ?: "Metal linear setup failed");
        }
    }
}

std::unique_ptr<MpsPlan> make_conv3d(const Volume &input, const Volume &weight,
                                     const Volume &output, const Stride &stride) {
    @autoreleasepool {
        @try {
            return std::make_unique<Graph>(input, weight, output, stride);
        } @catch (NSException *exception) {
            throw std::runtime_error(exception.reason.UTF8String ?: "Metal Conv3D setup failed");
        }
    }
}
}
