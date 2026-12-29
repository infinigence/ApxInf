#include "bridge.h"
#include "mps_graph.h"
#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>
#include <mlx/mlx.h>
#include <mlx/compile.h>
#include <mlx/fast.h>
#include <mlx/version.h>
#include <mlx/memory.h>
#include <algorithm>
#include <mlx/linalg.h>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <math.h>

void apx_mlx_sincos_f32(float angle, float* sine, float* cosine) {
    __sincosf(angle, sine, cosine);
}

void apx_mlx_sincos_f64(double angle, double* sine, double* cosine) {
    __sincos(angle, sine, cosine);
}

namespace apxinf {
namespace core = mlx::core;

struct Stream {
    core::Stream mlx;
    std::shared_ptr<MpsStatus> status;

    std::shared_ptr<MpsStatus> mps_status() {
        if (!status) status = make_mps_status();
        return status;
    }

    void synchronize() const {
        core::synchronize(mlx);
        check_mps(status, true);
    }
};

class MpsOperation final : public core::UnaryPrimitive {
    std::shared_ptr<MpsStatus> status;
    std::unique_ptr<MpsPlan> plan;
    core::Shape output_shape;
    const char *label;

public:
    MpsOperation(Stream &stream, std::unique_ptr<MpsPlan> operation,
                 core::Shape shape, const char *name)
        : UnaryPrimitive(stream.mlx), status(stream.mps_status()), plan(std::move(operation)),
          output_shape(std::move(shape)), label(name) {}

    const char *name() const override { return label; }
    std::vector<core::Shape> output_shapes(const std::vector<core::array>&) override {
        return {output_shape};
    }
    void eval_cpu(const std::vector<core::array>&, core::array&) override {
        throw std::invalid_argument("MPSGraph requires Metal");
    }
    void eval_gpu(const std::vector<core::array> &inputs, core::array &output) override {
        for (const auto &value : inputs) {
            if (!value.flags().row_contiguous || value.offset() != 0 || value.nbytes() > value.buffer_size())
                throw std::invalid_argument("MPSGraph expects dense buffers without offsets");
        }
        output.set_data(core::allocator::malloc(output.nbytes()));
        auto &encoder = core::metal::get_command_encoder(stream());
        for (size_t index = 0; index < inputs.size(); ++index)
            encoder.set_input_array(inputs[index], static_cast<int>(index));
        encoder.end_encoding();
        plan->encode(status, encoder.get_command_buffer(), inputs[0].buffer().ptr(), inputs[1].buffer().ptr(),
                     inputs.size() == 3 ? inputs[2].buffer().ptr() : nullptr, output.buffer().ptr());
        encoder.set_output_array(output, 0);
        encoder.end_encoding();
    }
};

core::array conv1d(const std::vector<core::array> &inputs, int stride, int padding, int dilation,
                   bool transpose, Stream &stream) {
    const auto &source = inputs.at(0);
    const auto &weight = inputs.at(1);
    if (source.ndim() != 3 || weight.ndim() != 3 || inputs.size() > 3 ||
        source.dtype() != core::float32 || weight.dtype() != core::float32 ||
        source.shape(2) != weight.shape(transpose ? 0 : 1) ||
        stride <= 0 || padding < 0 || dilation <= 0 || (transpose && dilation != 1))
        throw std::invalid_argument("invalid Metal Conv1D inputs");
    const int outputs = weight.shape(transpose ? 1 : 0);
    const int kernel = weight.shape(2);
    const bool with_bias = inputs.size() == 3;
    if (with_bias && (inputs[2].ndim() != 1 || inputs[2].shape(0) != outputs ||
                      inputs[2].dtype() != core::float32))
        throw std::invalid_argument("invalid Metal Conv1D bias");
    const int64_t length = source.shape(1);
    const int64_t extent = int64_t(kernel - 1) * dilation + 1;
    const int64_t padded = length + 2LL * padding;
    const int64_t result = transpose ? (length - 1) * stride + extent - 2LL * padding :
        (padded - extent) / stride + 1;
    if ((!transpose && padded < extent) || result < 1 || result > INT32_MAX ||
        source.shape(0) < 1 || outputs < 1 || source.shape(0) > INT32_MAX / result / outputs)
        throw std::invalid_argument("Metal Conv1D output extent out of range");
    Conv1dSpec spec{source.shape(0), source.shape(1), source.shape(2), outputs,
                    kernel, stride, padding, dilation, int(result), transpose, with_bias};
    core::Shape shape{spec.batch, spec.result_length, outputs};
    auto op = std::make_shared<MpsOperation>(stream, make_conv1d(spec), shape, "Conv1dF32");
    return core::array(shape, core::float32, std::move(op), inputs);
}

core::array conv3d(const std::vector<core::array> &inputs, const Stride &stride, Stream &stream) {
    const auto &source = inputs.at(0);
    const auto &weights = inputs.at(1);
    const auto &bias = inputs.at(2);
    if (source.ndim() != 5 || weights.ndim() != 5 || bias.ndim() != 1 ||
        source.shape(4) != weights.shape(1) || weights.shape(0) != bias.shape(0) ||
        source.dtype() != core::float32 || weights.dtype() != core::float32 || bias.dtype() != core::float32)
        throw std::invalid_argument("expected NDHWC, OIDHW and bias in float32");
    Volume input, filter, output;
    std::copy_n(source.shape().begin(), 5, input.begin());
    std::copy_n(weights.shape().begin(), 5, filter.begin());
    output[0] = input[0];
    output[4] = filter[0];
    for (int axis = 0; axis < 3; ++axis) {
        if (stride[axis] <= 0 || filter[axis+2] <= 0 || input[axis+1] < filter[axis+2])
            throw std::invalid_argument("invalid Conv3D kernel or stride");
        output[axis+1] = 1 + (input[axis+1] - filter[axis+2]) / stride[axis];
    }
    core::Shape shape(output.begin(), output.end());
    auto op = std::make_shared<MpsOperation>(stream, make_conv3d(input, filter, output, stride), shape, "Conv3dF32");
    return core::array(shape, core::float32, std::move(op), inputs);
}

core::array self_attention(const std::vector<core::array> &inputs, Stream &stream) {
    auto shape = inputs.at(0).shape();
    auto dtype = inputs.at(0).dtype();
    if (inputs.size() != 3 || shape.size() != 3 || (dtype != core::bfloat16 && dtype != core::float32))
        throw std::invalid_argument("expected three rank-three BF16 or F32 operands");
    for (const auto &operand : inputs) {
        if (operand.shape() != shape || operand.dtype() != dtype)
            throw std::invalid_argument("incompatible self-attention operands");
    }
    auto plan = make_attention(shape[0], shape[1], shape[2], dtype == core::bfloat16);
    auto op = std::make_shared<MpsOperation>(stream, std::move(plan), shape, "SelfAttention");
    return core::array(shape, dtype, std::move(op), inputs);
}

core::array linear(const std::vector<core::array> &inputs, Stream &stream) {
    const auto &source = inputs.at(0);
    const auto &weight = inputs.at(1);
    const auto dtype = source.dtype();
    if (inputs.size() > 3 || source.ndim() != 2 || weight.ndim() != 2 ||
        source.shape(1) != weight.shape(1) || (dtype != core::bfloat16 && dtype != core::float32) ||
        weight.dtype() != dtype || (inputs.size() == 3 &&
        (inputs[2].dtype() != dtype || inputs[2].ndim() != 1 || inputs[2].shape(0) != weight.shape(0))))
        throw std::invalid_argument("invalid Metal linear inputs");
    core::Shape shape{source.shape(0), weight.shape(0)};
    auto plan = make_linear(shape[0], source.shape(1), shape[1], inputs.size() == 3, dtype == core::bfloat16);
    auto op = std::make_shared<MpsOperation>(stream, std::move(plan), shape, "MpsLinear");
    return core::array(shape, dtype, std::move(op), inputs);
}
}
namespace mx = mlx::core;
namespace {
thread_local std::string last_error;
using A = mx::array;
using S = apxinf::Stream;
using F = std::function<std::vector<A>(const std::vector<A>&)>;
using K = mx::fast::CustomKernelFunction;
#define TRY try {
#define CATCH } catch (const std::exception& e) { last_error = e.what(); return -1; } catch (...) { last_error = "unknown MLX exception"; return -1; } return 0;
mx::Dtype dtype(int32_t d) { switch(d) {case 0:return mx::float32;case 1:return mx::float16;case 2:return mx::bfloat16;case 3:return mx::int32;case 4:return mx::uint32;case 5:return mx::bool_;default:throw std::invalid_argument("unsupported MLX ABI dtype");} }
int32_t dtype_code(mx::Dtype d) {for(int32_t i=0;i<6;++i)if(dtype(i)==d)return i;throw std::invalid_argument("MLX dtype outside bridge contract");}
mx::Shape shape(const int32_t* values,size_t n) {mx::Shape out;for(size_t i=0;i<n;++i){if(values[i]<0)throw std::invalid_argument("negative shape extent");out.push_back(values[i]);}return out;}
std::vector<A> arrays(const void* const* handles,size_t n) {std::vector<A> out;out.reserve(n);for(size_t i=0;i<n;++i){if(!handles[i])throw std::invalid_argument("null array");out.push_back(*static_cast<const A*>(handles[i]));}return out;}
void publish(const std::vector<A>& values,void** out,size_t count) {if(values.size()!=count)throw std::invalid_argument("output count differs from contract");std::vector<std::unique_ptr<A>> owned;for(const auto& v:values)owned.emplace_back(std::make_unique<A>(v));for(size_t i=0;i<count;++i)out[i]=owned[i].release();}
template<class T>A upload(const uint8_t* bytes,size_t len,mx::Shape sh,mx::Dtype dt){std::vector<T> owned(len/sizeof(T));if(len)std::memcpy(owned.data(),bytes,len);return A(owned.begin(),sh,dt);}
}
extern "C" {
const char* apx_mlx_error(void){return last_error.c_str();}
int apx_mlx_stream_new(int32_t gpu,int32_t index,void** out){TRY
 if(std::string(mx::version())!="0.32.3")throw std::runtime_error("linked MLX runtime differs from pinned 0.32.3 SDK");
 mx::Device d(gpu?mx::Device::gpu:mx::Device::cpu,index);
 if(!mx::is_available(d))throw std::runtime_error("requested MLX device unavailable");
 // Reuse MLX's thread-local device stream: MLX 0.32.3 has no individual
 // stream-destruction API, so new_stream per model would retain global queues.
 *out=new S{mx::default_stream(d), nullptr};CATCH}
void apx_mlx_stream_free(void* p){delete static_cast<S*>(p);}
// MLX starts with its cache limit equal to its memory limit and has no getter
// for the cache limit, so any other previous value was set by the caller.
int apx_mlx_default_cache_limit(size_t limit){TRY
 const size_t initial=mx::get_memory_limit();const size_t previous=mx::set_cache_limit(limit);
 if(previous!=initial)mx::set_cache_limit(previous);CATCH}
int apx_mlx_sync(void* p){TRY static_cast<S*>(p)->synchronize();CATCH}
int apx_mlx_memory_stats(size_t* active,size_t* cache,size_t* peak){TRY *active=mx::get_active_memory();*cache=mx::get_cache_memory();*peak=mx::get_peak_memory();CATCH}
int apx_mlx_reset_peak_memory(void){TRY mx::reset_peak_memory();CATCH}
int apx_mlx_clear_cache(void){TRY mx::clear_cache();CATCH}
int apx_mlx_set_cache_limit(size_t limit,size_t* previous){TRY *previous=mx::set_cache_limit(limit);CATCH}
// gpu::device_info returns MLX's function-local static map, so both strings
// live for the process. `architecture` is what MLX's own Metal dispatch reads.
int apx_mlx_device_info(int32_t index,const char** name,const char** architecture){TRY
 const auto& info=mx::gpu::device_info(index);
 *name=std::get<std::string>(info.at("device_name")).c_str();
 *architecture=std::get<std::string>(info.at("architecture")).c_str();CATCH}
int apx_mlx_array_new(void*,const int32_t* dims,size_t rank,int32_t dt,const uint8_t* bytes,size_t len,void** out){TRY
 auto sh=shape(dims,rank);size_t count=1;for(auto d:sh){if(d&&count>SIZE_MAX/size_t(d))throw std::overflow_error("shape overflow");count*=d;}
 if(count>SIZE_MAX/mx::size_of(dtype(dt))||count*mx::size_of(dtype(dt))!=len)throw std::invalid_argument("upload byte length mismatch");
 A result=[&](){switch(dt){case 0:return upload<float>(bytes,len,sh,dtype(dt));case 1:return upload<mx::float16_t>(bytes,len,sh,dtype(dt));case 2:return upload<mx::bfloat16_t>(bytes,len,sh,dtype(dt));case 3:return upload<int32_t>(bytes,len,sh,dtype(dt));case 4:return upload<uint32_t>(bytes,len,sh,dtype(dt));default:throw std::invalid_argument("bool host upload unsupported");}}();*out=new A(std::move(result));CATCH}
int apx_mlx_array_clone(const void* p,void** out){TRY *out=new A(*static_cast<const A*>(p));CATCH}
void apx_mlx_array_free(void* p){delete static_cast<A*>(p);}
int apx_mlx_array_info(const void* p,int32_t* dims,size_t capacity,size_t* rank,int32_t* dt){TRY
 const auto& a=*static_cast<const A*>(p);*rank=a.ndim();*dt=dtype_code(a.dtype());if(capacity<a.ndim())throw std::invalid_argument("shape output too short");for(size_t i=0;i<a.ndim();++i)dims[i]=a.shape(i);CATCH}
int apx_mlx_array_read(void* stream,const void* input,uint8_t* bytes,size_t len){TRY
    auto &handle = *static_cast<S*>(stream);
    auto value = mx::contiguous(*static_cast<const A*>(input), false, handle.mlx);
    if (value.nbytes() != len) throw std::invalid_argument("download byte length mismatch");
    mx::eval(value);
    handle.synchronize();
    if (len) std::memcpy(bytes, value.data<uint8_t>(), len);
CATCH}
int apx_mlx_array_read_ready(void* stream,const void* input,uint8_t* bytes,size_t len){TRY
    auto value = *static_cast<const A*>(input);
    mx::eval(value);
    apxinf::check_mps(static_cast<S*>(stream)->status, false);
    if (!value.flags().row_contiguous || value.nbytes() != len)
        throw std::invalid_argument("ready download needs a row-contiguous array of the requested length");
    if (len) std::memcpy(bytes, value.data<uint8_t>(), len);
CATCH}
int apx_mlx_eval(void* stream,const void* const* inputs,size_t count){TRY
    mx::eval(arrays(inputs, count));
    static_cast<S*>(stream)->synchronize();
CATCH}
// Enqueues evaluation and returns; a later eval or read of the same arrays waits for it.
int apx_mlx_async_eval(const void* const* p,size_t n){TRY mx::async_eval(arrays(p,n));CATCH}
int apx_mlx_op(void* stream,int32_t op,const void* const* inputs,size_t count,const int32_t* ints,size_t nints,const float* floats,size_t nfloats,void** out){TRY
 auto &handle=*static_cast<S*>(stream);auto s=handle.mlx;auto a=arrays(inputs,count);std::vector<int> iv(ints,ints+nints);
 auto i=[&](size_t n){if(n>=nints)throw std::invalid_argument("missing integer argument");return ints[n];};
 auto f=[&](size_t n){if(n>=nfloats)throw std::invalid_argument("missing scalar argument");return floats[n];};
 A result=[&]() -> A {switch(op){
 case 0:return mx::astype(a.at(0),dtype(i(0)),s);
 case 1:return mx::reshape(a.at(0),shape(ints,nints),s);
 case 2:return mx::transpose(a.at(0),iv,s);
 case 3:return mx::contiguous(a.at(0),false,s);
 case 4:{auto rank=a.at(0).ndim();if(nints!=2*rank)throw std::invalid_argument("slice rank mismatch");return mx::slice(a[0],shape(ints,rank),shape(ints+rank,rank),s);}
 case 5:return mx::concatenate(a,i(0),s);
 case 6:return mx::broadcast_to(a.at(0),shape(ints,nints),s);
 case 7:return mx::matmul(a.at(0),a.at(1),s);
 case 8:return mx::add(a.at(0),a.at(1),s);
 case 9:return mx::multiply(a.at(0),a.at(1),s);
 case 10:return mx::divide(a.at(0),a.at(1),s);
 case 11:return mx::power(a.at(0),a.at(1),s);
 case 12:return mx::rsqrt(a.at(0),s);
 case 13:return mx::exp(a.at(0),s);
 case 14:return mx::sigmoid(a.at(0),s);
 case 15:return mx::softmax(a.at(0),i(0),true,s);
 case 16:return mx::sum(a.at(0),std::vector<int>(iv.begin()+1,iv.end()),i(0)!=0,s);
 case 17:return mx::mean(a.at(0),std::vector<int>(iv.begin()+1,iv.end()),i(0)!=0,s);
 case 18:return mx::arange(f(0),f(1),f(2),dtype(i(0)),s);
 case 19:return mx::take(a.at(0),a.at(1),i(0),s);
 case 20:return mx::slice_update(a.at(0),a.at(1),a.at(2),iv,s);
 case 21:return mx::argmax(a.at(0),i(0),false,s);
 case 22:return mx::subtract(a.at(0),a.at(1),s);
 case 23:return mx::negative(a.at(0),s);
 case 24:return mx::cos(a.at(0),s);
 case 25:return mx::sin(a.at(0),s);
 case 26:return mx::less_equal(a.at(0),a.at(1),s);
 case 27:return mx::where(a.at(0),a.at(1),a.at(2),s);
 case 28:return mx::zeros(shape(ints+1,nints-1),dtype(i(0)),s);
 case 29:return mx::fast::scaled_dot_product_attention(a.at(0),a.at(1),a.at(2),f(0),i(0)?"causal":"",a.size()>3?std::optional<A>(a[3]):std::nullopt,std::nullopt,false,s);
 case 30:return mx::fast::rope(a.at(0),i(0),i(1)!=0,f(0),f(1),a.at(1),std::nullopt,s);
 case 31:return mx::quantized_matmul(a.at(0),a.at(1),a.at(2),a.at(3),i(0)!=0,i(1),i(2),"affine",s);
 case 32:{size_t rank=i(0);if(nints!=2+2*rank)throw std::invalid_argument("strides rank mismatch");mx::Strides strides;for(size_t j=0;j<rank;++j)strides.push_back(i(1+rank+j));return mx::as_strided(a.at(0),shape(ints+1,rank),strides,i(1+2*rank),s);}
 case 33:return mx::copy(a.at(0),s);
 case 34:return mx::isfinite(a.at(0),s);
 case 35:return mx::max(a.at(0),i(0),true,s);
 case 36:return mx::equal(a.at(0),a.at(1),s);
 case 37:return mx::nan_to_num(a.at(0),f(0),f(1),f(2),s);
 case 38:return mx::fast::rms_norm(a.at(0),a.size()>1?std::optional<A>(a[1]):std::nullopt,f(0),s);
 case 39:return mx::dequantize(a.at(0),a.at(1),a.at(2),i(0),i(1),"affine",std::nullopt,std::nullopt,s);
 case 40:return mx::erf(a.at(0),s);
 case 41:return mx::logaddexp(a.at(0),a.at(1),s);
 case 42:{size_t n=1;auto w=i(0)?std::optional<A>(a.at(n++)):std::nullopt;auto b=i(1)?std::optional<A>(a.at(n++)):std::nullopt;if(n!=a.size())throw std::invalid_argument("layer_norm operand count mismatch");return mx::fast::layer_norm(a.at(0),w,b,f(0),s);}
 case 43:return mx::conv1d(a.at(0),a.at(1),i(0),i(1),i(2),i(3),s);
 case 44:return mx::abs(a.at(0),s);
 case 45:return mx::maximum(a.at(0),a.at(1),s);
 case 46:return mx::minimum(a.at(0),a.at(1),s);
 case 47:return mx::addmm(a.at(0),a.at(1),a.at(2),f(0),f(1),s);
 case 48:return mx::linalg::norm(a.at(0),std::vector<int>(iv.begin()+1,iv.end()),i(0)!=0,s);
 case 49:return mx::softmax(a.at(0),i(0),i(1)!=0,s);
 case 50:return mx::tanh(a.at(0),s);
 case 51:return mx::sqrt(a.at(0),s);
 case 52:return mx::clip(a.at(0),a.at(1),a.at(2),s);
 case 53:return mx::conv2d(a.at(0),a.at(1),{i(0),i(1)},{i(2),i(3)},{i(4),i(5)},i(6),s);
 case 54:return mx::repeat(a.at(0),i(0),i(1),s);
 case 55:return mx::random::key((uint64_t(uint32_t(i(1)))<<32)|uint64_t(uint32_t(i(0))));
 case 56:return mx::random::normal(shape(ints+1,nints-1),dtype(i(0)),std::nullopt,std::nullopt,a.at(0),s);
 case 57:return mx::argpartition(a.at(0),i(0),i(1),s);
 case 58:return mx::put_along_axis(a.at(0),a.at(1),a.at(2),i(0),s);
 case 59:{auto rank=size_t(i(0));if(nints!=1+2*rank||a.at(0).ndim()!=rank)throw std::invalid_argument("pad rank mismatch");std::vector<int> axes(rank);for(size_t k=0;k<rank;++k)axes[k]=int(k);return mx::pad(a[0],axes,shape(ints+1,rank),shape(ints+1+rank,rank),a.at(1),"constant",s);}
 case 60:return mx::conv_transpose1d(a.at(0),a.at(1),i(0),i(1),i(2),i(3),i(4),s);
 case 61:return mx::random::split(a.at(0),2,s);
 case 62:return mx::random::categorical(a.at(0),i(0),a.at(1),s);
 case 63:return apxinf::conv3d(a,{i(0),i(1),i(2)},handle);
 case 64:return apxinf::linear(a,handle);
 case 65:return apxinf::self_attention(a,handle);
 case 66:return apxinf::conv1d(a,i(0),i(1),i(2),i(3)!=0,handle);
 default:throw std::invalid_argument("unknown MLX bridge operation");}}();
 *out=new A(std::move(result));CATCH}
int apx_mlx_compile_new(apx_mlx_callback cb,void* ctx,size_t outputs,int32_t shapeless,void** out){TRY
 // MLX treats presence as disabled, including values such as "0". Required
 // compiled execution must never silently receive its original eager body.
 if(std::getenv("MLX_DISABLE_COMPILE"))throw std::runtime_error("MLX_DISABLE_COMPILE is set; required compiled execution is unavailable");
 F body=[cb,ctx,outputs](const std::vector<A>& input){std::vector<const void*> in;for(const auto& a:input)in.push_back(&a);std::vector<void*> handles(outputs,nullptr);
 int status=cb(ctx,in.data(),in.size(),handles.data(),outputs);std::vector<std::unique_ptr<A>> owned;for(auto h:handles)owned.emplace_back(static_cast<A*>(h));
 if(status!=0)throw std::runtime_error("Rust MLX trace callback failed");std::vector<A> result;for(auto& h:owned){if(!h)throw std::runtime_error("trace callback returned null");result.push_back(*h);}return result;};
 *out=new F(mx::compile(body,shapeless!=0));CATCH}
void apx_mlx_compile_free(void* p){delete static_cast<F*>(p);}
int apx_mlx_compile_call(void* p,const void* const* inputs,size_t n,void** outputs,size_t count){TRY auto result=(*static_cast<F*>(p))(arrays(inputs,n));publish(result,outputs,count);CATCH}
int apx_mlx_quantize(void* s,const void* input,int32_t group,int32_t bits,void** outputs){TRY auto result=mx::quantize(*static_cast<const A*>(input),group,bits,"affine",std::nullopt,static_cast<S*>(s)->mlx);publish(result,outputs,3);CATCH}
// Lazy MLX Load arrays in name order; MLX reads on its CPU device when evaluated.
using Loaded=std::vector<std::pair<std::string,A>>;
int apx_mlx_safetensors_load(const char* path,void** out,size_t* count){TRY
 auto entries=std::make_unique<Loaded>();for(auto& item:mx::load_safetensors(std::string(path)).first)entries->emplace_back(item.first,item.second);
 std::sort(entries->begin(),entries->end(),[](const auto& a,const auto& b){return a.first<b.first;});*count=entries->size();*out=entries.release();CATCH}
int apx_mlx_safetensors_entry(const void* p,size_t i,const char** name,void** out){TRY const auto& entry=static_cast<const Loaded*>(p)->at(i);*out=new A(entry.second);*name=entry.first.c_str();CATCH}
void apx_mlx_safetensors_free(void* p){delete static_cast<Loaded*>(p);}
int apx_mlx_metal_new(const char* name,const char* source,const char* header,const char* const* ins,size_t ni,const char* const* outs,size_t no,void** out){TRY
 std::vector<std::string> input_names,output_names;for(size_t i=0;i<ni;++i)input_names.emplace_back(ins[i]);for(size_t i=0;i<no;++i)output_names.emplace_back(outs[i]);*out=new K(mx::fast::metal_kernel(name,input_names,output_names,source,header,true,false));CATCH}
void apx_mlx_metal_free(void* p){delete static_cast<K*>(p);}
int apx_mlx_metal_call(void* stream,void* kernel,const void* const* inputs,size_t ni,const int32_t* dims,const size_t* ranks,const int32_t* dtypes,size_t no,const int32_t* grid,const int32_t* group,const char* const* tnames,const int32_t* tkinds,const int32_t* tvalues,size_t nt,void** outputs){TRY
 std::vector<mx::Shape> shapes;std::vector<mx::Dtype> types;size_t offset=0;for(size_t j=0;j<no;++j){shapes.push_back(shape(dims+offset,ranks[j]));offset+=ranks[j];types.push_back(dtype(dtypes[j]));}
 // Template kinds: 0 dtype code, 1 int, 2 bool.
 std::vector<std::pair<std::string,mx::fast::TemplateArg>> templates;for(size_t j=0;j<nt;++j){switch(tkinds[j]){case 0:templates.push_back({tnames[j],dtype(tvalues[j])});break;case 1:templates.push_back({tnames[j],int(tvalues[j])});break;case 2:templates.push_back({tnames[j],tvalues[j]!=0});break;default:throw std::invalid_argument("unknown Metal template kind");}}
 auto result=(*static_cast<K*>(kernel))(arrays(inputs,ni),shapes,types,{grid[0],grid[1],grid[2]},{group[0],group[1],group[2]},templates,std::nullopt,false,static_cast<S*>(stream)->mlx);publish(result,outputs,no);CATCH}
}
