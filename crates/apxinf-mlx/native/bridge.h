#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
const char* apx_mlx_error(void);
const char* apx_mlx_version(void);
int apx_mlx_loaded_library_path(const char** out);
int apx_mlx_stream_new(int32_t gpu, int32_t index, void** out);
void apx_mlx_stream_free(void* stream);
int apx_mlx_default_cache_limit(size_t limit);
int apx_mlx_sync(void* stream);
int apx_mlx_memory_stats(size_t* active, size_t* cache, size_t* peak);
int apx_mlx_reset_peak_memory(void);
int apx_mlx_set_cache_limit(size_t limit, size_t* previous);
int apx_mlx_clear_cache(void);
int apx_mlx_device_info(int32_t index, const char** name, const char** architecture);
int apx_mlx_set_memory_limit(size_t limit, size_t* previous);
int apx_mlx_array_new(void* stream, const int32_t* shape, size_t rank, int32_t dtype, const uint8_t* bytes, size_t len, void** out);
// Private file I/O ABI. Destination buffers are owned by unpublished MLX arrays.
typedef struct {
    size_t file, source_offset, dest_offset, bytes;
    void *buffer;
} ApxMlxRead;
typedef struct {
    const ApxMlxRead *reads;
    size_t count;
} ApxMlxBatch;
int apx_mlx_io_fail(const char *message);
int apx_mlx_files_open(const char *const *paths, size_t count, void **out);
void apx_mlx_files_free(void *files);
int apx_mlx_files_read(void *files, const ApxMlxBatch *batches, size_t count);
int apx_mlx_io_alloc(const int32_t *dims, size_t rank, int32_t dt, size_t bytes,
                     void **out, void **buffer);
int apx_mlx_array_clone(const void* array, void** out);
void apx_mlx_array_free(void* array);
int apx_mlx_array_info(const void* array, int32_t* shape, size_t capacity, size_t* rank, int32_t* dtype);
int apx_mlx_array_read(void* stream, const void* array, uint8_t* bytes, size_t len);
/* Waits for this row-contiguous array only (not the rest of its stream) and copies its bytes. */
int apx_mlx_array_read_ready(const void* array, uint8_t* bytes, size_t len);
int apx_mlx_eval(void* stream, const void* const* arrays, size_t count);
int apx_mlx_async_eval(const void* const* arrays, size_t count);
int apx_mlx_op(void* stream, int32_t op, const void* const* inputs, size_t count, const int32_t* ints, size_t nints, const float* floats, size_t nfloats, void** out);
typedef int (*apx_mlx_callback)(void*, const void* const*, size_t, void**, size_t);
int apx_mlx_compile_new(apx_mlx_callback callback, void* context, size_t outputs, int32_t shapeless, void** out);
void apx_mlx_compile_free(void* compiled);
int apx_mlx_compile_call(void* compiled, const void* const* inputs, size_t count, void** outputs, size_t output_count);
int apx_mlx_quantize(void* stream, const void* input, int32_t group, int32_t bits, void** outputs);
int apx_mlx_safetensors_load(const char* path, void** out, size_t* count);
int apx_mlx_safetensors_entry(const void* loaded, size_t index, const char** name, void** array);
void apx_mlx_safetensors_free(void* loaded);
int apx_mlx_metal_new(const char* name, const char* source, const char* header, const char* const* inputs, size_t input_count, const char* const* outputs, size_t output_count, int row_contiguous, void** out);
int apx_mlx_metal_new_opts(const char* name, const char* source, const char* header, const char* const* inputs, size_t input_count, const char* const* outputs, size_t output_count, int row_contiguous, int atomic_outputs, void** out);
void apx_mlx_metal_free(void* kernel);
int apx_mlx_metal_call(void* stream, void* kernel, const void* const* inputs, size_t input_count, const int32_t* shapes, const size_t* ranks, const int32_t* dtypes, size_t output_count, const int32_t* grid, const int32_t* group, const char* const* template_names, const int32_t* template_kinds, const int32_t* template_values, size_t template_count, void** outputs);
int apx_mlx_metal_call_opts(void* stream, void* kernel, const void* const* inputs, size_t input_count, const int32_t* shapes, const size_t* ranks, const int32_t* dtypes, size_t output_count, const int32_t* grid, const int32_t* group, const char* const* template_names, const int32_t* template_kinds, const int32_t* template_values, size_t template_count, int has_init_value, float init_value, void** outputs);
#ifdef __cplusplus
}
#endif
