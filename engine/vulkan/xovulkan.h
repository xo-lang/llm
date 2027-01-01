// Minimal C surface over Vulkan 1.1+ compute API for Xo's `use c`.
// Dynamically loads vulkan-1.dll (Windows) or libvulkan.so.1 (Linux) so no
// Vulkan SDK is required at build time or runtime.
// Handles are positive integers; 0 is failure, and xv_last_error() holds the text.
#ifndef XOVULKAN_H
#define XOVULKAN_H

#include <stdint.h>

typedef struct xv_bytes {
  const void *p;
  int64_t n;
} xv_bytes;

// Device info and diagnostics.
const char *xv_device(void);
const char *xv_last_error(void);
int64_t xv_max_buffer(void);
int64_t xv_subgroup_size(void);
int64_t xv_has_fp16(void);
int64_t xv_has_int8(void);
int64_t xv_has_coop_matrix(void);
int64_t xv_has_int_dot(void);
int64_t xv_live(void);
int64_t xv_peak_footprint(void);
int64_t xv_now_us(void);

// Loads an offline-compiled SPIR-V compute shader module and creates its pipeline.
// `num_bufs` storage buffers are bound at set 0, bindings 0..num_bufs-1.
// `push_bytes` is the push constant range size in bytes (0..128; rounded up to 4).
int64_t xv_load_pipeline(const unsigned char *spv, int64_t n, int64_t num_bufs, int64_t push_bytes);
int64_t xv_load_pipeline_w32(const unsigned char *spv, int64_t n, int64_t num_bufs, int64_t push_bytes);

// Buffer allocation, upload, readback, copy, zero, and free.
void xv_set_vram_budget(int64_t bytes);
int64_t xv_vram_budget(void);
int64_t xv_vram_total(void);
int64_t xv_auto_vram_budget(void);
int64_t xv_vram_used(void);
int64_t xv_host_used(void);
int64_t xv_alloc(int64_t n);
int64_t xv_alloc_dedicated(int64_t n);
int64_t xv_alloc_host(int64_t n);
int64_t xv_buffer(const unsigned char *data, int64_t n);
int64_t xv_buffer_dedicated(const unsigned char *data, int64_t n);
int64_t xv_buffer_from_file(const char *path, int64_t file_offset, int64_t n);
int64_t xv_buffer_from_file_host(const char *path, int64_t file_offset, int64_t n);
int64_t xv_buffer_q4_0_from_bf16(const unsigned char *bf16_data, int64_t bf16_len, int64_t rows, int64_t cols);
int64_t xv_buffer_q4_0_from_bf16_file(const char *path, int64_t file_offset, int64_t rows, int64_t cols);
xv_bytes xv_file_read(const char *path, int64_t file_offset, int64_t n);
void xv_fread_add(int64_t dst_buf, int64_t dst_off, const char *path, int64_t file_off, int64_t n);
int64_t xv_fread_run(void);
void xv_fread_close_all(void);
void xv_free(int64_t handle);
int64_t xv_len(int64_t handle);

xv_bytes xv_read(int64_t buffer);
xv_bytes xv_read_at(int64_t buffer, int64_t offset, int64_t n);
void xv_write_at(int64_t buffer, int64_t offset, const unsigned char *data, int64_t n);
void xv_copy(int64_t dst, int64_t src, int64_t n);
void xv_copy_at(int64_t dst, int64_t doff, int64_t src, int64_t soff, int64_t n);
void xv_zero(int64_t buffer);

// Buffer aliases (for KV cache conversation slots without re-wiring layers).
int64_t xv_alias(void);
void xv_point(int64_t alias, int64_t buffer);
void xv_point_at(int64_t alias, int64_t buffer, int64_t offset);
int64_t xv_target(int64_t handle);

// Command batch recording and submission.
// gx, gy, gz are workgroup counts (passed directly to vkCmdDispatch).
int64_t xv_begin(void);
int64_t xv_dispatch(int64_t pipeline, const int64_t *bufs, int64_t buf_count,
                    int64_t gx, int64_t gy, int64_t gz,
                    const uint32_t *params, int64_t count);
int64_t xv_dispatch_nb(int64_t pipeline, const int64_t *bufs, int64_t buf_count,
                       int64_t gx, int64_t gy, int64_t gz,
                       const uint32_t *params, int64_t count);
int64_t xv_dispatch_indirect(int64_t pipeline, const int64_t *bufs, int64_t buf_count,
                             int64_t indirect_buf, int64_t indirect_offset,
                             const uint32_t *params, int64_t count);
int64_t xv_commit(void);
void xv_abort(void);
int64_t xv_run(int64_t pipeline, const int64_t *bufs, int64_t buf_count,
               int64_t gx, int64_t gy, int64_t gz,
               const uint32_t *params, int64_t count);

int64_t xv_last_encode_us(void);
int64_t xv_last_gpu_us(void);
int64_t xv_desc_cache_hits(void);
int64_t xv_desc_cache_misses(void);

#endif
