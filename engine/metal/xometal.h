// A small C surface over Apple's Metal compute API for Xo's `use c`
// (xo-ai notes, step 11). Xo holds the kernel source (Metal Shading
// Language), the buffers and the dispatch; this file only forwards.
// Handles are positive integers; 0 is a failure, and xg_last_error()
// has its text.
#ifndef XOMETAL_H
#define XOMETAL_H

#include <stdint.h>

typedef struct xg_bytes {
  const void *p;
  int64_t n;
} xg_bytes;

const char *xg_device(void);
const char *xg_last_error(void);
// The path this library was loaded from (the image that holds this
// function, as the loader names it); "" when it cannot be told.
const char *xg_self_path(void);
// Compiles src and returns the compute function `name` as a kernel.
int64_t xg_kernel(const char *src, const char *name);
// A buffer holding a copy of the n bytes at data.
int64_t xg_buffer(const unsigned char *data, int64_t n);
// A buffer over the n bytes at data with no copy. data must be mapped
// memory (a mapped file's bytes) that stays mapped while the buffer
// lives: Metal is handed the whole pages around it and kernels see the
// data at index 0. 0 when Metal refuses it. Not for xg_read.
int64_t xg_buffer_in_place(const unsigned char *data, int64_t n);
int64_t xg_buffer_in_place_align(const unsigned char *data, int64_t n, int64_t align);
// Wraps a page-aligned 64-bit mmap region (e.g. std/mmap.MappedRegion, >4 GiB supported)
// as a single zero-copy shared MTLBuffer; sub-tensors bind via xg_alias + xg_point_at.
int64_t xg_mmap_buffer(uint64_t addr, int64_t n);
// Keeps mapped memory resident (mlock); 0, or errno.
int64_t xg_wire(const unsigned char *data, int64_t n);
// A zeroed buffer of n bytes.
int64_t xg_alloc(int64_t n);
// A zeroed host-copy-only buffer of n bytes (excluded from Metal 4 MTLResidencySet so
// per-request CPU KV/state snapshots never dirty or re-commit res4).
int64_t xg_alloc_host(int64_t n);
int64_t xg_make_resident_all(void);
// Runs kernel over a gx by gy grid with buffers b0 to b3 at indexes 0 to
// 3 (0 leaves an index unset) and four uint32 parameters as a struct at
// index 4. Waits for the GPU. The run's wall time in microseconds, or -1.
int64_t xg_run(int64_t kernel, int64_t b0, int64_t b1, int64_t b2, int64_t b3,
               int64_t gx, int64_t gy, int64_t p0, int64_t p1, int64_t p2, int64_t p3);
// xg_run with the grid given in threadgroups: gx by gy groups of
// `threads` threads each (32 is one SIMD group on Apple GPUs), for
// kernels whose threads cooperate (simdgroup_matrix).
int64_t xg_run_groups(int64_t kernel, int64_t b0, int64_t b1, int64_t b2, int64_t b3,
                      int64_t gx, int64_t gy, int64_t threads,
                      int64_t p0, int64_t p1, int64_t p2, int64_t p3);
// A batch: xg_begin, any number of xg_add (run in order, each a kernel
// over a gx by gy grid with up to 16 buffers at indexes 0 up and `count`
// uint32 parameters as an array at index 30), then xg_commit, which
// waits for the GPU once and returns the batch's wall time in
// microseconds (-1 on failure). One batch at a time.
void xg_begin(void);
// group_width > 0 runs threadgroups of that many threads in x and one
// in y (32 is one SIMD group on Apple GPUs, for kernels using simd_sum);
// 0 lets the shim pick.
int64_t xg_add(int64_t kernel, const int64_t *bufs, int64_t buf_count,
               int64_t gx, int64_t gy, int64_t group_width, const uint32_t *params, int64_t count);
// GPU-driven indirect dispatch (task #2619): dispatches threadgroups whose
// (gx, gy, gz) counts are read by the GPU from 3 uint32s (12 bytes) at
// indirect_off bytes into indirect_buf. Compatible with XO_METAL_CONC=7
// (tracks indirect_buf [indirect_off, indirect_off + 12) as a read) and
// with xg_tmpl_begin/xg_tmpl_end recorded templates.
int64_t xg_add_indirect(int64_t kernel, const int64_t *bufs, int64_t buf_count,
                        int64_t indirect_buf, int64_t indirect_off,
                        int64_t group_width, const uint32_t *params, int64_t count);
int64_t xg_commit(void);
// The next xg_add runs without a barrier after the one before it
// (XO_METAL_CONC=1 only).
void xg_free_next(void);
void xg_free_more(void);
void xg_free_more3(void);
int64_t xg_conc(void);
// XO_METAL_CONC=7 (a prototype, task #1026): the barriers the shim placed
// by itself and the runs it judged, since the process began.
int64_t xg_auto_barriers(void);
int64_t xg_auto_runs(void);
// XO_METAL_CONC=7: the bytes the next xg_add touches at each binding,
// as count / 2 (lo, hi) pairs counted from where the binding starts; hi <= lo
// means the whole buffer. Two runs then conflict only where their bytes
// of one buffer overlap. A wrong hint is a data race.
void xg_ranges(const int64_t *lo_hi, int64_t count);
// Level 7's judgment alone, for tests without a GPU: a run of count / 4
// bindings, each (a made-up buffer id, lo, hi, 1 when written; hi <= lo
// is the whole buffer). 1 when xg_add would place a barrier before such
// a run. It shares its lists with real runs: xg_auto_reset (which
// forgets what runs read and wrote, as a barrier does) before and after.
int64_t xg_auto_judge(const int64_t *uses, int64_t count);
void xg_auto_reset(void);
void xg_conc_set(int64_t level);
// The buffer's bytes; valid until it is freed (Xo copies).
// File ranges read into a buffer's memory, several at once (xometal.m).
int64_t xg_max_buffer(void);
void xg_fread_add(int64_t buffer, int64_t at, const char *path, int64_t file_off, int64_t n);
void xg_note(const char *text);
int64_t xg_fread_run(void);
int64_t xg_fread_mark(void);
int64_t xg_fread_chain(void);
int64_t xg_fread_chain_wait(int64_t stage);
int64_t xg_fread_us(void);
int64_t xg_fread_start(void);
int64_t xg_fread_join(void);
int64_t xg_fread_poll(void);
int64_t xg_fread_wait_us(void);
int64_t xg_fread_bytes(void);
// How many of xg_fread's preads had an offset, a length or a memory address off a page (they go through the
// file cache whatever F_NOCACHE says): 0 since fr_read.
int64_t xg_fread_unaligned(void);
// on != 0: from now the reads go through the OS file cache (the files opened so far too), as plain reads of
// each range; 0: bypassing it again (the start). Task #985: the cache as a tier behind the experts' pool.
void xg_fread_cached(int64_t on);
// Closes all file descriptors cached by xg_fread_add (call only when no async fread is running).
void xg_fread_close_all(void);
// The microseconds of all xg_commit batches so far, xg_begin to the wait's return, and of their part from the
// commit to the wait's return (the GPU's time and the wake after it).
int64_t xg_batch_us(void);
// The calling thread's QoS class from now: 1 user interactive, 2 user initiated (task #987: does the class of
// the thread that waits for a batch change the wake after it).
void xg_qos(int64_t cls);
int64_t xg_wait_us(void);
// A buffer's memory, address and length (std's read_ranges reads into a window of it: it binds as a MutBytes);
// {0, 0} for a handle that is no buffer.
struct xg_win { void *p; int64_t n; };
struct xg_win xg_contents(int64_t buffer);
// Microseconds on a clock that only goes forward.
int64_t xg_now_us(void);
xg_bytes xg_read(int64_t buffer);
// The GPU's own time for the last xg_run or xg_run_groups, microseconds
// (the wall time those return also holds the hand-off and the wait).
// xg_commit without the wait: the batch is handed to the GPU and the
// caller may begin the next one at once (the queue runs them in order).
// xg_wait waits for the oldest such batch: its microseconds on the GPU,
// -1 on failure. 0 or -1.
int64_t xg_commit_async(void);
int64_t xg_wait(void);
// Drops the oldest batch in flight from xg_wait's line without waiting:
// it still runs, before any batch handed over after it.
void xg_forget(void);
// How many runs of a batch go to the GPU at a time while the rest is
// encoded (32; 0: the whole batch at xg_commit).
void xg_batch_chunk(int64_t runs);
// A probe: xg_commit watches the batch's status in a loop (a core kept
// busy for the batch) where it otherwise sleeps until woken.
void xg_batch_spin(int64_t on);
int64_t xg_last_gpu_us(void);
// The last batch's microseconds from xg_begin to the end of encoding
// (the calling thread's work before the GPU is handed anything).
int64_t xg_last_encode_us(void);
// How many rows of SIMD groups a threadgroup of an xg_add with a
// group width holds (1: a threadgroup a SIMD group). A probe: what a
// cooperating run pays for.
void xg_group_rows(int64_t rows);
// A handle that stands for whichever buffer xg_point last gave it: a
// model binds its kernels to aliases once, and a conversation's own key
// and value buffers are pointed at before each batch.
int64_t xg_alias(void);
void xg_point(int64_t alias, int64_t buffer);
// xg_point with a byte offset: the alias stands for the buffer from
// there on (a conversation's range of a layer's key or value buffer).
void xg_point_at(int64_t alias, int64_t buffer, int64_t offset);
// The buffer an alias points at (the handle itself for a buffer).
int64_t xg_target(int64_t handle);
// Copies n bytes inside or between buffers, from src + soff to dst +
// doff (both idle: no batch open).
void xg_copy_at(int64_t dst, int64_t doff, int64_t src, int64_t soff, int64_t n);
// n bytes of a buffer from a byte offset (valid until it is freed; Xo
// copies), and n bytes at data stored there (both idle: no batch open).
xg_bytes xg_read_at(int64_t buffer, int64_t offset, int64_t n);
void xg_write_at(int64_t buffer, int64_t offset, const unsigned char *data, int64_t n);
// A buffer's length in bytes (an alias: its target's); 0 for none.
int64_t xg_len(int64_t buffer);
// Copies the first n bytes of src to dst (both idle: no batch open).
void xg_copy(int64_t dst, int64_t src, int64_t n);
// Clears a buffer made by xg_alloc or xg_buffer.
void xg_zero(int64_t buffer);
void xg_free(int64_t handle);
int64_t xg_live(void);
// The process's largest memory footprint so far, in bytes: what
// /usr/bin/time -l prints as "peak memory footprint" (the buffers the
// GPU holds are in it; pages of mapped files are not). 0 when the system
// does not say. A run prints it at its end (task #953), so that no
// program has to stand between a run script and the model to measure it.
int64_t xg_peak_footprint(void);

// A kernel's GPU time inside a batch: on (1, sums cleared) or off (0);
// the report is "all N us", then "name runs microseconds" a kernel,
// the largest first. Each run is its own pass while it is on.
// Profiler & disk swap helpers
int64_t xg_prof(int64_t on);
const char *xg_prof_report(void);
int64_t xg_swap_write(const char *path, const unsigned char *data, int64_t n);
int64_t xg_swap_size(const char *path);
int64_t xg_swap_read(const char *path, int64_t buffer, int64_t n);
void xg_swap_remove(const char *path);

// Recorded command template (task #2618): binds static pipelines, weight
// buffers, threadgroup shapes, and XO_METAL_CONC=7 barriers once, then
// replays into an open xg_begin() batch with minimal CPU overhead by
// patching only dynamic parameter words (e.g. n_tok, p0) or grid sizes.
//
// Between xg_tmpl_begin() and xg_tmpl_end(), xg_add / xg_ranges /
// xg_free_next record into the template rather than encoding a batch.
void xg_tmpl_begin(void);
int64_t xg_tmpl_rec_len(void);
int64_t xg_tmpl_end(void);
int64_t xg_tmpl_len(int64_t tmpl);
int64_t xg_tmpl_bind_param(int64_t tmpl, int64_t step, int64_t word_idx, int64_t tag);
int64_t xg_tmpl_set_tag(int64_t tmpl, int64_t tag, int64_t val);
int64_t xg_tmpl_patch_u32(int64_t tmpl, int64_t step, int64_t word_idx, int64_t val);
int64_t xg_tmpl_patch_grid(int64_t tmpl, int64_t step, int64_t gx, int64_t gy);
int64_t xg_tmpl_replay(int64_t tmpl);
void xg_tmpl_free(int64_t tmpl);

// Thunderbolt 5 RDMA zero-copy transport over shared MTLBuffer unified memory
// (task #2626, macOS 26.2+ librdma / ibverbs with in-process loopback fallback).
int64_t xg_rdma_available(void);
int64_t xg_rdma_init(const char *dev_name);
int64_t xg_rdma_loopback_init(int64_t world_size);
int64_t xg_rdma_reg_buf(int64_t mtl_buf);
void xg_rdma_dereg_buf(int64_t mr);
int64_t xg_rdma_mr_rkey(int64_t mr);
int64_t xg_rdma_mr_addr(int64_t mr);
int64_t xg_rdma_qp_create(int64_t peer_id);
int64_t xg_rdma_qp_num(int64_t peer_id);
int64_t xg_rdma_local_lid(void);
const char *xg_rdma_local_gid(void);
const char *xg_rdma_dev_name(void);
int64_t xg_rdma_qp_connect(int64_t peer_id, int64_t remote_qpn, int64_t remote_lid, const char *remote_gid_hex, int64_t psn);
int64_t xg_rdma_post_recv(int64_t peer_id, int64_t mr, int64_t offset, int64_t len);
int64_t xg_rdma_poll_recv(int64_t peer_id, int64_t mr, int64_t offset, int64_t len);
int64_t xg_rdma_send(int64_t peer_id, int64_t mr, int64_t offset, int64_t len);
int64_t xg_rdma_recv(int64_t peer_id, int64_t mr, int64_t offset, int64_t len);
int64_t xg_rdma_write(int64_t peer_id, int64_t local_mr, int64_t local_off, int64_t remote_addr, int64_t remote_rkey, int64_t len);
int64_t xg_rdma_write_burst(int64_t peer_id, int64_t local_mr, int64_t local_off, int64_t remote_addr, int64_t remote_rkey, int64_t len, int64_t iters, int64_t batch);
int64_t xg_rdma_bw_send_recv(int64_t peer_id, int64_t rank, int64_t send_mr, int64_t recv_mr, int64_t len, int64_t iters, int64_t batch);
int64_t xg_rdma_pingpong_ns(int64_t peer_id, int64_t rank, int64_t send_mr, int64_t recv_mr, int64_t remote_recv_addr, int64_t remote_recv_rkey, int64_t len, int64_t warmup, int64_t iters);
int64_t xg_rdma_pingpong_min_ns(void);
int64_t xg_rdma_allreduce_sum_f32(const int64_t *mrs, int64_t n_ranks, int64_t offset, int64_t count);
int64_t xg_rdma_ring_allreduce_sum_f32(int64_t rank, int64_t world_size, int64_t send_peer, int64_t recv_peer, int64_t local_mr, int64_t scratch_mr, int64_t remote_scratch_addr, int64_t remote_scratch_rkey, int64_t offset, int64_t count);
void xg_rdma_close(void);

#endif
