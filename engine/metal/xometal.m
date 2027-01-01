#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <string.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <errno.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <libproc.h>
#include <unistd.h>
#include <unistd.h>
#include <fcntl.h>
#include "xometal.h"

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static NSMutableDictionary<NSNumber *, id> *objs;
static NSMutableDictionary<NSNumber *, NSNumber *> *offs; // in place buffers: where the data starts
static NSLock *lock;
static NSMutableDictionary<NSNumber *, NSNumber *> *aliases; // alias handle: its buffer
static NSMutableDictionary<NSNumber *, NSNumber *> *alias_at; // alias handle: its byte offset there
static int64_t next_id = 1;
static char err[1024];
static int64_t last_gpu_us;
static int64_t last_encode_us;
static int64_t group_rows = 1;
static char xg_devname[256];

// A kernel's time on the GPU inside a batch (xg_prof): each run gets
// its own compute pass whose start and end the GPU stamps (a counter
// sample buffer; Apple's GPUs sample at a pass's boundaries only), and
// xg_commit adds the differences up by kernel. The passes follow one
// another as the runs of one pass do, so this is the run's time in its
// place, which leaving it out or running it twice did not give (steps
// 76 to 79). A pass a run costs a little itself: the whole reads
// higher than unprofiled.
// (a sample buffer holds 32,768 bytes at most: 4096 stamps, 2048
// runs; PROF_BUFS of them)
#define PROF_PER 2048
#define PROF_BUFS 8
#define PROF_MAX (PROF_PER * PROF_BUFS)
static int prof_on;
static id<MTLCounterSampleBuffer> prof_sb[PROF_BUFS];
static id<MTLCounterSet> prof_set;
static uint64_t prof_head, prof_tail, batch_prof0, prof_epoch;
static int64_t prof_k[PROF_MAX];
static NSMutableDictionary<NSNumber *, NSString *> *knames;
static NSMutableDictionary<NSNumber *, NSNumber *> *prof_ticks;
static NSMutableDictionary<NSNumber *, NSNumber *> *prof_cnt;
static NSMutableArray<NSArray<NSNumber *> *> *flying_prof;
static char prof_text[32768];

// Metal 4 host compute encoding (XO_METAL_MTL4=1, macOS 26+):
// Zero per-batch command buffer allocation (MTL4CommandAllocator), explicit
// residency set (zero per-dispatch retain/hazard tracking), raw GPU-address
// MTL4ArgumentTable binding, and lightweight MTL4VisibilityOptionDevice barriers.
#define MTL4_RING 4
#define MTL4_ARGS 16
#define MTL4_PARAM_SLOT (2 * 1024 * 1024)
static int mtl4_on;
API_AVAILABLE(macos(26.0)) static id<MTL4CommandQueue> queue4;
API_AVAILABLE(macos(26.0)) static id<MTL4CommandAllocator> alloc4[MTL4_RING];
API_AVAILABLE(macos(26.0)) static id<MTL4CommandBuffer> cb4[MTL4_RING];
API_AVAILABLE(macos(26.0)) static id<MTL4ComputeCommandEncoder> enc4;
API_AVAILABLE(macos(26.0)) static id<MTL4ArgumentTable> arg4_ring[MTL4_ARGS];
API_AVAILABLE(macos(26.0)) static id<MTLResidencySet> res4;
static id<MTLSharedEvent> ev4;
static id<MTLBuffer> param_ring4;
static char *param_ptr4;
static uint64_t param_gpu4;
static size_t param_off4;
static uint64_t ev4_val;
static uint64_t slot4_ev[MTL4_RING];
static int slot4_cur;
static int arg4_cur;
static int res4_dirty;
static uint64_t res4_bytes;
static uint64_t sys_wired_at_init;
static int mtl4_spin;
static uint64_t flying4_ev[64];
static int flying4_head, flying4_tail;
static int tmpl_need_barrier;

static void mtl4_res_add(id o) {
  if (!mtl4_on) return;
  if (@available(macOS 26.0, *)) {
    if (res4 && [o conformsToProtocol:@protocol(MTLAllocation)]) {
      id<MTLAllocation> al = (id<MTLAllocation>)o;
      [res4 addAllocation:al];
      res4_bytes += (uint64_t)al.allocatedSize;
      res4_dirty = 1;
    }
  }
}

static void mtl4_res_remove(id o) {
  if (!mtl4_on) return;
  if (@available(macOS 26.0, *)) {
    if (res4 && [o conformsToProtocol:@protocol(MTLAllocation)]) {
      id<MTLAllocation> al = (id<MTLAllocation>)o;
      [res4 removeAllocation:al];
      uint64_t sz = (uint64_t)al.allocatedSize;
      res4_bytes = (res4_bytes > sz) ? (res4_bytes - sz) : 0;
      res4_dirty = 1;
    }
  }
}

static int mtl4_check_wired_headroom(void) {
  if (!mtl4_on || !dev || res4_bytes < (8ULL << 30)) return 1;
  uint64_t max_ws = (uint64_t)dev.recommendedMaxWorkingSetSize;
  if (max_ws == 0) return 1;
  uint64_t other_wired = sys_wired_at_init;
  uint64_t margin = 2ULL << 30;
  if (res4_bytes + other_wired + margin > max_ws) {
    fprintf(stderr, "xometal: Metal 4 residency (%.1f GB) + other wired (%.1f GB) exceeds GPU working set (%.1f GB); falling back to Metal 3 chunked encoding\n",
            (double)res4_bytes / (double)(1ULL << 30),
            (double)other_wired / (double)(1ULL << 30),
            (double)max_ws / (double)(1ULL << 30));
    mtl4_on = 0;
    return 0;
  }
  return 1;
}

static void fail(NSString *s) { strlcpy(err, s.UTF8String ?: "error", sizeof err); }

static int ready(void) {
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    dev = MTLCreateSystemDefaultDevice();
    if (dev) queue = [dev newCommandQueue];
    objs = [NSMutableDictionary new];
    offs = [NSMutableDictionary new];
    aliases = [NSMutableDictionary new];
    alias_at = [NSMutableDictionary new];
    lock = [NSLock new];
    const char *m4 = getenv("XO_METAL_MTL4");
    if (dev && m4 && m4[0] == '1') {
      if (@available(macOS 26.0, *)) {
        NSError *e = nil;
        queue4 = [dev newMTL4CommandQueue];
        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 31;
        int ok4 = 1;
        for (int i = 0; i < MTL4_ARGS; i++) {
          arg4_ring[i] = [dev newArgumentTableWithDescriptor:atd error:&e];
          if (!arg4_ring[i]) ok4 = 0;
        }
        MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 4096;
        res4 = [dev newResidencySetWithDescriptor:rsd error:&e];
        ev4 = [dev newSharedEvent];
        param_ring4 = [dev newBufferWithLength:(NSUInteger)(MTL4_RING * MTL4_PARAM_SLOT) options:MTLResourceStorageModeShared];
        ok4 = ok4 && (queue4 && res4 && ev4 && param_ring4);
        for (int i = 0; i < MTL4_RING && ok4; i++) {
          alloc4[i] = [dev newCommandAllocator];
          cb4[i] = [dev newCommandBuffer];
          if (!alloc4[i] || !cb4[i]) ok4 = 0;
        }
        if (ok4) {
          [res4 addAllocation:param_ring4];
          [res4 commit];
          [queue4 addResidencySet:res4];
          param_ptr4 = (char *)param_ring4.contents;
          param_gpu4 = param_ring4.gpuAddress;
          {
            vm_size_t page_sz = 16384;
            host_page_size(mach_host_self(), &page_sz);
            vm_statistics64_data_t vm;
            mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) == KERN_SUCCESS) {
              sys_wired_at_init = (uint64_t)vm.wire_count * (uint64_t)page_sz;
            }
          }
          mtl4_on = 1;
          const char *sp = getenv("XO_METAL_SPIN");
          mtl4_spin = (sp && sp[0] == '1') ? 1 : 0;
          fprintf(stderr, "xometal: Metal 4 compute queue enabled (MTL4CommandQueue + MTL4ArgumentTable%s)\n", mtl4_spin ? " + spin" : "");
        }
      }
    }
  });
  if (!dev) fail(@"no Metal device");
  return dev != nil;
}

// What a handle resolves to for xg_add (its buffer and the byte offset
// kernels are handed), kept by handle so that a run's buffers cost an
// array read each: the dictionaries above, with a boxed number a
// lookup, were most of a token's 0.7 ms of encoding. An entry is
// dropped when its handle is pointed elsewhere, all of them when a
// handle is freed. Read and written with `lock` held.
static __unsafe_unretained id<MTLBuffer> *rc_buf;
static NSUInteger *rc_off;
static unsigned char *rc_ok;
static int64_t rc_cap;

static void rc_drop(int64_t h) {
  if (h >= 0 && h < rc_cap) rc_ok[h] = 0;
}

static void rc_clear(void) {
  if (rc_cap > 0) memset(rc_ok, 0, (size_t)rc_cap);
}

static void rc_room(int64_t h) {
  if (h < rc_cap) return;
  int64_t cap = rc_cap ? rc_cap : 4096;
  while (cap <= h) cap *= 2;
  rc_buf = (__unsafe_unretained id<MTLBuffer> *)realloc((void *)rc_buf, (size_t)cap * sizeof(void *));
  rc_off = (NSUInteger *)realloc(rc_off, (size_t)cap * sizeof(NSUInteger));
  rc_ok = (unsigned char *)realloc(rc_ok, (size_t)cap);
  memset(rc_ok + rc_cap, 0, (size_t)(cap - rc_cap));
  rc_cap = cap;
}

static int64_t keep(id o) {
  [lock lock];
  int64_t h = next_id++;
  objs[@(h)] = o;
  mtl4_res_add(o);
  [lock unlock];
  return h;
}


// h, or what the alias h points at (the lock held).
static int64_t target(int64_t h) {
  NSNumber *t = aliases[@(h)];
  return t ? t.longLongValue : h;
}

static id get(int64_t h) {
  [lock lock];
  id o = objs[@(target(h))];
  [lock unlock];
  return o;
}

static id get_off(int64_t a, NSUInteger *out_off) {
  [lock lock];
  int64_t h = target(a);
  id o = objs[@(h)];
  if (out_off) {
    *out_off = o ? (offs[@(h)].unsignedIntegerValue + alias_at[@(a)].unsignedIntegerValue) : 0;
  }
  [lock unlock];
  return o;
}

const char *xg_device(void) {
  if (!ready()) return "none";
  strlcpy(xg_devname, dev.name.UTF8String, sizeof xg_devname);
  return xg_devname;
}

const char *xg_last_error(void) { return err; }

const char *xg_self_path(void) {
  Dl_info info;
  if (dladdr((const void *)&xg_self_path, &info) == 0 || info.dli_fname == NULL) {
    return "";
  }
  return info.dli_fname;
}

// Per kernel handle: (used << 32) | writes, the buffer indexes it has and may write.
static NSMutableDictionary<NSNumber *, NSNumber *> *kaccess;

// (task #1051, xw #512: one library a (compile options, source) and one pipeline a (library, kernel name),
// kept for the process, backed by an on-disk MTLBinaryArchive per source digest so cold starts load
// compiled pipelines without recompiling from scratch; XO_METAL_ARCHIVE=0 disables the disk archive)
static NSMutableDictionary<NSString *, id<MTLLibrary>> *klibs;
static NSMutableDictionary<NSString *, NSMutableDictionary<NSString *, NSNumber *> *> *kpipes;
static NSMutableDictionary<NSString *, id<MTLBinaryArchive>> *karchs;
static NSMutableDictionary<NSString *, NSNumber *> *karch_loaded;
static NSMutableDictionary<NSString *, NSString *> *karch_paths;
static NSMutableSet<NSString *> *karch_dirty;
static int karch_atexit_set;

static void flush_archives(void) {
  @autoreleasepool {
    if (!karch_dirty || karch_dirty.count == 0) return;
    for (NSString *ckey in [karch_dirty allObjects]) {
      id<MTLBinaryArchive> arch = karchs[ckey];
      NSString *apath = karch_paths[ckey];
      if (!arch || !apath) continue;
      NSError *ae = nil;
      NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d", apath, (int)getpid()];
      if ([arch serializeToURL:[NSURL fileURLWithPath:tmp] error:&ae]) {
        rename(tmp.UTF8String, apath.UTF8String);
      } else {
        unlink(tmp.UTF8String);
      }
    }
    [karch_dirty removeAllObjects];
  }
}

static NSString *archive_dir_path(void) {
  const char *env = getenv("XO_METAL_ARCHIVE");
  if (env && !strcmp(env, "0")) return nil;
  const char *sv = getenv("MTL_SHADER_VALIDATION");
  if (sv && sv[0] == '1') return nil;
  const char *dir = getenv("XO_METAL_ARCHIVE_DIR");
  NSString *base = nil;
  if (dir && dir[0]) {
    base = @(dir);
  } else {
    const char *home = getenv("HOME");
    if (!home || !home[0]) return nil;
    base = [NSString stringWithFormat:@"%s/Library/Caches/xo/metal-archive", home];
  }
  [[NSFileManager defaultManager] createDirectoryAtPath:base withIntermediateDirectories:YES attributes:nil error:nil];
  return base;
}

static NSString *archive_path_for(NSString *ckey) {
  NSString *dir = archive_dir_path();
  if (!dir) return nil;
  NSString *osv = [[NSProcessInfo processInfo] operatingSystemVersionString] ?: @"";
  NSString *full = [NSString stringWithFormat:@"%@\n%@\n%@", dev.name ?: @"", osv, ckey];
  NSData *data = [full dataUsingEncoding:NSUTF8StringEncoding];
  unsigned char dig[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.bytes, (CC_LONG)data.length, dig);
  char hex[33];
  for (int i = 0; i < 16; i++) snprintf(hex + i * 2, 3, "%02x", dig[i]);
  hex[32] = '\0';
  return [NSString stringWithFormat:@"%@/%s.binarch", dir, hex];
}

int64_t xg_kernel(const char *src, const char *name) {
  @autoreleasepool {
    if (!ready()) return 0;
    if (!klibs) {
      klibs = [NSMutableDictionary new];
      kpipes = [NSMutableDictionary new];
      karchs = [NSMutableDictionary new];
      karch_loaded = [NSMutableDictionary new];
      karch_paths = [NSMutableDictionary new];
      karch_dirty = [NSMutableSet new];
    }
    if (!karch_atexit_set) {
      karch_atexit_set = 1;
      atexit(flush_archives);
    }
    const char *mm = getenv("XO_METAL_MATH");
    NSString *ssrc = @(src);
    NSString *sname = @(name);
    NSString *ckey = [NSString stringWithFormat:@"%s\n%@", mm ? mm : "", ssrc];
    NSMutableDictionary<NSString *, NSNumber *> *pmap = kpipes[ckey];
    if (pmap) {
      NSNumber *hit = pmap[sname];
      if (hit) {
        if (get(hit.longLongValue)) return hit.longLongValue;
        [pmap removeObjectForKey:sname];
      }
    }
    NSError *e = nil;
    // Metal 4's language for the tensor types and MetalPerformancePrimitives
    MTLCompileOptions *opts = [MTLCompileOptions new];
    if (@available(macOS 26.0, *)) opts.languageVersion = MTLLanguageVersion4_0;
    // XO_METAL_MATH=safe: no reordering or contraction of float
    // arithmetic (the default is Metal's fast math, under which the
    // same source gave other bits in another kernel); relaxed: Metal's
    // middle mode
    if (mm) {
      if (@available(macOS 15.0, *)) {
        if (!strcmp(mm, "safe")) { opts.mathMode = MTLMathModeSafe; opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; }
        else if (!strcmp(mm, "relaxed")) opts.mathMode = MTLMathModeRelaxed;
      }
    }
    id<MTLLibrary> lib = klibs[ckey];
    if (!lib) {
      lib = [dev newLibraryWithSource:ssrc options:opts error:&e];
      if (!lib) {
        // the description lists warnings first; keep from the first error's
        // line so the 1,024 byte message holds the error
        NSString *d = e.localizedDescription ?: @"error";
        NSRange r = [d rangeOfString:@"error:"];
        if (r.location != NSNotFound) {
          NSRange ln = [d lineRangeForRange:NSMakeRange(r.location, 0)];
          d = [d substringFromIndex:ln.location];
        }
        fail(d);
        return 0;
      }
      klibs[ckey] = lib;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:sname];
    if (!fn) { fail([NSString stringWithFormat:@"no kernel function named %s", name]); return 0; }
    // (the kernel's own account of its buffers, for XO_METAL_CONC=7: bit
    // i of `used` when it has a buffer at index i, of `writes` when it
    // may write it; a kernel whose account cannot be had writes all)
    id<MTLBinaryArchive> arch = karchs[ckey];
    NSString *apath = karch_paths[ckey];
    BOOL from_disk = [karch_loaded[ckey] boolValue];
    if (!arch) {
      apath = archive_path_for(ckey);
      if (apath) {
        MTLBinaryArchiveDescriptor *ad = [MTLBinaryArchiveDescriptor new];
        if ([[NSFileManager defaultManager] fileExistsAtPath:apath]) {
          ad.url = [NSURL fileURLWithPath:apath];
          NSError *ae = nil;
          arch = [dev newBinaryArchiveWithDescriptor:ad error:&ae];
          if (arch) from_disk = YES;
        }
        if (!arch) {
          ad.url = nil;
          NSError *ae = nil;
          arch = [dev newBinaryArchiveWithDescriptor:ad error:&ae];
          from_disk = NO;
        }
        if (arch) {
          karchs[ckey] = arch;
          karch_paths[ckey] = apath;
          karch_loaded[ckey] = @(from_disk);
        }
      }
    }
    MTLComputePipelineReflection *refl = nil;
    id<MTLComputePipelineState> p = nil;
    if (arch) {
      MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
      pd.computeFunction = fn;
      pd.binaryArchives = @[arch];
      BOOL arch_hit = NO;
      if (from_disk) {
        NSError *me = nil;
        p = [dev newComputePipelineStateWithDescriptor:pd options:(MTLPipelineOptionBindingInfo | MTLPipelineOptionFailOnBinaryArchiveMiss) reflection:&refl error:&me];
        if (p) arch_hit = YES;
      }
      if (!p) {
        p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionBindingInfo reflection:&refl error:&e];
      }
      if (p && !arch_hit && apath) {
        NSError *ae = nil;
        if ([arch addComputePipelineFunctionsWithDescriptor:pd error:&ae]) {
          [karch_dirty addObject:ckey];
        }
      }
    } else {
      p = [dev newComputePipelineStateWithFunction:fn options:MTLPipelineOptionBindingInfo reflection:&refl error:&e];
    }
    if (!p) { fail(e.localizedDescription); return 0; }
    uint32_t used = 0xffffffffu, writes = 0xffffffffu;
    if (refl) {
      used = 0; writes = 0;
      for (id<MTLBinding> bd in refl.bindings) {
        if (bd.type != MTLBindingTypeBuffer || bd.index >= 30) continue;
        used |= 1u << bd.index;
        if (bd.access != MTLBindingAccessReadOnly) writes |= 1u << bd.index;
      }
    }
    int64_t kh = keep(p);
    if (!knames) knames = [NSMutableDictionary new];
    knames[@(kh)] = sname;
    if (!kaccess) kaccess = [NSMutableDictionary new];
    kaccess[@(kh)] = @(((uint64_t)used << 32) | writes);
    if (!pmap) { pmap = [NSMutableDictionary new]; kpipes[ckey] = pmap; }
    pmap[sname] = @(kh);
    return kh;
  }
}

int64_t xg_buffer(const unsigned char *data, int64_t n) {
  if (!ready() || n <= 0) { fail(@"empty buffer"); return 0; }
  id<MTLBuffer> b = [dev newBufferWithBytes:data length:(NSUInteger)n options:MTLResourceStorageModeShared];
  if (!b) { fail(@"buffer allocation failed"); return 0; }
  return keep(b);
}

// Keeps n bytes of mapped memory resident (mlock on whole pages): a
// model's weights mapped from its file are otherwise the first thing
// the system takes back when memory is short, and the next token
// waits for the disk. 0, or errno.
int64_t xg_wire(const unsigned char *data, int64_t n) {
  if (n <= 0) return 0;
  uintptr_t page = (uintptr_t)getpagesize();
  uintptr_t off = (uintptr_t)data % page;
  size_t len = ((size_t)n + off + page - 1) / page * page;
  if (mlock((void *)((uintptr_t)data - off), len) != 0) return errno;
  return 0;
}

// XO_METAL_PREFAULT=1: a mapped buffer's pages are read on other
// threads from the moment it is handed over (a byte a page, 64 MB a
// block, every core), so the GPU's first use of the weights finds them
// in memory instead of faulting them in one at a time (the first prompt
// of a process: 0.26 to 0.95 s). Nothing waits for it.
// XO_METAL_WARM=N: before the first batch, every mapped buffer is bound
// once (a 16 byte blit) from N threads, a command buffer each, so the
// GPU's mapping of the weights is made on several threads at once and
// not buffer by buffer inside the first prompt (a probe, step 88).
// (a set: xg_free takes a freed buffer out, or it would stay alive, and
// its pages wired, for the life of the process: qwen.xo frees the
// buffers of experts it no longer holds)
static NSMutableSet *inplace;
static NSMutableSet *host_only;
static void warm_inplace(void) {
  static int done = 0;
  if (done) return;
  done = 1;
  const char *e = getenv("XO_METAL_WARM");
  int groups = e ? atoi(e) : 0;
  if (groups <= 0) return;
  NSArray *bs;
  [lock lock];
  bs = [inplace allObjects];
  [lock unlock];
  if (bs.count == 0) return;
  dispatch_apply((size_t)groups, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t g) {
    @autoreleasepool {
      id<MTLBuffer> dst = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> en = [cb blitCommandEncoder];
      for (NSUInteger i = g; i < bs.count; i += (NSUInteger)groups)
        [en copyFromBuffer:bs[i] sourceOffset:0 toBuffer:dst destinationOffset:0 size:16];
      [en endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }
  });
}

static void prefault(const void *p, size_t len) {
  static int on = -1;
  if (on < 0) { const char *e = getenv("XO_METAL_PREFAULT"); on = (e && e[0] == '1') ? 1 : 0; }
  if (!on) return;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
  dispatch_async(q, ^{
    size_t chunk = (size_t)64 << 20, blocks = (len + chunk - 1) / chunk;
    dispatch_apply(blocks, q, ^(size_t i) {
      const volatile unsigned char *b = (const volatile unsigned char *)p + i * chunk;
      size_t end = (i + 1) * chunk > len ? len - i * chunk : chunk;
      unsigned sum = 0;
      for (size_t o = 0; o < end; o += 16384) sum += b[o];
      (void)sum;
    });
  });
}

int64_t xg_buffer_in_place_align(const unsigned char *data, int64_t n, int64_t align) {
  @autoreleasepool {
    if (!ready() || n <= 0) { fail(@"empty buffer"); return 0; }
    if (align < 1) align = 1;
    // XO_METAL_COPY=1 (a probe): the bytes copied into memory Metal
    // allocates, as xg_buffer does, in place of the mapped file's pages
    {
      static int copy = -1;
      if (copy < 0) { const char *e = getenv("XO_METAL_COPY"); copy = (e && e[0] == '1') ? 1 : ((e && e[0] == '2') ? 2 : 0); }
      if (copy == 1) return xg_buffer(data, n);
      if (copy == 2) {
        // (2: into a private buffer, the GPU's own memory, by a blit)
        uintptr_t pg = (uintptr_t)getpagesize();
        uintptr_t o2 = (uintptr_t)data % pg;
        NSUInteger l2 = ((NSUInteger)n + o2 + pg - 1) / pg * pg;
        id<MTLBuffer> src = [dev newBufferWithBytesNoCopy:(void *)((uintptr_t)data - o2) length:l2 options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> dst = [dev newBufferWithLength:l2 options:MTLResourceStorageModePrivate];
        if (!src || !dst) { fail(@"no private buffer"); return 0; }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> en = [cb blitCommandEncoder];
        [en copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:l2];
        [en endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        int64_t h2 = keep(dst);
        [lock lock];
        offs[@(h2)] = @(o2);
        [lock unlock];
        return h2;
      }
    }
    if ((uintptr_t)data % (uintptr_t)align != 0) { fail([NSString stringWithFormat:@"the tensor is not %lld byte aligned in its file: align the file first (mlxgen align IN OUT)", (long long)align]); return 0; }
    // Metal wants whole pages: the buffer starts at the page holding data
    // and the kernels are handed the offset
    uintptr_t page = (uintptr_t)getpagesize();
    uintptr_t off = (uintptr_t)data % page;
    NSUInteger len = ((NSUInteger)n + off + page - 1) / page * page;
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void *)((uintptr_t)data - off) length:len options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) { fail(@"Metal refused the memory in place"); return 0; }
    int64_t h = keep(b);
    prefault((void *)((uintptr_t)data - off), (size_t)len);
    [lock lock];
    if (!inplace) inplace = [NSMutableSet set];
    [inplace addObject:b];
    offs[@(h)] = @(off);
    [lock unlock];
    return h;
  }
}

int64_t xg_buffer_in_place(const unsigned char *data, int64_t n) {
  return xg_buffer_in_place_align(data, n, 4);
}

int64_t xg_mmap_buffer(uint64_t addr, int64_t n) {
  @autoreleasepool {
    if (!ready() || addr == 0 || n <= 0) { fail(@"xg_mmap_buffer: invalid region"); return 0; }
    uintptr_t page = (uintptr_t)getpagesize();
    if ((uintptr_t)addr % page != 0) {
      fail(@"xg_mmap_buffer: base address is not page-aligned");
      return 0;
    }
    NSUInteger aligned_len = ((NSUInteger)n + page - 1) / page * page;
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void *)(uintptr_t)addr
                                             length:aligned_len
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
    if (!b) { fail(@"xg_mmap_buffer: Metal refused mmap region"); return 0; }
    int64_t h = keep(b);
    prefault((void *)(uintptr_t)addr, (size_t)aligned_len);
    [lock lock];
    if (!inplace) inplace = [NSMutableSet set];
    [inplace addObject:b];
    [lock unlock];
    return h;
  }
}

static id<MTLResidencySet> res_set API_AVAILABLE(macos(15.0));

int64_t xg_make_resident_all(void) {
  @autoreleasepool {
    if (!ready()) return -1;
    if (@available(macOS 15.0, *)) {
      [lock lock];
      NSArray *vals = [objs allValues];
      [lock unlock];
      uint64_t total_bytes = 0;
      for (id obj in vals) {
        if ([obj conformsToProtocol:@protocol(MTLBuffer)]) {
          total_bytes += (uint64_t)((id<MTLBuffer>)obj).allocatedSize;
        }
      }
      uint64_t max_ws = (uint64_t)dev.recommendedMaxWorkingSetSize;
      uint64_t cur_wired = sys_wired_at_init;
      if (cur_wired == 0) {
        vm_size_t page_sz = 16384;
        host_page_size(mach_host_self(), &page_sz);
        vm_statistics64_data_t vm;
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) == KERN_SUCCESS) {
          cur_wired = (uint64_t)vm.wire_count * (uint64_t)page_sz;
        }
      }
      uint64_t margin = (4ULL << 30);
      if (max_ws > 0 && (total_bytes + margin > max_ws || total_bytes + cur_wired + (2ULL << 30) > max_ws)) {
        // Co-resident multi-model footprint exceeds IOGPU wired working-set limit:
        // do not attach an oversized global residency set to `queue` (which would
        // force IOGPU to fault/wire both models on every single command buffer).
        if (res_set) {
          [queue removeResidencySet:res_set];
          res_set = nil;
        }
        return 0;
      }
      if (!res_set) {
        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = vals.count + 256;
        NSError *e = nil;
        res_set = [dev newResidencySetWithDescriptor:desc error:&e];
        if (!res_set) { fail(e.localizedDescription ?: @"residency set failed"); return -1; }
        [queue addResidencySet:res_set];
      }
      int64_t added = 0;
      for (id obj in vals) {
        if ([obj conformsToProtocol:@protocol(MTLBuffer)]) {
          [res_set addAllocation:(id<MTLAllocation>)obj];
          added++;
        }
      }
      [res_set requestResidency];
      [res_set commit];
      return added;
    }
    return 0;
  }
}

int64_t xg_alloc(int64_t n) {
  @autoreleasepool {
    if (!ready() || n <= 0) { fail(@"empty buffer"); return 0; }
    id<MTLBuffer> b = [dev newBufferWithLength:(NSUInteger)n options:MTLResourceStorageModeShared];
    // a new buffer is zero filled by Metal; clearing it again here would
    // touch every page of scratch space that may never be used
    if (!b) { fail(@"buffer allocation failed"); return 0; }
    return keep(b);
  }
}

int64_t xg_alloc_host(int64_t n) {
  @autoreleasepool {
    if (!ready() || n <= 0) { fail(@"empty buffer"); return 0; }
    id<MTLBuffer> b = [dev newBufferWithLength:(NSUInteger)n options:MTLResourceStorageModeShared];
    if (!b) { fail(@"host buffer allocation failed"); return 0; }
    [lock lock];
    int64_t h = next_id++;
    objs[@(h)] = b;
    if (!host_only) host_only = [NSMutableSet set];
    [host_only addObject:b];
    [lock unlock];
    return h;
  }
}

static int64_t run(int64_t kernel, int64_t *hs, int64_t gx, int64_t gy, int64_t threads, uint32_t *ps) {
  @autoreleasepool {
    if (gx <= 0 || gy <= 0) { fail(@"invalid grid dimensions"); return -1; }
    id<MTLComputePipelineState> p = get(kernel);
    if (!p) { fail(@"no such kernel"); return -1; }
    uint64_t t0 = mach_absolute_time();
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    for (int i = 0; i < 4; i++) {
      if (!hs[i]) continue;
      NSUInteger off = 0;
      id<MTLBuffer> b = get_off(hs[i], &off);
      if (!b) { [enc endEncoding]; fail(@"no such buffer"); return -1; }
      [enc setBuffer:b offset:off atIndex:i];
    }
    [enc setBytes:ps length:4 * sizeof(uint32_t) atIndex:4];
    if (threads > 0) {
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger)threads, 1, 1)];
    } else {
      NSUInteger w = p.threadExecutionWidth;
      NSUInteger h = p.maxTotalThreadsPerThreadgroup / w;
      if (gy == 1) { w = p.maxTotalThreadsPerThreadgroup; h = 1; }
      if (w > (NSUInteger)gx) w = (NSUInteger)gx;
      if (h > (NSUInteger)gy) h = (NSUInteger)gy;
      [enc dispatchThreads:MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, 1) threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { fail(cb.error.localizedDescription); return -1; }
    last_gpu_us = (int64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    return (int64_t)((mach_absolute_time() - t0) * tb.numer / tb.denom / 1000);
  }
}

int64_t xg_run(int64_t kernel, int64_t b0, int64_t b1, int64_t b2, int64_t b3,
               int64_t gx, int64_t gy, int64_t p0, int64_t p1, int64_t p2, int64_t p3) {
  int64_t hs[4] = {b0, b1, b2, b3};
  uint32_t ps[4] = {(uint32_t)p0, (uint32_t)p1, (uint32_t)p2, (uint32_t)p3};
  return run(kernel, hs, gx, gy, 0, ps);
}

int64_t xg_run_groups(int64_t kernel, int64_t b0, int64_t b1, int64_t b2, int64_t b3,
                      int64_t gx, int64_t gy, int64_t threads,
                      int64_t p0, int64_t p1, int64_t p2, int64_t p3) {
  int64_t hs[4] = {b0, b1, b2, b3};
  uint32_t ps[4] = {(uint32_t)p0, (uint32_t)p1, (uint32_t)p2, (uint32_t)p3};
  if (threads <= 0) { fail(@"xg_run_groups: threads must be positive"); return -1; }
  return run(kernel, hs, gx, gy, threads, ps);
}

static id<MTLCommandBuffer> batch_cb;
static id<MTLComputeCommandEncoder> batch_enc;
static uint64_t batch_t0;
static int batch_bad;
// A batch is handed to the GPU a part at a time: after batch_chunk runs
// the command buffer so far is committed and encoding goes on in a new
// one, so the GPU works while the rest is encoded (a token of Gemma 4
// E4B is about 450 runs and 0.7 ms of encoding, which the GPU otherwise
// sat out). The queue keeps the parts in order. 0: one command buffer.
static int64_t batch_chunk = 32;
static int64_t batch_runs;
static NSMutableArray<id<MTLCommandBuffer>> *batch_sent;
void xg_batch_chunk(int64_t runs) { batch_chunk = runs < 0 ? 0 : runs; }
static int batch_spin;
void xg_batch_spin(int64_t on) { batch_spin = on != 0; }

// XO_METAL_CONC=1 (task #811): the batch's encoders dispatch
// concurrently, with a buffer barrier before every run but one that
// xg_free_next marks as independent of the run before it.
static int conc_on = -1, free_next;
// XO_METAL_CONC=7 (task #1026, a prototype): the shim places the
// barriers itself. Since the last barrier (or the encoder's start) it
// keeps the buffers runs wrote and the buffers they only read; a run
// gets a barrier only when it has a buffer one of them wrote, or writes
// one that one of them read. A buffer is the Metal buffer under the
// handle. Without a hint a run is taken to touch the whole buffer, so
// two ranges of one buffer conflict; xg_ranges before a run gives the
// bytes it touches at each binding, and two runs then conflict only
// where their bytes of one buffer overlap. Past AUTO_CAP entries the
// next run takes a barrier.
#define AUTO_CAP 96
// (a buffer here is its object's address, or a made-up id from the
// test hook xg_auto_judge)
static uintptr_t auto_w[AUTO_CAP], auto_r[AUTO_CAP];
static NSUInteger auto_wlo[AUTO_CAP], auto_whi[AUTO_CAP], auto_rlo[AUTO_CAP], auto_rhi[AUTO_CAP];
static int auto_nw, auto_nr;
// XO_METAL_CONC_HIST=1: which runs got level 7's barriers and why, for
// the line at exit: the kernel that got the barrier, its binding, the
// kernel whose earlier write (or read) of that buffer caused it.
static int64_t auto_wk[AUTO_CAP], auto_rk[AUTO_CAP];
#define HIST_CAP 2048
static struct { int64_t k, ck; int idx, kind; int64_t n; } hist[HIST_CAP];
static int hist_n, hist_on = -1;
static int64_t hist_lost;
// kind: 0 an earlier write, 1 an earlier read (this run writes), 2 the
// tracked list was full
static void hist_add(int64_t k, int64_t ck, int idx, int kind) {
  for (int i = 0; i < hist_n; i++) {
    if (hist[i].k == k && hist[i].ck == ck && hist[i].idx == idx && hist[i].kind == kind) { hist[i].n++; return; }
  }
  if (hist_n == HIST_CAP) { hist_lost++; return; }
  hist[hist_n].k = k; hist[hist_n].ck = ck; hist[hist_n].idx = idx; hist[hist_n].kind = kind; hist[hist_n].n = 1;
  hist_n++;
}
// The next xg_add's hint: binding i touches bytes lo_hi[2i] up to (not
// including) lo_hi[2i+1], counted from where the binding starts (an
// alias's offset is added by the shim). hi <= lo: the whole buffer. A
// wrong hint is a data race the shim cannot see.
static int64_t hint_lo[30], hint_hi[30];
static int hint_n;
void xg_ranges(const int64_t *lo_hi, int64_t count) {
  int64_t pairs = count / 2;
  hint_n = pairs < 0 ? 0 : pairs > 30 ? 30 : (int)pairs;
  for (int i = 0; i < hint_n; i++) { hint_lo[i] = lo_hi[2 * i]; hint_hi[i] = lo_hi[2 * i + 1]; }
}
static int64_t auto_barriers, auto_runs;
int64_t xg_auto_barriers(void) { return auto_barriers; }
// (a line on standard error when a process that used level 7 ends)
static void auto_report(void) {
  fprintf(stderr, "xometal: XO_METAL_CONC=7 placed %lld barriers for %lld runs\n", (long long)auto_barriers, (long long)auto_runs);
  for (int shown = 0; shown < 20 && shown < hist_n; shown++) {
    int best = -1;
    for (int i = 0; i < hist_n; i++) if (hist[i].n > 0 && (best < 0 || hist[i].n > hist[best].n)) best = i;
    if (best < 0) break;
    NSString *a = knames[@(hist[best].k)], *b = knames[@(hist[best].ck)];
    if (hist[best].kind == 2) fprintf(stderr, "xometal: barriers %lld: %s, the tracked list full\n", (long long)hist[best].n, a ? a.UTF8String : "?");
    else fprintf(stderr, "xometal: barriers %lld: %s binding %d after %s's %s\n", (long long)hist[best].n, a ? a.UTF8String : "?", hist[best].idx, b ? b.UTF8String : "?", hist[best].kind ? "read" : "write");
    hist[best].n = 0;
  }
  if (hist_lost) fprintf(stderr, "xometal: barriers %lld more not counted by cause (over %d causes)\n", (long long)hist_lost, HIST_CAP);
}
int64_t xg_auto_runs(void) { return auto_runs; }
// One binding of a run for the judgment: the buffer, the bytes of it
// the run touches (lo up to hi), whether the run may write them, and the
// binding's index (for the histogram).
typedef struct { uintptr_t b; NSUInteger lo, hi; int w, idx; } auto_use;
// Level 7's judgment of one run: 1 when it needs a barrier before it,
// which is when one of its bindings overlaps bytes a run since the last
// barrier wrote (a read after a write, a write after a write), or it
// writes bytes one of them read (a write after a read), or the lists
// are full. Two reads never conflict. The run's own bindings are then
// kept for the runs after it (after a barrier they are all that is
// kept); one already kept with the same bytes is not kept twice.
static int auto_judge(const auto_use *u, int n, int64_t kernel) {
  if (hist_on < 0) { const char *e = getenv("XO_METAL_CONC_HIST"); hist_on = e && e[0] == '1'; }
  int need = auto_nw + n > AUTO_CAP || auto_nr + n > AUTO_CAP;
  if (need && hist_on) hist_add(kernel, 0, 0, 2);
  for (int i = 0; i < n && !need; i++) {
    for (int j = 0; j < auto_nw && !need; j++) {
      need = auto_w[j] == u[i].b && u[i].lo < auto_whi[j] && auto_wlo[j] < u[i].hi;
      if (need && hist_on) hist_add(kernel, auto_wk[j], u[i].idx, 0);
    }
    if (u[i].w) for (int j = 0; j < auto_nr && !need; j++) {
      need = auto_r[j] == u[i].b && u[i].lo < auto_rhi[j] && auto_rlo[j] < u[i].hi;
      if (need && hist_on) hist_add(kernel, auto_rk[j], u[i].idx, 1);
    }
  }
  if (need) { auto_nw = 0; auto_nr = 0; }
  for (int i = 0; i < n; i++) {
    int have = 0;
    if (u[i].w) {
      for (int j = 0; j < auto_nw && !have; j++) have = auto_w[j] == u[i].b && auto_wlo[j] == u[i].lo && auto_whi[j] == u[i].hi;
      if (!have) { auto_w[auto_nw] = u[i].b; auto_wk[auto_nw] = kernel; auto_wlo[auto_nw] = u[i].lo; auto_whi[auto_nw++] = u[i].hi; }
    } else {
      for (int j = 0; j < auto_nr && !have; j++) have = auto_r[j] == u[i].b && auto_rlo[j] == u[i].lo && auto_rhi[j] == u[i].hi;
      if (!have) { auto_r[auto_nr] = u[i].b; auto_rk[auto_nr] = kernel; auto_rlo[auto_nr] = u[i].lo; auto_rhi[auto_nr++] = u[i].hi; }
    }
  }
  return need;
}
// The judgment alone, for tests without a GPU: a run of count / 4
// bindings, each (a made-up buffer id, lo, hi, 1 when written); hi <= lo
// is the whole buffer. Gives 1 when xg_add would place a barrier. It
// shares the lists with real runs: call xg_auto_reset before and after.
int64_t xg_auto_judge(const int64_t *uses, int64_t count) {
  auto_use u[30];
  int n = (int)(count / 4);
  if (n > 30) n = 30;
  for (int i = 0; i < n; i++) {
    u[i].b = (uintptr_t)uses[4 * i];
    u[i].lo = 0; u[i].hi = NSUIntegerMax;
    if (uses[4 * i + 1] >= 0 && uses[4 * i + 2] > uses[4 * i + 1]) { u[i].lo = (NSUInteger)uses[4 * i + 1]; u[i].hi = (NSUInteger)uses[4 * i + 2]; }
    u[i].w = uses[4 * i + 3] != 0;
    u[i].idx = i;
  }
  return auto_judge(u, n, 0);
}
// Forgets what runs read and wrote, as a barrier or a new encoder does.
void xg_auto_reset(void) { auto_nw = 0; auto_nr = 0; }
static id<MTLComputeCommandEncoder> new_enc(id<MTLCommandBuffer> cb) {
  if (conc_on < 0) { const char *e = getenv("XO_METAL_CONC"); conc_on = e && e[0] >= '1' && e[0] <= '7' ? e[0] - '0' : 0; }
  // (a new encoder runs after the one before it: what was read and
  // written before it is settled)
  auto_nw = 0; auto_nr = 0;
  return conc_on > 0 ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
}
void xg_free_next(void) { free_next = 1; }
// (XO_METAL_CONC=2 only: the norms' marks)
void xg_free_more(void) { if (conc_on >= 2) free_next = 1; }
// (XO_METAL_CONC=3 only: the expert setup's marks)
void xg_free_more3(void) { if (conc_on >= 3) free_next = 1; }
// Sets the level for the batches begun after it (over XO_METAL_CONC).
void xg_conc_set(int64_t level) { conc_on = level < 0 ? 0 : level > 7 ? 7 : (int)level; }
// The XO_METAL_CONC level (0 when off).
int64_t xg_conc(void) { if (conc_on < 0) { const char *e = getenv("XO_METAL_CONC"); conc_on = e && e[0] >= '1' && e[0] <= '7' ? e[0] - '0' : 0; } return conc_on; }

void xg_begin(void) {
  @autoreleasepool {
    if (!ready()) return;
    batch_t0 = mach_absolute_time();
    free_next = 0;
    batch_bad = 0;
    batch_runs = 0;
    tmpl_need_barrier = 0;
    batch_prof0 = prof_head;
    if (mtl4_on && !prof_on && (!res4_dirty || mtl4_check_wired_headroom())) {
      if (@available(macOS 26.0, *)) {
        if (enc4) {
          [enc4 endEncoding];
          [cb4[slot4_cur] endCommandBuffer];
          enc4 = nil;
        }
        if (slot4_ev[slot4_cur] > 0 && ev4.signaledValue < slot4_ev[slot4_cur]) {
          if (![ev4 waitUntilSignaledValue:slot4_ev[slot4_cur] timeoutMS:60000]) {
            fail(@"mtl4 slot wait timed out");
            batch_bad = 1;
            return;
          }
        }
        [alloc4[slot4_cur] reset];
        [cb4[slot4_cur] beginCommandBufferWithAllocator:alloc4[slot4_cur]];
        enc4 = [cb4[slot4_cur] computeCommandEncoder];
        arg4_cur = 0;
        param_off4 = (size_t)slot4_cur * MTL4_PARAM_SLOT;
        if (conc_on < 0) { const char *e = getenv("XO_METAL_CONC"); conc_on = e && e[0] >= '1' && e[0] <= '7' ? e[0] - '0' : 0; }
        auto_nw = 0; auto_nr = 0;
        return;
      }
    }
    batch_cb = [queue commandBuffer];
    batch_enc = new_enc(batch_cb);
    batch_sent = [NSMutableArray array];
  }
}

// The i-th sample buffer, made on its first use (nil when it cannot be).
static id<MTLCounterSampleBuffer> prof_buf(NSUInteger i) {
  if (i >= PROF_BUFS || !prof_set) return nil;
  if (!prof_sb[i]) {
    MTLCounterSampleBufferDescriptor *sd = [MTLCounterSampleBufferDescriptor new];
    sd.counterSet = prof_set;
    sd.storageMode = MTLStorageModeShared;
    sd.sampleCount = 2 * PROF_PER;
    NSError *e = nil;
    prof_sb[i] = [dev newCounterSampleBufferWithDescriptor:sd error:&e];
    if (!prof_sb[i]) fail(e.localizedDescription);
  }
  return prof_sb[i];
}

static void prof_resolve_range(uint64_t from, uint64_t to) {
  uint64_t pos = from;
  while (pos < to) {
    NSUInteger slot = (NSUInteger)(pos % PROF_MAX);
    NSUInteger buf_idx = slot / PROF_PER;
    NSUInteger off = slot % PROF_PER;
    NSUInteger cnt = PROF_PER - off;
    if (pos + cnt > to) cnt = (NSUInteger)(to - pos);
    id<MTLCounterSampleBuffer> sb = prof_sb[buf_idx];
    NSData *d = sb ? [sb resolveCounterRange:NSMakeRange(2 * off, 2 * cnt)] : nil;
    if (d && d.length >= 2 * cnt * sizeof(MTLCounterResultTimestamp)) {
      const MTLCounterResultTimestamp *ts = d.bytes;
      for (NSUInteger i = 0; i < cnt; i++) {
        uint64_t a = ts[2 * i].timestamp, b = ts[2 * i + 1].timestamp;
        if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
        NSNumber *k = @(prof_k[(pos + i) % PROF_MAX]);
        prof_ticks[k] = @(prof_ticks[k].unsignedLongLongValue + (b - a));
        prof_cnt[k] = @(prof_cnt[k].longLongValue + 1);
      }
    }
    pos += cnt;
  }
}

static void prof_resolve_range(uint64_t from, uint64_t to);
static int64_t tmpl_record_add(int64_t kernel, const int64_t *bufs, int64_t buf_count,
                               int64_t gx, int64_t gy, int64_t group_width,
                               const uint32_t *params, int64_t count);
static int64_t tmpl_record_add_indirect(int64_t kernel, const int64_t *bufs, int64_t buf_count,
                                        int64_t indirect_buf, int64_t indirect_off,
                                        int64_t group_width, const uint32_t *params, int64_t count);
static int tmpl_recording(void);

int64_t xg_add(int64_t kernel, const int64_t *bufs, int64_t buf_count,
               int64_t gx, int64_t gy, int64_t group_width, const uint32_t *params, int64_t count) {
  if (tmpl_recording()) {
    return tmpl_record_add(kernel, bufs, buf_count, gx, gy, group_width, params, count);
  }
  @autoreleasepool {
  if (!batch_enc && !enc4) { fail(@"xg_add outside a batch"); return -1; }
  if (gx <= 0 || gy <= 0) { fail(@"invalid grid dimensions"); batch_bad = 1; return -1; }
  id<MTLComputePipelineState> p = get(kernel);
  if (!p || buf_count > 29) { fail(@"no such kernel, or more than 29 buffers"); batch_bad = 1; return -1; }
  if (enc4) {
    if (@available(macOS 26.0, *)) {
      id<MTL4ArgumentTable> a4 = arg4_ring[arg4_cur];
      arg4_cur = (arg4_cur + 1) & (MTL4_ARGS - 1);
      [enc4 setComputePipelineState:p];
      uint64_t kacc = ~0ull;
      auto_use run_u[30];
      int run_n = 0;
      if (conc_on == 7) {
        static int64_t kc_key4[256];
        static uint64_t kc_val4[256];
        int s = (int)(kernel & 255);
        if (kc_key4[s] != kernel) {
          NSNumber *ka = kaccess[@(kernel)];
          kc_val4[s] = ka ? ka.unsignedLongLongValue : ~0ull;
          kc_key4[s] = kernel;
        }
        kacc = kc_val4[s];
      }
      [lock lock];
      for (int64_t i = 0; i < buf_count; i++) {
        int64_t a = bufs[i];
        if (a <= 0) continue;
        rc_room(a);
        if (!rc_ok[a]) {
          int64_t h = target(a);
          id<MTLBuffer> b = objs[@(h)];
          if (!b) { [lock unlock]; fail(@"no such buffer"); batch_bad = 1; return -1; }
          rc_buf[a] = b;
          rc_off[a] = offs[@(h)].unsignedIntegerValue + alias_at[@(a)].unsignedIntegerValue;
          rc_ok[a] = 1;
        }
        [a4 setAddress:(rc_buf[a].gpuAddress + rc_off[a]) atIndex:(NSUInteger)i];
        if (conc_on == 7 && i < 30 && ((kacc >> 32) >> i) & 1) {
          if (run_n < 30) {
            run_u[run_n].b = (uintptr_t)(__bridge void *)rc_buf[a]; run_u[run_n].w = (kacc >> i) & 1; run_u[run_n].idx = (int)i;
            run_u[run_n].lo = 0; run_u[run_n].hi = NSUIntegerMax;
            if (i < hint_n && hint_lo[i] >= 0 && hint_hi[i] > hint_lo[i]) {
              run_u[run_n].lo = rc_off[a] + (NSUInteger)hint_lo[i];
              run_u[run_n].hi = rc_off[a] + (NSUInteger)hint_hi[i];
            }
            run_n++;
          }
        }
      }
      [lock unlock];
      if (count > 0) {
        size_t nb = (size_t)count * sizeof(uint32_t);
        size_t step = (nb + 63) & ~(size_t)63;
        size_t slot_end = ((size_t)slot4_cur + 1) * MTL4_PARAM_SLOT;
        if (param_off4 + step > slot_end) { fail(@"mtl4 param ring overflow"); batch_bad = 1; return -1; }
        memcpy(param_ptr4 + param_off4, params, nb);
        [a4 setAddress:(param_gpu4 + param_off4) atIndex:30];
        param_off4 += step;
      }
      [enc4 setArgumentTable:a4];
      NSUInteger w = p.threadExecutionWidth;
      NSUInteger h = p.maxTotalThreadsPerThreadgroup / w;
      if (gy == 1) { w = p.maxTotalThreadsPerThreadgroup; h = 1; }
      if (group_width > 0) { w = (NSUInteger)group_width; h = (NSUInteger)group_rows; }
      if (w > (NSUInteger)gx) w = (NSUInteger)gx;
      if (h > (NSUInteger)gy) h = (NSUInteger)gy;
      if (conc_on == 7) {
        int need = auto_judge(run_u, run_n, kernel);
        if (tmpl_need_barrier || need) {
          [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
          auto_barriers++;
          tmpl_need_barrier = 0;
        }
        if (auto_runs++ == 0) atexit(auto_report);
      } else if (batch_runs > 0 && (conc_on == 0 || !free_next)) {
        [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
      }
      free_next = 0;
      hint_n = 0;
      [enc4 dispatchThreads:MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, 1) threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
      batch_runs++;
      return 0;
    }
  }
  uint64_t pslot = prof_head % PROF_MAX;
  if (prof_on && (prof_head - prof_tail) < PROF_MAX && prof_buf((NSUInteger)(pslot / PROF_PER))) {
    [batch_enc endEncoding];
    MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
    pd.sampleBufferAttachments[0].sampleBuffer = prof_sb[pslot / PROF_PER];
    pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * (pslot % PROF_PER);
    pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * (pslot % PROF_PER) + 1;
    batch_enc = [batch_cb computeCommandEncoderWithDescriptor:pd];
    // XO_METAL_LABELS=1 (with the per-kernel profile, which gives every run its own encoder): the encoder is
    // labeled with the kernel's name, so a GPU trace (xctrace's Metal instruments) shows runs by kernel
    static int labels = -1;
    if (labels < 0) labels = getenv("XO_METAL_LABELS") ? 1 : 0;
    if (labels) { NSString *kn = knames[@(kernel)]; if (kn) batch_enc.label = kn; }
    prof_k[pslot] = kernel;
    prof_head++;
  }
  [batch_enc setComputePipelineState:p];
  uint64_t kacc = ~0ull;
  auto_use run_u[30];
  int run_n = 0;
  if (conc_on == 7) {
    // (a small table in front of the dictionary: a lookup a run was a
    // third of level 7's encode cost)
    static int64_t kc_key[256];
    static uint64_t kc_val[256];
    int s = (int)(kernel & 255);
    if (kc_key[s] != kernel) {
      NSNumber *ka = kaccess[@(kernel)];
      kc_val[s] = ka ? ka.unsignedLongLongValue : ~0ull;
      kc_key[s] = kernel;
    }
    kacc = kc_val[s];
  }
  [lock lock];
  for (int64_t i = 0; i < buf_count; i++) {
    int64_t a = bufs[i];
    if (a <= 0) continue;
    rc_room(a);
    if (!rc_ok[a]) {
      int64_t h = target(a);
      id<MTLBuffer> b = objs[@(h)];
      if (!b) { [lock unlock]; fail(@"no such buffer"); batch_bad = 1; return -1; }
      rc_buf[a] = b;
      rc_off[a] = offs[@(h)].unsignedIntegerValue + alias_at[@(a)].unsignedIntegerValue;
      rc_ok[a] = 1;
    }
    [batch_enc setBuffer:rc_buf[a] offset:rc_off[a] atIndex:(NSUInteger)i];
    if (conc_on == 7 && i < 30 && ((kacc >> 32) >> i) & 1) {
      if (run_n < 30) {
        run_u[run_n].b = (uintptr_t)(__bridge void *)rc_buf[a]; run_u[run_n].w = (kacc >> i) & 1; run_u[run_n].idx = (int)i;
        run_u[run_n].lo = 0; run_u[run_n].hi = NSUIntegerMax;
        if (i < hint_n && hint_lo[i] >= 0 && hint_hi[i] > hint_lo[i]) {
          run_u[run_n].lo = rc_off[a] + (NSUInteger)hint_lo[i];
          run_u[run_n].hi = rc_off[a] + (NSUInteger)hint_hi[i];
        }
        run_n++;
      }
    }
  }
  [lock unlock];
  if (count > 0) [batch_enc setBytes:params length:(NSUInteger)count * sizeof(uint32_t) atIndex:30];
  NSUInteger w = p.threadExecutionWidth;
  NSUInteger h = p.maxTotalThreadsPerThreadgroup / w;
  if (gy == 1) { w = p.maxTotalThreadsPerThreadgroup; h = 1; }
  if (group_width > 0) { w = (NSUInteger)group_width; h = (NSUInteger)group_rows; }
  if (w > (NSUInteger)gx) w = (NSUInteger)gx;
  if (h > (NSUInteger)gy) h = (NSUInteger)gy;
  if (conc_on == 7) {
    if (auto_judge(run_u, run_n, kernel)) {
      [batch_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      auto_barriers++;
    }
    if (auto_runs++ == 0) atexit(auto_report);
  } else if (conc_on > 0 && !free_next) [batch_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  free_next = 0;
  hint_n = 0;
  // XO_METAL_SKIP=name,name (task #1051): a measurement of a kernel's wall ceiling, not for output: the runs of these kernels are
  // not dispatched, so the results are wrong and the time is the batch's without them.
  static NSSet<NSString *> *skip_set; static int skip_init;
  if (!skip_init) {
    skip_init = 1;
    const char *e = getenv("XO_METAL_SKIP");
    if (e && e[0]) skip_set = [NSSet setWithArray:[@(e) componentsSeparatedByString:@","]];
  }
  if (skip_set && [skip_set containsObject:(knames[@(kernel)] ?: @"")]) { batch_runs++; return 0; }
  [batch_enc dispatchThreads:MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, 1) threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
  batch_runs++;
  // the first part goes after 4 runs, so the GPU starts at once
  if (batch_chunk > 0 && (batch_runs % batch_chunk == 0 || batch_runs == 4)) {
    [batch_enc endEncoding];
    [batch_cb commit];
    [batch_sent addObject:batch_cb];
    batch_cb = [queue commandBuffer];
    batch_enc = new_enc(batch_cb);
  }
  return 0;
  }
}

int64_t xg_add_indirect(int64_t kernel, const int64_t *bufs, int64_t buf_count,
                        int64_t indirect_buf, int64_t indirect_off,
                        int64_t group_width, const uint32_t *params, int64_t count) {
  if (tmpl_recording()) {
    return tmpl_record_add_indirect(kernel, bufs, buf_count, indirect_buf, indirect_off, group_width, params, count);
  }
  @autoreleasepool {
  if (!batch_enc && !enc4) { fail(@"xg_add_indirect outside a batch"); return -1; }
  if (indirect_buf <= 0 || indirect_off < 0 || (indirect_off & 3) != 0) {
    fail(@"xg_add_indirect: invalid indirect buffer or offset (must be >= 0 and 4-byte aligned)");
    batch_bad = 1;
    return -1;
  }
  id<MTLComputePipelineState> p = get(kernel);
  if (!p || buf_count < 0 || buf_count > 29) {
    fail(@"no such kernel, or more than 29 buffers");
    batch_bad = 1;
    return -1;
  }
  if (enc4) {
    if (@available(macOS 26.0, *)) {
      id<MTL4ArgumentTable> a4 = arg4_ring[arg4_cur];
      arg4_cur = (arg4_cur + 1) & (MTL4_ARGS - 1);
      [enc4 setComputePipelineState:p];
      uint64_t kacc = ~0ull;
      auto_use run_u[31];
      int run_n = 0;
      if (conc_on == 7) {
        static int64_t kc_key4i[256];
        static uint64_t kc_val4i[256];
        int s = (int)(kernel & 255);
        if (kc_key4i[s] != kernel) {
          NSNumber *ka = kaccess[@(kernel)];
          kc_val4i[s] = ka ? ka.unsignedLongLongValue : ~0ull;
          kc_key4i[s] = kernel;
        }
        kacc = kc_val4i[s];
      }
      id<MTLBuffer> ibuf = nil;
      NSUInteger ioff = 0;
      [lock lock];
      for (int64_t i = 0; i < buf_count; i++) {
        int64_t a = bufs[i];
        if (a <= 0) continue;
        rc_room(a);
        if (!rc_ok[a]) {
          int64_t h = target(a);
          id<MTLBuffer> b = objs[@(h)];
          if (!b) { [lock unlock]; fail(@"no such buffer"); batch_bad = 1; return -1; }
          rc_buf[a] = b;
          rc_off[a] = offs[@(h)].unsignedIntegerValue + alias_at[@(a)].unsignedIntegerValue;
          rc_ok[a] = 1;
        }
        [a4 setAddress:(rc_buf[a].gpuAddress + rc_off[a]) atIndex:(NSUInteger)i];
        if (conc_on == 7 && i < 30 && ((kacc >> 32) >> i) & 1) {
          if (run_n < 30) {
            run_u[run_n].b = (uintptr_t)(__bridge void *)rc_buf[a];
            run_u[run_n].w = (kacc >> i) & 1;
            run_u[run_n].idx = (int)i;
            run_u[run_n].lo = 0;
            run_u[run_n].hi = NSUIntegerMax;
            if (i < hint_n && hint_lo[i] >= 0 && hint_hi[i] > hint_lo[i]) {
              run_u[run_n].lo = rc_off[a] + (NSUInteger)hint_lo[i];
              run_u[run_n].hi = rc_off[a] + (NSUInteger)hint_hi[i];
            }
            run_n++;
          }
        }
      }
      rc_room(indirect_buf);
      if (!rc_ok[indirect_buf]) {
        int64_t ih = target(indirect_buf);
        id<MTLBuffer> ib = objs[@(ih)];
        if (!ib) { [lock unlock]; fail(@"xg_add_indirect: no such indirect buffer"); batch_bad = 1; return -1; }
        rc_buf[indirect_buf] = ib;
        rc_off[indirect_buf] = offs[@(ih)].unsignedIntegerValue + alias_at[@(indirect_buf)].unsignedIntegerValue;
        rc_ok[indirect_buf] = 1;
      }
      ibuf = rc_buf[indirect_buf];
      ioff = rc_off[indirect_buf] + (NSUInteger)indirect_off;
      [lock unlock];
      if (ioff > ibuf.length || ibuf.length - ioff < 12) {
        fail(@"xg_add_indirect: indirect buffer out of bounds");
        batch_bad = 1;
        return -1;
      }
      hint_n = 0;
      if (conc_on == 7 && run_n < 31) {
        run_u[run_n].b = (uintptr_t)(__bridge void *)ibuf;
        run_u[run_n].w = 0; run_u[run_n].idx = 30;
        run_u[run_n].lo = ioff; run_u[run_n].hi = ioff + 12;
        run_n++;
      }
      if (count > 0) {
        size_t nb = (size_t)count * sizeof(uint32_t);
        size_t step = (nb + 63) & ~(size_t)63;
        size_t slot_end = ((size_t)slot4_cur + 1) * MTL4_PARAM_SLOT;
        if (param_off4 + step > slot_end) { fail(@"mtl4 param ring overflow"); batch_bad = 1; return -1; }
        memcpy(param_ptr4 + param_off4, params, nb);
        [a4 setAddress:(param_gpu4 + param_off4) atIndex:30];
        param_off4 += step;
      }
      [enc4 setArgumentTable:a4];
      NSUInteger w = group_width > 0 ? (NSUInteger)group_width : p.threadExecutionWidth;
      NSUInteger h = group_width > 0 ? (NSUInteger)group_rows : 1;
      if (w > p.maxTotalThreadsPerThreadgroup) w = p.maxTotalThreadsPerThreadgroup;
      if (w * h > p.maxTotalThreadsPerThreadgroup) h = p.maxTotalThreadsPerThreadgroup / w;
      if (h < 1) h = 1;
      if (conc_on == 7) {
        int need = auto_judge(run_u, run_n, kernel);
        if (tmpl_need_barrier || need) {
          [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
          auto_barriers++;
          tmpl_need_barrier = 0;
        }
        if (auto_runs++ == 0) atexit(auto_report);
      } else if (batch_runs > 0 && (conc_on == 0 || !free_next)) {
        [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
      }
      free_next = 0;
      hint_n = 0;
      [enc4 dispatchThreadgroupsWithIndirectBuffer:(ibuf.gpuAddress + ioff) threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
      batch_runs++;
      return 0;
    }
  }
  uint64_t pslot = prof_head % PROF_MAX;
  if (prof_on && (prof_head - prof_tail) < PROF_MAX && prof_buf((NSUInteger)(pslot / PROF_PER))) {
    [batch_enc endEncoding];
    MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
    pd.sampleBufferAttachments[0].sampleBuffer = prof_sb[pslot / PROF_PER];
    pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * (pslot % PROF_PER);
    pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * (pslot % PROF_PER) + 1;
    batch_enc = [batch_cb computeCommandEncoderWithDescriptor:pd];
    static int labels = -1;
    if (labels < 0) labels = getenv("XO_METAL_LABELS") ? 1 : 0;
    if (labels) { NSString *kn = knames[@(kernel)]; if (kn) batch_enc.label = kn; }
    prof_k[pslot] = kernel;
    prof_head++;
  }
  [batch_enc setComputePipelineState:p];
  uint64_t kacc = ~0ull;
  auto_use run_u[31];
  int run_n = 0;
  if (conc_on == 7) {
    static int64_t kc_key[256];
    static uint64_t kc_val[256];
    int s = (int)(kernel & 255);
    if (kc_key[s] != kernel) {
      NSNumber *ka = kaccess[@(kernel)];
      kc_val[s] = ka ? ka.unsignedLongLongValue : ~0ull;
      kc_key[s] = kernel;
    }
    kacc = kc_val[s];
  }
  id<MTLBuffer> ibuf = nil;
  NSUInteger ioff = 0;
  [lock lock];
  for (int64_t i = 0; i < buf_count; i++) {
    int64_t a = bufs[i];
    if (a <= 0) continue;
    rc_room(a);
    if (!rc_ok[a]) {
      int64_t h = target(a);
      id<MTLBuffer> b = objs[@(h)];
      if (!b) { [lock unlock]; fail(@"no such buffer"); batch_bad = 1; return -1; }
      rc_buf[a] = b;
      rc_off[a] = offs[@(h)].unsignedIntegerValue + alias_at[@(a)].unsignedIntegerValue;
      rc_ok[a] = 1;
    }
    [batch_enc setBuffer:rc_buf[a] offset:rc_off[a] atIndex:(NSUInteger)i];
    if (conc_on == 7 && i < 30 && ((kacc >> 32) >> i) & 1) {
      if (run_n < 30) {
        run_u[run_n].b = (uintptr_t)(__bridge void *)rc_buf[a];
        run_u[run_n].w = (kacc >> i) & 1;
        run_u[run_n].idx = (int)i;
        run_u[run_n].lo = 0;
        run_u[run_n].hi = NSUIntegerMax;
        if (i < hint_n && hint_lo[i] >= 0 && hint_hi[i] > hint_lo[i]) {
          run_u[run_n].lo = rc_off[a] + (NSUInteger)hint_lo[i];
          run_u[run_n].hi = rc_off[a] + (NSUInteger)hint_hi[i];
        }
        run_n++;
      }
    }
  }
  rc_room(indirect_buf);
  if (!rc_ok[indirect_buf]) {
    int64_t ih = target(indirect_buf);
    id<MTLBuffer> ib = objs[@(ih)];
    if (!ib) { [lock unlock]; fail(@"xg_add_indirect: no such indirect buffer"); batch_bad = 1; return -1; }
    rc_buf[indirect_buf] = ib;
    rc_off[indirect_buf] = offs[@(ih)].unsignedIntegerValue + alias_at[@(indirect_buf)].unsignedIntegerValue;
    rc_ok[indirect_buf] = 1;
  }
  ibuf = rc_buf[indirect_buf];
  ioff = rc_off[indirect_buf] + (NSUInteger)indirect_off;
  [lock unlock];
  if (!ibuf || ioff > ibuf.length || ibuf.length - ioff < 12) {
    fail(@"xg_add_indirect: indirect buffer too small for 12-byte dispatch arguments");
    batch_bad = 1;
    return -1;
  }
  if (conc_on == 7 && run_n < 31) {
    run_u[run_n].b = (uintptr_t)(__bridge void *)ibuf;
    run_u[run_n].w = 0;
    run_u[run_n].idx = 30;
    run_u[run_n].lo = ioff;
    run_u[run_n].hi = ioff + 12;
    run_n++;
  }
  if (count > 0) [batch_enc setBytes:params length:(NSUInteger)count * sizeof(uint32_t) atIndex:30];
  NSUInteger w = group_width > 0 ? (NSUInteger)group_width : p.threadExecutionWidth;
  NSUInteger h = group_width > 0 ? (NSUInteger)group_rows : 1;
  if (w > p.maxTotalThreadsPerThreadgroup) w = p.maxTotalThreadsPerThreadgroup;
  if (w * h > p.maxTotalThreadsPerThreadgroup) h = p.maxTotalThreadsPerThreadgroup / w;
  if (h < 1) h = 1;
  if (conc_on == 7) {
    if (auto_judge(run_u, run_n, kernel)) {
      [batch_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      auto_barriers++;
    }
    if (auto_runs++ == 0) atexit(auto_report);
  } else if (conc_on > 0 && !free_next) {
    [batch_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  free_next = 0;
  hint_n = 0;
  static NSSet<NSString *> *skip_set_ind; static int skip_init_ind;
  if (!skip_init_ind) {
    skip_init_ind = 1;
    const char *e = getenv("XO_METAL_SKIP");
    if (e && e[0]) skip_set_ind = [NSSet setWithArray:[@(e) componentsSeparatedByString:@","]];
  }
  if (skip_set_ind && [skip_set_ind containsObject:(knames[@(kernel)] ?: @"")]) { batch_runs++; return 0; }
  [batch_enc dispatchThreadgroupsWithIndirectBuffer:ibuf
                               indirectBufferOffset:ioff
                              threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
  batch_runs++;
  if (batch_chunk > 0 && (batch_runs % batch_chunk == 0 || batch_runs == 4)) {
    [batch_enc endEncoding];
    [batch_cb commit];
    [batch_sent addObject:batch_cb];
    batch_cb = [queue commandBuffer];
    batch_enc = new_enc(batch_cb);
  }
  return 0;
  }
}

// XO_METAL_CBLOG=1 (task #1051): after each batch's wait, one stderr line: the parts (command buffers), the
// GPU busy time (the union of the parts' start to end), the gaps between parts, the gap before the batch's
// first part since the last batch's end, the batch's span, and (xg_commit) the encode and wait microseconds.
static CFTimeInterval cblog_last_end;
static int64_t cblog_wait_prev;
static void cblog(NSArray<id<MTLCommandBuffer>> *parts, const char *kind, int64_t enc_us, int64_t wait_us) {
  static int on = -1;
  if (on < 0) { const char *e = getenv("XO_METAL_CBLOG"); on = e && e[0] == '1'; }
  if (!on || parts.count == 0) return;
  CFTimeInterval prev = 0, busy = 0, gaps = 0;
  int first = 1;
  for (id<MTLCommandBuffer> c in parts) {
    CFTimeInterval a = c.GPUStartTime, b = c.GPUEndTime;
    if (first) { prev = a; first = 0; }
    if (a > prev) gaps += a - prev;
    CFTimeInterval s0 = a > prev ? a : prev;
    if (b > s0) busy += b - s0;
    if (b > prev) prev = b;
  }
  CFTimeInterval lead = cblog_last_end > 0 ? parts[0].GPUStartTime - cblog_last_end : 0;
  fprintf(stderr, "CBLOG %s parts=%lu busy_us=%lld gaps_us=%lld lead_gap_us=%lld span_us=%lld enc_us=%lld wait_us=%lld\n",
          kind, (unsigned long)parts.count, (long long)(busy * 1e6), (long long)(gaps * 1e6), (long long)(lead * 1e6),
          (long long)((prev - parts[0].GPUStartTime) * 1e6), (long long)enc_us, (long long)wait_us);
  cblog_last_end = prev;
}

// Batches committed and not yet waited for, oldest first: each is its
// parts (command buffers) in order. A token's batch can be handed over
// before the one before it has finished (the queue runs them in order),
// so the GPU never waits for the calling thread between tokens.
static NSMutableArray<NSArray<id<MTLCommandBuffer>> *> *flying;

int64_t xg_commit_async(void) {
  @autoreleasepool {
    if (enc4) {
      if (@available(macOS 26.0, *)) {
        [enc4 endEncoding];
        [cb4[slot4_cur] endCommandBuffer];
        if (res4_dirty) { [res4 commit]; res4_dirty = 0; }
        id<MTL4CommandBuffer> cbs[1] = { cb4[slot4_cur] };
        [queue4 commit:cbs count:1];
        uint64_t v = ++ev4_val;
        [queue4 signalEvent:ev4 value:v];
        slot4_ev[slot4_cur] = v;
        if (flying4_tail - flying4_head >= 64) {
          uint64_t oldv = flying4_ev[flying4_head & 63];
          flying4_head++;
          if (![ev4 waitUntilSignaledValue:oldv timeoutMS:60000]) {
            fail(@"mtl4 flying ring wait timed out");
            batch_bad = 1;
          }
        }
        flying4_ev[flying4_tail & 63] = v;
        flying4_tail++;
        slot4_cur = (slot4_cur + 1) & (MTL4_RING - 1);
        enc4 = nil;
        return batch_bad ? -1 : 0;
      }
    }
    if (!batch_enc) { fail(@"xg_commit_async outside a batch"); return -1; }
    [batch_enc endEncoding];
    [batch_cb commit];
    [batch_sent addObject:batch_cb];
    if (!flying) flying = [NSMutableArray array];
    if (!flying_prof) flying_prof = [NSMutableArray array];
    [flying addObject:[batch_sent copy]];
    [flying_prof addObject:@[@(prof_on ? (uint64_t)batch_prof0 : 0ULL), @(prof_on ? (uint64_t)prof_head : 0ULL), @(prof_epoch)]];
    batch_enc = nil;
    batch_cb = nil;
    batch_sent = nil;
    return batch_bad ? -1 : 0;
  }
}

// Waits for the oldest batch xg_commit_async handed over: its
// microseconds on the GPU, -1 on failure or when there is none.
int64_t xg_wait(void) {
  @autoreleasepool {
    if (mtl4_on && flying4_head < flying4_tail) {
      uint64_t v = flying4_ev[flying4_head & 63];
      flying4_head++;
      uint64_t c0 = mach_absolute_time();
      if (![ev4 waitUntilSignaledValue:v timeoutMS:60000]) {
        fail(@"mtl4 xg_wait timed out");
        return -1;
      }
      mach_timebase_info_data_t tb;
      mach_timebase_info(&tb);
      last_gpu_us = (int64_t)((mach_absolute_time() - c0) * tb.numer / tb.denom / 1000);
      return last_gpu_us;
    }
    if (flying.count == 0) { fail(@"xg_wait with no batch in flight"); return -1; }
    NSArray<id<MTLCommandBuffer>> *parts = flying[0];
    [flying removeObjectAtIndex:0];
    NSArray<NSNumber *> *pinfo = flying_prof.count > 0 ? flying_prof[0] : nil;
    if (flying_prof.count > 0) [flying_prof removeObjectAtIndex:0];
    id<MTLCommandBuffer> last = parts.lastObject;
    [last waitUntilCompleted];
    NSError *e = nil;
    for (id<MTLCommandBuffer> c in parts) {
      if (c.error && !e) e = c.error;
    }
    if (pinfo) {
      uint64_t p0 = pinfo[0].unsignedLongLongValue;
      uint64_t p1 = pinfo[1].unsignedLongLongValue;
      uint64_t ep = pinfo[2].unsignedLongLongValue;
      if (prof_on && ep == prof_epoch) {
        if (!e && p1 > p0) prof_resolve_range(p0, p1);
        if (p1 > prof_tail) prof_tail = p1;
      }
    }
    if (e) { fail(e.localizedDescription); return -1; }
    last_gpu_us = (int64_t)((last.GPUEndTime - parts[0].GPUStartTime) * 1e6);
    cblog(parts, "async", 0, 0);
    return last_gpu_us;
  }
}

// The oldest batch in flight is no longer waited for (it still runs,
// and before anything handed over after it).
void xg_forget(void) {
  @autoreleasepool {
    if (mtl4_on && flying4_head < flying4_tail) {
      flying4_head++;
      return;
    }
    if (flying.count > 0) [flying removeObjectAtIndex:0];
    if (flying_prof.count > 0) {
      NSArray<NSNumber *> *pinfo = flying_prof[0];
      [flying_prof removeObjectAtIndex:0];
      uint64_t p1 = pinfo[1].unsignedLongLongValue;
      uint64_t ep = pinfo[2].unsignedLongLongValue;
      if (prof_on && ep == prof_epoch && p1 > prof_tail) prof_tail = p1;
    }
  }
}

// (task #987: the microseconds of every xg_commit batch from xg_begin to the wait's return, and of the part
// from the commit to the wait's return)
static int64_t batch_us_all, wait_us_all;
int64_t xg_batch_us(void) { return batch_us_all; }
void xg_qos(int64_t cls) {
  pthread_set_qos_class_self_np(cls == 1 ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_USER_INITIATED, 0);
}
int64_t xg_wait_us(void) { return wait_us_all; }
int64_t xg_commit(void) {
  @autoreleasepool {
    if (enc4) {
      if (@available(macOS 26.0, *)) {
        [enc4 endEncoding];
        [cb4[slot4_cur] endCommandBuffer];
        warm_inplace();
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        last_encode_us = (int64_t)((mach_absolute_time() - batch_t0) * tb.numer / tb.denom / 1000);
        uint64_t c0 = mach_absolute_time();
        if (res4_dirty) { [res4 commit]; res4_dirty = 0; }
        id<MTL4CommandBuffer> cbs[1] = { cb4[slot4_cur] };
        [queue4 commit:cbs count:1];
        uint64_t v = ++ev4_val;
        [queue4 signalEvent:ev4 value:v];
        if (mtl4_spin) {
          for (int sp = 0; sp < 8000 && ev4.signaledValue < v; sp++) {
            __builtin_arm_yield();
          }
        }
        if (ev4.signaledValue < v) {
          BOOL ok = [ev4 waitUntilSignaledValue:v timeoutMS:60000];
          if (!ok && ev4.signaledValue < v) {
            fail([NSString stringWithFormat:@"mtl4 xg_commit timed out (sig=%llu want=%llu)", (unsigned long long)ev4.signaledValue, (unsigned long long)v]);
            batch_bad = 1;
          }
        }
        slot4_ev[slot4_cur] = v;
        slot4_cur = (slot4_cur + 1) & (MTL4_RING - 1);
        enc4 = nil;
        uint64_t c1 = mach_absolute_time();
        int64_t wus = (int64_t)((c1 - c0) * tb.numer / tb.denom / 1000);
        int64_t bus = (int64_t)((c1 - batch_t0) * tb.numer / tb.denom / 1000);
        wait_us_all += wus;
        batch_us_all += bus;
        last_gpu_us = wus;
        return batch_bad ? -1 : bus;
      }
    }
    if (!batch_enc) { fail(@"xg_commit outside a batch"); return -1; }
    [batch_enc endEncoding];
    warm_inplace();
    {
      mach_timebase_info_data_t tb0;
      mach_timebase_info(&tb0);
      last_encode_us = (int64_t)((mach_absolute_time() - batch_t0) * tb0.numer / tb0.denom / 1000);
    }
    uint64_t c0 = mach_absolute_time();
    [batch_cb commit];
    if (batch_spin) {
      // a probe: watch the status in place of sleeping until woken
      while (batch_cb.status < MTLCommandBufferStatusCompleted) {}
    }
    [batch_cb waitUntilCompleted];
    {
      mach_timebase_info_data_t tb1;
      mach_timebase_info(&tb1);
      uint64_t c1 = mach_absolute_time();
      wait_us_all += (int64_t)((c1 - c0) * tb1.numer / tb1.denom / 1000);
      batch_us_all += (int64_t)((c1 - batch_t0) * tb1.numer / tb1.denom / 1000);
    }
    CFTimeInterval g0 = batch_sent.count > 0 ? batch_sent[0].GPUStartTime : batch_cb.GPUStartTime;
    last_gpu_us = (int64_t)((batch_cb.GPUEndTime - g0) * 1e6);
    {
      NSMutableArray<id<MTLCommandBuffer>> *all = [NSMutableArray arrayWithArray:batch_sent ? batch_sent : @[]];
      [all addObject:batch_cb];
      cblog(all, "sync", last_encode_us, wait_us_all - cblog_wait_prev);
      cblog_wait_prev = wait_us_all;
    }
    if (prof_on && prof_head > batch_prof0) {
      prof_resolve_range(batch_prof0, prof_head);
      if (batch_prof0 == prof_tail) prof_tail = prof_head;
    }
    NSError *e = batch_cb.error;
    for (id<MTLCommandBuffer> c in batch_sent) {
      if (c.error && !e) e = c.error;
    }
    batch_sent = nil;
    batch_enc = nil;
    batch_cb = nil;
    if (e) { fail(e.localizedDescription); return -1; }
    if (batch_bad) return -1;
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    return (int64_t)((mach_absolute_time() - batch_t0) * tb.numer / tb.denom / 1000);
  }
}

xg_bytes xg_read_at(int64_t buffer, int64_t offset, int64_t n) {
  @autoreleasepool {
    xg_bytes out = {0, 0};
    NSUInteger base = 0;
    id<MTLBuffer> b = get_off(buffer, &base);
    if (!b || offset < 0 || n < 0 || base > b.length ||
        (NSUInteger)offset > b.length - base ||
        (NSUInteger)n > (b.length - base) - (NSUInteger)offset) {
      fail(@"read outside a buffer");
      return out;
    }
    out.p = (const char *)b.contents + base + offset;
    out.n = n;
    return out;
  }
}

void xg_write_at(int64_t buffer, int64_t offset, const unsigned char *data, int64_t n) {
  @autoreleasepool {
    NSUInteger base = 0;
    id<MTLBuffer> b = get_off(buffer, &base);
    if (!b || !data || offset < 0 || n <= 0 || base > b.length ||
        (NSUInteger)offset > b.length - base ||
        (NSUInteger)n > (b.length - base) - (NSUInteger)offset) return;
    memcpy((char *)b.contents + base + offset, data, (size_t)n);
  }
}

// File ranges read straight into a buffer's memory, several at once
// (qwen.xo's pool of experts: a mapped file's pages read through a
// buffer made over them come by page faults, 0.7 GB a second, and stay
// wired; these are ordinary reads into memory that is the process's
// own). xg_fread_add queues a read, xg_fread_run makes the queued ones
// on the system's threads: 0, or -1 when a read or a queued range failed.
typedef struct { void *dst; int fd; off_t off; size_t n; } fread_job;
static fread_job *fr_jobs;
static size_t fr_n, fr_cap;
static int fr_bad;
// (not 0: the reads go through the OS file cache, xg_fread_cached)
static _Atomic int fr_cached;
static pthread_mutex_t fr_mu = PTHREAD_MUTEX_INITIALIZER;
static NSMutableDictionary *fr_fds;
// A line on standard error (a server's progress where the caller has no
// stream to write to).
void xg_note(const char *text) { if (text) fprintf(stderr, "%s\n", text); }
int64_t xg_max_buffer(void) { if (!ready()) return 0; return (int64_t)dev.maxBufferLength; }
// One range read whole, past the file cache. F_NOCACHE keeps a read out of the cache only when the file offset,
// the length and the memory are all page aligned; an unaligned read (every expert's: its tensor starts where the
// file's header ends) left about 40% of its bytes in the cache, measured, and a run's reads filled the free
// memory until the GPU's weights were no longer kept resident (knowledgebase/gotchas/gpu-weights-not-resident.md).
// So an unaligned range is read as the page aligned span around it into an aligned buffer, 8 MB at a time, and
// copied; an aligned one goes straight to its place.
static _Atomic int64_t fr_unaligned;
int64_t xg_fread_unaligned(void) { return fr_unaligned; }
void xg_fread_cached(int64_t on) {
  fr_cached = on != 0;
  pthread_mutex_lock(&fr_mu);
  for (NSString *k in fr_fds) fcntl(((NSNumber *)fr_fds[k]).intValue, F_NOCACHE, fr_cached ? 0 : 1);
  pthread_mutex_unlock(&fr_mu);
}
// Fast 4-slot C path->fd cache + 262,144-slot direct-mapped C hot-row cache (69 MB) for 264-byte Engram rows.
#define FR_FAST_MAX 4
static char fr_fast_paths[FR_FAST_MAX][512];
static int fr_fast_fds[FR_FAST_MAX];
static int fr_fast_n = 0;

#define EG_CACHE_BITS 18
#define EG_CACHE_SLOTS (1u << EG_CACHE_BITS)
#define EG_CACHE_MASK (EG_CACHE_SLOTS - 1u)
#define EG_ROW_BYTES 264u
typedef struct {
  uint64_t tag;
  unsigned char data[EG_ROW_BYTES];
} eg_cache_slot;
static eg_cache_slot *eg_cache = NULL;

static inline uint32_t eg_slot_idx(uint64_t tag) {
  uint64_t h = tag * 0x9e3779b97f4a7c15ULL;
  return (uint32_t)((h >> (64 - EG_CACHE_BITS)) & EG_CACHE_MASK);
}

void xg_fread_close_all(void) {
  pthread_mutex_lock(&fr_mu);
  if (fr_fds) {
    for (NSString *k in fr_fds) {
      int fd = ((NSNumber *)fr_fds[k]).intValue;
      if (fd >= 0) close(fd);
    }
    [fr_fds removeAllObjects];
  }
  fr_fast_n = 0;
  if (eg_cache) memset(eg_cache, 0, EG_CACHE_SLOTS * sizeof(eg_cache_slot));
  pthread_mutex_unlock(&fr_mu);
}
struct xg_win xg_contents(int64_t buffer) {
  @autoreleasepool {
    struct xg_win w = {0, 0};
    NSUInteger base = 0;
    id<MTLBuffer> b = get_off(buffer, &base);
    if (b && base <= b.length) {
      w.p = (char *)b.contents + base;
      w.n = (int64_t)(b.length - base);
    }
    return w;
  }
}
int64_t xg_now_us(void) {
  mach_timebase_info_data_t tb;
  mach_timebase_info(&tb);
  return (int64_t)(mach_absolute_time() * tb.numer / tb.denom / 1000);
}
static inline void fr_note(const void *mem, size_t len, off_t off) {
  if (((uintptr_t)mem % 16384) != 0 || (len % 16384) != 0 || ((size_t)off % 16384) != 0) fr_unaligned++;
}
static int fr_read(int fd, char *dst, size_t n, off_t off) {
  const size_t PG = 16384, CH = (size_t)8 << 20;
  size_t done = 0;
  if (fr_cached) {
    // (through the file cache: the range as it is, a copy from the cache where it is held)
    while (done < n) {
      ssize_t r = pread(fd, dst + done, n - done, off + (off_t)done);
      if (r <= 0) return -1;
      done += (size_t)r;
    }
    return 0;
  }
  if (n <= 512 || (((uintptr_t)dst % PG) == 0 && ((size_t)off % PG) == 0 && (n % PG) == 0)) {
    while (done < n) {
      fr_note(dst + done, n - done, off + (off_t)done);
      ssize_t r = pread(fd, dst + done, n - done, off + (off_t)done);
      if (r <= 0) return -1;
      done += (size_t)r;
    }
    return 0;
  }
  size_t cap = ((n + 2 * PG - 1) / PG) * PG;
  if (cap > CH) cap = CH;
  void *mem = NULL;
  if (posix_memalign(&mem, PG, cap) != 0) return -1;
  char *buf = (char *)mem;
  int ok = 1;
  while (done < n) {
    off_t at = off + (off_t)done;
    off_t a = at - (off_t)((size_t)at % PG);
    size_t skip = (size_t)(at - a);
    size_t want = n - done + skip;
    if (want > cap) want = cap;
    size_t span = ((want + PG - 1) / PG) * PG;
    fr_note(buf, span, a);
    ssize_t r = pread(fd, buf, span, a);
    if (r <= (ssize_t)skip) { ok = 0; break; }
    size_t got = (size_t)r - skip;
    if (got > n - done) got = n - done;
    memcpy(dst + done, buf + skip, got);
    done += got;
  }
  free(mem);
  return ok ? 0 : -1;
}
void xg_fread_add(int64_t buffer, int64_t at, const char *path, int64_t file_off, int64_t n) {
  NSUInteger base = 0;
  id<MTLBuffer> b = get_off(buffer, &base);
  if (!b || !path || at < 0 || n <= 0 || base > b.length ||
      (NSUInteger)at > b.length - base ||
      (NSUInteger)n > (b.length - base) - (NSUInteger)at) {
    fr_bad = 1;
    return;
  }
  int fd = -1;
  for (int fi = 0; fi < fr_fast_n; fi++) {
    if (strcmp(fr_fast_paths[fi], path) == 0) { fd = fr_fast_fds[fi]; break; }
  }
  if (fd < 0) {
    NSString *key = [NSString stringWithUTF8String:path];
    if (!key) { fr_bad = 1; return; }
    pthread_mutex_lock(&fr_mu);
    if (!fr_fds) fr_fds = [NSMutableDictionary dictionary];
    NSNumber *have = fr_fds[key];
    if (have) {
      fd = have.intValue;
    } else {
      fd = open(path, O_RDONLY);
      if (fd < 0) { pthread_mutex_unlock(&fr_mu); fr_bad = 1; return; }
      // Keep OS page cache enabled for small random Engram row reads (n <= 512); F_NOCACHE only for bulk weight loads.
      if (!fr_cached && n > 512) fcntl(fd, F_NOCACHE, 1);
      fr_fds[key] = @(fd);
    }
    if (fr_fast_n < FR_FAST_MAX && strlen(path) < sizeof(fr_fast_paths[0])) {
      strcpy(fr_fast_paths[fr_fast_n], path);
      fr_fast_fds[fr_fast_n] = fd;
      fr_fast_n++;
    }
    pthread_mutex_unlock(&fr_mu);
  }
  char *dst = (char *)b.contents + base + at;
  if ((size_t)n == EG_ROW_BYTES || (size_t)n == 72u || (size_t)n == 136u) {
    if (!eg_cache) {
      eg_cache = (eg_cache_slot *)calloc(EG_CACHE_SLOTS, sizeof(eg_cache_slot));
    }
    if (eg_cache) {
      uint64_t tag = (((uint64_t)(uint32_t)fd + 1ULL) << 44) | ((uint64_t)file_off & ((1ULL << 44) - 1ULL));
      uint32_t slot = eg_slot_idx(tag);
      if (eg_cache[slot].tag == tag) {
        memcpy(dst, eg_cache[slot].data, (size_t)n);
        return;
      }
    }
  }
  if (fr_n == fr_cap) {
    fr_cap = fr_cap ? fr_cap * 2 : 256;
    fr_jobs = realloc(fr_jobs, fr_cap * sizeof(fread_job));
  }
  fr_jobs[fr_n++] = (fread_job){dst, fd, (off_t)file_off, (size_t)n};
}
// The microseconds xg_fread_run has taken in all, and the bytes it has read.
static int64_t fr_us, fr_bytes;
int64_t xg_fread_us(void) { return fr_us; }
int64_t xg_fread_bytes(void) { return fr_bytes; }
int64_t xg_fread_run(void) {
  size_t n = fr_n;
  fr_n = 0;
  uint64_t fr_t0 = mach_absolute_time();
  for (size_t i = 0; i < n; i++) fr_bytes += (int64_t)fr_jobs[i].n;
  __block int bad = fr_bad;
  fr_bad = 0;
  if (n == 0) return bad ? -1 : 0;
  fread_job *jobs = fr_jobs;
  dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
    if (fr_read(jobs[i].fd, (char *)jobs[i].dst, jobs[i].n, jobs[i].off) != 0) bad = 1;
  });
  if (!bad && eg_cache) {
    for (size_t i = 0; i < n; i++) {
      if (jobs[i].n == EG_ROW_BYTES || jobs[i].n == 72u || jobs[i].n == 136u) {
        uint64_t tag = (((uint64_t)(uint32_t)jobs[i].fd + 1ULL) << 44) | ((uint64_t)jobs[i].off & ((1ULL << 44) - 1ULL));
        uint32_t slot = eg_slot_idx(tag);
        eg_cache[slot].tag = tag;
        memcpy(eg_cache[slot].data, jobs[i].dst, jobs[i].n);
      }
    }
  }
  {
    mach_timebase_info_data_t tb1;
    mach_timebase_info(&tb1);
    fr_us += (int64_t)((mach_absolute_time() - fr_t0) * tb1.numer / tb1.denom / 1000);
  }
  return bad ? -1 : 0;
}
// xg_fread_run's reads made behind the caller: xg_fread_start takes the
// queued reads and returns at once (-1 when reads it started are still
// going or a queued range was bad), xg_fread_join waits for them (0, or
// -1 when one failed). The caller keeps the GPU off the ranges meanwhile
// (qwen.xo's soft picks: a slot is in no table until its reads are joined).
static dispatch_semaphore_t fr_sem;
static int fr_flying, fr_flew_bad;
// The microseconds xg_fread_join has waited in all.
static int64_t fr_wait_us;
int64_t xg_fread_wait_us(void) { return fr_wait_us; }
int64_t xg_fread_start(void) {
  if (fr_flying) return -1;
  size_t n = fr_n;
  fr_n = 0;
  int bad0 = fr_bad;
  fr_bad = 0;
  if (bad0) return -1;
  if (n == 0) return 0;
  fread_job *jobs = malloc(n * sizeof(fread_job));
  memcpy(jobs, fr_jobs, n * sizeof(fread_job));
  for (size_t i = 0; i < n; i++) fr_bytes += (int64_t)jobs[i].n;
  if (!fr_sem) fr_sem = dispatch_semaphore_create(0);
  fr_flying = 1;
  fr_flew_bad = 0;
  dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
    uint64_t t0 = mach_absolute_time();
    __block _Atomic int bad = 0;
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
      if (fr_read(jobs[i].fd, (char *)jobs[i].dst, jobs[i].n, jobs[i].off) != 0) atomic_store(&bad, 1);
    });
    mach_timebase_info_data_t tb1;
    mach_timebase_info(&tb1);
    __atomic_fetch_add(&fr_us, (int64_t)((mach_absolute_time() - t0) * tb1.numer / tb1.denom / 1000), __ATOMIC_RELAXED);
    fr_flew_bad = atomic_load(&bad);
    free(jobs);
    dispatch_semaphore_signal(fr_sem);
  });
  return 0;
}
// 1 when no started reads are still going (they are then joined), 0
// while they are, -1 when one failed.
int64_t xg_fread_poll(void) {
  if (!fr_flying) return 1;
  if (dispatch_semaphore_wait(fr_sem, DISPATCH_TIME_NOW) != 0) return 0;
  fr_flying = 0;
  return fr_flew_bad ? -1 : 1;
}
int64_t xg_fread_join(void) {
  if (!fr_flying) return 0;
  uint64_t t0 = mach_absolute_time();
  dispatch_semaphore_wait(fr_sem, DISPATCH_TIME_FOREVER);
  mach_timebase_info_data_t tb1;
  mach_timebase_info(&tb1);
  fr_wait_us += (int64_t)((mach_absolute_time() - t0) * tb1.numer / tb1.denom / 1000);
  fr_flying = 0;
  return fr_flew_bad ? -1 : 0;
}

// The queued reads made in stages behind the caller, a stage after
// another in order (qwen.xo's experts read in a layer at a time while
// the first prompt already runs): xg_fread_mark ends a stage of the
// reads queued since the last, xg_fread_chain starts them all,
// xg_fread_chain_wait(k) returns when stage k is done (0, or -1 when a
// read in a stage up to it failed).
static size_t *ch_end;
static size_t ch_n, ch_cap;
static pthread_mutex_t ch_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ch_cv = PTHREAD_COND_INITIALIZER;
static int64_t ch_done;
static int ch_bad;
int64_t xg_fread_mark(void) {
  if (ch_n == ch_cap) {
    ch_cap = ch_cap ? ch_cap * 2 : 128;
    ch_end = realloc(ch_end, ch_cap * sizeof(size_t));
  }
  ch_end[ch_n++] = fr_n;
  return (int64_t)ch_n - 1;
}
int64_t xg_fread_chain(void) {
  size_t n = fr_n, stages = ch_n;
  if (fr_bad) { fr_bad = 0; fr_n = 0; ch_n = 0; return -1; }
  fread_job *jobs = malloc((n ? n : 1) * sizeof(fread_job));
  memcpy(jobs, fr_jobs, n * sizeof(fread_job));
  for (size_t i = 0; i < n; i++) fr_bytes += (int64_t)jobs[i].n;
  fr_n = 0;
  size_t *ends = malloc((stages ? stages : 1) * sizeof(size_t));
  memcpy(ends, ch_end, stages * sizeof(size_t));
  ch_n = 0;
  ch_done = 0;
  ch_bad = 0;
  dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
    size_t from = 0;
    for (size_t st = 0; st < stages; st++) {
      size_t to = ends[st];
      __block int bad = 0;
      if (to > from) {
        dispatch_apply(to - from, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
          fread_job j = jobs[from + i];
          if (fr_read(j.fd, (char *)j.dst, j.n, j.off) != 0) bad = 1;
        });
      }
      from = to;
      pthread_mutex_lock(&ch_mu);
      if (bad) ch_bad = 1;
      ch_done = (int64_t)st + 1;
      pthread_cond_broadcast(&ch_cv);
      pthread_mutex_unlock(&ch_mu);
    }
    free(ends);
    free(jobs);
  });
  return 0;
}
int64_t xg_fread_chain_wait(int64_t stage) {
  pthread_mutex_lock(&ch_mu);
  while (ch_done <= stage) pthread_cond_wait(&ch_cv, &ch_mu);
  int bad = ch_bad;
  pthread_mutex_unlock(&ch_mu);
  return bad ? -1 : 0;
}

xg_bytes xg_read(int64_t buffer) {
  @autoreleasepool {
    xg_bytes out = {0, 0};
    NSUInteger base = 0;
    id<MTLBuffer> b = get_off(buffer, &base);
    if (!b || base > b.length) { fail(@"no such buffer"); return out; }
    out.p = (const char *)b.contents + base;
    out.n = (int64_t)(b.length - base);
    return out;
  }
}

int64_t xg_last_gpu_us(void) { return last_gpu_us; }
int64_t xg_last_encode_us(void) { return last_encode_us; }

void xg_group_rows(int64_t rows) { group_rows = rows < 1 ? 1 : rows; }

int64_t xg_alias(void) {
  @autoreleasepool {
    if (!ready()) return 0;
    [lock lock];
    int64_t h = next_id++;
    aliases[@(h)] = @0;
    [lock unlock];
    return h;
  }
}

void xg_point_at(int64_t alias, int64_t buffer, int64_t offset) {
  @autoreleasepool {
    [lock lock];
    if (aliases[@(alias)]) {
      aliases[@(alias)] = @(buffer);
      alias_at[@(alias)] = @(offset);
      rc_drop(alias);
    }
    [lock unlock];
  }
}

void xg_point(int64_t alias, int64_t buffer) { xg_point_at(alias, buffer, 0); }

int64_t xg_target(int64_t handle) {
  @autoreleasepool {
    [lock lock];
    int64_t t = target(handle);
    [lock unlock];
    return t;
  }
}

void xg_copy_at(int64_t dst, int64_t doff, int64_t src, int64_t soff, int64_t n) {
  @autoreleasepool {
    NSUInteger dbase = 0, sbase = 0;
    id<MTLBuffer> d = get_off(dst, &dbase), s = get_off(src, &sbase);
    if (!d || !s || n <= 0 || doff < 0 || soff < 0 || dbase > d.length || sbase > s.length ||
        (NSUInteger)doff > d.length - dbase || (NSUInteger)n > (d.length - dbase) - (NSUInteger)doff ||
        (NSUInteger)soff > s.length - sbase || (NSUInteger)n > (s.length - sbase) - (NSUInteger)soff) return;
    memmove((char *)d.contents + dbase + doff, (char *)s.contents + sbase + soff, (size_t)n);
  }
}

int64_t xg_len(int64_t buffer) {
  @autoreleasepool {
    NSUInteger base = 0;
    id<MTLBuffer> b = get_off(buffer, &base);
    return (b && base <= b.length) ? (int64_t)(b.length - base) : 0;
  }
}

void xg_copy(int64_t dst, int64_t src, int64_t n) {
  @autoreleasepool {
    NSUInteger dbase = 0, sbase = 0;
    id<MTLBuffer> d = get_off(dst, &dbase), s = get_off(src, &sbase);
    if (!d || !s || n <= 0 || dbase > d.length || sbase > s.length ||
        (NSUInteger)n > d.length - dbase || (NSUInteger)n > s.length - sbase) return;
    memmove((char *)d.contents + dbase, (char *)s.contents + sbase, (size_t)n);
  }
}

void xg_zero(int64_t buffer) {
  @autoreleasepool {
    NSUInteger base = 0;
    id<MTLBuffer> b = get_off(buffer, &base);
    if (b && base <= b.length) memset((char *)b.contents + base, 0, b.length - base);
  }
}

void xg_free(int64_t handle) {
  @autoreleasepool {
    [lock lock];
    id gone = objs[@(handle)];
    if (gone && inplace) [inplace removeObject:gone];
    if (gone && host_only && [host_only containsObject:gone]) {
      [host_only removeObject:gone];
    } else if (gone) {
      mtl4_res_remove(gone);
    }
    [objs removeObjectForKey:@(handle)];
    [offs removeObjectForKey:@(handle)];
    [aliases removeObjectForKey:@(handle)];
    [alias_at removeObjectForKey:@(handle)];
    rc_clear();
    [lock unlock];
  }
}

int64_t xg_peak_footprint(void) {
  struct rusage_info_v4 ri;
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&ri) != 0) return 0;
  return (int64_t)ri.ri_lifetime_max_phys_footprint;
}
int64_t xg_live(void) {
  if (!ready()) return 0;
  [lock lock];
  int64_t n = (int64_t)objs.count;
  [lock unlock];
  return n;
}

// Profiling on (1, the sums cleared) or off (0). -1 when the device
// does not sample counters at a pass's boundaries.
int64_t xg_prof(int64_t on) {
  @autoreleasepool {
    if (!ready()) return -1;
    prof_on = 0;
    prof_epoch++;
    prof_head = 0;
    prof_tail = 0;
    batch_prof0 = 0;
    prof_ticks = [NSMutableDictionary new];
    prof_cnt = [NSMutableDictionary new];
    if (!on) return 0;
    if (!prof_set) {
      if (![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) { fail(@"no counter sampling at pass boundaries"); return -1; }
      for (id<MTLCounterSet> c in dev.counterSets) {
        if ([c.name isEqualToString:MTLCommonCounterSetTimestamp]) prof_set = c;
      }
      if (!prof_set) { fail(@"no timestamp counter set"); return -1; }
    }
    if (!prof_buf(0)) return -1;
    prof_on = 1;
    return 0;
  }
}

// The sums since xg_prof(1), a kernel a line, the largest first:
// "name runs microseconds". The GPU's stamps are taken as nanoseconds.
const char *xg_prof_report(void) {
  @autoreleasepool {
    prof_text[0] = 0;
    if (!prof_ticks) return prof_text;
    NSArray<NSNumber *> *ks = [prof_ticks keysSortedByValueUsingComparator:^NSComparisonResult(NSNumber *x, NSNumber *y) { return [y compare:x]; }];
    size_t at = 0;
    unsigned long long all = 0;
    for (NSNumber *k in ks) all += prof_ticks[k].unsignedLongLongValue;
    at += (size_t)snprintf(prof_text + at, sizeof prof_text - at, "all %llu us\n", all / 1000);
    for (NSNumber *k in ks) {
      if (at + 128 > sizeof prof_text) break;
      at += (size_t)snprintf(prof_text + at, sizeof prof_text - at, "%s %lld %llu\n", (knames[k] ?: @"?").UTF8String, prof_cnt[k].longLongValue, prof_ticks[k].unsignedLongLongValue / 1000);
    }
    return prof_text;
  }
}

static int xg_mkdir_p_parent(const char *path) {
  if (!path || !*path) return -1;
  char tmp[4096];
  size_t len = strlen(path);
  if (len >= sizeof(tmp)) return -1;
  memcpy(tmp, path, len + 1);
  char *slash = strrchr(tmp, '/');
  if (!slash || slash == tmp) return 0;
  *slash = '\0';
  for (char *p = tmp + 1; *p; p++) {
    if (*p == '/') {
      *p = '\0';
      if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
      *p = '/';
    }
  }
  if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
  return 0;
}

int64_t xg_swap_write(const char *path, const unsigned char *data, int64_t n) {
  if (!path || n < 0 || (n > 0 && !data)) {
    fail(@"xg_swap_write: invalid argument");
    return -1;
  }
  if (xg_mkdir_p_parent(path) != 0) {
    fail([NSString stringWithFormat:@"xg_swap_write: mkdir failed for %s: %s", path, strerror(errno)]);
    return -1;
  }
  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    fail([NSString stringWithFormat:@"xg_swap_write: open %s: %s", path, strerror(errno)]);
    return -1;
  }
  int64_t off = 0;
  while (off < n) {
    ssize_t w = write(fd, data + off, (size_t)(n - off));
    if (w < 0) {
      if (errno == EINTR) continue;
      int e = errno;
      close(fd);
      unlink(path);
      fail([NSString stringWithFormat:@"xg_swap_write: write %s: %s", path, strerror(e)]);
      return -1;
    }
    off += (int64_t)w;
  }
  if (close(fd) != 0) {
    fail([NSString stringWithFormat:@"xg_swap_write: close %s: %s", path, strerror(errno)]);
    return -1;
  }
  return 0;
}

int64_t xg_swap_size(const char *path) {
  if (!path) return -1;
  struct stat st;
  if (stat(path, &st) != 0) return -1;
  return (int64_t)st.st_size;
}

int64_t xg_swap_read(const char *path, int64_t buffer, int64_t n) {
  @autoreleasepool {
    if (!path || n < 0) {
      fail(@"xg_swap_read: invalid argument");
      return -1;
    }
    NSUInteger base = 0;
    id<MTLBuffer> b = get_off(buffer, &base);
    if (!b || (uint64_t)n > b.length || base > b.length - (NSUInteger)n) {
      fail(@"xg_swap_read: destination buffer too small");
      return -1;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
      fail([NSString stringWithFormat:@"xg_swap_read: open %s: %s", path, strerror(errno)]);
      return -1;
    }
    unsigned char *dst = (unsigned char *)b.contents + base;
    int64_t off = 0;
    while (off < n) {
      ssize_t r = read(fd, dst + off, (size_t)(n - off));
      if (r < 0) {
        if (errno == EINTR) continue;
        int e = errno;
        close(fd);
        fail([NSString stringWithFormat:@"xg_swap_read: read %s: %s", path, strerror(e)]);
        return -1;
      }
      if (r == 0) {
        close(fd);
        fail([NSString stringWithFormat:@"xg_swap_read: unexpected EOF on %s", path]);
        return -1;
      }
      off += (int64_t)r;
    }
    close(fd);
    return 0;
  }
}

void xg_swap_remove(const char *path) {
  if (path && *path) {
    unlink(path);
  }
}

// ---------------------------------------------------------------------------
// Recorded command template (task #2618): pre-bound dispatch table replay

typedef struct {
  int64_t kernel;
  __unsafe_unretained id<MTLComputePipelineState> pipe;
  int64_t bufs[30];
  __unsafe_unretained id<MTLBuffer> mbufs[30];
  NSUInteger moffs[30];
  uint64_t mgpus[30];
  uint8_t is_alias[30];
  int buf_count;
  uint8_t has_alias;
  int64_t gx, gy, group_width, group_rows;
  NSUInteger tg_w, tg_h;
  uint32_t params[32];
  int param_count;
  uint8_t conc7_barrier;
  uint8_t conc1_free;
  uint8_t is_indirect;
  uint8_t indirect_is_alias;
  int64_t indirect_buf;
  int64_t indirect_off;
  __unsafe_unretained id<MTLBuffer> indirect_mbuf;
  NSUInteger indirect_moff;
} xg_tmpl_step;

typedef struct {
  int64_t step;
  int32_t word_idx;
  int64_t tag;
} xg_tmpl_binding;

typedef struct {
  xg_tmpl_step *steps;
  int64_t len, cap;
  xg_tmpl_binding *binds;
  int64_t bind_len, bind_cap;
  int conc_recorded;
  int has_any_alias;
  int64_t chunk_recorded;
  void *retained; // CF-retained NSMutableArray holding pipes & static buffers
} xg_tmpl;

#define TMPL_MAX 256
static xg_tmpl *tmpl_table[TMPL_MAX];
static xg_tmpl *tmpl_rec;
static int64_t tmpl_rec_runs;
static int tmpl_rec_bad;

static int tmpl_recording(void) { return tmpl_rec != NULL; }

static xg_tmpl *tmpl_get(int64_t h) {
  if (h < 1 || h >= TMPL_MAX) return NULL;
  return tmpl_table[h];
}

static void tmpl_compute_tg(xg_tmpl_step *s) {
  id<MTLComputePipelineState> p = s->pipe;
  NSUInteger w = p.threadExecutionWidth;
  NSUInteger h = p.maxTotalThreadsPerThreadgroup / w;
  if (s->gy == 1) { w = p.maxTotalThreadsPerThreadgroup; h = 1; }
  if (s->group_width > 0) { w = (NSUInteger)s->group_width; h = (NSUInteger)s->group_rows; }
  if (w > (NSUInteger)s->gx) w = (NSUInteger)s->gx;
  if (h > (NSUInteger)s->gy) h = (NSUInteger)s->gy;
  s->tg_w = w;
  s->tg_h = h;
}

static void tmpl_destroy(xg_tmpl *t) {
  if (!t) return;
  if (t->retained) {
    CFRelease(t->retained);
    t->retained = NULL;
  }
  free(t->steps);
  free(t->binds);
  free(t);
}

void xg_tmpl_begin(void) {
  @autoreleasepool {
    if (!ready()) return;
    if (tmpl_rec) {
      tmpl_destroy(tmpl_rec);
      tmpl_rec = NULL;
    }
    xg_tmpl *t = (xg_tmpl *)calloc(1, sizeof(xg_tmpl));
    if (!t) { fail(@"xg_tmpl_begin: out of memory"); return; }
    NSMutableArray *ret = [NSMutableArray array];
    t->retained = (__bridge_retained void *)ret;
    t->conc_recorded = (int)xg_conc();
    t->chunk_recorded = mtl4_on ? 0 : batch_chunk;
    tmpl_rec = t;
    tmpl_rec_runs = 0;
    tmpl_rec_bad = 0;
    auto_nw = 0;
    auto_nr = 0;
    free_next = 0;
    hint_n = 0;
  }
}

static int64_t tmpl_record_add(int64_t kernel, const int64_t *bufs, int64_t buf_count,
                               int64_t gx, int64_t gy, int64_t group_width,
                               const uint32_t *params, int64_t count) {
  @autoreleasepool {
    xg_tmpl *t = tmpl_rec;
    if (!t) { fail(@"xg_add: no open template"); return -1; }
    if (gx <= 0 || gy <= 0) { fail(@"invalid grid dimensions"); tmpl_rec_bad = 1; return -1; }
    id<MTLComputePipelineState> p = get(kernel);
    if (!p || buf_count < 0 || buf_count > 29 || count < 0 || count > 32) {
      fail(@"no such kernel, or invalid buffer/param count");
      tmpl_rec_bad = 1;
      return -1;
    }
    if (t->len == t->cap) {
      int64_t ncap = t->cap ? t->cap * 2 : 128;
      xg_tmpl_step *ns = (xg_tmpl_step *)realloc(t->steps, (size_t)ncap * sizeof(xg_tmpl_step));
      if (!ns) { fail(@"xg_tmpl: out of memory"); tmpl_rec_bad = 1; return -1; }
      t->steps = ns;
      t->cap = ncap;
    }
    xg_tmpl_step *s = &t->steps[t->len];
    memset(s, 0, sizeof(*s));
    s->kernel = kernel;
    s->pipe = p;
    NSMutableArray *ret = (__bridge NSMutableArray *)t->retained;
    [ret addObject:p];
    s->gx = gx;
    s->gy = gy;
    s->group_width = group_width;
    s->group_rows = group_rows;
    tmpl_compute_tg(s);
    s->buf_count = (int)buf_count;
    s->param_count = (int)count;
    if (count > 0 && params) memcpy(s->params, params, (size_t)count * sizeof(uint32_t));

    uint64_t kacc = ~0ull;
    auto_use run_u[30];
    int run_n = 0;
    if (t->conc_recorded == 7) {
      NSNumber *ka = kaccess[@(kernel)];
      kacc = ka ? ka.unsignedLongLongValue : ~0ull;
    }
    [lock lock];
    for (int64_t i = 0; i < buf_count; i++) {
      int64_t a = bufs[i];
      s->bufs[i] = a;
      if (a <= 0) {
        s->mbufs[i] = nil;
        s->moffs[i] = 0;
        s->is_alias[i] = 0;
        continue;
      }
      BOOL is_al = (aliases[@(a)] != nil);
      s->is_alias[i] = is_al ? 1 : 0;
      if (is_al) {
        s->has_alias = 1;
        t->has_any_alias = 1;
      }
      int64_t h = target(a);
      id<MTLBuffer> b = objs[@(h)];
      if (!b && !is_al) {
        [lock unlock];
        fail(@"no such buffer");
        tmpl_rec_bad = 1;
        return -1;
      }
      if (b) {
        if (!is_al) [ret addObject:b];
        s->mbufs[i] = b;
        s->moffs[i] = offs[@(h)].unsignedIntegerValue + alias_at[@(a)].unsignedIntegerValue;
        s->mgpus[i] = b.gpuAddress + s->moffs[i];
        if (t->conc_recorded == 7 && i < 30 && (((kacc >> 32) >> i) & 1)) {
          if (run_n < 30) {
            run_u[run_n].b = (uintptr_t)(__bridge void *)b;
            run_u[run_n].w = (kacc >> i) & 1;
            run_u[run_n].idx = (int)i;
            run_u[run_n].lo = 0;
            run_u[run_n].hi = NSUIntegerMax;
            if (i < hint_n && hint_lo[i] >= 0 && hint_hi[i] > hint_lo[i]) {
              run_u[run_n].lo = s->moffs[i] + (NSUInteger)hint_lo[i];
              run_u[run_n].hi = s->moffs[i] + (NSUInteger)hint_hi[i];
            }
            run_n++;
          }
        }
      }
    }
    [lock unlock];

    if (t->conc_recorded == 7) {
      s->conc7_barrier = auto_judge(run_u, run_n, kernel) ? 1 : 0;
    }
    s->conc1_free = free_next ? 1 : 0;
    free_next = 0;
    hint_n = 0;
    t->len++;
    tmpl_rec_runs++;
    if (t->chunk_recorded > 0 && (tmpl_rec_runs % t->chunk_recorded == 0 || tmpl_rec_runs == 4)) {
      auto_nw = 0;
      auto_nr = 0;
    }
    return 0;
  }
}

static int64_t tmpl_record_add_indirect(int64_t kernel, const int64_t *bufs, int64_t buf_count,
                                        int64_t indirect_buf, int64_t indirect_off,
                                        int64_t group_width, const uint32_t *params, int64_t count) {
  @autoreleasepool {
    xg_tmpl *t = tmpl_rec;
    if (!t) { fail(@"xg_add_indirect: no open template"); return -1; }
    if (indirect_buf <= 0 || indirect_off < 0 || (indirect_off & 3) != 0) {
      fail(@"xg_add_indirect: invalid indirect buffer or offset");
      tmpl_rec_bad = 1;
      return -1;
    }
    id<MTLComputePipelineState> p = get(kernel);
    if (!p || buf_count < 0 || buf_count > 29 || count < 0 || count > 32) {
      fail(@"no such kernel, or invalid buffer/param count");
      tmpl_rec_bad = 1;
      return -1;
    }
    if (t->len == t->cap) {
      int64_t ncap = t->cap ? t->cap * 2 : 128;
      xg_tmpl_step *ns = (xg_tmpl_step *)realloc(t->steps, (size_t)ncap * sizeof(xg_tmpl_step));
      if (!ns) { fail(@"xg_tmpl: out of memory"); tmpl_rec_bad = 1; return -1; }
      t->steps = ns;
      t->cap = ncap;
    }
    xg_tmpl_step *s = &t->steps[t->len];
    memset(s, 0, sizeof(*s));
    s->kernel = kernel;
    s->pipe = p;
    NSMutableArray *ret = (__bridge NSMutableArray *)t->retained;
    [ret addObject:p];
    s->is_indirect = 1;
    s->indirect_buf = indirect_buf;
    s->indirect_off = indirect_off;
    s->group_width = group_width;
    s->group_rows = group_rows;
    NSUInteger w = group_width > 0 ? (NSUInteger)group_width : p.threadExecutionWidth;
    NSUInteger h = group_width > 0 ? (NSUInteger)group_rows : 1;
    if (w > p.maxTotalThreadsPerThreadgroup) w = p.maxTotalThreadsPerThreadgroup;
    if (w * h > p.maxTotalThreadsPerThreadgroup) h = p.maxTotalThreadsPerThreadgroup / w;
    if (h < 1) h = 1;
    s->tg_w = w;
    s->tg_h = h;
    s->buf_count = (int)buf_count;
    s->param_count = (int)count;
    if (count > 0 && params) memcpy(s->params, params, (size_t)count * sizeof(uint32_t));

    uint64_t kacc = ~0ull;
    auto_use run_u[31];
    int run_n = 0;
    if (t->conc_recorded == 7) {
      NSNumber *ka = kaccess[@(kernel)];
      kacc = ka ? ka.unsignedLongLongValue : ~0ull;
    }
    [lock lock];
    for (int64_t i = 0; i < buf_count; i++) {
      int64_t a = bufs[i];
      s->bufs[i] = a;
      if (a <= 0) continue;
      BOOL is_al = (aliases[@(a)] != nil);
      s->is_alias[i] = is_al ? 1 : 0;
      if (is_al) { s->has_alias = 1; t->has_any_alias = 1; }
      int64_t th = target(a);
      id<MTLBuffer> b = objs[@(th)];
      if (!b && !is_al) { [lock unlock]; fail(@"no such buffer"); tmpl_rec_bad = 1; return -1; }
      if (b) {
        if (!is_al) [ret addObject:b];
        s->mbufs[i] = b;
        s->moffs[i] = offs[@(th)].unsignedIntegerValue + alias_at[@(a)].unsignedIntegerValue;
        s->mgpus[i] = b.gpuAddress + s->moffs[i];
        if (t->conc_recorded == 7 && i < 30 && (((kacc >> 32) >> i) & 1) && run_n < 30) {
          run_u[run_n].b = (uintptr_t)(__bridge void *)b;
          run_u[run_n].w = (kacc >> i) & 1;
          run_u[run_n].idx = (int)i;
          run_u[run_n].lo = 0;
          run_u[run_n].hi = NSUIntegerMax;
          if (i < hint_n && hint_lo[i] >= 0 && hint_hi[i] > hint_lo[i]) {
            run_u[run_n].lo = s->moffs[i] + (NSUInteger)hint_lo[i];
            run_u[run_n].hi = s->moffs[i] + (NSUInteger)hint_hi[i];
          }
          run_n++;
        }
      }
    }
    BOOL ial = (aliases[@(indirect_buf)] != nil);
    s->indirect_is_alias = ial ? 1 : 0;
    if (ial) { s->has_alias = 1; t->has_any_alias = 1; }
    int64_t ih = target(indirect_buf);
    id<MTLBuffer> ib = objs[@(ih)];
    if (!ib && !ial) { [lock unlock]; fail(@"xg_add_indirect: no such indirect buffer"); tmpl_rec_bad = 1; return -1; }
    if (ib) {
      if (!ial) [ret addObject:ib];
      s->indirect_mbuf = ib;
      s->indirect_moff = offs[@(ih)].unsignedIntegerValue + alias_at[@(indirect_buf)].unsignedIntegerValue + (NSUInteger)indirect_off;
      if (s->indirect_moff > ib.length || ib.length - s->indirect_moff < 12) {
        [lock unlock];
        fail(@"xg_add_indirect: indirect buffer out of bounds");
        tmpl_rec_bad = 1;
        return -1;
      }
      if (t->conc_recorded == 7 && run_n < 31) {
        run_u[run_n].b = (uintptr_t)(__bridge void *)ib;
        run_u[run_n].w = 0;
        run_u[run_n].idx = 30;
        run_u[run_n].lo = s->indirect_moff;
        run_u[run_n].hi = s->indirect_moff + 12;
        run_n++;
      }
    }
    [lock unlock];

    if (t->conc_recorded == 7) s->conc7_barrier = auto_judge(run_u, run_n, kernel) ? 1 : 0;
    s->conc1_free = free_next ? 1 : 0;
    free_next = 0;
    hint_n = 0;
    t->len++;
    tmpl_rec_runs++;
    if (t->chunk_recorded > 0 && (tmpl_rec_runs % t->chunk_recorded == 0 || tmpl_rec_runs == 4)) {
      auto_nw = 0;
      auto_nr = 0;
    }
    return 0;
  }
}

int64_t xg_tmpl_rec_len(void) {
  return tmpl_rec ? tmpl_rec->len : -1;
}

int64_t xg_tmpl_end(void) {
  @autoreleasepool {
    xg_tmpl *t = tmpl_rec;
    tmpl_rec = NULL;
    auto_nw = 0;
    auto_nr = 0;
    if (!t) { fail(@"xg_tmpl_end outside xg_tmpl_begin"); return 0; }
    if (tmpl_rec_bad) { tmpl_destroy(t); return 0; }
    for (int64_t h = 1; h < TMPL_MAX; h++) {
      if (!tmpl_table[h]) {
        tmpl_table[h] = t;
        return h;
      }
    }
    tmpl_destroy(t);
    fail(@"xg_tmpl_end: too many live templates");
    return 0;
  }
}

int64_t xg_tmpl_len(int64_t tmpl) {
  xg_tmpl *t = tmpl_get(tmpl);
  return t ? t->len : 0;
}

int64_t xg_tmpl_bind_param(int64_t tmpl, int64_t step, int64_t word_idx, int64_t tag) {
  xg_tmpl *t = tmpl_get(tmpl);
  if (!t || step < 0 || step >= t->len || word_idx < 0 || word_idx >= 32) {
    fail(@"xg_tmpl_bind_param: invalid template, step, or word index");
    return -1;
  }
  if (t->bind_len == t->bind_cap) {
    int64_t ncap = t->bind_cap ? t->bind_cap * 2 : 64;
    xg_tmpl_binding *nb = (xg_tmpl_binding *)realloc(t->binds, (size_t)ncap * sizeof(xg_tmpl_binding));
    if (!nb) { fail(@"xg_tmpl_bind_param: out of memory"); return -1; }
    t->binds = nb;
    t->bind_cap = ncap;
  }
  t->binds[t->bind_len++] = (xg_tmpl_binding){step, (int32_t)word_idx, tag};
  if (word_idx >= t->steps[step].param_count) t->steps[step].param_count = (int)word_idx + 1;
  return 0;
}

int64_t xg_tmpl_set_tag(int64_t tmpl, int64_t tag, int64_t val) {
  xg_tmpl *t = tmpl_get(tmpl);
  if (!t) { fail(@"xg_tmpl_set_tag: invalid template"); return -1; }
  uint32_t v = (uint32_t)val;
  int64_t n = t->bind_len;
  xg_tmpl_binding *bs = t->binds;
  xg_tmpl_step *ss = t->steps;
  for (int64_t i = 0; i < n; i++) {
    if (bs[i].tag == tag) ss[bs[i].step].params[bs[i].word_idx] = v;
  }
  return 0;
}

int64_t xg_tmpl_patch_u32(int64_t tmpl, int64_t step, int64_t word_idx, int64_t val) {
  xg_tmpl *t = tmpl_get(tmpl);
  if (!t || step < 0 || step >= t->len || word_idx < 0 || word_idx >= 32) {
    fail(@"xg_tmpl_patch_u32: invalid template, step, or word index");
    return -1;
  }
  t->steps[step].params[word_idx] = (uint32_t)val;
  if (word_idx >= t->steps[step].param_count) t->steps[step].param_count = (int)word_idx + 1;
  return 0;
}

int64_t xg_tmpl_patch_grid(int64_t tmpl, int64_t step, int64_t gx, int64_t gy) {
  xg_tmpl *t = tmpl_get(tmpl);
  if (!t || step < 0 || step >= t->len || gx <= 0 || gy <= 0) {
    fail(@"xg_tmpl_patch_grid: invalid template, step, or grid");
    return -1;
  }
  xg_tmpl_step *s = &t->steps[step];
  s->gx = gx;
  s->gy = gy;
  tmpl_compute_tg(s);
  return 0;
}

int64_t xg_tmpl_replay(int64_t tmpl) {
  @autoreleasepool {
    if (!batch_enc && !enc4) { fail(@"xg_tmpl_replay outside a batch"); return -1; }
    xg_tmpl *t = tmpl_get(tmpl);
    if (!t) { fail(@"xg_tmpl_replay: invalid template"); batch_bad = 1; return -1; }
    int64_t len = t->len;
    xg_tmpl_step *steps = t->steps;

    // Refresh any alias bindings once under a single lock acquisition.
    if (t->has_any_alias) {
      [lock lock];
      for (int64_t i = 0; i < len; i++) {
        xg_tmpl_step *s = &steps[i];
        if (!s->has_alias) continue;
        for (int j = 0; j < s->buf_count; j++) {
          if (!s->is_alias[j]) continue;
          int64_t a = s->bufs[j];
          rc_room(a);
          if (!rc_ok[a]) {
            int64_t h = target(a);
            id<MTLBuffer> b = objs[@(h)];
            if (!b) { [lock unlock]; fail(@"xg_tmpl_replay: unbound alias"); batch_bad = 1; return -1; }
            rc_buf[a] = b;
            rc_off[a] = offs[@(h)].unsignedIntegerValue + alias_at[@(a)].unsignedIntegerValue;
            rc_ok[a] = 1;
          }
          s->mbufs[j] = rc_buf[a];
          s->moffs[j] = rc_off[a];
          s->mgpus[j] = rc_buf[a].gpuAddress + rc_off[a];
        }
        if (s->is_indirect && s->indirect_is_alias) {
          int64_t a = s->indirect_buf;
          rc_room(a);
          if (!rc_ok[a]) {
            int64_t h = target(a);
            id<MTLBuffer> b = objs[@(h)];
            if (!b) { [lock unlock]; fail(@"xg_tmpl_replay: unbound indirect alias"); batch_bad = 1; return -1; }
            rc_buf[a] = b;
            rc_off[a] = offs[@(h)].unsignedIntegerValue + alias_at[@(a)].unsignedIntegerValue;
            rc_ok[a] = 1;
          }
          s->indirect_mbuf = rc_buf[a];
          s->indirect_moff = rc_off[a] + (NSUInteger)s->indirect_off;
        }
      }
      [lock unlock];
    }

    int use_conc7_precomp = (conc_on == 7 && t->conc_recorded == 7 && t->chunk_recorded == (mtl4_on ? 0 : batch_chunk) && batch_runs == 0);
    __unsafe_unretained id<MTLComputePipelineState> prev_pipe = nil;

    if (enc4) {
      if (@available(macOS 26.0, *)) {
        size_t slot_end = ((size_t)slot4_cur + 1) * MTL4_PARAM_SLOT;
        for (int64_t i = 0; i < len; i++) {
          xg_tmpl_step *s = &steps[i];
          id<MTL4ArgumentTable> a4 = arg4_ring[arg4_cur];
          arg4_cur = (arg4_cur + 1) & (MTL4_ARGS - 1);
          if (s->pipe != prev_pipe) {
            [enc4 setComputePipelineState:s->pipe];
            prev_pipe = s->pipe;
          }
          for (int j = 0; j < s->buf_count; j++) {
            [a4 setAddress:s->mgpus[j] atIndex:(NSUInteger)j];
          }
          if (s->param_count > 0) {
            size_t nb = (size_t)s->param_count * sizeof(uint32_t);
            size_t step = (nb + 63) & ~(size_t)63;
            if (param_off4 + step > slot_end) { fail(@"mtl4 param ring overflow"); batch_bad = 1; return -1; }
            memcpy(param_ptr4 + param_off4, s->params, nb);
            [a4 setAddress:(param_gpu4 + param_off4) atIndex:30];
            param_off4 += step;
          }
          [enc4 setArgumentTable:a4];
          if (conc_on == 7) {
            if (use_conc7_precomp ? s->conc7_barrier : 1) {
              [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
              auto_barriers++;
            }
            if (auto_runs++ == 0) atexit(auto_report);
          } else if (batch_runs > 0 && (conc_on == 0 || !s->conc1_free)) {
            [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
          }
          if (s->is_indirect) {
            [enc4 dispatchThreadgroupsWithIndirectBuffer:(s->indirect_mbuf.gpuAddress + s->indirect_moff)
                                   threadsPerThreadgroup:MTLSizeMake(s->tg_w, s->tg_h, 1)];
          } else {
            [enc4 dispatchThreads:MTLSizeMake((NSUInteger)s->gx, (NSUInteger)s->gy, 1)
                 threadsPerThreadgroup:MTLSizeMake(s->tg_w, s->tg_h, 1)];
          }
          batch_runs++;
        }
        tmpl_need_barrier = 1;
        auto_nw = 0;
        auto_nr = 0;
        return 0;
      }
    }

    for (int64_t i = 0; i < len; i++) {
      xg_tmpl_step *s = &steps[i];
      if (prof_on) {
        uint64_t pslot = prof_head % PROF_MAX;
        if ((prof_head - prof_tail) < PROF_MAX && prof_buf((NSUInteger)(pslot / PROF_PER))) {
          [batch_enc endEncoding];
          MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
          pd.sampleBufferAttachments[0].sampleBuffer = prof_sb[pslot / PROF_PER];
          pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * (pslot % PROF_PER);
          pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * (pslot % PROF_PER) + 1;
          batch_enc = [batch_cb computeCommandEncoderWithDescriptor:pd];
          prev_pipe = nil;
          prof_k[pslot] = s->kernel;
          prof_head++;
        }
      }
      if (s->pipe != prev_pipe) {
        [batch_enc setComputePipelineState:s->pipe];
        prev_pipe = s->pipe;
      }
      if (s->buf_count > 0) {
        [batch_enc setBuffers:s->mbufs offsets:s->moffs withRange:NSMakeRange(0, (NSUInteger)s->buf_count)];
      }
      if (s->param_count > 0) {
        [batch_enc setBytes:s->params length:(NSUInteger)s->param_count * sizeof(uint32_t) atIndex:30];
      }
      if (conc_on == 7) {
        if (use_conc7_precomp ? s->conc7_barrier : 1) {
          [batch_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          auto_barriers++;
        }
        if (auto_runs++ == 0) atexit(auto_report);
      } else if (conc_on > 0 && !s->conc1_free) {
        [batch_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      }
      if (s->is_indirect) {
        [batch_enc dispatchThreadgroupsWithIndirectBuffer:s->indirect_mbuf
                                     indirectBufferOffset:s->indirect_moff
                                    threadsPerThreadgroup:MTLSizeMake(s->tg_w, s->tg_h, 1)];
      } else {
        [batch_enc dispatchThreads:MTLSizeMake((NSUInteger)s->gx, (NSUInteger)s->gy, 1)
             threadsPerThreadgroup:MTLSizeMake(s->tg_w, s->tg_h, 1)];
      }
      batch_runs++;
      if (batch_chunk > 0 && (batch_runs % batch_chunk == 0 || batch_runs == 4)) {
        [batch_enc endEncoding];
        [batch_cb commit];
        [batch_sent addObject:batch_cb];
        batch_cb = [queue commandBuffer];
        batch_enc = new_enc(batch_cb);
        prev_pipe = nil;
      }
    }
    return 0;
  }
}

void xg_tmpl_free(int64_t tmpl) {
  if (tmpl < 1 || tmpl >= TMPL_MAX) return;
  xg_tmpl *t = tmpl_table[tmpl];
  tmpl_table[tmpl] = NULL;
  tmpl_destroy(t);
}

// ---------------------------------------------------------------------------
// Thunderbolt 5 RDMA zero-copy transport over MTLBuffer unified memory (#2626)
// Dynamically loads macOS 26.2+ librdma.dylib (ibverbs) via dlopen/dlsym so
// libxometal.dylib has no hard link-time dependency, plus an in-process
// loopback mode for single-Mac testing over real MTLBuffers.
// ---------------------------------------------------------------------------
#if defined(XO_HAS_IBVERBS_HDR) || __has_include(<infiniband/verbs.h>)
#undef XO_HAS_IBVERBS_HDR
#include <infiniband/verbs.h>
#define XO_HAS_IBVERBS_HDR 1
#else
#define XO_HAS_IBVERBS_HDR 0
#endif

typedef struct {
  int active;
  int64_t buf_handle;
  void *ptr;
  size_t len;
  uint32_t rkey;
  void *ibv_mr_ptr;
} xg_rdma_mr;

typedef struct {
  int active;
  uint32_t qpn;
  void *ibv_qp_ptr;
} xg_rdma_qp;

#define RDMA_MAX_MRS 512
#define RDMA_MAX_QPS 64

static int rdma_mode = 0; // 0 = off, 1 = hardware ibverbs, 2 = loopback
static int64_t rdma_world_size = 1;
static xg_rdma_mr rdma_mrs[RDMA_MAX_MRS];
static xg_rdma_qp rdma_qps[RDMA_MAX_QPS];

// Loopback staging ring per peer_id (used only when rdma_mode == 2)
typedef struct {
  unsigned char *data;
  size_t len;
} rdma_loop_msg;
static rdma_loop_msg rdma_loop_q[RDMA_MAX_QPS];

#if XO_HAS_IBVERBS_HDR
static void *ibv_dl = NULL;
static struct ibv_device **(*fn_get_device_list)(int *);
static void (*fn_free_device_list)(struct ibv_device **);
static const char *(*fn_get_device_name)(struct ibv_device *);
static struct ibv_context *(*fn_open_device)(struct ibv_device *);
static int (*fn_close_device)(struct ibv_context *);
static struct ibv_pd *(*fn_alloc_pd)(struct ibv_context *);
static int (*fn_dealloc_pd)(struct ibv_pd *);
static struct ibv_cq *(*fn_create_cq)(struct ibv_context *, int, void *, struct ibv_comp_channel *, int);
static int (*fn_destroy_cq)(struct ibv_cq *);
static struct ibv_mr *(*fn_reg_mr)(struct ibv_pd *, void *, size_t, int);
static int (*fn_dereg_mr)(struct ibv_mr *);
static struct ibv_qp *(*fn_create_qp)(struct ibv_pd *, struct ibv_qp_init_attr *);
static int (*fn_destroy_qp)(struct ibv_qp *);
static int (*fn_modify_qp)(struct ibv_qp *, struct ibv_qp_attr *, int);
static int (*fn_query_device)(struct ibv_context *, struct ibv_device_attr *);
static int (*fn_query_port)(struct ibv_context *, uint8_t, struct ibv_port_attr *);
static int (*fn_query_gid)(struct ibv_context *, uint8_t, int, union ibv_gid *);

static struct ibv_context *rdma_ctx = NULL;
static struct ibv_pd *rdma_pd = NULL;
static struct ibv_cq *rdma_send_cq = NULL;
static struct ibv_cq *rdma_recv_cq = NULL;
static int rdma_max_qp_rd_atom = 0;
static int rdma_max_qp_init_rd_atom = 0;
static int rdma_qp_is_uc = 0;
static int rdma_gid_index = 0;
static size_t rdma_max_mr_size = 0xfa0000;
static size_t rdma_max_msg_sz = 0xfa0000;
static char rdma_dev_name_buf[64] = "";
static char rdma_gid_hex_buf[33] = "00000000000000000000000000000000";

static int rdma_load_lib(void) {
  if (ibv_dl) return 1;
  ibv_dl = dlopen("/usr/lib/librdma.dylib", RTLD_LAZY);
  if (!ibv_dl) ibv_dl = dlopen("libibverbs.dylib", RTLD_LAZY);
  if (!ibv_dl) return 0;
  fn_get_device_list = dlsym(ibv_dl, "ibv_get_device_list");
  fn_free_device_list = dlsym(ibv_dl, "ibv_free_device_list");
  fn_get_device_name = dlsym(ibv_dl, "ibv_get_device_name");
  fn_open_device = dlsym(ibv_dl, "ibv_open_device");
  fn_close_device = dlsym(ibv_dl, "ibv_close_device");
  fn_alloc_pd = dlsym(ibv_dl, "ibv_alloc_pd");
  fn_dealloc_pd = dlsym(ibv_dl, "ibv_dealloc_pd");
  fn_create_cq = dlsym(ibv_dl, "ibv_create_cq");
  fn_destroy_cq = dlsym(ibv_dl, "ibv_destroy_cq");
  fn_reg_mr = dlsym(ibv_dl, "ibv_reg_mr");
  fn_dereg_mr = dlsym(ibv_dl, "ibv_dereg_mr");
  fn_create_qp = dlsym(ibv_dl, "ibv_create_qp");
  fn_destroy_qp = dlsym(ibv_dl, "ibv_destroy_qp");
  fn_modify_qp = dlsym(ibv_dl, "ibv_modify_qp");
  fn_query_device = dlsym(ibv_dl, "ibv_query_device");
  fn_query_port = dlsym(ibv_dl, "ibv_query_port");
  fn_query_gid = dlsym(ibv_dl, "ibv_query_gid");
  return fn_get_device_list && fn_open_device && fn_alloc_pd && fn_create_cq && fn_reg_mr && fn_create_qp && fn_modify_qp;
}
#endif

int64_t xg_rdma_available(void) {
#if XO_HAS_IBVERBS_HDR
  if (!rdma_load_lib()) return 0;
  int n = 0;
  struct ibv_device **list = fn_get_device_list(&n);
  if (list) fn_free_device_list(list);
  return n > 0 ? (int64_t)n : 0;
#else
  return 0;
#endif
}

int64_t xg_rdma_init(const char *dev_name) {
  xg_rdma_close();
#if XO_HAS_IBVERBS_HDR
  if (!rdma_load_lib()) {
    fail(@"xg_rdma_init: librdma.dylib / ibverbs not available on this host");
    return -1;
  }
  int n = 0;
  struct ibv_device **list = fn_get_device_list(&n);
  if (!list || n <= 0) {
    if (list) fn_free_device_list(list);
    fail(@"xg_rdma_init: no RDMA devices found (enable via rdma_ctl on macOS 26.2+)");
    return -1;
  }
  rdma_dev_name_buf[0] = '\0';
  const char *want_dev = (dev_name && dev_name[0]) ? dev_name : getenv("XO_RDMA_DEV");
  if (want_dev && want_dev[0]) {
    struct ibv_device *picked = NULL;
    for (int i = 0; i < n; i++) {
      const char *nm = fn_get_device_name ? fn_get_device_name(list[i]) : "";
      if (nm && strcmp(nm, want_dev) == 0) { picked = list[i]; break; }
    }
    if (!picked) {
      fn_free_device_list(list);
      fail(@"xg_rdma_init: requested RDMA device not found");
      return -1;
    }
    rdma_ctx = fn_open_device(picked);
    if (rdma_ctx && fn_get_device_name) {
      snprintf(rdma_dev_name_buf, sizeof(rdma_dev_name_buf), "%s", fn_get_device_name(picked));
    }
  } else {
    // Each Thunderbolt 5 receptacle exposes its own HCA (rdma_en1, rdma_en2, rdma_en6, ...).
    // Auto-select the first HCA whose port 1 is IBV_PORT_ACTIVE; fall back to list[0] if none are active yet.
    for (int i = 0; i < n; i++) {
      struct ibv_context *c = fn_open_device(list[i]);
      if (!c) continue;
      struct ibv_port_attr pa;
      memset(&pa, 0, sizeof(pa));
      if (fn_query_port && fn_query_port(c, 1, &pa) == 0 && pa.state == IBV_PORT_ACTIVE) {
        rdma_ctx = c;
        if (fn_get_device_name) {
          snprintf(rdma_dev_name_buf, sizeof(rdma_dev_name_buf), "%s", fn_get_device_name(list[i]));
        }
        break;
      }
      if (fn_close_device) fn_close_device(c);
    }
    if (!rdma_ctx) {
      rdma_ctx = fn_open_device(list[0]);
      if (rdma_ctx && fn_get_device_name) {
        snprintf(rdma_dev_name_buf, sizeof(rdma_dev_name_buf), "%s", fn_get_device_name(list[0]));
      }
    }
  }
  fn_free_device_list(list);
  if (!rdma_ctx) { fail(@"xg_rdma_init: ibv_open_device failed"); return -1; }
  // Query HCA hardware limits (Apple TB5: max_qp_rd_atom=0, max_qp_init_rd_atom=0, max_mr_size=0xfa0000).
  rdma_max_qp_rd_atom = 0;
  rdma_max_qp_init_rd_atom = 0;
  rdma_max_mr_size = 0xfa0000;
  rdma_max_msg_sz = 0xfa0000;
  if (fn_query_device) {
    struct ibv_device_attr da;
    memset(&da, 0, sizeof(da));
    if (fn_query_device(rdma_ctx, &da) == 0) {
      rdma_max_qp_rd_atom = da.max_qp_rd_atom;
      rdma_max_qp_init_rd_atom = da.max_qp_init_rd_atom;
      if (da.max_mr_size > 0) rdma_max_mr_size = (size_t)da.max_mr_size;
    }
  }
  if (fn_query_port) {
    struct ibv_port_attr pa;
    memset(&pa, 0, sizeof(pa));
    if (fn_query_port(rdma_ctx, 1, &pa) == 0 && pa.max_msg_sz > 0) {
      rdma_max_msg_sz = (size_t)pa.max_msg_sz;
    }
  }
  // Prefer IPv4-mapped GID (::ffff:a.b.c.d) as required by Apple Thunderbolt RDMA (JACCL),
  // falling back to fe80:: link-local GID if no IPv4-mapped GID is published yet.
  rdma_gid_index = 0;
  if (fn_query_gid) {
    int gid_len = 16;
    if (fn_query_port) {
      struct ibv_port_attr pa;
      memset(&pa, 0, sizeof(pa));
      if (fn_query_port(rdma_ctx, 1, &pa) == 0 && pa.gid_tbl_len > 0) {
        gid_len = pa.gid_tbl_len < 1024 ? pa.gid_tbl_len : 1024;
      }
    }
    int fe80_idx = -1;
    int ipv4_idx = -1;
    for (int idx = 0; idx < gid_len; idx++) {
      union ibv_gid g;
      memset(&g, 0, sizeof(g));
      if (fn_query_gid(rdma_ctx, 1, idx, &g) == 0) {
        int is_v4 = 1;
        for (int b = 0; b < 10; b++) { if (g.raw[b] != 0) { is_v4 = 0; break; } }
        if (is_v4 && g.raw[10] == 0xff && g.raw[11] == 0xff) {
          ipv4_idx = idx;
          break;
        }
        if (fe80_idx < 0 && g.raw[0] == 0xfe && g.raw[1] == 0x80) {
          fe80_idx = idx;
        }
      }
    }
    if (ipv4_idx >= 0) rdma_gid_index = ipv4_idx;
    else if (fe80_idx >= 0) rdma_gid_index = fe80_idx;
  }
  rdma_pd = fn_alloc_pd(rdma_ctx);
  rdma_send_cq = rdma_pd ? fn_create_cq(rdma_ctx, 1024, NULL, NULL, 0) : NULL;
  rdma_recv_cq = rdma_pd ? fn_create_cq(rdma_ctx, 1024, NULL, NULL, 0) : NULL;
  if (!rdma_pd || !rdma_send_cq || !rdma_recv_cq) {
    xg_rdma_close();
    fail(@"xg_rdma_init: ibv_alloc_pd / ibv_create_cq failed");
    return -1;
  }
  rdma_mode = 1;
  return 0;
#else
  (void)dev_name;
  fail(@"xg_rdma_init: compiled without infiniband/verbs.h");
  return -1;
#endif
}

int64_t xg_rdma_loopback_init(int64_t world_size) {
  xg_rdma_close();
  if (world_size < 1 || world_size > RDMA_MAX_QPS) {
    fail(@"xg_rdma_loopback_init: invalid world_size");
    return -1;
  }
  rdma_mode = 2;
  rdma_world_size = world_size;
  return 0;
}

int64_t xg_rdma_reg_buf(int64_t mtl_buf) {
  @autoreleasepool {
    if (rdma_mode == 0) { fail(@"xg_rdma_reg_buf: RDMA not initialized"); return 0; }
    NSUInteger base = 0;
    id<MTLBuffer> b = get_off(mtl_buf, &base);
    if (!b || base > b.length) { fail(@"xg_rdma_reg_buf: invalid MTLBuffer handle"); return 0; }
    void *ptr = (char *)b.contents + base;
    size_t len = (size_t)(b.length - base);
    int slot = 0;
    for (int i = 1; i < RDMA_MAX_MRS; i++) {
      if (!rdma_mrs[i].active) { slot = i; break; }
    }
    if (slot == 0) { fail(@"xg_rdma_reg_buf: MR table full"); return 0; }
    void *ibv_m = NULL;
    uint32_t rkey = (uint32_t)(0x52440000u | (uint32_t)slot);
#if XO_HAS_IBVERBS_HDR
    if (rdma_mode == 1) {
      if (len == 0 || (rdma_max_mr_size > 0 && len > rdma_max_mr_size)) {
        fail([NSString stringWithFormat:@"xg_rdma_reg_buf: buffer size %zu exceeds HCA max_mr_size %zu (Apple TB5 limit is 0xfa0000 = 1000 x 16 KiB pages)", len, rdma_max_mr_size]);
        return 0;
      }
      int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | (rdma_max_qp_rd_atom > 0 ? IBV_ACCESS_REMOTE_READ : 0);
      struct ibv_mr *m = fn_reg_mr(rdma_pd, ptr, len, access);
      if (!m) {
        fail([NSString stringWithFormat:@"xg_rdma_reg_buf: ibv_reg_mr failed (len=%zu, errno=%d)", len, errno]);
        return 0;
      }
      ibv_m = m;
      rkey = m->rkey;
    }
#endif
    rdma_mrs[slot] = (xg_rdma_mr){1, mtl_buf, ptr, len, rkey, ibv_m};
    return (int64_t)slot;
  }
}

void xg_rdma_dereg_buf(int64_t mr) {
  if (mr < 1 || mr >= RDMA_MAX_MRS || !rdma_mrs[mr].active) return;
#if XO_HAS_IBVERBS_HDR
  if (rdma_mode == 1 && rdma_mrs[mr].ibv_mr_ptr && fn_dereg_mr) {
    fn_dereg_mr((struct ibv_mr *)rdma_mrs[mr].ibv_mr_ptr);
  }
#endif
  memset(&rdma_mrs[mr], 0, sizeof(rdma_mrs[mr]));
}

int64_t xg_rdma_mr_rkey(int64_t mr) {
  if (mr < 1 || mr >= RDMA_MAX_MRS || !rdma_mrs[mr].active) return 0;
  return (int64_t)rdma_mrs[mr].rkey;
}

int64_t xg_rdma_mr_addr(int64_t mr) {
  if (mr < 1 || mr >= RDMA_MAX_MRS || !rdma_mrs[mr].active) return 0;
  return (int64_t)(uintptr_t)rdma_mrs[mr].ptr;
}

int64_t xg_rdma_qp_create(int64_t peer_id) {
  if (rdma_mode == 0 || peer_id < 0 || peer_id >= RDMA_MAX_QPS) return -1;
  if (rdma_mode == 2) {
    rdma_qps[peer_id] = (xg_rdma_qp){1, (uint32_t)(1000 + peer_id), NULL};
    return 0;
  }
#if XO_HAS_IBVERBS_HDR
  struct ibv_qp_init_attr attr;
  memset(&attr, 0, sizeof(attr));
  attr.send_cq = rdma_send_cq;
  attr.recv_cq = rdma_recv_cq;
  attr.qp_type = IBV_QPT_RC;
  attr.cap.max_send_wr = 256;
  attr.cap.max_recv_wr = 256;
  attr.cap.max_send_sge = 1;
  attr.cap.max_recv_sge = 1;
  struct ibv_qp *qp = fn_create_qp(rdma_pd, &attr);
  rdma_qp_is_uc = 0;
  if (!qp) {
    // Apple Thunderbolt 5 RDMA (transport=Thunderbolt) implements IBV_QPT_UC (reliable link layer, no RDMA READ/atomic).
    attr.qp_type = IBV_QPT_UC;
    qp = fn_create_qp(rdma_pd, &attr);
    if (qp) rdma_qp_is_uc = 1;
  }
  if (!qp) {
    fail([NSString stringWithFormat:@"xg_rdma_qp_create: ibv_create_qp failed (errno=%d)", errno]);
    return -1;
  }
  rdma_qps[peer_id] = (xg_rdma_qp){1, qp->qp_num, qp};
  return 0;
#else
  return -1;
#endif
}

int64_t xg_rdma_qp_num(int64_t peer_id) {
  if (peer_id < 0 || peer_id >= RDMA_MAX_QPS || !rdma_qps[peer_id].active) return 0;
  return (int64_t)rdma_qps[peer_id].qpn;
}

int64_t xg_rdma_local_lid(void) {
#if XO_HAS_IBVERBS_HDR
  if (rdma_mode == 1 && rdma_ctx && fn_query_port) {
    struct ibv_port_attr pa;
    memset(&pa, 0, sizeof(pa));
    if (fn_query_port(rdma_ctx, 1, &pa) == 0) return (int64_t)pa.lid;
  }
#endif
  return 0;
}

const char *xg_rdma_local_gid(void) {
#if XO_HAS_IBVERBS_HDR
  if (rdma_mode == 1 && rdma_ctx && fn_query_gid) {
    union ibv_gid g;
    memset(&g, 0, sizeof(g));
    if (fn_query_gid(rdma_ctx, 1, rdma_gid_index, &g) == 0) {
      for (int i = 0; i < 16; i++) {
        snprintf(rdma_gid_hex_buf + i * 2, 3, "%02x", g.raw[i]);
      }
      return rdma_gid_hex_buf;
    }
  }
#endif
  return "00000000000000000000000000000000";
}

const char *xg_rdma_dev_name(void) {
#if XO_HAS_IBVERBS_HDR
  if (rdma_mode == 1 && rdma_dev_name_buf[0]) return rdma_dev_name_buf;
#endif
  return rdma_mode == 2 ? "loopback" : "";
}

int64_t xg_rdma_qp_connect(int64_t peer_id, int64_t remote_qpn, int64_t remote_lid, const char *remote_gid_hex, int64_t psn) {
  if (rdma_mode == 0 || peer_id < 0 || peer_id >= RDMA_MAX_QPS || !rdma_qps[peer_id].active) return -1;
  if (rdma_mode == 2) return 0;
#if XO_HAS_IBVERBS_HDR
  struct ibv_qp *qp = (struct ibv_qp *)rdma_qps[peer_id].ibv_qp_ptr;
  struct ibv_qp_attr attr;
  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = 1;
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | (rdma_max_qp_rd_atom > 0 ? IBV_ACCESS_REMOTE_READ : 0);
  int st_init = fn_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
  if (st_init != 0) {
    fail([NSString stringWithFormat:@"xg_rdma_qp_connect: INIT transition failed (status=%d)", st_init]);
    return -1;
  }
  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = IBV_MTU_4096;
  attr.dest_qp_num = (uint32_t)remote_qpn;
  attr.rq_psn = (uint32_t)psn;
  attr.ah_attr.dlid = (uint16_t)remote_lid;
  attr.ah_attr.port_num = 1;
  if (remote_gid_hex && strlen(remote_gid_hex) >= 32) {
    attr.ah_attr.is_global = 1;
    attr.ah_attr.grh.sgid_index = (uint8_t)rdma_gid_index;
    attr.ah_attr.grh.hop_limit = 1;
    for (int i = 0; i < 16; i++) {
      unsigned int byte_v = 0;
      sscanf(remote_gid_hex + i * 2, "%2x", &byte_v);
      attr.ah_attr.grh.dgid.raw[i] = (uint8_t)byte_v;
    }
  }
  int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN;
  if (!rdma_qp_is_uc) {
    attr.max_dest_rd_atomic = (uint8_t)(rdma_max_qp_rd_atom > 0 ? 1 : 0);
    attr.min_rnr_timer = 12;
    rtr_mask |= IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
  }
  int st_rtr = fn_modify_qp(qp, &attr, rtr_mask);
  if (st_rtr != 0) {
    fail([NSString stringWithFormat:@"xg_rdma_qp_connect: RTR transition failed (uc=%d status=%d sgid=%d)", rdma_qp_is_uc, st_rtr, rdma_gid_index]);
    return -1;
  }
  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.sq_psn = (uint32_t)psn;
  int rts_mask = IBV_QP_STATE | IBV_QP_SQ_PSN;
  if (!rdma_qp_is_uc) {
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.max_rd_atomic = (uint8_t)(rdma_max_qp_init_rd_atom > 0 ? 1 : 0);
    rts_mask |= IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC;
  }
  int st_rts = fn_modify_qp(qp, &attr, rts_mask);
  if (st_rts != 0) {
    fail([NSString stringWithFormat:@"xg_rdma_qp_connect: RTS transition failed (uc=%d status=%d)", rdma_qp_is_uc, st_rts]);
    return -1;
  }
  return 0;
#else
  (void)remote_qpn; (void)remote_lid; (void)remote_gid_hex; (void)psn;
  return -1;
#endif
}

int64_t xg_rdma_send(int64_t peer_id, int64_t mr, int64_t offset, int64_t len) {
  if (rdma_mode == 0 || peer_id < 0 || peer_id >= RDMA_MAX_QPS || mr < 1 || mr >= RDMA_MAX_MRS || !rdma_mrs[mr].active) return -1;
  if (offset < 0 || len < 0 || (size_t)offset + (size_t)len > rdma_mrs[mr].len) return -1;
  if (rdma_mode == 2) {
    free(rdma_loop_q[peer_id].data);
    rdma_loop_q[peer_id].data = (unsigned char *)malloc(len > 0 ? (size_t)len : 1);
    if (len > 0) memcpy(rdma_loop_q[peer_id].data, (char *)rdma_mrs[mr].ptr + offset, (size_t)len);
    rdma_loop_q[peer_id].len = (size_t)len;
    return 0;
  }
#if XO_HAS_IBVERBS_HDR
  struct ibv_qp *qp = (struct ibv_qp *)rdma_qps[peer_id].ibv_qp_ptr;
  struct ibv_mr *imr = (struct ibv_mr *)rdma_mrs[mr].ibv_mr_ptr;
  struct ibv_sge sge = {(uintptr_t)((char *)rdma_mrs[mr].ptr + offset), (uint32_t)len, imr->lkey};
  struct ibv_send_wr wr, *bad = NULL;
  memset(&wr, 0, sizeof(wr));
  if (len > 0) { wr.sg_list = &sge; wr.num_sge = 1; }
  wr.opcode = IBV_WR_SEND; wr.send_flags = IBV_SEND_SIGNALED;
  if (ibv_post_send(qp, &wr, &bad) != 0) return -1;
  struct ibv_wc wc;
  while (ibv_poll_cq(rdma_send_cq, 1, &wc) == 0) {}
  return wc.status == IBV_WC_SUCCESS ? 0 : -1;
#else
  return -1;
#endif
}

// Pre-post a receive WR before the peer calls xg_rdma_send to eliminate RNR NAK races on hardware RoCE/TB5.
int64_t xg_rdma_post_recv(int64_t peer_id, int64_t mr, int64_t offset, int64_t len) {
  if (rdma_mode == 0 || peer_id < 0 || peer_id >= RDMA_MAX_QPS || mr < 1 || mr >= RDMA_MAX_MRS || !rdma_mrs[mr].active) return -1;
  if (offset < 0 || len < 0 || (size_t)offset + (size_t)len > rdma_mrs[mr].len) return -1;
  if (rdma_mode == 2) return 0;
#if XO_HAS_IBVERBS_HDR
  struct ibv_qp *qp = (struct ibv_qp *)rdma_qps[peer_id].ibv_qp_ptr;
  struct ibv_mr *imr = (struct ibv_mr *)rdma_mrs[mr].ibv_mr_ptr;
  struct ibv_sge sge = {(uintptr_t)((char *)rdma_mrs[mr].ptr + offset), (uint32_t)len, imr->lkey};
  struct ibv_recv_wr wr, *bad = NULL;
  memset(&wr, 0, sizeof(wr));
  if (len > 0) { wr.sg_list = &sge; wr.num_sge = 1; }
  return ibv_post_recv(qp, &wr, &bad) == 0 ? 0 : -1;
#else
  return -1;
#endif
}

int64_t xg_rdma_poll_recv(int64_t peer_id, int64_t mr, int64_t offset, int64_t len) {
  if (rdma_mode == 0 || peer_id < 0 || peer_id >= RDMA_MAX_QPS || mr < 1 || mr >= RDMA_MAX_MRS || !rdma_mrs[mr].active) return -1;
  if (offset < 0 || len < 0 || (size_t)offset + (size_t)len > rdma_mrs[mr].len) return -1;
  if (rdma_mode == 2) {
    if (!rdma_loop_q[peer_id].data || rdma_loop_q[peer_id].len < (size_t)len) return -1;
    if (len > 0) memcpy((char *)rdma_mrs[mr].ptr + offset, rdma_loop_q[peer_id].data, (size_t)len);
    free(rdma_loop_q[peer_id].data);
    rdma_loop_q[peer_id].data = NULL;
    rdma_loop_q[peer_id].len = 0;
    return 0;
  }
#if XO_HAS_IBVERBS_HDR
  struct ibv_wc wc;
  while (ibv_poll_cq(rdma_recv_cq, 1, &wc) == 0) {}
  return wc.status == IBV_WC_SUCCESS ? 0 : -1;
#else
  return -1;
#endif
}

int64_t xg_rdma_recv(int64_t peer_id, int64_t mr, int64_t offset, int64_t len) {
  if (xg_rdma_post_recv(peer_id, mr, offset, len) != 0) return -1;
  return xg_rdma_poll_recv(peer_id, mr, offset, len);
}

int64_t xg_rdma_write(int64_t peer_id, int64_t local_mr, int64_t local_off, int64_t remote_addr, int64_t remote_rkey, int64_t len) {
  if (rdma_mode == 0 || local_mr < 1 || local_mr >= RDMA_MAX_MRS || !rdma_mrs[local_mr].active) return -1;
  if (local_off < 0 || len < 0 || (size_t)local_off + (size_t)len > rdma_mrs[local_mr].len) return -1;
  if (rdma_mode == 2) {
    // One-sided RDMA WRITE directly into remote MTLBuffer unified memory address
    if (!remote_addr) return -1;
    if (len > 0) memcpy((void *)(uintptr_t)remote_addr, (char *)rdma_mrs[local_mr].ptr + local_off, (size_t)len);
    return 0;
  }
#if XO_HAS_IBVERBS_HDR
  if (peer_id < 0 || peer_id >= RDMA_MAX_QPS || !rdma_qps[peer_id].active) return -1;
  struct ibv_qp *qp = (struct ibv_qp *)rdma_qps[peer_id].ibv_qp_ptr;
  struct ibv_mr *imr = (struct ibv_mr *)rdma_mrs[local_mr].ibv_mr_ptr;
  size_t max_chunk = rdma_max_msg_sz > 0 ? rdma_max_msg_sz : 0xfa0000;
  size_t sent = 0;
  do {
    size_t chunk = (size_t)len - sent;
    if (chunk > max_chunk) chunk = max_chunk;
    struct ibv_sge sge = {(uintptr_t)((char *)rdma_mrs[local_mr].ptr + local_off + sent), (uint32_t)chunk, imr->lkey};
    struct ibv_send_wr wr, *bad = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.sg_list = &sge; wr.num_sge = 1; wr.opcode = IBV_WR_RDMA_WRITE; wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = (uint64_t)remote_addr + (uint64_t)sent;
    wr.wr.rdma.rkey = (uint32_t)remote_rkey;
    if (ibv_post_send(qp, &wr, &bad) != 0) return -1;
    struct ibv_wc wc;
    while (ibv_poll_cq(rdma_send_cq, 1, &wc) == 0) {}
    if (wc.status != IBV_WC_SUCCESS) return -1;
    sent += chunk;
  } while (sent < (size_t)len);
  return 0;
#else
  (void)peer_id; (void)remote_addr; (void)remote_rkey;
  return -1;
#endif
}

// Pipelined multi-WR RDMA WRITE burst to saturate the 80 Gb/s TB5 link without SQ/CQ bubbles.
// Keeps up to `batch` WRs in flight (clamped to [1, 64]) and polls send_cq periodically.
int64_t xg_rdma_write_burst(
  int64_t peer_id,
  int64_t local_mr,
  int64_t local_off,
  int64_t remote_addr,
  int64_t remote_rkey,
  int64_t len,
  int64_t iters,
  int64_t batch
) {
  if (rdma_mode == 0 || local_mr < 1 || local_mr >= RDMA_MAX_MRS || !rdma_mrs[local_mr].active) return -1;
  if (local_off < 0 || len < 0 || iters <= 0 || (size_t)local_off + (size_t)len > rdma_mrs[local_mr].len) return -1;
  if (rdma_mode == 2) {
    if (!remote_addr) return -1;
    for (int64_t i = 0; i < iters; i++) {
      if (len > 0) memcpy((void *)(uintptr_t)remote_addr, (char *)rdma_mrs[local_mr].ptr + local_off, (size_t)len);
    }
    return 0;
  }
#if XO_HAS_IBVERBS_HDR
  if (peer_id < 0 || peer_id >= RDMA_MAX_QPS || !rdma_qps[peer_id].active) return -1;
  if (batch < 1) batch = 1;
  if (batch > 64) batch = 64;
  // Apple TB5 RQ/SQ ring holds 4095 MTU-sized packet descriptors total.
  // Chunk transfers > 512 KB into 512 KB WRs when batch > 1 (or 1 MB for single-WR) so
  // 2*batch in-flight WRs never exceed the 4095-packet hardware descriptor ring (-ENOMEM).
  int64_t chunk_len = len;
  int64_t sub_iters = iters;
  if (chunk_len > 524288) {
    int64_t n_chunks = (len + 524287) / 524288;
    chunk_len = (len + n_chunks - 1) / n_chunks;
    // Align chunk_len to 4096 B, cap to mr len
    chunk_len = (chunk_len + 4095) & ~4095LL;
    if ((size_t)chunk_len > rdma_mrs[local_mr].len) chunk_len = len;
    sub_iters = iters * ((len + chunk_len - 1) / chunk_len);
  }
  int64_t pkts_per_wr = (chunk_len + 4095) / 4096;
  if (pkts_per_wr < 1) pkts_per_wr = 1;
  int64_t max_batch = 1536 / pkts_per_wr; // keeps 2*batch*pkts <= 3072 < 4095
  if (max_batch < 1) max_batch = 1;
  if (batch > max_batch) batch = max_batch;
  len = chunk_len;
  iters = sub_iters;
  struct ibv_qp *qp = (struct ibv_qp *)rdma_qps[peer_id].ibv_qp_ptr;
  struct ibv_mr *imr = (struct ibv_mr *)rdma_mrs[local_mr].ibv_mr_ptr;
  struct ibv_sge sge = {(uintptr_t)((char *)rdma_mrs[local_mr].ptr + local_off), (uint32_t)len, imr->lkey};
  struct ibv_send_wr wr, *bad = NULL;
  memset(&wr, 0, sizeof(wr));
  wr.sg_list = &sge; wr.num_sge = 1; wr.opcode = IBV_WR_RDMA_WRITE;
  wr.wr.rdma.remote_addr = (uint64_t)remote_addr;
  wr.wr.rdma.rkey = (uint32_t)remote_rkey;
  int64_t inflight_sig = 0;
  for (int64_t i = 0; i < iters; i++) {
    int sig = ((i + 1) % batch == 0) || (i == iters - 1);
    wr.send_flags = sig ? IBV_SEND_SIGNALED : 0;
    if (ibv_post_send(qp, &wr, &bad) != 0) return -1;
    if (sig) {
      inflight_sig++;
      if (inflight_sig >= 2 || i == iters - 1) {
        struct ibv_wc wc;
        while (ibv_poll_cq(rdma_send_cq, 1, &wc) == 0) {}
        if (wc.status != IBV_WC_SUCCESS) return -1;
        inflight_sig--;
      }
    }
  }
  while (inflight_sig > 0) {
    struct ibv_wc wc;
    while (ibv_poll_cq(rdma_send_cq, 1, &wc) == 0) {}
    if (wc.status != IBV_WC_SUCCESS) return -1;
    inflight_sig--;
  }
  return 0;
#else
  (void)peer_id; (void)remote_addr; (void)remote_rkey; (void)batch;
  return -1;
#endif
}

static int cmp_i64(const void *a, const void *b) {
  int64_t va = *(const int64_t *)a, vb = *(const int64_t *)b;
  return (va > vb) - (va < vb);
}

// Pipelined zero-copy RDMA SEND/RECV sustained bandwidth benchmark (works on Apple TB5 IBV_QPT_UC & RC).
// Rank 1 pre-posts 2*batch RECV WRs and sends 64B credit ACKs every `batch` receives so UC never overflows RQ.
int64_t xg_rdma_bw_send_recv(
  int64_t peer_id,
  int64_t rank,
  int64_t send_mr,
  int64_t recv_mr,
  int64_t len,
  int64_t iters,
  int64_t batch
) {
  if (rdma_mode != 1 || peer_id < 0 || peer_id >= RDMA_MAX_QPS || !rdma_qps[peer_id].active) return -1;
  if (send_mr < 1 || send_mr >= RDMA_MAX_MRS || !rdma_mrs[send_mr].active) return -1;
  if (recv_mr < 1 || recv_mr >= RDMA_MAX_MRS || !rdma_mrs[recv_mr].active) return -1;
  if (len <= 0 || iters <= 0 || (size_t)len > rdma_mrs[send_mr].len || (size_t)len > rdma_mrs[recv_mr].len) return -1;
#if XO_HAS_IBVERBS_HDR
  if (batch < 1) batch = 1;
  if (batch > 64) batch = 64;
  // Apple TB5 RQ holds ~3 MB of posted RECV buffers at once (4095 x 1 KiB internal descriptors).
  // Keep 2 * batch * chunk_len <= 2 MB (e.g. 256 KB x 4 pipelined, or 1 MB x 1 sync) so post_recv never hits -ENOMEM.
  int64_t max_chunk = (batch > 1) ? 262144 : 1048576;
  int64_t chunk_len = len;
  int64_t sub_iters = iters;
  if (chunk_len > max_chunk) {
    int64_t n_chunks = (len + max_chunk - 1) / max_chunk;
    chunk_len = (len + n_chunks - 1) / n_chunks;
    chunk_len = (chunk_len + 4095) & ~4095LL;
    if ((size_t)chunk_len > rdma_mrs[send_mr].len) chunk_len = len;
    sub_iters = iters * ((len + chunk_len - 1) / chunk_len);
  }
  int64_t max_batch = 1048576 / chunk_len; // 2 * max_batch * chunk_len <= 2 MB
  if (max_batch < 1) max_batch = 1;
  if (batch > max_batch) batch = max_batch;
  len = chunk_len;
  iters = sub_iters;
  struct ibv_qp *qp = (struct ibv_qp *)rdma_qps[peer_id].ibv_qp_ptr;
  struct ibv_mr *smr = (struct ibv_mr *)rdma_mrs[send_mr].ibv_mr_ptr;
  struct ibv_mr *rmr = (struct ibv_mr *)rdma_mrs[recv_mr].ibv_mr_ptr;
  struct ibv_wc wc;
  if (rank == 0) {
    struct ibv_sge rsge = {(uintptr_t)rdma_mrs[recv_mr].ptr, 64, rmr->lkey};
    struct ibv_recv_wr rwr, *rbad = NULL;
    memset(&rwr, 0, sizeof(rwr));
    rwr.sg_list = &rsge; rwr.num_sge = 1;
    int64_t n_acks = 1 + (iters + batch - 1) / batch;
    int64_t pre_r = n_acks < 32 ? n_acks : 32;
    for (int64_t k = 0; k < pre_r; k++) {
      if (ibv_post_recv(qp, &rwr, &rbad) != 0) return -1;
    }
    int64_t posted_r = pre_r;

    while (ibv_poll_cq(rdma_recv_cq, 1, &wc) == 0) {}
    if (wc.status != IBV_WC_SUCCESS) return -1;
    if (posted_r < n_acks) {
      if (ibv_post_recv(qp, &rwr, &rbad) != 0) return -1;
      posted_r++;
    }

    struct ibv_sge ssge = {(uintptr_t)rdma_mrs[send_mr].ptr, (uint32_t)len, smr->lkey};
    struct ibv_send_wr swr, *sbad = NULL;
    memset(&swr, 0, sizeof(swr));
    swr.sg_list = &ssge; swr.num_sge = 1; swr.opcode = IBV_WR_SEND; swr.send_flags = IBV_SEND_SIGNALED;

    int64_t inflight = 0;
    int64_t credits = batch * 2;
    int64_t acks_done = 0;
    int64_t acks_need = (iters + batch - 1) / batch;

    for (int64_t i = 0; i < iters; i++) {
      while (credits == 0) {
        while (ibv_poll_cq(rdma_recv_cq, 1, &wc) == 0) {}
        if (wc.status != IBV_WC_SUCCESS) return -1;
        acks_done++;
        credits += batch;
        if (posted_r < n_acks) {
          if (ibv_post_recv(qp, &rwr, &rbad) != 0) return -1;
          posted_r++;
        }
      }
      if (ibv_post_send(qp, &swr, &sbad) != 0) return -1;
      inflight++;
      credits--;
      while (inflight >= batch) {
        int n = ibv_poll_cq(rdma_send_cq, 1, &wc);
        if (n > 0) {
          if (wc.status != IBV_WC_SUCCESS) return -1;
          inflight--;
        }
      }
    }
    while (inflight > 0) {
      while (ibv_poll_cq(rdma_send_cq, 1, &wc) == 0) {}
      if (wc.status != IBV_WC_SUCCESS) return -1;
      inflight--;
    }
    while (acks_done < acks_need) {
      while (ibv_poll_cq(rdma_recv_cq, 1, &wc) == 0) {}
      if (wc.status != IBV_WC_SUCCESS) return -1;
      acks_done++;
    }
    return 0;
  } else {
    struct ibv_sge rsge = {(uintptr_t)rdma_mrs[recv_mr].ptr, (uint32_t)len, rmr->lkey};
    struct ibv_recv_wr rwr, *rbad = NULL;
    memset(&rwr, 0, sizeof(rwr));
    rwr.sg_list = &rsge; rwr.num_sge = 1;

    struct ibv_sge asge = {(uintptr_t)rdma_mrs[send_mr].ptr, 64, smr->lkey};
    struct ibv_send_wr awr, *abad = NULL;
    memset(&awr, 0, sizeof(awr));
    awr.sg_list = &asge; awr.num_sge = 1; awr.opcode = IBV_WR_SEND; awr.send_flags = IBV_SEND_SIGNALED;

    int64_t pre = iters < (batch * 2) ? iters : (batch * 2);
    for (int64_t i = 0; i < pre; i++) {
      if (ibv_post_recv(qp, &rwr, &rbad) != 0) return -1;
    }
    int64_t posted = pre;

    usleep(2000);
    if (ibv_post_send(qp, &awr, &abad) != 0) return -1;
    while (ibv_poll_cq(rdma_send_cq, 1, &wc) == 0) {}
    if (wc.status != IBV_WC_SUCCESS) return -1;

    int64_t got = 0;
    while (got < iters) {
      while (ibv_poll_cq(rdma_recv_cq, 1, &wc) == 0) {}
      if (wc.status != IBV_WC_SUCCESS) return -1;
      got++;
      if (posted < iters) {
        if (ibv_post_recv(qp, &rwr, &rbad) != 0) return -1;
        posted++;
      }
      if ((got % batch == 0) || got == iters) {
        if (ibv_post_send(qp, &awr, &abad) != 0) return -1;
        while (ibv_poll_cq(rdma_send_cq, 1, &wc) == 0) {}
        if (wc.status != IBV_WC_SUCCESS) return -1;
      }
    }
    return 0;
  }
#else
  (void)peer_id; (void)rank; (void)send_mr; (void)recv_mr; (void)len; (void)iters; (void)batch;
  return -1;
#endif
}

static int64_t rdma_pp_last_min_ns = 0;

int64_t xg_rdma_pingpong_min_ns(void) {
  return rdma_pp_last_min_ns;
}

// Zero-copy RDMA SEND/RECV ping-pong latency benchmark (returns 1-way median ns on rank 0, 0 on rank 1, -1 on error).
// Works natively on Apple Thunderbolt 5 IBV_QPT_UC as well as RC.
int64_t xg_rdma_pingpong_ns(
  int64_t peer_id,
  int64_t rank,
  int64_t send_mr,
  int64_t recv_mr,
  int64_t remote_recv_addr,
  int64_t remote_recv_rkey,
  int64_t len,
  int64_t warmup,
  int64_t iters
) {
  (void)remote_recv_addr;
  (void)remote_recv_rkey;
  if (rdma_mode != 1 || peer_id < 0 || peer_id >= RDMA_MAX_QPS || !rdma_qps[peer_id].active) return -1;
  if (send_mr < 1 || send_mr >= RDMA_MAX_MRS || !rdma_mrs[send_mr].active) return -1;
  if (recv_mr < 1 || recv_mr >= RDMA_MAX_MRS || !rdma_mrs[recv_mr].active) return -1;
  if (len <= 0 || (size_t)len > rdma_mrs[send_mr].len || (size_t)len > rdma_mrs[recv_mr].len || iters <= 0) return -1;
#if XO_HAS_IBVERBS_HDR
  struct ibv_qp *qp = (struct ibv_qp *)rdma_qps[peer_id].ibv_qp_ptr;
  struct ibv_mr *smr = (struct ibv_mr *)rdma_mrs[send_mr].ibv_mr_ptr;
  struct ibv_mr *rmr = (struct ibv_mr *)rdma_mrs[recv_mr].ibv_mr_ptr;

  struct ibv_sge ssge = {(uintptr_t)rdma_mrs[send_mr].ptr, (uint32_t)len, smr->lkey};
  struct ibv_send_wr swr, *sbad = NULL;
  memset(&swr, 0, sizeof(swr));
  swr.sg_list = &ssge; swr.num_sge = 1; swr.opcode = IBV_WR_SEND; swr.send_flags = IBV_SEND_SIGNALED;

  struct ibv_sge rsge = {(uintptr_t)rdma_mrs[recv_mr].ptr, (uint32_t)len, rmr->lkey};
  struct ibv_recv_wr rwr, *rbad = NULL;
  memset(&rwr, 0, sizeof(rwr));
  rwr.sg_list = &rsge; rwr.num_sge = 1;

  int64_t total = warmup + iters;
  int64_t *samples = (rank == 0) ? (int64_t *)malloc((size_t)iters * sizeof(int64_t)) : NULL;
  struct ibv_wc wc;

  if (rank == 1) {
    int64_t pre = total < 2 ? total : 2;
    for (int64_t p = 0; p < pre; p++) {
      int st = ibv_post_recv(qp, &rwr, &rbad);
      if (st != 0) {
        fail([NSString stringWithFormat:@"pingpong r1 post_recv failed (len=%lld p=%lld st=%d)", (long long)len, (long long)p, st]);
        return -1;
      }
    }
    int64_t posted = pre;
    for (int64_t i = 0; i < total; i++) {
      while (ibv_poll_cq(rdma_recv_cq, 1, &wc) == 0) {}
      if (wc.status != IBV_WC_SUCCESS) {
        fail([NSString stringWithFormat:@"pingpong r1 recv wc error (len=%lld i=%lld status=%d)", (long long)len, (long long)i, (int)wc.status]);
        return -1;
      }
      int st = ibv_post_send(qp, &swr, &sbad);
      if (st != 0) {
        fail([NSString stringWithFormat:@"pingpong r1 post_send failed (len=%lld i=%lld st=%d)", (long long)len, (long long)i, st]);
        return -1;
      }
      if (posted < total) {
        int st2 = ibv_post_recv(qp, &rwr, &rbad);
        if (st2 != 0) {
          fail([NSString stringWithFormat:@"pingpong r1 repost_recv failed (len=%lld i=%lld st=%d)", (long long)len, (long long)i, st2]);
          return -1;
        }
        posted++;
      }
      while (ibv_poll_cq(rdma_send_cq, 1, &wc) == 0) {}
      if (wc.status != IBV_WC_SUCCESS) {
        fail([NSString stringWithFormat:@"pingpong r1 send wc error (len=%lld i=%lld status=%d)", (long long)len, (long long)i, (int)wc.status]);
        return -1;
      }
    }
    return 0;
  }

  usleep(5000);
  for (int64_t i = 0; i < total; i++) {
    if (ibv_post_recv(qp, &rwr, &rbad) != 0) { free(samples); return -1; }
    uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (ibv_post_send(qp, &swr, &sbad) != 0) { free(samples); return -1; }
    while (ibv_poll_cq(rdma_recv_cq, 1, &wc) == 0) {}
    uint64_t t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (wc.status != IBV_WC_SUCCESS) { free(samples); return -1; }
    while (ibv_poll_cq(rdma_send_cq, 1, &wc) == 0) {}
    if (wc.status != IBV_WC_SUCCESS) { free(samples); return -1; }
    if (i >= warmup) samples[i - warmup] = (int64_t)((t1 - t0) / 2);
  }
  int64_t med_ns = 0;
  if (samples) {
    qsort(samples, (size_t)iters, sizeof(int64_t), cmp_i64);
    rdma_pp_last_min_ns = samples[0];
    med_ns = samples[iters / 2];
    free(samples);
  }
  return med_ns;
#else
  (void)peer_id; (void)rank; (void)send_mr; (void)recv_mr;
  (void)len; (void)warmup; (void)iters;
  return -1;
#endif
}

int64_t xg_rdma_allreduce_sum_f32(const int64_t *mrs, int64_t n_ranks, int64_t offset, int64_t count) {
  if (rdma_mode == 0 || !mrs || n_ranks < 1 || offset < 0 || count < 0) return -1;
  size_t need = (size_t)offset + (size_t)count * sizeof(float);
  for (int64_t r = 0; r < n_ranks; r++) {
    int64_t m = mrs[r];
    if (m < 1 || m >= RDMA_MAX_MRS || !rdma_mrs[m].active || rdma_mrs[m].len < need) return -1;
  }
  float *dst0 = (float *)((char *)rdma_mrs[mrs[0]].ptr + offset);
  for (int64_t r = 1; r < n_ranks; r++) {
    const float *src = (const float *)((char *)rdma_mrs[mrs[r]].ptr + offset);
    for (int64_t i = 0; i < count; i++) dst0[i] += src[i];
  }
  for (int64_t r = 1; r < n_ranks; r++) {
    float *dst = (float *)((char *)rdma_mrs[mrs[r]].ptr + offset);
    memcpy(dst, dst0, (size_t)count * sizeof(float));
  }
  return 0;
}

// Hardware + loopback ring all-reduce SUM over F32 using one-sided IBV_WR_RDMA_WRITE.
// Each rank writes its local buffer to its right neighbor's `remote_scratch_addr`,
// synchronizes with its left neighbor, and accumulates `scratch` into `local`.
int64_t xg_rdma_ring_allreduce_sum_f32(
  int64_t rank,
  int64_t world_size,
  int64_t send_peer,
  int64_t recv_peer,
  int64_t local_mr,
  int64_t scratch_mr,
  int64_t remote_scratch_addr,
  int64_t remote_scratch_rkey,
  int64_t offset,
  int64_t count
) {
  if (rdma_mode == 0 || world_size < 1 || rank < 0 || rank >= world_size || offset < 0 || count < 0) return -1;
  if (world_size == 1 || count == 0) return 0;
  if (local_mr < 1 || local_mr >= RDMA_MAX_MRS || !rdma_mrs[local_mr].active) return -1;
  if (scratch_mr < 1 || scratch_mr >= RDMA_MAX_MRS || !rdma_mrs[scratch_mr].active) return -1;
  size_t nbytes = (size_t)count * sizeof(float);
  if ((size_t)offset + nbytes > rdma_mrs[local_mr].len || (size_t)offset + nbytes > rdma_mrs[scratch_mr].len) return -1;
  if (!remote_scratch_addr) return -1;

  float *local_f = (float *)((char *)rdma_mrs[local_mr].ptr + offset);
  float *scratch_f = (float *)((char *)rdma_mrs[scratch_mr].ptr + offset);
  for (int64_t step = 0; step < world_size - 1; step++) {
    if (rdma_mode == 1) {
      // Zero-copy two-sided RDMA SEND/RECV (works natively on Apple TB5 IBV_QPT_UC and RC)
      if (xg_rdma_post_recv(recv_peer, scratch_mr, offset, (int64_t)nbytes) != 0) return -1;
      if (xg_rdma_send(send_peer, local_mr, offset, (int64_t)nbytes) != 0) return -1;
      if (xg_rdma_poll_recv(recv_peer, scratch_mr, offset, (int64_t)nbytes) != 0) return -1;
    } else {
      if (xg_rdma_write(send_peer, local_mr, offset, remote_scratch_addr + offset, remote_scratch_rkey, (int64_t)nbytes) != 0) return -1;
    }
    for (int64_t i = 0; i < count; i++) {
      local_f[i] += scratch_f[i];
    }
  }
  return 0;
}

void xg_rdma_close(void) {
  for (int i = 1; i < RDMA_MAX_MRS; i++) {
    if (rdma_mrs[i].active) xg_rdma_dereg_buf(i);
  }
  for (int i = 0; i < RDMA_MAX_QPS; i++) {
#if XO_HAS_IBVERBS_HDR
    if (rdma_mode == 1 && rdma_qps[i].ibv_qp_ptr && fn_destroy_qp) {
      fn_destroy_qp((struct ibv_qp *)rdma_qps[i].ibv_qp_ptr);
    }
#endif
    free(rdma_loop_q[i].data);
    rdma_loop_q[i].data = NULL;
    rdma_loop_q[i].len = 0;
    memset(&rdma_qps[i], 0, sizeof(rdma_qps[i]));
  }
#if XO_HAS_IBVERBS_HDR
  if (rdma_send_cq && fn_destroy_cq) { fn_destroy_cq(rdma_send_cq); rdma_send_cq = NULL; }
  if (rdma_recv_cq && fn_destroy_cq) { fn_destroy_cq(rdma_recv_cq); rdma_recv_cq = NULL; }
  if (rdma_pd && fn_dealloc_pd) { fn_dealloc_pd(rdma_pd); rdma_pd = NULL; }
  if (rdma_ctx && fn_close_device) { fn_close_device(rdma_ctx); rdma_ctx = NULL; }
#endif
  rdma_mode = 0;
}
