// Optional dynamic loader & handle manager for guidance-ai/llguidance (v1.0.x C ABI).
// Compiles cleanly on macOS, Linux, and Windows with no external headers or SDKs.
#include "xollg.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE llg_lib_t;
typedef CRITICAL_SECTION llg_mutex_t;
static llg_mutex_t g_mu;
static INIT_ONCE g_mu_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK init_mu_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
  (void)once;
  (void)param;
  (void)ctx;
  InitializeCriticalSection(&g_mu);
  return TRUE;
}
static void mu_lock(void) {
  InitOnceExecuteOnce(&g_mu_once, init_mu_cb, NULL, NULL);
  EnterCriticalSection(&g_mu);
}
static void mu_unlock(void) { LeaveCriticalSection(&g_mu); }
static llg_lib_t llg_dlopen(const char *p) { return LoadLibraryA(p); }
static void *llg_dlsym(llg_lib_t h, const char *s) { return (void *)GetProcAddress(h, s); }
static void llg_dlclose(llg_lib_t h) {
  if (h) FreeLibrary(h);
}
#define XOLLG_TLS __declspec(thread)
#else
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
typedef void *llg_lib_t;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static void mu_lock(void) { pthread_mutex_lock(&g_mu); }
static void mu_unlock(void) { pthread_mutex_unlock(&g_mu); }
static llg_lib_t llg_dlopen(const char *p) { return dlopen(p, RTLD_LAZY | RTLD_LOCAL); }
static void *llg_dlsym(llg_lib_t h, const char *s) { return dlsym(h, s); }
static void llg_dlclose(llg_lib_t h) {
  if (h) dlclose(h);
}
#define XOLLG_TLS _Thread_local
#endif

// ---- llguidance v1.0.x C ABI structs (exact layout match with parser/llguidance.h) ----

typedef struct LlgTokenizer LlgTokenizer;
typedef struct LlgMatcher LlgMatcher;

typedef struct LlgParserLimits {
  size_t max_items_in_row;
  uint64_t initial_lexer_fuel;
  uint64_t step_lexer_fuel;
  size_t step_max_items;
  size_t max_lexer_states;
  size_t max_grammar_size;
  bool precompute_large_lexemes;
} LlgParserLimits;

typedef struct LlgConstraintInit {
  const LlgTokenizer *tokenizer;
  uint32_t log_buffer_level;
  uint32_t log_stderr_level;
  bool ff_tokens_ok;
  bool backtrack_ok;
  LlgParserLimits limits;
} LlgConstraintInit;

typedef size_t (*LlgTokenizeFn)(const void *user_data, const uint8_t *bytes, size_t bytes_len,
                                uint32_t *output_tokens, size_t output_tokens_len);

typedef struct LlgTokenizerInit {
  uint32_t vocab_size;
  uint32_t tok_eos;
  const uint32_t *token_lens;
  const uint8_t *token_bytes;
  const char *tokenizer_json;
  bool tokenize_assumes_string;
  LlgTokenizeFn tokenize_fn;
  bool use_approximate_greedy_tokenize_fn;
  const void *tokenize_user_data;
  const char *const *slices;
} LlgTokenizerInit;

// ---- Dynamic symbol table ----

typedef LlgTokenizer *(*fn_new_tokenizer)(const LlgTokenizerInit *, char *, size_t);
typedef LlgTokenizer *(*fn_clone_tokenizer)(const LlgTokenizer *);
typedef void (*fn_free_tokenizer)(LlgTokenizer *);
typedef void (*fn_constraint_init_defaults)(LlgConstraintInit *, const LlgTokenizer *);
typedef LlgMatcher *(*fn_new_matcher)(const LlgConstraintInit *, const char *, const char *);
typedef const char *(*fn_matcher_get_error)(LlgMatcher *);
typedef size_t (*fn_matcher_get_mask_byte_size)(LlgMatcher *);
typedef int32_t (*fn_matcher_compute_mask_into)(LlgMatcher *, uint32_t *, size_t);
typedef int32_t (*fn_matcher_consume_token)(LlgMatcher *, uint32_t);
typedef bool (*fn_matcher_is_stopped)(const LlgMatcher *);
typedef bool (*fn_matcher_is_accepting)(LlgMatcher *);
typedef int32_t (*fn_matcher_compute_ff_tokens)(LlgMatcher *, uint32_t *, size_t);
typedef int32_t (*fn_matcher_rollback)(LlgMatcher *, size_t);
typedef int32_t (*fn_matcher_reset)(LlgMatcher *);
typedef void (*fn_free_matcher)(LlgMatcher *);

typedef struct {
  int init_done;
  int loaded;
  llg_lib_t lib;
  fn_new_tokenizer new_tokenizer;
  fn_clone_tokenizer clone_tokenizer;
  fn_free_tokenizer free_tokenizer;
  fn_constraint_init_defaults constraint_init_defaults;
  fn_new_matcher new_matcher;
  fn_matcher_get_error matcher_get_error;
  fn_matcher_get_mask_byte_size matcher_get_mask_byte_size;
  fn_matcher_compute_mask_into matcher_compute_mask_into;
  fn_matcher_consume_token matcher_consume_token;
  fn_matcher_is_stopped matcher_is_stopped;
  fn_matcher_is_accepting matcher_is_accepting;
  fn_matcher_compute_ff_tokens matcher_compute_ff_tokens;
  fn_matcher_rollback matcher_rollback;
  fn_matcher_reset matcher_reset;
  fn_free_matcher free_matcher;
} LlgApi;

static LlgApi G;

static XOLLG_TLS char g_err[1024];

static void set_err(const char *msg) {
  if (!msg) {
    g_err[0] = '\0';
    return;
  }
  size_t n = strlen(msg);
  if (n >= sizeof(g_err)) n = sizeof(g_err) - 1;
  memcpy(g_err, msg, n);
  g_err[n] = '\0';
}

const char *xollg_last_error(void) { return g_err; }

static int bind_symbols(llg_lib_t lib) {
#define LOAD_SYM(field, sym)                                     \
  do {                                                           \
    void *p = llg_dlsym(lib, sym);                               \
    if (!p) {                                                    \
      set_err("llguidance missing symbol: " sym);                \
      return 0;                                                  \
    }                                                            \
    memcpy(&G.field, &p, sizeof(p));                             \
  } while (0)

  LOAD_SYM(new_tokenizer, "llg_new_tokenizer");
  LOAD_SYM(clone_tokenizer, "llg_clone_tokenizer");
  LOAD_SYM(free_tokenizer, "llg_free_tokenizer");
  LOAD_SYM(constraint_init_defaults, "llg_constraint_init_set_defaults");
  LOAD_SYM(new_matcher, "llg_new_matcher");
  LOAD_SYM(matcher_get_error, "llg_matcher_get_error");
  LOAD_SYM(matcher_get_mask_byte_size, "llg_matcher_get_mask_byte_size");
  LOAD_SYM(matcher_compute_mask_into, "llg_matcher_compute_mask_into");
  LOAD_SYM(matcher_consume_token, "llg_matcher_consume_token");
  LOAD_SYM(matcher_is_stopped, "llg_matcher_is_stopped");
  LOAD_SYM(matcher_is_accepting, "llg_matcher_is_accepting");
  LOAD_SYM(matcher_compute_ff_tokens, "llg_matcher_compute_ff_tokens");
  LOAD_SYM(matcher_rollback, "llg_matcher_rollback");
  LOAD_SYM(matcher_reset, "llg_matcher_reset");
  LOAD_SYM(free_matcher, "llg_free_matcher");
#undef LOAD_SYM
  return 1;
}

static int try_open_path(const char *path) {
  if (!path || !path[0]) return 0;
  llg_lib_t lib = llg_dlopen(path);
  if (!lib) return 0;
  if (!bind_symbols(lib)) {
    llg_dlclose(lib);
    return 0;
  }
  G.lib = lib;
  G.loaded = 1;
  G.init_done = 1;
  set_err("");
  return 1;
}

static int ensure_loaded_locked(void) {
  if (G.loaded) return 1;
  if (G.init_done) {
    set_err("libllguidance not found; set XO_LLGUIDANCE_LIB to libllguidance.{dylib,so}/llguidance.dll");
    return 0;
  }
  G.init_done = 1;
  const char *env_path = getenv("XO_LLGUIDANCE_LIB");
  if (env_path && env_path[0]) {
    if (try_open_path(env_path)) return 1;
  }
  // Check for a sibling libllguidance next to the running executable (works from any cwd).
  {
    char exe_buf[4096];
    size_t exe_len = 0;
#ifdef _WIN32
    DWORD n = GetModuleFileNameA(NULL, exe_buf, (DWORD)(sizeof(exe_buf) - 1));
    if (n > 0 && n < sizeof(exe_buf) - 1) exe_len = (size_t)n;
#elif defined(__APPLE__)
    uint32_t sz = (uint32_t)sizeof(exe_buf);
    if (_NSGetExecutablePath(exe_buf, &sz) == 0) exe_len = strlen(exe_buf);
#else
    ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
      exe_buf[n] = '\0';
      exe_len = (size_t)n;
    }
#endif
    if (exe_len > 0) {
      char *slash = strrchr(exe_buf, '/');
#ifdef _WIN32
      char *bslash = strrchr(exe_buf, '\\');
      if (bslash && (!slash || bslash > slash)) slash = bslash;
#endif
      if (slash) {
        size_t dir_len = (size_t)(slash - exe_buf);
        char sib[4096];
#ifdef _WIN32
        const char *lib_name = "llguidance.dll";
#elif defined(__APPLE__)
        const char *lib_name = "libllguidance.dylib";
#else
        const char *lib_name = "libllguidance.so";
#endif
        if (dir_len + 1 + strlen(lib_name) + 1 < sizeof(sib)) {
          memcpy(sib, exe_buf, dir_len);
          sib[dir_len] = '/';
          strcpy(sib + dir_len + 1, lib_name);
          if (try_open_path(sib)) return 1;
        }
      }
    }
  }
#ifdef _WIN32
  const char *candidates[] = {"llguidance.dll", "libllguidance.dll", "bin\\llguidance.dll", NULL};
#elif defined(__APPLE__)
  const char *candidates[] = {
      "libllguidance.dylib",
      "bin/libllguidance.dylib",
      "/usr/local/lib/libllguidance.dylib",
      "/opt/homebrew/lib/libllguidance.dylib",
      NULL,
  };
#else
  const char *candidates[] = {
      "libllguidance.so",
      "libllguidance.so.1",
      "bin/libllguidance.so",
      "/usr/local/lib/libllguidance.so",
      NULL,
  };
#endif
  for (int i = 0; candidates[i] != NULL; i++) {
    if (try_open_path(candidates[i])) return 1;
  }
  set_err("libllguidance not found; set XO_LLGUIDANCE_LIB to libllguidance.{dylib,so}/llguidance.dll");
  return 0;
}

int64_t xollg_available(void) {
  mu_lock();
  int ok = ensure_loaded_locked();
  mu_unlock();
  return ok ? 1 : 0;
}

int64_t xollg_load(const char *path) {
  if (!path || !path[0]) {
    set_err("xollg_load: empty path");
    return 0;
  }
  mu_lock();
  if (G.loaded) {
    mu_unlock();
    return 1;
  }
  int ok = try_open_path(path);
  if (!ok && g_err[0] == '\0') {
    set_err("xollg_load: failed to open shared library");
  }
  mu_unlock();
  return ok ? 1 : 0;
}

// ---- Tokenizer cache + handle table ----

typedef struct {
  int in_use;
  uint32_t vocab_size;
  uint32_t tok_eos;
  int64_t fp;
  uint64_t hash;
  LlgTokenizer *tok;
} TokSlot;

typedef struct {
  int in_use;
  LlgMatcher *m;
  LlgTokenizer *tok;  // cloned ref kept alive while matcher exists
  uint32_t *mask_buf;
  size_t mask_bytes;
  uint32_t *ff_buf;
} MatcherSlot;

static TokSlot *g_toks = NULL;
static int64_t g_toks_cap = 0;

static MatcherSlot *g_matchers = NULL;
static int64_t g_matchers_cap = 0;
static int64_t g_live_matchers = 0;

static uint64_t fnv1a_bytes(uint64_t h, const unsigned char *p, int64_t n) {
  for (int64_t i = 0; i < n; i++) {
    h ^= (uint64_t)p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

static int64_t alloc_tok_slot_locked(void) {
  for (int64_t i = 1; i < g_toks_cap; i++) {
    if (!g_toks[i].in_use) return i;
  }
  int64_t ncap = g_toks_cap < 16 ? 16 : g_toks_cap * 2;
  TokSlot *nt = (TokSlot *)calloc((size_t)ncap, sizeof(TokSlot));
  if (!nt) return 0;
  if (g_toks) {
    memcpy(nt, g_toks, (size_t)g_toks_cap * sizeof(TokSlot));
    free(g_toks);
  }
  int64_t idx = g_toks_cap == 0 ? 1 : g_toks_cap;
  g_toks = nt;
  g_toks_cap = ncap;
  return idx;
}

static int64_t alloc_matcher_slot_locked(void) {
  for (int64_t i = 1; i < g_matchers_cap; i++) {
    if (!g_matchers[i].in_use) return i;
  }
  int64_t ncap = g_matchers_cap < 32 ? 32 : g_matchers_cap * 2;
  MatcherSlot *nm = (MatcherSlot *)calloc((size_t)ncap, sizeof(MatcherSlot));
  if (!nm) return 0;
  if (g_matchers) {
    memcpy(nm, g_matchers, (size_t)g_matchers_cap * sizeof(MatcherSlot));
    free(g_matchers);
  }
  int64_t idx = g_matchers_cap == 0 ? 1 : g_matchers_cap;
  g_matchers = nm;
  g_matchers_cap = ncap;
  return idx;
}

int64_t xollg_tokenizer_find(int64_t vocab_size, int64_t tok_eos, int64_t fp) {
  if (vocab_size <= 0 || tok_eos < 0 || tok_eos >= vocab_size) return 0;
  mu_lock();
  if (!G.loaded) {
    mu_unlock();
    return 0;
  }
  for (int64_t i = 1; i < g_toks_cap; i++) {
    if (g_toks[i].in_use && g_toks[i].vocab_size == (uint32_t)vocab_size &&
        g_toks[i].tok_eos == (uint32_t)tok_eos && g_toks[i].fp == fp) {
      mu_unlock();
      return i;
    }
  }
  mu_unlock();
  return 0;
}

int64_t xollg_tokenizer_get(int64_t vocab_size, int64_t tok_eos, int64_t fp,
                            const unsigned char *data, int64_t n) {
  if (vocab_size <= 0 || tok_eos < 0 || tok_eos >= vocab_size) {
    set_err("xollg_tokenizer_get: invalid vocab_size or tok_eos");
    return 0;
  }
  int64_t lens_n = vocab_size * 4;
  if (!data || n < lens_n) {
    set_err("xollg_tokenizer_get: packed buffer too small");
    return 0;
  }
  const unsigned char *lens_le32 = data;
  const unsigned char *tok_bytes = data + lens_n;
  int64_t tok_bytes_n = n - lens_n;

  uint64_t h = 14695981039346656037ULL;
  h = fnv1a_bytes(h, data, n);

  mu_lock();
  if (!ensure_loaded_locked()) {
    mu_unlock();
    return 0;
  }

  // Return cached tokenizer handle if identical vocab + EOS already built.
  for (int64_t i = 1; i < g_toks_cap; i++) {
    if (g_toks[i].in_use && g_toks[i].vocab_size == (uint32_t)vocab_size &&
        g_toks[i].tok_eos == (uint32_t)tok_eos && g_toks[i].hash == h) {
      mu_unlock();
      set_err("");
      return i;
    }
  }

  // Decode little-endian uint32 lengths safely (alignment-independent).
  uint32_t *lens = (uint32_t *)malloc((size_t)vocab_size * sizeof(uint32_t));
  if (!lens) {
    mu_unlock();
    set_err("xollg_tokenizer_get: out of memory");
    return 0;
  }
  uint64_t total = 0;
  for (int64_t i = 0; i < vocab_size; i++) {
    const unsigned char *p = lens_le32 + i * 4;
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
                 ((uint32_t)p[3] << 24);
    lens[i] = v;
    total += v;
  }
  if (total != (uint64_t)tok_bytes_n) {
    free(lens);
    mu_unlock();
    set_err("xollg_tokenizer_get: sum(token_lens) != tok_bytes_n");
    return 0;
  }

  LlgTokenizerInit tinit;
  memset(&tinit, 0, sizeof(tinit));
  tinit.vocab_size = (uint32_t)vocab_size;
  tinit.tok_eos = (uint32_t)tok_eos;
  tinit.token_lens = lens;
  tinit.token_bytes = tok_bytes ? tok_bytes : (const unsigned char *)"";
  tinit.tokenizer_json = NULL;
  tinit.tokenize_assumes_string = true;
  tinit.tokenize_fn = NULL;
  tinit.use_approximate_greedy_tokenize_fn = true;
  tinit.tokenize_user_data = NULL;
  tinit.slices = NULL;

  char err_buf[1024];
  err_buf[0] = '\0';
  LlgTokenizer *tok = G.new_tokenizer(&tinit, err_buf, sizeof(err_buf));
  free(lens);
  if (!tok) {
    mu_unlock();
    set_err(err_buf[0] ? err_buf : "llg_new_tokenizer failed");
    return 0;
  }

  int64_t slot = alloc_tok_slot_locked();
  if (slot <= 0) {
    G.free_tokenizer(tok);
    mu_unlock();
    set_err("xollg_tokenizer_get: out of memory");
    return 0;
  }
  g_toks[slot].in_use = 1;
  g_toks[slot].vocab_size = (uint32_t)vocab_size;
  g_toks[slot].tok_eos = (uint32_t)tok_eos;
  g_toks[slot].fp = fp;
  g_toks[slot].hash = h;
  g_toks[slot].tok = tok;
  mu_unlock();
  set_err("");
  return slot;
}

void xollg_tokenizer_free(int64_t tok_h) {
  // Cached tokenizers stay resident across requests for fast reuse.
  (void)tok_h;
}

int64_t xollg_matcher_new(int64_t tok_h, const char *kind, const char *data) {
  if (!kind || !kind[0]) {
    set_err("xollg_matcher_new: empty grammar kind");
    return 0;
  }
  mu_lock();
  if (!ensure_loaded_locked()) {
    mu_unlock();
    return 0;
  }
  if (tok_h <= 0 || tok_h >= g_toks_cap || !g_toks[tok_h].in_use || !g_toks[tok_h].tok) {
    mu_unlock();
    set_err("xollg_matcher_new: invalid tokenizer handle");
    return 0;
  }
  LlgTokenizer *tok_ref = G.clone_tokenizer(g_toks[tok_h].tok);
  mu_unlock();

  if (!tok_ref) {
    set_err("llg_clone_tokenizer failed");
    return 0;
  }

  LlgConstraintInit cinit;
  memset(&cinit, 0, sizeof(cinit));
  G.constraint_init_defaults(&cinit, tok_ref);
  cinit.log_stderr_level = 0;
  const char *log_env = getenv("LLGUIDANCE_LOG_LEVEL");
  if (log_env && log_env[0]) {
    cinit.log_stderr_level = (uint32_t)atoi(log_env);
  }

  LlgMatcher *m = G.new_matcher(&cinit, kind, data ? data : "");
  if (!m) {
    G.free_tokenizer(tok_ref);
    set_err("llg_new_matcher returned NULL");
    return 0;
  }
  const char *merr = G.matcher_get_error(m);
  if (merr && merr[0]) {
    set_err(merr);
    G.free_matcher(m);
    G.free_tokenizer(tok_ref);
    return 0;
  }

  size_t mbytes = G.matcher_get_mask_byte_size(m);
  uint32_t *mbuf = (uint32_t *)calloc(1, mbytes > 0 ? mbytes : 4);
  if (!mbuf) {
    G.free_matcher(m);
    G.free_tokenizer(tok_ref);
    set_err("xollg_matcher_new: out of memory for mask buffer");
    return 0;
  }

  uint32_t *ffbuf = (uint32_t *)calloc(128, sizeof(uint32_t));
  if (!ffbuf) {
    free(mbuf);
    G.free_matcher(m);
    G.free_tokenizer(tok_ref);
    set_err("xollg_matcher_new: out of memory for ff buffer");
    return 0;
  }

  mu_lock();
  int64_t slot = alloc_matcher_slot_locked();
  if (slot <= 0) {
    mu_unlock();
    free(ffbuf);
    free(mbuf);
    G.free_matcher(m);
    G.free_tokenizer(tok_ref);
    set_err("xollg_matcher_new: out of memory");
    return 0;
  }
  g_matchers[slot].in_use = 1;
  g_matchers[slot].m = m;
  g_matchers[slot].tok = tok_ref;
  g_matchers[slot].mask_buf = mbuf;
  g_matchers[slot].mask_bytes = mbytes;
  g_matchers[slot].ff_buf = ffbuf;
  g_live_matchers++;
  mu_unlock();
  set_err("");
  return slot;
}

static MatcherSlot *get_matcher_locked(int64_t m_h) {
  if (m_h <= 0 || m_h >= g_matchers_cap || !g_matchers[m_h].in_use || !g_matchers[m_h].m) {
    return NULL;
  }
  return &g_matchers[m_h];
}

int64_t xollg_matcher_mask_size(int64_t m_h) {
  mu_lock();
  MatcherSlot *s = get_matcher_locked(m_h);
  int64_t n = s ? (int64_t)s->mask_bytes : 0;
  mu_unlock();
  return n;
}

xollg_bytes xollg_matcher_mask(int64_t m_h) {
  xollg_bytes empty = {NULL, 0};
  mu_lock();
  MatcherSlot *s = get_matcher_locked(m_h);
  if (!s) {
    mu_unlock();
    set_err("xollg_matcher_mask: invalid matcher handle");
    return empty;
  }
  LlgMatcher *m = s->m;
  uint32_t *buf = s->mask_buf;
  size_t mbytes = s->mask_bytes;
  mu_unlock();

  if (G.matcher_compute_mask_into(m, buf, mbytes) != 0) {
    const char *merr = G.matcher_get_error(m);
    set_err(merr && merr[0] ? merr : "llg_matcher_compute_mask_into failed");
    return empty;
  }
  set_err("");
  xollg_bytes out = {buf, (int64_t)mbytes};
  return out;
}

int64_t xollg_matcher_consume(int64_t m_h, int64_t tok) {
  if (tok < 0) return -1;
  mu_lock();
  MatcherSlot *s = get_matcher_locked(m_h);
  if (!s) {
    mu_unlock();
    set_err("xollg_matcher_consume: invalid matcher handle");
    return -1;
  }
  LlgMatcher *m = s->m;
  mu_unlock();

  if (G.matcher_consume_token(m, (uint32_t)tok) != 0) {
    const char *merr = G.matcher_get_error(m);
    set_err(merr && merr[0] ? merr : "llg_matcher_consume_token failed");
    return -1;
  }
  set_err("");
  return 0;
}

int64_t xollg_matcher_is_stopped(int64_t m_h) {
  mu_lock();
  MatcherSlot *s = get_matcher_locked(m_h);
  if (!s) {
    mu_unlock();
    return 1;
  }
  LlgMatcher *m = s->m;
  mu_unlock();
  return G.matcher_is_stopped(m) ? 1 : 0;
}

int64_t xollg_matcher_is_accepting(int64_t m_h) {
  mu_lock();
  MatcherSlot *s = get_matcher_locked(m_h);
  if (!s) {
    mu_unlock();
    return 0;
  }
  LlgMatcher *m = s->m;
  mu_unlock();
  return G.matcher_is_accepting(m) ? 1 : 0;
}

xollg_bytes xollg_matcher_ff_tokens(int64_t m_h) {
  xollg_bytes empty = {NULL, 0};
  mu_lock();
  MatcherSlot *s = get_matcher_locked(m_h);
  if (!s) {
    mu_unlock();
    return empty;
  }
  LlgMatcher *m = s->m;
  uint32_t *ff = s->ff_buf;
  mu_unlock();

  int32_t n = G.matcher_compute_ff_tokens(m, ff, 128);
  if (n <= 0) return empty;
  xollg_bytes out = {ff, (int64_t)n * 4};
  return out;
}

int64_t xollg_matcher_rollback(int64_t m_h, int64_t n) {
  if (n < 0) return -1;
  mu_lock();
  MatcherSlot *s = get_matcher_locked(m_h);
  if (!s) {
    mu_unlock();
    return -1;
  }
  LlgMatcher *m = s->m;
  mu_unlock();
  return G.matcher_rollback(m, (size_t)n) == 0 ? 0 : -1;
}

int64_t xollg_matcher_reset(int64_t m_h) {
  mu_lock();
  MatcherSlot *s = get_matcher_locked(m_h);
  if (!s) {
    mu_unlock();
    return -1;
  }
  LlgMatcher *m = s->m;
  mu_unlock();
  return G.matcher_reset(m) == 0 ? 0 : -1;
}

void xollg_matcher_free(int64_t m_h) {
  mu_lock();
  MatcherSlot *s = get_matcher_locked(m_h);
  if (!s) {
    mu_unlock();
    return;
  }
  LlgMatcher *m = s->m;
  LlgTokenizer *tok = s->tok;
  uint32_t *mbuf = s->mask_buf;
  uint32_t *ffbuf = s->ff_buf;
  memset(s, 0, sizeof(*s));
  g_live_matchers--;
  mu_unlock();

  if (m) G.free_matcher(m);
  if (tok) G.free_tokenizer(tok);
  free(mbuf);
  free(ffbuf);
}

int64_t xollg_live_matchers(void) {
  mu_lock();
  int64_t n = g_live_matchers;
  mu_unlock();
  return n;
}
