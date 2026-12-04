// Minimal C shim for optional runtime LLGuidance constrained decoding.
// Dynamically loads libllguidance.{dylib,so} / llguidance.dll on first use
// (via XO_LLGUIDANCE_LIB or standard library search paths) so Xo builds
// with zero Rust or external library dependencies.
// Handles are positive int64 values; 0 indicates failure and xollg_last_error()
// holds the error text.
#ifndef XOLLG_H
#define XOLLG_H

#include <stdint.h>

typedef struct xollg_bytes {
  const void *p;
  int64_t n;
} xollg_bytes;

// Availability & dynamic loading.
int64_t xollg_available(void);
int64_t xollg_load(const char *path);
const char *xollg_last_error(void);

// Fast O(1) lookup for an already-cached tokenizer by (vocab_size, tok_eos, fingerprint).
// Returns handle > 0 on hit, 0 on miss.
int64_t xollg_tokenizer_find(int64_t vocab_size, int64_t tok_eos, int64_t fp);

// Cached tokenizer creation from packed buffer:
//   [vocab_size * 4 bytes of little-endian uint32 token lengths | concatenated token bytes].
// Special tokens should be prefixed with byte 0xFF (matching llguidance's convention).
int64_t xollg_tokenizer_get(int64_t vocab_size, int64_t tok_eos, int64_t fp,
                            const unsigned char *data, int64_t n);
void xollg_tokenizer_free(int64_t tok_h);

// Matcher lifecycle & per-token mask computation.
// kind: "json_schema" (or "json"), "json_object", "lark", "regex", "llguidance".
int64_t xollg_matcher_new(int64_t tok_h, const char *kind, const char *data);
int64_t xollg_matcher_mask_size(int64_t m_h);
xollg_bytes xollg_matcher_mask(int64_t m_h);
int64_t xollg_matcher_consume(int64_t m_h, int64_t tok);
int64_t xollg_matcher_is_stopped(int64_t m_h);
int64_t xollg_matcher_is_accepting(int64_t m_h);
xollg_bytes xollg_matcher_ff_tokens(int64_t m_h);
int64_t xollg_matcher_rollback(int64_t m_h, int64_t n);
int64_t xollg_matcher_reset(int64_t m_h);
void xollg_matcher_free(int64_t m_h);

// Diagnostic counter of live (unfreed) matchers.
int64_t xollg_live_matchers(void);

#endif
