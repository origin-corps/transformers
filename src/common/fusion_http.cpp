// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): new Fusion-authored TU.
// The HTTP wrapper is header-only (fusion_http.h, internal header over the
// vendored HTTP library linked PRIVATE to fusion-common). This TU exists
// so the wrapper header is compile-checked in the library build and so
// the fusion_http_get_free_port helper gains an externally visible anchor
// if a consumer needs it; behavior matches the pinned header-only code.

#include "fusion/common/fusion_http.h"

// Anchor: reference one pure helper so the header is instantiated.
namespace {
[[maybe_unused]] int fusion_http_anchor() { return fusion_http_get_free_port(); }
} // namespace
