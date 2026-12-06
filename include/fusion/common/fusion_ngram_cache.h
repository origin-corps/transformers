// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/ngram-cache.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Token type comes from the Fusion seam; n-gram size constants renamed.
#pragma once

#include "fusion/common/fusion_core_seam.h"

#include <unordered_map>
#include <string>
#include <vector>

#define FUSION_NGRAM_MIN    1
#define FUSION_NGRAM_MAX    4
#define FUSION_NGRAM_STATIC 2

// Data structures to map n-grams to empirical token probabilities:

struct fusion_ngram {
    fusion_token tokens[FUSION_NGRAM_MAX];

    fusion_ngram() {
        for (int i = 0; i < FUSION_NGRAM_MAX; ++i) {
            tokens[i] = FUSION_TOKEN_NULL;
        }
    }

    fusion_ngram(const fusion_token * input, const int ngram_size) {
        for (int i = 0; i < FUSION_NGRAM_MAX; ++i) {
            tokens[i] = i < ngram_size ? input[i] : FUSION_TOKEN_NULL;
        }
    }

    bool operator==(const fusion_ngram & other) const {
        for (int i = 0; i < FUSION_NGRAM_MAX; ++i) {
            if (tokens[i] != other.tokens[i]) {
                return false;
            }
        }
        return true;
    }
};

struct fusion_token_hash_function {
    size_t operator()(const fusion_token token) const {
        // see https://probablydance.com/2018/06/16/fibonacci-hashing-the-optimization-that-the-world-forgot-or-a-better-alternative-to-integer-modulo/
        return token * 11400714819323198485llu;
    }
};

struct fusion_ngram_hash_function {
    size_t operator()(const fusion_ngram & ngram) const {
        size_t hash = fusion_token_hash_function{}(ngram.tokens[0]);
        for (int i = 1; i < FUSION_NGRAM_MAX; ++i) {
            hash ^= fusion_token_hash_function{}(ngram.tokens[i]);
        }
        return hash;
    }
};

// token -> number of times token has been seen
typedef std::unordered_map<fusion_token, int32_t> fusion_ngram_cache_part;

// n-gram -> empirical distribution of following tokens
typedef std::unordered_map<fusion_ngram, fusion_ngram_cache_part, fusion_ngram_hash_function> fusion_ngram_cache;


// Update an ngram cache with tokens.
// ngram_cache:         the cache to modify.
// ngram_min/ngram_max: the min/max size of the ngrams to extract from inp_data.
// inp_data:            the token sequence with which to update ngram_cache.
// nnew:                how many new tokens have been appended to inp_data since the last call to this function.
// print_progress:      whether to print progress to stderr.
//
// In order to get correct results inp_data can ONLY BE APPENDED TO.
// Changes in the middle need a complete rebuild.
void fusion_ngram_cache_update(
    fusion_ngram_cache & ngram_cache, int ngram_min, int ngram_max, std::vector<fusion_token> & inp_data, int nnew, bool print_progress);

// Try to draft tokens from ngram caches.
// inp:                the tokens generated so far.
// draft:              the token sequence to draft. Expected to initially contain the previously sampled token.
// n_draft:            maximum number of tokens to add to draft.
// ngram_min/gram_max: the min/max size of the ngrams in nc_context and nc_dynamic.
// nc_context:         ngram cache based on current context.
// nc_dynamic:         ngram cache based on previous user generations.
// nc_static:          ngram cache generated from a large text corpus, used for validation.
void fusion_ngram_cache_draft(
    std::vector<fusion_token> & inp, std::vector<fusion_token> & draft, int n_draft, int ngram_min, int ngram_max,
    fusion_ngram_cache & nc_context, fusion_ngram_cache & nc_dynamic, fusion_ngram_cache & nc_static);

// Save an ngram cache to a file.
// ngram_cache: the ngram cache to save.
// filename:    the path under which to save the ngram cache.
void fusion_ngram_cache_save(fusion_ngram_cache & ngram_cache, const std::string & filename);

// Load an ngram cache saved with fusion_ngram_cache_save.
// filename: the path from which to load the ngram cache.
// returns:  an ngram cache containing the information saved to filename.
fusion_ngram_cache fusion_ngram_cache_load(const std::string & filename);

// Merge two ngram caches.
// ngram_cache_target: the ngram cache to which to add the information from ngram_cache_add.
// ngram_cache_add:    the ngram cache to add to ngram_cache_target.
void fusion_ngram_cache_merge(fusion_ngram_cache & ngram_cache_target, fusion_ngram_cache & ngram_cache_add);
