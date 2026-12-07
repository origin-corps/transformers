#include "quant/staircheck.h"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <random>

namespace quant {

// Self-contained pure-C++ SHA-256 (FIPS 180-4) for D-41 content hashing.

namespace {

struct SHA256Ctx { uint32_t s[8]; uint64_t bitlen; uint8_t buf[64]; size_t buflen; };
inline uint32_t rotr(uint32_t x, uint32_t n){ return (x>>n)|(x<<(32-n)); }
const uint32_t K[64]={
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
void sha256_init(SHA256Ctx&c){ static const uint32_t H0[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19}; for(int i=0;i<8;i++)c.s[i]=H0[i]; c.bitlen=0; c.buflen=0; }
void sha256_block(SHA256Ctx&c,const uint8_t*block){ uint32_t w[64]; for(int i=0;i<16;i++) w[i]=((uint32_t)block[i*4]<<24)|((uint32_t)block[i*4+1]<<16)|((uint32_t)block[i*4+2]<<8)|((uint32_t)block[i*4+3]); for(int i=16;i<64;i++){ uint32_t s0=rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3); uint32_t s1=rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10); w[i]=w[i-16]+s0+w[i-7]+s1; } uint32_t a=c.s[0],b=c.s[1],cc=c.s[2],d=c.s[3],e=c.s[4],f=c.s[5],g=c.s[6],h=c.s[7]; for(int i=0;i<64;i++){ uint32_t S1=rotr(e,6)^rotr(e,11)^rotr(e,25); uint32_t ch=(e&f)^((~e)&g); uint32_t t1=h+S1+ch+K[i]+w[i]; uint32_t S0=rotr(a,2)^rotr(a,13)^rotr(a,22); uint32_t maj=(a&b)^(a&cc)^(b&cc); uint32_t t2=S0+maj; h=g;g=f;f=e;e=d+t1;d=cc;cc=b;b=a;a=t1+t2; } c.s[0]+=a;c.s[1]+=b;c.s[2]+=cc;c.s[3]+=d;c.s[4]+=e;c.s[5]+=f;c.s[6]+=g;c.s[7]+=h; }
void sha256_update(SHA256Ctx&c,const uint8_t*data,size_t len){ c.bitlen+=(uint64_t)len*8; while(len>0){ size_t take=64-c.buflen; if(take>len)take=len; std::memcpy(c.buf+c.buflen,data,take); c.buflen+=take; data+=take; len-=take; if(c.buflen==64){ sha256_block(c,c.buf); c.buflen=0; } } }
void sha256_final(SHA256Ctx&c,uint8_t out[32]){ c.buf[c.buflen++]=0x80; if(c.buflen>56){ while(c.buflen<64)c.buf[c.buflen++]=0; sha256_block(c,c.buf); c.buflen=0; } while(c.buflen<56)c.buf[c.buflen++]=0; for(int i=7;i>=0;i--) c.buf[c.buflen++]=(uint8_t)(c.bitlen>>(i*8)); sha256_block(c,c.buf); for(int i=0;i<8;i++){ out[i*4]=(uint8_t)(c.s[i]>>24); out[i*4+1]=(uint8_t)(c.s[i]>>16); out[i*4+2]=(uint8_t)(c.s[i]>>8); out[i*4+3]=(uint8_t)(c.s[i]); } }

} // namespace

std::string staircheck_content_hash(const void* data, size_t n, const std::string& domain) {
    SHA256Ctx c; sha256_init(c);
    sha256_update(c, (const uint8_t*)domain.data(), domain.size());
    uint8_t sep = 0; sha256_update(c, &sep, 1);
    if (n > 0 && data) sha256_update(c, (const uint8_t*)data, n);
    uint8_t out[32]; sha256_final(c, out);
    static const char* hexmap = "0123456789abcdef";
    std::string hex; hex.reserve(64);
    for (int i = 0; i < 32; ++i) { hex.push_back(hexmap[(out[i]>>4)&0xf]); hex.push_back(hexmap[out[i]&0xf]); }
    return hex;
}

PairedBootstrapResult paired_bootstrap_95(const std::vector<double>& a,
                                          const std::vector<double>& b,
                                          int boot, uint64_t seed) {
    PairedBootstrapResult r;
    const size_t n = std::min(a.size(), b.size());
    if (n == 0 || boot <= 0) return r;
    // diff: better direction = lower (caller passes a,b; we test b better than a
    // by caller constructing a=worse,b=better). Here diff = b - a for accuracy
    // (higher better) OR a - b for lower-better handled by caller. We compute
    // raw diff b - a and let significance check exclude 0 in `better_dir`.
    // Caller wraps for lower-better; see staircheck_pair.
    std::vector<double> diffs(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) { diffs[i] = b[i] - a[i]; sum += diffs[i]; }
    r.mean_diff = sum / (double)n;
    r.n = (int)n; r.boot = boot;

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> pick(0, n - 1);
    std::vector<double> means; means.reserve((size_t)boot);
    for (int it = 0; it < boot; ++it) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += diffs[pick(rng)];
        means.push_back(s / (double)n);
    }
    std::sort(means.begin(), means.end());
    auto pct = [&](double q) {
        if (means.empty()) return 0.0;
        size_t idx = (size_t)std::floor(q * (double)(means.size() - 1));
        return means[idx];
    };
    r.ci95_lo = pct(0.025);
    r.ci95_hi = pct(0.975);
    // significant: 95% CI excludes 0 (any direction; caller checks direction)
    r.significant_95 = (r.ci95_lo > 0.0) || (r.ci95_hi < 0.0);
    return r;
}

StaircaseVerdict staircheck_pair(const StaircasePair& p) {
    StaircaseVerdict v;
    if (!p.has_measured || p.paired_a.size() < 2 || p.paired_b.size() < 2) {
        v.status = StaircaseStatus::NO_DATA;
        v.reason = "no real measured per-sample data; never claimed (honest no-data)";
        return v;
    }
    if (!p.adjacent) {
        v.status = StaircaseStatus::NOT_VERIFIED;
        v.reason = "not an adjacent BPW pair (D-41 scope = adjacent only)";
        return v;
    }
    // PRIMARY PPL: relative improvement of b over a (lower PPL better).
    if (p.ppl_a > 0.0) {
        v.rel_ppl_improvement = (p.ppl_a - p.ppl_b) / p.ppl_a;
    }
    v.rel_ppl_ok = v.rel_ppl_improvement >= 0.005;   // >= 0.5% relative

    // paired bootstrap on per-sample diffs in the BETTER direction:
    //   lower-better (PPL/NLL): diff = a - b ; better when diff > 0
    //   higher-better (accuracy): diff = b - a ; better when diff > 0
    const size_t np = std::min(p.paired_a.size(), p.paired_b.size());
    std::vector<double> diffs(np), zeros(np, 0.0);
    for (size_t i = 0; i < np; ++i) {
        diffs[i] = p.paired_is_lower_better ? (p.paired_a[i] - p.paired_b[i])
                                            : (p.paired_b[i] - p.paired_a[i]);
    }
    PairedBootstrapResult pb = paired_bootstrap_95(zeros, diffs, 10000, 0x5EED);
    v.paired_sig_95 = pb.ci95_lo > 0.0;   // 95% CI strictly excludes 0 in better dir

    // secondary zero-shot not worse (honest; not a hard bar)
    v.zero_shot_ok = (p.zero_shot_b + 1e-9) >= p.zero_shot_a;

    if (v.rel_ppl_ok && v.paired_sig_95) {
        v.status = StaircaseStatus::PASS;
        v.reason = "adjacent + paired-bootstrap 95% + >=0.5% rel PPL";
    } else {
        v.status = StaircaseStatus::NOT_VERIFIED;
        v.reason = !v.rel_ppl_ok ? "rel PPL improvement < 0.5%"
                                 : "not paired-bootstrap 95% significant";
    }
    return v;
}

StaircaseVerdict staircheck_mixed_vs_uniform(const StaircasePair& p) {
    StaircaseVerdict v;
    if (!p.has_measured) { v.status = StaircaseStatus::NO_DATA; v.reason="no real measured data"; return v; }
    // mixed >= uniform at same BPW point: mixed PPL not worse + sig not required
    if (p.ppl_b <= p.ppl_a + 1e-9) { v.status = StaircaseStatus::PASS; v.reason="mixed >= uniform at same BPW"; }
    else { v.status = StaircaseStatus::NOT_VERIFIED; v.reason="mixed worse than uniform at same BPW"; }
    return v;
}

void StaircheckCache::upsert(const StaircheckNode& node) { nodes_[node.id] = node; }

int StaircheckCache::mark_dirty(int id) {
    int n = 0;
    auto it = nodes_.find(id);
    if (it == nodes_.end()) return 0;
    if (!it->second.dirty) { it->second.dirty = true; ++n; }
    for (int nb : it->second.neighbors) {
        auto jt = nodes_.find(nb);
        if (jt != nodes_.end() && !jt->second.dirty) { jt->second.dirty = true; ++n; }
    }
    return n;
}

void StaircheckCache::mark_clean(int id) { auto it=nodes_.find(id); if(it!=nodes_.end()) it->second.dirty=false; }

std::vector<int> StaircheckCache::dirty_nodes() const {
    std::vector<int> out; for (auto& kv : nodes_) if (kv.second.dirty) out.push_back(kv.first);
    std::sort(out.begin(), out.end()); return out;
}

bool StaircheckCache::set_content_hash(int id, const std::string& hex) {
    auto it = nodes_.find(id); if (it == nodes_.end()) return false;
    if (it->second.content_hash == hex) return false;   // unchanged
    it->second.content_hash = hex; mark_dirty(id); return true;
}

bool StaircheckCache::is_verified(int id) const {
    auto it = nodes_.find(id); return it != nodes_.end() && !it->second.dirty && !it->second.content_hash.empty();
}

} // namespace quant


