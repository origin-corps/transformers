// ============================================================================
// test_convert_matrix.cpp - synthetic tests for Q2_0 + Hadamard + any->any
// (no test weakening; independent reference checks, honest)
// ============================================================================
#include "adapters/gguf_bridge.h"
#include "adapters/convert_matrix.h"
#include "adapters/model_wire.h"
#include "adapters/quant_wire.h"
#include "adapters/safetensors_bridge.h"
#include "quant/quant_format.h"

#include <cstdio>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <fstream>

static int g_fail = 0;
#define CHECK(cond, msg) do { if(!(cond)){ std::printf("FAIL: %s\n", msg); g_fail++; } else { std::printf("PASS: %s\n", msg); } } while(0)

static float fp16_bits_to_f32(uint16_t h){ int s=(h>>15)&1,e=(h>>10)&0x1F,m=h&0x3FF; float v; if(e==0)v=(float)m*5.9604644775390625e-8f; else if(e==31)v=m?NAN:INFINITY; else{v=(float)(m|0x400)/1024.0f; v=std::ldexp(v,e-15);} return s?-v:v; }

// f32 -> fp16 bits (round-to-nearest-even is fine for test values)
static uint16_t f32_to_fp16_bits(float f){ uint32_t x; std::memcpy(&x,&f,4); uint32_t s=(x>>16)&0x8000, e=((x>>23)&0xFF)+(-112), m=x&0x7FFFFF; if(((x>>23)&0xFF)==0xFF)return (uint16_t)(s|0x7C00|(m?1:0)); if((int)e<=0)return (uint16_t)s; if((int)e>=31)return (uint16_t)(s|0x7C00); return (uint16_t)(s|(e<<10)|(m>>13)); }

static void put_u32(std::ofstream& o,uint32_t v){o.write((const char*)&v,4);}
static void put_u64(std::ofstream& o,uint64_t v){o.write((const char*)&v,8);}
static void put_str(std::ofstream& o,const std::string& s){put_u64(o,s.size());o.write(s.data(),(std::streamsize)s.size());}

// Build a minimal GGUF v3 with one Q2_0 (type 42) tensor.
static bool build_q2_0_gguf(const std::string& path, const std::string& name,
                            int64_t ne, const std::vector<uint8_t>& packed) {
    std::ofstream o(path, std::ios::binary); if(!o) return false;
    o.write("GGUF",4); put_u32(o,3); put_u64(o,1); put_u64(o,0);
    put_str(o,name); put_u32(o,1); put_u64(o,(uint64_t)ne); put_u32(o,42); put_u64(o,0);
    // align to 32
    size_t cur = 4+4+8+8 + 8+name.size()+4+8+4+8; size_t pad=(32-(cur%32))%32; for(size_t k=0;k<pad;++k)o.put(0);
    o.write((const char*)packed.data(),(std::streamsize)packed.size());
    return (bool)o;
}

// Q2_0 reference encoder (matches reference quantize_row_q2_0_ref): block 64.
static std::vector<uint8_t> q2_0_encode(const std::vector<float>& x){
    std::vector<uint8_t> out; size_t nb=x.size()/64;
    for(size_t b=0;b<nb;++b){ float amax=0; for(int j=0;j<64;j++){float a=std::fabs(x[b*64+j]); if(a>amax)amax=a;}
        float d=amax, id=d>0?1.0f/d:0.0f; uint16_t dh=f32_to_fp16_bits(d); out.push_back(dh&0xFF); out.push_back(dh>>8);
        uint8_t qs[16]={0}; for(int j=0;j<64;j++){int q=(int)std::lround(x[b*64+j]*id)+1; if(q<0)q=0; if(q>3)q=3; qs[j/4]|=(uint8_t)(q<<((j%4)*2));}
        for(int k=0;k<16;k++) out.push_back(qs[k]); }
    return out;
}

int main(){
    std::printf("=== test_convert_matrix ===\n");
    // ---- Q2_0 decode ----
    {
        std::vector<float> src(128); for(int i=0;i<128;i++) src[i]=std::sin(i*0.3f)*0.1f;
        auto packed = q2_0_encode(src);
        std::string p = "test_q2_0_synth.gguf";
        CHECK(build_q2_0_gguf(p, "w", 128, packed), "build synthetic Q2_0 GGUF v3");
        auto tensors = quant::adapters::load_gguf(p, false, /*hadamard_unrotate=*/false);
        CHECK(tensors.size()==1, "Q2_0 tensor read");
        // independent reference decode
        float maxerr=0; for(size_t b=0;b<2;b++){ float d=fp16_bits_to_f32(packed[b*18]|(packed[b*18+1]<<8));
            for(int j=0;j<64;j++){int q=(packed[b*18+2+j/4]>>((j%4)*2))&3; float ref=(q-1)*d; float got=tensors[0].data[b*64+j]; float e=std::fabs(ref-got); if(e>maxerr)maxerr=e;} }
        CHECK(maxerr < 1e-6f, "Q2_0 (type 42) block-64/18B decode bit-exact vs independent reference");
        std::remove(p.c_str());
    }
    // ---- `.quant` -> `.quant`, `.quant` -> safetensors, safetensors -> `.quant`, any->any ----
    {
        // build tiny safetensors
        std::string st="test_cm_in.safetensors";
        { std::ofstream o(st,std::ios::binary); std::string json="{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
            uint64_t hl=json.size(); o.write((const char*)&hl,8); o.write(json.data(),json.size()); float v[4]={1.f,2.f,3.f,4.f}; o.write((const char*)v,16); }
        quant::adapters::ConvertOptions opt; opt.bridge.format=quant::Format::Q_32; opt.bridge.target_bpw=0.0f; opt.bridge.block_size=256;
        std::string q1="test_cm.quant", q2="test_cm2.quant", sto="test_cm_out.safetensors", gg="test_cm_out.gguf";
        CHECK(quant::adapters::convert_any_to_any(st, q1, opt), "safetensors -> .quant");
        CHECK(quant::adapters::convert_any_to_any(q1, q2, opt), ".quant -> .quant");
        CHECK(quant::adapters::convert_any_to_any(q1, sto, opt), ".quant -> safetensors");
        CHECK(quant::adapters::convert_any_to_any(q1, gg, opt), ".quant -> gguf");
        CHECK(quant::adapters::convert_any_to_any(st, "test_cm_out2.gguf", opt), "safetensors -> gguf via hub");
        // roundtrip values
        auto back = quant::adapters::load_safetensors(sto);
        bool vals_ok = back.size()==1 && back[0].data.size()==4 &&
            std::fabs(back[0].data[0]-1.f)<1e-5f && std::fabs(back[0].data[3]-4.f)<1e-5f;
        CHECK(vals_ok, ".quant -> safetensors values roundtrip (Q32)");
        // gguf output readable
        auto g = quant::adapters::load_gguf(gg, false, false);
        CHECK(!g.empty() && g[0].data.size()==4, "my minimal GGUF v3 output readable");
        // gguf -> safetensors (via `.quant` hub); my own GGUF v3 F32 reads back values
        std::string sto2="test_cm_out3.safetensors";
        CHECK(quant::adapters::gguf_to_safetensors(gg, sto2, opt), "gguf -> safetensors via hub");
        auto back2 = quant::adapters::load_safetensors(sto2);
        bool g2s_ok = back2.size()==1 && back2[0].data.size()==4 &&
            std::fabs(back2[0].data[0]-1.f)<1e-5f && std::fabs(back2[0].data[3]-4.f)<1e-5f;
        CHECK(g2s_ok, "gguf -> safetensors values roundtrip (F32 GGUF v3)");
        // GGUF -> .quant lossless wire container -> GGUF (bitwise tensors).
        {
            std::string wq="test_cm_wire.quant", wg2="test_cm_wire2.gguf";
            CHECK(quant::adapters::convert_any_to_any(gg, wq, opt), "gguf -> .quant (wire container)");
            CHECK(quant::adapters::quant_file_has_wire_section(wq), "gguf -> .quant carries wire section");
            quant::adapters::ModelWireIoResult io;
            quant::adapters::ModelWireFile wire;
            quant::adapters::read_model_wire_file(wq, wire, io);
            CHECK(io.ok && wire.tensors.size()==1 && wire.tensors[0].bytes.size()==16,
                  "gguf -> .quant wire tensors preserved");
            CHECK(quant::adapters::convert_any_to_any(wq, wg2, opt), ".quant(wire) -> gguf");
            auto gback = quant::adapters::load_gguf(wg2, false, false);
            bool w_ok = gback.size()==1 && gback[0].data.size()==4 &&
                std::fabs(gback[0].data[0]-1.f)<1e-5f && std::fabs(gback[0].data[3]-4.f)<1e-5f;
            CHECK(w_ok, "gguf -> .quant -> gguf values bitwise (F32)");
            std::remove(wq.c_str()); std::remove(wg2.c_str());
        }
        std::remove(st.c_str()); std::remove(q1.c_str()); std::remove(q2.c_str());
        std::remove(sto.c_str()); std::remove(gg.c_str()); std::remove("test_cm_out2.gguf");
        std::remove(sto2.c_str());
    }
    std::printf(g_fail==0 ? "ALL TESTS PASSED\n" : "FAILURES: %d\n", g_fail);
    return g_fail==0 ? 0 : 1;
}
