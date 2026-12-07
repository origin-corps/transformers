#include "quant/hybrid_moe_model.h"
#include "quant/quant_format.h"
#include "quant/test.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>
using namespace quant;
int main(){
 TEST_SUITE("hybrid_moe");
 printf("=== HybridMoE wiring tests ===\n\n");
 printf("--- T1: 4-layer hybrid MoE ---\n");
 {
  TransformerConfig cfg; cfg.hidden_size=16; cfg.num_heads=2; cfg.head_dim=8; cfg.num_layers=4; cfg.max_seq_len=16; cfg.ffn_hidden_size=32; cfg.vocab_size=64;
  moe::MoEAllConfig mcfg; mcfg.num_experts=4; mcfg.top_k=2; mcfg.expert_hidden_size=32;
  auto sched=build_hybrid_schedule(4,3);
  TEST_CHECK(sched.num_std==4,"all STD");
  HybridMoeModel model(cfg,mcfg,sched);
  TEST_CHECK(model.param_count()>0,"params >0");
  printf("  params=%lld\n",(long long)model.param_count());
 }
 printf("--- T2: forward shape/finite ---\n");
 {
  TransformerConfig cfg; cfg.hidden_size=16; cfg.num_heads=2; cfg.head_dim=8; cfg.num_layers=2; cfg.max_seq_len=16; cfg.ffn_hidden_size=32; cfg.vocab_size=32;
  moe::MoEAllConfig mcfg; mcfg.num_experts=2; mcfg.top_k=1; mcfg.expert_hidden_size=32;
  auto sched=build_hybrid_schedule(2,3);
  TEST_CHECK(sched.num_std==2,"all STD");
  HybridMoeModel model(cfg,mcfg,sched);
  Tensor ids(Shape{1,4}); Tensor pos(Shape{1,4}); for(int i=0;i<4;++i){ ids.data<float>()[i]=(float)(i%30+1); pos.data<float>()[i]=(float)i; }
  Tensor y=model.forward(ids,pos,nullptr);
  TEST_CHECK(y.dim(0)==1 && y.dim(1)==4,"shape");
  bool fin=true; for(int64_t i=0;i<y.numel();++i) if(!std::isfinite(y.data<float>()[i])) fin=false;
  TEST_CHECK(fin,"finite");
  printf("  y[0]=%.4f\n",y.data<float>()[0]);
 }
 printf("--- T3: .quant save/load roundtrip (hybrid extension, bitwise logits) ---\n");
 {
  TransformerConfig cfg; cfg.hidden_size=16; cfg.num_heads=2; cfg.head_dim=8; cfg.num_layers=2; cfg.max_seq_len=16; cfg.ffn_hidden_size=32; cfg.vocab_size=32;
  moe::MoEAllConfig mcfg; mcfg.num_experts=3; mcfg.top_k=2; mcfg.expert_hidden_size=24; mcfg.use_shared_expert=true; mcfg.variant=moe::MoEVariant::SPARSE_TOPK;
  auto sched=build_hybrid_schedule(2,3);
  HybridMoeModel model(cfg,mcfg,sched);
  // Deterministic fill of every tensor the .quant mapping stores.
  uint64_t ctr=0;
  auto fill=[&](Tensor& t){ float* d=t.data<float>(); for(int64_t i=0;i<t.numel();++i){ d[i]=(float)((int64_t)((ctr*37+11)%17)-8)*0.002f; ++ctr; } };
  auto fill_norm=[&](Tensor& t){ float* d=t.data<float>(); for(int64_t i=0;i<t.numel();++i){ d[i]=1.0f+(float)((int64_t)(ctr%5)-2)*0.05f; ++ctr; } };
  auto fill_lin=[&](Linear& l){ fill(l.weight); fill(l.bias); };
  fill(model.tok_embeddings->weight);
  for(auto& blk: model.blocks){
   fill_norm(blk.attention_norm.weight); fill_norm(blk.ffn_norm.weight);
   fill_lin(blk.attn.q_proj); fill_lin(blk.attn.k_proj); fill_lin(blk.attn.v_proj); fill_lin(blk.attn.o_proj);
   fill_lin(blk.moe->router_weight);
   for(auto& e: blk.moe->experts){ fill_lin(e.gate_proj); fill_lin(e.up_proj); fill_lin(e.down_proj); }
   if(blk.shared_expert){ fill_lin(blk.shared_expert->gate_proj); fill_lin(blk.shared_expert->up_proj); fill_lin(blk.shared_expert->down_proj); }
  }
  fill_norm(model.norm->weight); fill_lin(*model.lm_head);
  Tensor ids(Shape{1,4}); Tensor pos(Shape{1,4});
  const float idv[4]={3,17,9,28}; for(int i=0;i<4;++i){ ids.data<float>()[i]=idv[i]; pos.data<float>()[i]=(float)i; }
  Tensor y0=model.forward(ids,pos,nullptr);
  std::vector<float> y0v(y0.data<float>(),y0.data<float>()+y0.numel());
  bool fin=true; for(int64_t i=0;i<y0.numel();++i) if(!std::isfinite(y0.data<float>()[i])) fin=false;
  TEST_CHECK(fin,"T3 original forward finite");
  auto dir=std::filesystem::temp_directory_path();
  auto path=(dir/"fusion_hybrid_moe_roundtrip.quant").string();
  std::filesystem::remove(path);
  model.save(path);
  TEST_CHECK(std::filesystem::exists(path),"T3 .quant file written");
  HybridMoeModel loaded;
  loaded.load(path);
  TEST_CHECK(loaded.param_count()==model.param_count(),"T3 param_count roundtrips");
  TEST_CHECK(loaded.moe_config.num_experts==3 && loaded.moe_config.top_k==2 && loaded.moe_config.expert_hidden_size==24 && loaded.moe_config.use_shared_expert && loaded.moe_config.variant==moe::MoEVariant::SPARSE_TOPK,"T3 moe routing config roundtrips via extension");
  TEST_CHECK(loaded.schedule_.total()==2 && loaded.schedule_.num_std==2,"T3 schedule roundtrips");
  TEST_CHECK(loaded.blocks.size()==2 && loaded.blocks[0].moe->experts.size()==3 && loaded.blocks[0].shared_expert!=nullptr,"T3 hybrid blocks rebuilt");
  Tensor y1=loaded.forward(ids,pos,nullptr);
  std::vector<float> y1v(y1.data<float>(),y1.data<float>()+y1.numel());
  double maxdiff=0.0; bool same_shape=(y0v.size()==y1v.size());
  if(same_shape){ for(size_t i=0;i<y0v.size();++i){ double d=std::fabs((double)y0v[i]-(double)y1v[i]); if(d>maxdiff) maxdiff=d; } }
  TEST_CHECK(same_shape && maxdiff==0.0,"T3 loaded logits bitwise equal to original");
  fin=true; for(size_t i=0;i<y1v.size();++i) if(!std::isfinite(y1v[i])) fin=false;
  TEST_CHECK(fin,"T3 loaded forward finite");
  loaded.lm_head->weight.data<float>()[0]+=1.0f;
  loaded.lm_head->bias.data<float>()[0]+=1.0f;
  Tensor y2=loaded.forward(ids,pos,nullptr);
  bool differs=false; if(y2.numel()==(int64_t)y1v.size()){ for(size_t i=0;i<y1v.size();++i) if(y2.data<float>()[i]!=y1v[i]) differs=true; }
  TEST_CHECK(differs,"T3 loaded weights drive forward (perturbation propagates)");
  printf("  roundtrip maxdiff=%.3g params=%lld\n",maxdiff,(long long)loaded.param_count());

  printf("--- T4: .quant loud failures by name ---\n");
  auto throws_contains=[&](const char* label, auto&& fn, const char* needle){
   bool ok=false; std::string what;
   try{ fn(); }catch(const std::exception& e){ what=e.what(); ok=what.find(needle)!=std::string::npos; }
   if(!ok) printf("  expected throw containing '%s', got '%s'\n",needle,what.c_str());
   TEST_CHECK(ok,label);
  };
  // Dense-written file: no hybrid extension -> unmappable, named.
  {
   DenseModel dense(cfg); auto dpath=(dir/"fusion_dense_for_hybrid.quant").string();
   dense.save(dpath);
   HybridMoeModel h2;
   throws_contains("T4 dense file rejected naming hybrid extension",[&]{ h2.load(dpath); },"hybrid extension");
   std::filesystem::remove(dpath);
  }
  // Garbage container.
  {
   auto gpath=(dir/"fusion_hybrid_garbage.quant"); { std::ofstream o(gpath,std::ios::binary); o<<"NOPE-not-a-quant-file"; }
   HybridMoeModel h3;
   throws_contains("T4 garbage file rejected by name",[&]{ h3.load(gpath.string()); },"cannot open valid .quant");
   std::filesystem::remove(gpath);
  }
  // Non-.quant suffix.
  {
   HybridMoeModel h4;
   throws_contains("T4 non-.quant path rejected by name",[&]{ h4.load("model.gguf"); },"only .quant");
  }
  // Rewrite helpers: same config blob/tensors, one omission or one extra.
  auto rewrite=[&](const std::string& src,const std::filesystem::path& dst,const std::string& omit,const std::string& extra){
   QuantReader reader(src); TEST_CHECK(reader.valid(),"T4 rewrite source valid");
   auto cfg_blob=reader.read_config();
   std::unordered_map<std::string,Tensor> tensors;
   std::vector<std::string> names;
   for(auto& n: reader.tensor_names()){ if(n==omit) continue; tensors[n]=reader.read_tensor(n); names.push_back(n); }
   if(!extra.empty()){ tensors[extra]=Tensor::zeros(Shape{1}); names.push_back(extra); }
   std::vector<FormatBlockEntry> ft; std::vector<TensorEntry> te; std::vector<BlockData> blocks;
   uint32_t bid=0; uint32_t bs=0;
   for(auto& n: names){
    auto& t=tensors[n]; const float* td=t.data<float>(); uint32_t bcnt=0; uint32_t start=bs;
    for(int64_t off=0;off<t.numel();){
     uint32_t sz=(uint32_t)std::min<int64_t>(32768,t.numel()-off);
     BlockData bd; bd.format=Format::Q_32; bd.num_weights=sz; bd.indices.resize((size_t)sz*4);
     std::memcpy(bd.indices.data(),td+off,(size_t)sz*4); blocks.push_back(std::move(bd));
     FormatBlockEntry fbe; fbe.block_id=bid++; fbe.format=(uint8_t)Format::Q_32; fbe.cb_bytes=0; ft.push_back(fbe);
     ++bcnt; off+=sz;
    }
    TensorEntry e; e.block_start=start; e.num_blocks=bcnt; te.push_back(e); bs=bid;
   }
   QuantWriter w(dst.string()); QuantHeader hdr; std::memcpy(hdr.magic,"QUA1",4); hdr.version=1; hdr.flags=0; hdr.config_size=(uint32_t)cfg_blob.size();
   w.write_header(hdr,cfg_blob.data()); w.write_format_table(ft); w.write_tensor_table(te,names);
   for(auto& bd: blocks) w.write_block(bd);
   w.close();
  };
  {
   auto mpath=dir/"fusion_hybrid_missing.quant"; rewrite(path,mpath,"lm_head.weight","");
   HybridMoeModel h5;
   throws_contains("T4 missing tensor rejected by name",[&]{ h5.load(mpath.string()); },"missing: lm_head.weight");
   std::filesystem::remove(mpath);
  }
  {
   auto xpath=dir/"fusion_hybrid_extra.quant"; rewrite(path,xpath,"","layers.0.bogus_unmappable.weight");
   HybridMoeModel h6;
   throws_contains("T4 unmappable tensor rejected by name",[&]{ h6.load(xpath.string()); },"unmappable tensor 'layers.0.bogus_unmappable.weight'");
   std::filesystem::remove(xpath);
  }
  std::filesystem::remove(path);
 }

 printf("\nHybridMoE TESTS DONE.\n");
 int fails = TEST_REPORT();
 return fails > 0 ? 1 : 0;
}
