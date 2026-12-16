#include "sampled_checker.hpp"
#include <cstdio>
int main(){
 auto f=bf16ref::random_fixture(3,8,16,4242,"cpu");auto ref=bf16ref::reference(f.M,f.N,f.K,f.x,f.w);std::vector<uint16_t> y;
 for(auto v:ref.y)y.push_back(bf16ref::from_double_rne(static_cast<double>(v)));
 if(!sampledCheck(f.M,f.N,f.K,f.x,f.w,y,false).ok)return 1;
 y[0]=0xffff;if(sampledCheck(f.M,f.N,f.K,f.x,f.w,y,false).ok)return 2;
 bf16ref::fill_small_ints(f.x,3*16,7);bf16ref::fill_small_ints(f.w,8*16,8);ref=bf16ref::reference(f.M,f.N,f.K,f.x,f.w);y.clear();for(auto v:ref.y)y.push_back(bf16ref::from_double_rne(static_cast<double>(v)));
 auto pos=bf16ref::sampled_positions(f.M,f.N,5,512);
 if(!bf16ref::exact_sampled_check(f.M,f.N,f.K,f.x,f.w,y,pos).ok)return 3;
 y[0]=0;if(bf16ref::exact_sampled_check(f.M,f.N,f.K,f.x,f.w,y,pos).ok)return 4;
 auto sparse=bf16ref::random_fixture(32,16,8,88,"sparse");auto sr=bf16ref::reference(32,16,8,sparse.x,sparse.w);std::vector<uint16_t> sy;for(auto v:sr.y)sy.push_back(bf16ref::from_double_rne(static_cast<double>(v)));
 std::vector<bool> covered(sy.size(),false);for(auto pos:bf16ref::sampled_positions(32,16,99,512))covered[pos.first*16+pos.second]=true;
 size_t unseen=0;while(unseen<covered.size()&&covered[unseen])++unseen;if(unseen==covered.size())return 5;sy[unseen]=0xffff;
 if(sampledCheck(32,16,8,sparse.x,sparse.w,sy,false).ok)return 6;
 puts("PASS: same frozen tolerance/exact reference accepts correct BF16, rejects NaN and wrong output");
}
