#include "sampled_checker.hpp"
#include "lt_shapes.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
static void write(const std::string& path,const std::vector<uint16_t>& a){std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(a.data()),a.size()*2);if(!f)throw std::runtime_error("write failed");}
static std::vector<uint16_t> read(const std::string& path,size_t n){std::vector<uint16_t>a(n);std::ifstream f(path,std::ios::binary);f.read(reinterpret_cast<char*>(a.data()),n*2);if(!f||f.peek()!=EOF)throw std::runtime_error("bad input length");return a;}
int main(int argc,char** argv){
 if(argc!=6)return 2;std::string op=argv[1],shape=argv[2],prefix=argv[3],output=argv[4],kind=argv[5];
 const int M=shape=="P1"?ltshapes::M_PREFILL:shape=="D1"?ltshapes::M_DECODE1:shape=="D2"?ltshapes::M_DECODE16:0;const int N=ltshapes::N,K=ltshapes::K;if(!M)return 2;
 auto f=bf16ref::random_fixture(M,N,K,4242,"session4");
 if(kind=="exact"){bf16ref::fill_small_ints(f.x,static_cast<size_t>(M)*K,7);bf16ref::fill_small_ints(f.w,static_cast<size_t>(N)*K,8);}else if(kind!="random")return 2;
 if(op=="export"){write(prefix+"-x.bin",f.x);write(prefix+"-w.bin",f.w);std::cout<<"{\"M\":"<<M<<",\"N\":"<<N<<",\"K\":"<<K<<",\"weight_buffers\":"<<ltshapes::kWeightBuffers<<"}\n";return 0;}
 if(op!="check")return 2;
 auto got=read(output,static_cast<size_t>(M)*N);
 bool ok=false;long long count=0,bad=0;
 if(kind=="exact"){auto c=bf16ref::exact_sampled_check(M,N,K,f.x,f.w,got,bf16ref::sampled_positions(M,N,5,512));ok=c.ok;count=c.checked;bad=c.bad;}
 else{auto c=sampledCheck(M,N,K,f.x,f.w,got,false);ok=c.ok;count=c.checked;bad=c.bad;}
 std::cout<<"{\"reference\":\"frozen_125_sampledCheck_and_122_exact_sampled_check\",\"correct\":"<<(ok?"true":"false")<<",\"checked\":"<<count<<",\"bad\":"<<bad<<"}\n";return ok?0:1;
}
