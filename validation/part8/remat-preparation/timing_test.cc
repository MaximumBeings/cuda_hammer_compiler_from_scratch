#include "paired_timing.hpp"
#include <vector>
#include <cstdio>
int main(){
 std::vector<bool> order;int i=0;
 // Synthetic, not hardware data: common linear log drift cancels in the paired log ratio.
 auto round=rematRound([&](bool recompute){order.push_back(recompute);return (recompute?.71:1)*std::exp(.02*i++);});
 if(order!=std::vector<bool>{false,true,true,false})return 1;
 if(std::fabs(round.ratio-.71)>1e-12)return 2;
 for(double bad:{0.,-1.,double(INFINITY),double(NAN)}){bool rejected=false;try{rematRound([&](bool){return bad;});}catch(const std::runtime_error&){rejected=true;}if(!rejected)return 3;}
 std::puts("PASS ABBA callback order, synthetic linear-log drift cancellation, 4 invalid-duration rejections");return 0;
}
