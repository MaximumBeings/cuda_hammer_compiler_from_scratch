#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
struct RematRound { std::array<double,4> elapsed;double ratio; };
template<class Call> inline RematRound rematRound(Call call){
 RematRound r{{call(false),call(true),call(true),call(false)},0};
 for(double v:r.elapsed)if(!std::isfinite(v)||v<=0)throw std::runtime_error("nonpositive/nonfinite duration");
 r.ratio=std::exp((std::log(r.elapsed[1])+std::log(r.elapsed[2])-std::log(r.elapsed[0])-std::log(r.elapsed[3]))/2);
 return r;
}
