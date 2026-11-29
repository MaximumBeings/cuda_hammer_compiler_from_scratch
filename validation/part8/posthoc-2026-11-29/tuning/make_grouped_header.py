"""Exploratory grouped tile order; arithmetic and synchronization are copied unchanged from v2."""
import sys
from pathlib import Path
src=Path(sys.argv[1]).read_text()
a=src.index('__global__ void __launch_bounds__(256, 2) hammer_gemm_v2_t128x128_vec')
b=src.index('struct HammerGemmConfig')
base=src[a:b]
extra=[]
for group in [4,8]:
 s=base.replace('hammer_gemm_v2_t128x128',f'hammer_gemm_v2_t128x128_g{group}').replace('hammer_gemm_v2_last_path',f'hammer_gemm_v2_g{group}_last_path')
 old='    const int rowBase = (static_cast<int>(blockIdx.x) / tilesN) * BM, colBase = (static_cast<int>(blockIdx.x) % tilesN) * BN;'
 new=f'''    constexpr int GROUP_M = {group};
    const int tilesM = (M + BM - 1) / BM;
    const int bid = static_cast<int>(blockIdx.x), groupSpan = GROUP_M * tilesN;
    const int firstM = (bid / groupSpan) * GROUP_M;
    const int actualM = (tilesM - firstM < GROUP_M) ? tilesM - firstM : GROUP_M;
    const int inner = bid % groupSpan;
    const int rowBase = (firstM + inner % actualM) * BM, colBase = (inner / actualM) * BN;'''
 assert old in s
 extra.append(s.replace(old,new))
 oldrow='    {"v2_t128x128", hammer_gemm_v2_t128x128_launch, 128, 128, 8, 8, 8},'
 src=src.replace(oldrow,oldrow+f'\n    {{"v2_t128x128_g{group}", hammer_gemm_v2_t128x128_g{group}_launch, 128, 128, 8, 8, 8}},')
src=src.replace('struct HammerGemmConfig',''.join(extra)+'struct HammerGemmConfig',1).replace('hammer_gemm_num_configs = 4','hammer_gemm_num_configs = 6')
out=Path(sys.argv[2]);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(src)
