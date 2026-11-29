"""Exploratory single-resident-block launch bound; preserve v2 as comparison."""
import sys
from pathlib import Path
s=Path(sys.argv[1]).read_text()
a=s.index('__global__ void __launch_bounds__(256, 2) hammer_gemm_v2_t128x128_vec')
b=s.index('struct HammerGemmConfig')
x=s[a:b].replace('__launch_bounds__(256, 2)','__launch_bounds__(256, 1)').replace('hammer_gemm_v2_t128x128','hammer_gemm_v2_t128x128_lb1').replace('hammer_gemm_v2_last_path','hammer_gemm_v2_lb1_last_path')
s=s[:b]+x+s[b:]
row='    {"v2_t128x128", hammer_gemm_v2_t128x128_launch, 128, 128, 8, 8, 8},'
s=s.replace(row,row+'\n    {"v2_t128x128_lb1", hammer_gemm_v2_t128x128_lb1_launch, 128, 128, 8, 8, 8},').replace('hammer_gemm_num_configs = 4','hammer_gemm_num_configs = 5')
p=Path(sys.argv[2]);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
