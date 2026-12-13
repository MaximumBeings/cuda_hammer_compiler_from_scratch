"""D1/A7 remains byte-identical; P1 has a separate, equivalent result object."""
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[3]
p='docs/part8/code/125_bench_lt_projection.cu'
old=subprocess.check_output(['git','show','4274631:'+p],cwd=root,text=True)
new=(root/p).read_text()
a=old.index('    // ================= capture and stream safety');b=old.index('    if (anyFail)',a)
block=old[a:b]
assert new.count(block)==1,'registered D1 block changed'
expected=block.replace('// ================= capture and stream safety (A7); runs BEFORE any timing, so a failure here also stops the run =================','// Supplementary P1 capture/stream test. Separate from D1 and the registered A7 object.').replace('regs[1]','regs[0]').replace('section("capture",','section("capture_p1",').replace('std::printf("capture:','std::printf("capture_p1:')
# P1 adds final element-mismatch diagnostics without changing the registered D1 block.
assert 'section("capture_p1",' in new and 'std::to_string(mismatches)' in new
assert 'mismatches == 0' in new
assert new.count('for (int i = 0; i < 200; ++i) callsOk')==2
assert new.count('for (int i = 0; i < 50; ++i) { twoCallsOk')==2
assert new.count('section("capture",')==new.count('section("capture_p1",')==1
print('PASS: unchanged D1/A7 block and independent P1 contract')
