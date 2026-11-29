"""A failed null control must prevent an apparently excellent overhead result from passing."""
import importlib.util
from pathlib import Path
import unittest
p=Path(__file__).resolve().parents[1]/'tools/verify_projection_execution.py'
spec=importlib.util.spec_from_file_location('projection_evidence',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Controls(unittest.TestCase):
 def row(self,null_lo=-.01,null_hi=.01,lo=.05,hi=.1):
  return {'comparisons':[{'label':'hammer_vs_direct','median_diff_us':.08,'ci95_lo_us':lo,'ci95_hi_us':hi}, {'label':'null_direct2_vs_direct','median_diff_us':0.,'ci95_lo_us':null_lo,'ci95_hi_us':null_hi}, {'label':'positive_hammer_plus_500ns','median_diff_us':.58,'ci95_lo_us':.5,'ci95_hi_us':.6}, {'label':'positive_hammer_plus_1000ns','median_diff_us':1.08,'ci95_lo_us':1.,'ci95_hi_us':1.2}]}
 def test_biased_null_invalidates_submicrosecond_result(self):self.assertEqual(m.host_verdict(self.row(-.03,-.01)),'UNDECIDED')
 def test_valid_controls_allow_below_threshold(self):self.assertEqual(m.host_verdict(self.row()),'MET')
 def test_straddling_threshold_is_undecided(self):self.assertEqual(m.host_verdict(self.row(lo=.9,hi=1.1)),'UNDECIDED')
 def test_missed_positive_delay_invalidates_method(self):
  r=self.row();r['comparisons'][2]['median_diff_us']=.2;self.assertEqual(m.host_verdict(r),'UNDECIDED')
if __name__=='__main__':unittest.main()
