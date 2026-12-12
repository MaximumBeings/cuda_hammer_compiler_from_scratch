import importlib.util,unittest
from pathlib import Path
s=importlib.util.spec_from_file_location('derive',Path(__file__).with_name('derive_nsys.py'));d=importlib.util.module_from_spec(s);s.loader.exec_module(d)
class DeriveTests(unittest.TestCase):
 def test_busy_union_counts_overlap_once(self):self.assertEqual(d.union_length([(0,10),(5,15),(20,22)]),17)
 def test_spin_markers_attribute_shared_hand_names(self):
  ks=[{'name':'spin_kernel(unsigned long long)','start':0,'end':5},{'name':'same_hand_kernel()','start':6,'end':9},{'name':'flush_read_kernel()','start':10,'end':13},{'name':'spin_kernel(unsigned long long)','start':14,'end':19},{'name':'same_hand_kernel()','start':20,'end':23}]
  assigned,_=d.attribute(ks,[{'correct':True,'plan':p,'workload':'x','n':16,'reps':1,'kernels':1} for p in ['wave1','wave2']]);self.assertEqual([x['plan'] for x in assigned],['wave1','wave2'])
 def test_missing_marker_fails_closed(self):
  with self.assertRaises(AssertionError):d.attribute([], [{'correct':True,'plan':'p','reps':1}])
 def test_helper_not_misattributed_as_a_plan_kernel(self):
  with self.assertRaises(AssertionError):d.attribute([{'name':'spin_kernel(x)'},{'name':'flush_read_kernel(x)'}],[{'correct':True,'plan':'p','workload':'x','n':1,'reps':1,'kernels':1}])
if __name__=='__main__':unittest.main()
