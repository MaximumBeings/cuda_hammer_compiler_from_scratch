#!/usr/bin/env python3
"""The identity gate must reject real source differences; no normalization is permitted."""
import pathlib,sys,tempfile,unittest
sys.path.insert(0,str(pathlib.Path(__file__).parent))
from build_registry import verify_identity
class Identity(unittest.TestCase):
 def fixture(self,root):
  for policy in ('auto','force','never'):
   (root/policy).mkdir()
   for w in ('remat_help','remat_tie','remat_lose'):(root/policy/('hammer_'+w+'_selected.cuh')).write_bytes(b'canonical source\n')
 def test_identical(self):
  with tempfile.TemporaryDirectory() as t:
   root=pathlib.Path(t);self.fixture(root);self.assertEqual(len(verify_identity(root)),3)
 def test_each_selected_difference(self):
  for w,mode in [('remat_help','force'),('remat_tie','never'),('remat_lose','never')]:
   with tempfile.TemporaryDirectory() as t:
    root=pathlib.Path(t);self.fixture(root);(root/mode/('hammer_'+w+'_selected.cuh')).write_bytes(b'canonical source\n// different\n')
    with self.assertRaises(RuntimeError):verify_identity(root)
unittest.main()
