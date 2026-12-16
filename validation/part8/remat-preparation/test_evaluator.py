#!/usr/bin/env python3
"""Synthetic evaluator tests: these values are not GPU observations."""
import importlib.util,math,pathlib,sys,unittest
path=pathlib.Path(sys.argv.pop(1)) if len(sys.argv)>1 else pathlib.Path(__file__).with_name('evaluate_ratios.py')
spec=importlib.util.spec_from_file_location('evaluated',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Bands(unittest.TestCase):
 def positions(self,h,t,l):return [r['position'] for r in m.evaluate({'n':67108864,'ratios':dict(zip(['remat_help','remat_tie','remat_lose'],[h,t,l]))})['results']]
 def test_inside(self):self.assertEqual(self.positions(.71,1,1.1),['inside']*3)
 def test_outside(self):self.assertEqual(self.positions(.9,1.1,.95),['outside']*3)
 def test_help_edges(self):
  for h,want in [(.65,'inside'),(.85,'inside'),(math.nextafter(.65,0),'outside'),(math.nextafter(.85,1),'outside')]:self.assertEqual(self.positions(h,1,1.1)[0],want)
 def test_tie_edges(self):
  for t,want in [(.97,'inside'),(1.03,'inside'),(math.nextafter(.97,0),'outside'),(math.nextafter(1.03,2),'outside')]:self.assertEqual(self.positions(.71,t,1.1)[1],want)
 def test_lose_strict(self):
  for l,want in [(1,'outside'),(math.nextafter(1,2),'inside'),(math.nextafter(1,0),'outside')]:self.assertEqual(self.positions(.71,1,l)[2],want)
 def test_invalid(self):
  for value in [float('nan'),float('inf'),0,-1,True,'0.71',None]:
   with self.assertRaises(ValueError):self.positions(value,1,1.1)
  for p in [{'n':1,'ratios':{}},{'n':67108864,'ratios':{}},{'n':67108864,'ratios':{'remat_help':.71,'remat_tie':1,'remat_lose':1.1,'extra':1}}]:
   with self.assertRaises(ValueError):m.evaluate(p)
unittest.main()
