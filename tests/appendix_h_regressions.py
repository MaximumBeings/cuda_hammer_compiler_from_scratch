#!/usr/bin/env python3
"""Adversarial cases for the Appendix H graph and frontend contracts; CPU only."""
from pathlib import Path
import subprocess,tempfile
ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'docs/appendix/code'
CASES={
'111':r'''
int main(){Graph g;auto a=g.addInput("a");auto b=g.addInput("b");
 if(independentlyValidatesOrder(g,{a.nodeId,a.nodeId},2))return 1;
 if(independentlyValidatesOrder(g,{-1,b.nodeId},2))return 2;
 if(!independentlyValidatesOrder(g,{a.nodeId,b.nodeId},2))return 3;
 auto c=g.addBinary(OpKind::Add,a,a,"twice");long work=0;auto order=kahnWithUsers(g,work);
 if(!order.ok||!independentlyValidatesOrder(g,order.order,3))return 4;
 return c.nodeId==2?0:5;}
''',
'112':r'''
struct Collision {size_t operator()(const Key&)const{return 0;}};
int main(){
 Key a{static_cast<int>(OpKind::Input),-1,-1,0,"left"};
 Key b{static_cast<int>(OpKind::Input),-1,-1,0,"right"};
 std::unordered_map<Key,int,Collision> table;table[a]=1;table[b]=2;
 if(table.size()!=2||table[a]!=1||table[b]!=2)return 1;
 HashConsBuilder strict;auto x=strict.addInput("left");auto y=strict.addInput("right");
 if(x.nodeId==y.nodeId||strict.addInput("left").nodeId!=x.nodeId)return 2;
 if(strict.addBinary(OpKind::Add,x,y,"xy").nodeId==strict.addBinary(OpKind::Add,y,x,"yx").nodeId)return 3;
 HashConsBuilder finite(true);auto p=finite.addInput("p"),q=finite.addInput("q");
 if(finite.addBinary(OpKind::Add,p,q,"pq").nodeId!=finite.addBinary(OpKind::Add,q,p,"qp").nodeId)return 4;
 uint32_t n1=0x7fc00001,n2=0x7fc00002;float f1,f2;std::memcpy(&f1,&n1,4);std::memcpy(&f2,&n2,4);
 if(strict.addConst(f1,"nan1").nodeId==strict.addConst(f2,"nan2").nodeId)return 5;
 if(strict.addConst(0.0f,"plus").nodeId==strict.addConst(-0.0f,"minus").nodeId)return 6;
 return 0;}
''',
'114':r'''
int main(){
 const std::vector<std::string> malformed={
 "let a = input(unwanted)\n", "let 123 = input()\n", "let x.1 = input()\n",
 "let a = input() trailing\n", "let a = const(nonsense)\n", "let a = const(1.2.3)\n",
 "let a = const(1e999)\n", "let a = const(nan)\n", "let a = const(inf)\n",
 "let a = input()\nlet b = add(a a)\n", "let a = input()\nlet b = add(a,,a)\n",
 "let a = input()\nlet b = add(a,a,)\n", "let a = input()\nlet b = add(,a,a)\n"};
 for(const auto& s:malformed){auto error=tryProgram(s);if(error=="accepted"||error.find("line ")==std::string::npos)return 1;}
 Frontend fe;runProgram(fe,"let x = const(2)\nlet one = const(1e+0)\nlet early = add(x,one)\nx = mul(x,one)\n{\nlet x = const(9)\nx = add(x,one)\n}\nlet out = add(x,early)\n");
 Value old,out; if(!fe.symbols.lookup("early",old)||!fe.symbols.lookup("out",out))return 2;
 auto values=evaluateAll(fe.graph,0,0);if(values[old.nodeId]!=3||values[out.nodeId]!=5)return 3;
 ScopedSymbols names;try{names.pop();return 4;}catch(const std::runtime_error&){}
 return 0;}
'''}
with tempfile.TemporaryDirectory(prefix='hammer-h-regressions-') as temp:
 for prefix,body in CASES.items():
  source=next(CODE.glob(prefix+'_*.cpp'));wrapper=Path(temp)/(prefix+'.cpp');exe=Path(temp)/prefix
  wrapper.write_text('#define main lesson_main\n#include "'+str(source)+'"\n#undef main\n'+body)
  subprocess.run(['clang++','-std=c++17','-O1','-Wall','-Wextra','-Werror','-fsanitize=address,undefined,float-cast-overflow','-fno-sanitize-recover=all',str(wrapper),'-o',str(exe)],check=True)
  subprocess.run([str(exe)],check=True)
  print('PASS Appendix H adversarial contract '+prefix,flush=True)
