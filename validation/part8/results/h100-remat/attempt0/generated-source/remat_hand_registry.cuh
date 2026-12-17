#pragma once
#include "hand_twins.cuh"
static const char* const hn_remat_help_hand_force[]={"a","c","sum","y"};
static const int hk_remat_help_hand_force[]={0,0,2,3};
static const int hs_remat_help_hand_force[]={1,1,0,1};
static const char* const hn_remat_help_hand_never[]={"a","c","t","sum","y"};
static const int hk_remat_help_hand_never[]={0,0,2,2,3};
static const int hs_remat_help_hand_never[]={1,1,1,0,1};
static const char* const hn_remat_tie_hand_force[]={"a","c","d","sum","y"};
static const int hk_remat_tie_hand_force[]={0,0,0,2,3};
static const int hs_remat_tie_hand_force[]={1,1,1,0,1};
static const char* const hn_remat_tie_hand_never[]={"a","c","d","t","sum","y"};
static const int hk_remat_tie_hand_never[]={0,0,0,2,2,3};
static const int hs_remat_tie_hand_never[]={1,1,1,1,0,1};
static const char* const hn_remat_lose_hand_force[]={"a","c","d","e","sum","y"};
static const int hk_remat_lose_hand_force[]={0,0,0,0,2,3};
static const int hs_remat_lose_hand_force[]={1,1,1,1,0,1};
static const char* const hn_remat_lose_hand_never[]={"a","c","d","e","t","sum","y"};
static const int hk_remat_lose_hand_never[]={0,0,0,0,2,2,3};
static const int hs_remat_lose_hand_never[]={1,1,1,1,1,0,1};
static const HammerPlan remat_hand_plans[]={
{"remat_help_hand_force","remat_help","hand_force",0,2,5,4,hn_remat_help_hand_force,hk_remat_help_hand_force,hs_remat_help_hand_force,hand_remat_run<0,true>},
{"remat_help_hand_never","remat_help","hand_never",0,3,7,5,hn_remat_help_hand_never,hk_remat_help_hand_never,hs_remat_help_hand_never,hand_remat_run<0,false>},
{"remat_tie_hand_force","remat_tie","hand_force",0,2,7,5,hn_remat_tie_hand_force,hk_remat_tie_hand_force,hs_remat_tie_hand_force,hand_remat_run<1,true>},
{"remat_tie_hand_never","remat_tie","hand_never",0,3,7,6,hn_remat_tie_hand_never,hk_remat_tie_hand_never,hs_remat_tie_hand_never,hand_remat_run<1,false>},
{"remat_lose_hand_force","remat_lose","hand_force",0,2,9,6,hn_remat_lose_hand_force,hk_remat_lose_hand_force,hs_remat_lose_hand_force,hand_remat_run<2,true>},
{"remat_lose_hand_never","remat_lose","hand_never",0,3,8,7,hn_remat_lose_hand_never,hk_remat_lose_hand_never,hs_remat_lose_hand_never,hand_remat_run<2,false>}
};
static const int remat_hand_num_plans=6;
