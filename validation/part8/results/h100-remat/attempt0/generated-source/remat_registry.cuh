#pragma once
#include "hammer_registry.cuh"
namespace remat_help_auto {
#include "auto/hammer_remat_help_selected.cuh"
}
static const char* const names_remat_help_auto[]={"a","c","s","y"};
static const int kind_remat_help_auto[]={0,0,2,3};
static const int scales_remat_help_auto[]={1,1,0,1};
namespace remat_tie_auto {
#include "auto/hammer_remat_tie_selected.cuh"
}
static const char* const names_remat_tie_auto[]={"a","c","d","t","s","y"};
static const int kind_remat_tie_auto[]={0,0,0,2,2,3};
static const int scales_remat_tie_auto[]={1,1,1,1,0,1};
namespace remat_lose_auto {
#include "auto/hammer_remat_lose_selected.cuh"
}
static const char* const names_remat_lose_auto[]={"a","c","d","e","t","s","y"};
static const int kind_remat_lose_auto[]={0,0,0,0,2,2,3};
static const int scales_remat_lose_auto[]={1,1,1,1,1,0,1};
namespace remat_help_force = remat_help_auto;
static const char* const names_remat_help_force[]={"a","c","s","y"};
static const int kind_remat_help_force[]={0,0,2,3};
static const int scales_remat_help_force[]={1,1,0,1};
namespace remat_tie_force {
#include "force/hammer_remat_tie_selected.cuh"
}
static const char* const names_remat_tie_force[]={"a","c","d","s","y"};
static const int kind_remat_tie_force[]={0,0,0,2,3};
static const int scales_remat_tie_force[]={1,1,1,0,1};
namespace remat_lose_force {
#include "force/hammer_remat_lose_selected.cuh"
}
static const char* const names_remat_lose_force[]={"a","c","d","e","s","y"};
static const int kind_remat_lose_force[]={0,0,0,0,2,3};
static const int scales_remat_lose_force[]={1,1,1,1,0,1};
namespace remat_help_never {
#include "never/hammer_remat_help_selected.cuh"
}
static const char* const names_remat_help_never[]={"a","c","t","s","y"};
static const int kind_remat_help_never[]={0,0,2,2,3};
static const int scales_remat_help_never[]={1,1,1,0,1};
namespace remat_tie_never = remat_tie_auto;
static const char* const names_remat_tie_never[]={"a","c","d","t","s","y"};
static const int kind_remat_tie_never[]={0,0,0,2,2,3};
static const int scales_remat_tie_never[]={1,1,1,1,0,1};
namespace remat_lose_never = remat_lose_auto;
static const char* const names_remat_lose_never[]={"a","c","d","e","t","s","y"};
static const int kind_remat_lose_never[]={0,0,0,0,2,2,3};
static const int scales_remat_lose_never[]={1,1,1,1,1,0,1};
static const HammerPlan remat_plans[]={
{"remat_help_auto","remat_help","auto",0,2,5.0,4,names_remat_help_auto,kind_remat_help_auto,scales_remat_help_auto,remat_help_auto::hammer_run_remat_help_selected},
{"remat_tie_auto","remat_tie","auto",0,3,7.0,6,names_remat_tie_auto,kind_remat_tie_auto,scales_remat_tie_auto,remat_tie_auto::hammer_run_remat_tie_selected},
{"remat_lose_auto","remat_lose","auto",0,3,8.0,7,names_remat_lose_auto,kind_remat_lose_auto,scales_remat_lose_auto,remat_lose_auto::hammer_run_remat_lose_selected},
{"remat_help_force","remat_help","force",0,2,5.0,4,names_remat_help_force,kind_remat_help_force,scales_remat_help_force,remat_help_force::hammer_run_remat_help_selected},
{"remat_tie_force","remat_tie","force",0,2,7.0,5,names_remat_tie_force,kind_remat_tie_force,scales_remat_tie_force,remat_tie_force::hammer_run_remat_tie_selected},
{"remat_lose_force","remat_lose","force",0,2,9.0,6,names_remat_lose_force,kind_remat_lose_force,scales_remat_lose_force,remat_lose_force::hammer_run_remat_lose_selected},
{"remat_help_never","remat_help","never",0,3,7.0,5,names_remat_help_never,kind_remat_help_never,scales_remat_help_never,remat_help_never::hammer_run_remat_help_selected},
{"remat_tie_never","remat_tie","never",0,3,7.0,6,names_remat_tie_never,kind_remat_tie_never,scales_remat_tie_never,remat_tie_never::hammer_run_remat_tie_selected},
{"remat_lose_never","remat_lose","never",0,3,8.0,7,names_remat_lose_never,kind_remat_lose_never,scales_remat_lose_never,remat_lose_never::hammer_run_remat_lose_selected}
};
static const int remat_num_plans=9;
