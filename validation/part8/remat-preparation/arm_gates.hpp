#pragma once
#include <exception>
// Real harness scheduling, also exercised with actual kernels by the CPU mutation tests.
// Generated failures always escape before any optional-arm operation.
template<class GeneratedGate,class GeneratedPairs,class SaveGenerated,class HandGate,class HandPairs,class HandFailure>
inline bool runRematArms(bool hands,GeneratedGate gate,GeneratedPairs generated,SaveGenerated save,
                         HandGate handGate,HandPairs handPairs,HandFailure failure){
 gate();generated();save();
 if(!hands)return true;
 try{handGate();handPairs();return true;}
 catch(const std::exception& e){failure(e.what());return false;}
}
