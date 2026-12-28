// Trial R572. State for exactly one serial, post-root epoch of the master MIP.
// Thread-local routing keeps the frozen solver class layouts intact.
#pragma once
#include <cstdint>
#include <vector>
#include <new>
class HighsCutPool;
class HighsLpRelaxation;
class HighsDomain;

namespace tableau572 {
struct Epoch;
inline Epoch*& current(){
  static thread_local Epoch* p=nullptr;
  return p;
}
struct Epoch {
  Epoch* const outer;
  const HighsLpRelaxation* lp=nullptr;
  const HighsCutPool* pool=nullptr;
  std::vector<int64_t> created;  // -1 for non-tableau or already selected
  int64_t node=0;
  bool seen=false, inTableau=false, test=false, passed=false;
  Epoch():outer(current()){current()=nullptr;}
  Epoch(const Epoch&)=delete;
  Epoch& operator=(const Epoch&)=delete;
  ~Epoch(){current()=outer;}
  void start(const HighsLpRelaxation& master,const HighsCutPool& cuts){
    lp=&master;pool=&cuts;current()=this;
  }
  void disable(){current()=nullptr;test=false;passed=false;}
  int64_t nodes() const;
  const HighsDomain& domain() const;

  // A recycled slot must never inherit a previous cut's origin.
  bool inserted(HighsInt row,bool propagate,bool conflict){
    if(!inTableau||conflict){
      if(size_t(row)<created.size())created[row]=-1;
      return false;
    }
    if(propagate){
      disable();
      return false;
    }
    if(size_t(row)>=created.size()){
      try {
        created.resize(size_t(row)+1,-1);
      } catch (const std::bad_alloc&) {
        disable();
        return false;
      }
    }
    created[row]=node;
    return test&&!passed;
  }
  void selected(HighsInt row,int64_t now){
    if(size_t(row)>=created.size() || created[row]<0)return;
    if(now>created[row])disable();
    created[row]=-1;
  }
};

struct Round {
  Epoch* const state;
  const HighsInt k;
  HighsInt rank=0;
  Round(Epoch* e,HighsInt count,size_t eligible):state(e),k(count){
    if(!state)return;
    state->node=state->nodes();
    state->inTableau=true;
    state->passed=false;
    state->test=state->seen&&k>0&&size_t(k)<eligible;
    state->seen=true;
  }
  ~Round(){
    if(state){state->inTableau=false;state->test=false;}
  }
  // Called only after HiGHS's original stopping checks. Even an early
  // successful score must leave the entire prefix intact.
  bool stop(){
    if(!state || !state->test)return false;
    if(++rank<=k)return false;
    state->test=false;
    return state->passed;
  }
};
}  // namespace tableau572
