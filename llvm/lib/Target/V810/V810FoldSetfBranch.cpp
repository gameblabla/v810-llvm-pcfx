// Fold `cmp A,B ; %f = setf cc ; cmp %f,K ; bcond e/ne` into `cmp A,B ; bcond cc'` (the flags of the first cmp are still live).
// Seen after loop strength reduction: `add 1,r ; setf e,t ; cmp 1,t ; bne` for a plain `n != 0` loop exit.
#include "V810.h"
#include "V810InstrInfo.h"
#include "V810Subtarget.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/Support/CommandLine.h"
using namespace llvm;

#define DEBUG_TYPE "v810-fold-setf"

static cl::opt<bool> NoFoldSetf("v810-no-fold-setf", cl::init(false), cl::Hidden, cl::desc("V810: disable the setf+cmp+bcond folding pass"));

namespace {
struct V810FoldSetfBranch : public MachineFunctionPass {
  static char ID;
  V810FoldSetfBranch() : MachineFunctionPass(ID) { initializeV810FoldSetfBranchPass(*PassRegistry::getPassRegistry()); }
  bool runOnMachineFunction(MachineFunction &MF) override;
  StringRef getPassName() const override { return "V810 fold setf+cmp+bcond"; }
};
char V810FoldSetfBranch::ID = 0;
} // namespace

INITIALIZE_PASS(V810FoldSetfBranch, "v810-fold-setf", "V810 fold setf+cmp+bcond", false, false)

FunctionPass *llvm::createV810FoldSetfBranchPass() { return new V810FoldSetfBranch(); }

// `s = a + b ; cmp b, s ; setf c` (the carry out of an unsigned add, also the low-word carry of a 64-bit add): the add already
// set CY = (s <u b) = (s <u a), so the cmp goes when every reader of its flags only reads CY (setf/b<cc> with C or NC).
static bool foldCarryCmp(MachineFunction &MF, const TargetRegisterInfo *TRI) {
  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineBasicBlock::iterator I = MBB.begin(), E = MBB.end(); I != E;) {
      MachineInstr &Cmp = *I++;
      bool RR = Cmp.getOpcode() == V810::CMPrr, RI = Cmp.getOpcode() == V810::CMPri;
      if ((!RR && !RI) || !Cmp.getOperand(0).isReg()) continue;
      Register S = Cmp.getOperand(0).getReg();
      if (!S.isVirtual()) continue;
      // the last flag writer before the cmp must be the add that defined S
      MachineInstr *Add = nullptr;
      for (MachineBasicBlock::iterator J = MachineBasicBlock::iterator(Cmp); J != MBB.begin();) {
        --J;
        if (J->isDebugInstr()) continue;
        if (J->modifiesRegister(V810::SR5, TRI)) { Add = &*J; break; }
      }
      if (!Add || !Add->getOperand(0).isReg() || Add->getOperand(0).getReg() != S) continue;
      if (RR) {
        if (Add->getOpcode() != V810::ADDrr || !Cmp.getOperand(1).isReg()) continue;
        Register B = Cmp.getOperand(1).getReg();
        if (Add->getOperand(1).getReg() != B && Add->getOperand(2).getReg() != B) continue;
      } else {
        if (Add->getOpcode() != V810::ADDri || !Add->getOperand(2).isImm() || !Cmp.getOperand(1).isImm() ||
            Add->getOperand(2).getImm() != Cmp.getOperand(1).getImm() || Add->getOperand(2).getImm() == 0) continue;
      }
      // every reader of the cmp's flags reads only CY
      bool OK = true, Redefined = false;
      for (MachineBasicBlock::iterator J = std::next(MachineBasicBlock::iterator(Cmp)); J != MBB.end(); ++J) {
        if (J->readsRegister(V810::SR5, TRI)) {
          bool CYOnly = (J->getOpcode() == V810::SETF && J->getOperand(1).isImm() &&
                         (J->getOperand(1).getImm() == V810CC::CC_C || J->getOperand(1).getImm() == V810CC::CC_NC)) ||
                        (J->getOpcode() == V810::Bcond && J->getOperand(0).isImm() &&
                         (J->getOperand(0).getImm() == V810CC::CC_C || J->getOperand(0).getImm() == V810CC::CC_NC));
          if (!CYOnly) { OK = false; break; }
        }
        if (J->modifiesRegister(V810::SR5, TRI)) { Redefined = true; break; }
      }
      if (!OK) continue;
      if (!Redefined)
        for (MachineBasicBlock *Succ : MBB.successors())
          if (Succ->isLiveIn(V810::SR5)) { OK = false; break; }
      if (!OK) continue;
      for (MachineOperand &MO : Add->operands())
        if (MO.isReg() && MO.isDef() && MO.getReg() == V810::SR5)
          MO.setIsDead(false);
      Cmp.eraseFromParent();
      Changed = true;
    }
  }
  return Changed;
}

static cl::opt<bool> NoFoldCarry("v810-no-fold-carry", cl::init(false), cl::Hidden, cl::desc("V810: keep the cmp after an add whose carry is read"));

bool V810FoldSetfBranch::runOnMachineFunction(MachineFunction &MF) {
  if (NoFoldSetf) return false;
  MachineRegisterInfo &MRI = MF.getRegInfo();
  const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
  bool Changed = NoFoldCarry ? false : foldCarryCmp(MF, TRI);
  for (MachineBasicBlock &MBB : MF) {
    for (MachineBasicBlock::iterator I = MBB.begin(), E = MBB.end(); I != E; ++I) {
      MachineInstr &Br = *I;
      if (Br.getOpcode() != V810::Bcond || !Br.getOperand(0).isImm()) continue;
      const int B = Br.getOperand(0).getImm();
      if (B != V810CC::CC_E && B != V810CC::CC_NE) continue;
      MachineBasicBlock::iterator PI = I;
      if (PI == MBB.begin()) continue;
      do { --PI; } while (PI->isDebugInstr() && PI != MBB.begin());
      MachineInstr &Cmp2 = *PI;
      if (Cmp2.getOpcode() != V810::CMPri || !Cmp2.getOperand(0).isReg() || !Cmp2.getOperand(1).isImm()) continue;
      const int K = Cmp2.getOperand(1).getImm();
      if (K != 0 && K != 1) continue;
      Register R = Cmp2.getOperand(0).getReg();
      if (!R.isVirtual() || !MRI.hasOneNonDBGUse(R)) continue;
      MachineInstr *Setf = MRI.getVRegDef(R);
      if (!Setf || Setf->getOpcode() != V810::SETF || Setf->getParent() != &MBB || !Setf->getOperand(1).isImm()) continue;
      // no flag writer between SETF and the branch except Cmp2 itself
      bool Clobber = false;
      for (MachineBasicBlock::iterator J = std::next(MachineBasicBlock::iterator(Setf)); J != I; ++J)
        if (&*J != &Cmp2 && J->modifiesRegister(V810::SR5, TRI)) { Clobber = true; break; }
      if (Clobber) continue;
      int CC = Setf->getOperand(1).getImm();
      const bool TakenWhenTrue = (B == V810CC::CC_NE) == (K == 0);
      if (!TakenWhenTrue) CC ^= 8;
      Br.getOperand(0).setImm(CC);
      Cmp2.eraseFromParent();
      Setf->eraseFromParent();
      Changed = true;
    }
  }
  return Changed;
}
