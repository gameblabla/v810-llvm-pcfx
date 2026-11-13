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

bool V810FoldSetfBranch::runOnMachineFunction(MachineFunction &MF) {
  if (NoFoldSetf) return false;
  MachineRegisterInfo &MRI = MF.getRegInfo();
  const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
  bool Changed = false;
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
