// V810 flag-use stall: a conditional branch right behind the instruction that wrote the flags costs 2 extra clocks (the PSW is
// written late in the pipeline).  One flag-neutral instruction in between hides it.  This late pass (after register allocation
// and block placement, before branch relaxation) puts one there:
//   1. sink: an earlier instruction of the block that does not touch the flags (mov, movea, movhi, ld, st) moves down behind
//      the flag writer when nothing in between depends on it.  Forms the pure reordering of a post-link tool cannot do:
//        - `add imm, r` / `addi` whose flags nobody reads becomes `movea imm, r, r` (+2 bytes for the short form),
//        - a load / store moves across `add imm, base` with its displacement corrected,
//        - `mov a, b` moves across readers of b, which then read a.
//   2. hoist: the first instruction(s) of the fall-through block move up in front of the branch when that block has no other
//      predecessor and the result is dead on the taken path (mov / movea / movhi; loads only with -v810-stall-spec-load).
#include "V810.h"
#include "V810InstrInfo.h"
#include "V810Subtarget.h"
#include "MCTargetDesc/V810MCTargetDesc.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/Support/CommandLine.h"
using namespace llvm;

#define DEBUG_TYPE "v810-flag-stall"

STATISTIC(NumSunk, "flag stalls hidden by sinking an instruction of the block");
STATISTIC(NumHoisted, "flag stalls hidden by hoisting from the fall-through block");
STATISTIC(NumMovea, "add imm turned into movea to hide a flag stall");

static cl::opt<bool> NoFlagStall("v810-no-flag-stall", cl::init(false), cl::Hidden,
                                 cl::desc("V810: do not reorder to hide flag-use stalls in front of conditional branches"));
static cl::opt<bool> NoStallHoist("v810-no-stall-hoist", cl::init(false), cl::Hidden,
                                  cl::desc("V810: flag-stall pass: no hoisting from the fall-through block"));
static cl::opt<bool> StallSpecLoad("v810-stall-spec-load", cl::init(false), cl::Hidden,
                                   cl::desc("V810: flag-stall pass: a non-volatile load may be hoisted above the branch (speculative read)"));
static cl::opt<unsigned> StallWindow("v810-stall-window", cl::init(16), cl::Hidden,
                                     cl::desc("V810: flag-stall pass: instructions looked at behind / ahead of the branch"));

namespace {
struct V810FlagStall : public MachineFunctionPass {
  static char ID;
  V810FlagStall() : MachineFunctionPass(ID) { initializeV810FlagStallPass(*PassRegistry::getPassRegistry()); }
  bool runOnMachineFunction(MachineFunction &MF) override;
  StringRef getPassName() const override { return "V810 flag-stall avoidance"; }
  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
  }

private:
  const TargetRegisterInfo *TRI = nullptr;
  const TargetInstrInfo *TII = nullptr;
  const MachineRegisterInfo *MRI = nullptr;
  bool sink(MachineBasicBlock &MBB, MachineBasicBlock::iterator P, MachineBasicBlock::iterator T);
  bool hoist(MachineBasicBlock &MBB, MachineBasicBlock::iterator T);
};
char V810FlagStall::ID = 0;
} // namespace

INITIALIZE_PASS(V810FlagStall, DEBUG_TYPE, "V810 flag-stall avoidance", false, false)

FunctionPass *llvm::createV810FlagStallPass() { return new V810FlagStall(); }

static bool isLoad(unsigned Opc) { return Opc == V810::LD_B || Opc == V810::LD_H || Opc == V810::LD_W; }
static bool isStore(unsigned Opc) { return Opc == V810::ST_B || Opc == V810::ST_H || Opc == V810::ST_W; }
static bool isPlainMove(unsigned Opc) { return Opc == V810::MOVr || Opc == V810::MOVi || Opc == V810::MOVHI || Opc == V810::MOVEA; }
// r = r' + imm with the flags written: ADDri (two-address, imm5) and ADDI (imm16)
static bool isAddImm(const MachineInstr &MI) {
  return (MI.getOpcode() == V810::ADDri || MI.getOpcode() == V810::ADDI) && MI.getNumExplicitOperands() == 3 &&
         MI.getOperand(0).isReg() && MI.getOperand(1).isReg() && MI.getOperand(2).isImm();
}
// only plain register / immediate / frame-less operands: nothing this pass does not understand
static bool simpleOperands(const MachineInstr &MI) {
  for (const MachineOperand &MO : MI.operands())
    if (!MO.isReg() && !MO.isImm())
      return false;
  return true;
}
// an instruction nothing may move across
static bool isBarrier(const MachineInstr &MI) {
  if (MI.isCall() || MI.isTerminator() || MI.isInlineAsm() || MI.isPosition() || MI.isPseudo() || MI.hasUnmodeledSideEffects())
    return true;
  switch (MI.getOpcode()) {
  case V810::IN_B: case V810::IN_H: case V810::IN_W: case V810::OUT_B: case V810::OUT_H: case V810::OUT_W:
    return true;                                    // device accesses keep their place (timing between port writes)
  default:
    return false;
  }
}
static bool readsReg(const MachineInstr &MI, Register R, const TargetRegisterInfo *TRI) { return MI.readsRegister(R, TRI); }
static bool writesReg(const MachineInstr &MI, Register R, const TargetRegisterInfo *TRI) { return MI.modifiesRegister(R, TRI); }

// Try to place one flag-neutral instruction of MBB between P (the flag writer) and T (the branch).
bool V810FlagStall::sink(MachineBasicBlock &MBB, MachineBasicBlock::iterator P, MachineBasicBlock::iterator T) {
  unsigned Seen = 0;
  for (MachineBasicBlock::iterator NI = P; NI != MBB.begin() && Seen < StallWindow;) {
    --NI;
    MachineInstr &N = *NI;
    if (N.isDebugInstr()) continue;
    ++Seen;
    if (isBarrier(N)) break;
    const unsigned Opc = N.getOpcode();
    const bool Ld = isLoad(Opc), St = isStore(Opc), Add = isAddImm(N);
    if (!(isPlainMove(Opc) || Ld || St || Add) || (Add && !simpleOperands(N))) continue;
    if (N.getFlag(MachineInstr::FrameSetup) || N.getFlag(MachineInstr::FrameDestroy)) continue;
    if ((Ld || St) && N.hasOrderedMemoryRef()) continue;                  // volatile: stays where it is
    // registers: one def D at most (stores: none), uses U
    Register D;
    SmallVector<Register, 2> U;
    bool Bad = false;
    for (const MachineOperand &MO : N.operands()) {
      if (!MO.isReg() || !MO.getReg()) continue;
      if (MO.getReg() == V810::SR5) { if (!Add) Bad = true; continue; }
      if (MO.isDef()) { if (D || MO.isDead()) Bad = true; D = MO.getReg(); }
      else if (MO.getReg() != V810::R0) U.push_back(MO.getReg());
    }
    if (Bad || (D && MRI->isReserved(D))) continue;
    // memory operand of a load / store: base register and displacement (MEMri = base, disp)
    int BaseIdx = -1;
    if (Ld) BaseIdx = 1; else if (St) BaseIdx = 0;
    if (BaseIdx >= 0 && !N.getOperand(BaseIdx).isReg()) continue;
    const bool DispImm = BaseIdx >= 0 && N.getOperand(BaseIdx + 1).isImm();
    int64_t DispAdj = 0;                                                   // displacement correction of N when it crosses add imm, base
    const bool Copy = Opc == V810::MOVr && N.getOperand(1).isReg() && N.getOperand(1).getReg() != V810::R0;
    SmallVector<MachineOperand *, 4> Fwd;                                  // readers of D that will read the copy's source instead
    // every instruction N has to cross: (N, P]
    bool OK = true;
    for (MachineBasicBlock::iterator I = std::next(NI); I != T; ++I) {
      MachineInstr &X = *I;
      if (X.isDebugInstr()) continue;
      if (isBarrier(X)) { OK = false; break; }
      // stack adjustment: a load / store must not move across it (behind a deallocation an interrupt may overwrite the slot)
      if ((Ld || St) && (X.getFlag(MachineInstr::FrameSetup) || X.getFlag(MachineInstr::FrameDestroy) || writesReg(X, V810::R3, TRI))) { OK = false; break; }
      if (Add && readsReg(X, V810::SR5, TRI)) { OK = false; break; }      // somebody reads the add's flags
      if ((Ld && X.mayStore()) || (St && (X.mayStore() || X.mayLoad()))) { OK = false; break; }
      // X redefines a register N reads
      for (Register R : U) {
        if (!writesReg(X, R, TRI)) continue;
        // the base of a load / store stepped by a constant: N moves with a corrected displacement
        if (DispImm && R == N.getOperand(BaseIdx).getReg() && (isAddImm(X) || X.getOpcode() == V810::MOVEA) &&
            X.getOperand(0).isReg() && X.getOperand(1).isReg() && X.getOperand(0).getReg() == R && X.getOperand(1).getReg() == R &&
            X.getOperand(2).isImm() && !(St && N.getOperand(2).getReg() == R)) {
          DispAdj -= X.getOperand(2).getImm();
          continue;
        }
        OK = false; break;
      }
      if (!OK) break;
      if (D) {
        if (writesReg(X, D, TRI)) { OK = false; break; }
        if (readsReg(X, D, TRI)) {
          // `mov a, b` crossing a reader of b: the reader takes a (a itself is not rewritten in between: checked above through U)
          if (!Copy) { OK = false; break; }
          for (MachineOperand &MO : X.operands()) {
            if (!MO.isReg() || MO.getReg() != D) continue;
            if (MO.isDef() || MO.isImplicit() || MO.isTied()) { OK = false; break; }
            Fwd.push_back(&MO);
          }
          if (!OK) break;
        }
      }
    }
    if (!OK) continue;
    if (Add) {
      // the flags of the add must be dead at P at the latest: P writes them all?  P is a flag writer, but logic / shift
      // instructions keep CY (and mul / div keep others), so only a full writer (add, sub, cmp) makes the add's flags dead.
      const unsigned POpc = P->getOpcode();
      if (!(POpc == V810::ADDri || POpc == V810::ADDI || POpc == V810::ADDrr || POpc == V810::SUB || POpc == V810::CMPrr || POpc == V810::CMPri)) {
        // look for a full flag writer between N and P
        bool Full = false;
        for (MachineBasicBlock::iterator I = std::next(NI); I != P; ++I) {
          const unsigned O = I->getOpcode();
          if (O == V810::ADDri || O == V810::ADDI || O == V810::ADDrr || O == V810::SUB || O == V810::CMPrr || O == V810::CMPri) { Full = true; break; }
        }
        if (!Full) continue;
      }
    }
    const int64_t NewDisp = DispImm ? N.getOperand(BaseIdx + 1).getImm() + DispAdj : 0;
    if (DispImm && !isInt<16>(NewDisp)) continue;
    // commit
    for (MachineOperand *MO : Fwd) { MO->setReg(N.getOperand(1).getReg()); MO->setIsKill(false); }
    for (MachineBasicBlock::iterator I = std::next(NI); I != T; ++I) {
      for (Register R : U) I->clearRegisterKills(R, TRI);
      if (D) I->clearRegisterKills(D, TRI);
    }
    if (DispImm) N.getOperand(BaseIdx + 1).setImm(NewDisp);
    if (Add) {
      BuildMI(MBB, T, N.getDebugLoc(), TII->get(V810::MOVEA), N.getOperand(0).getReg())
          .addReg(N.getOperand(1).getReg())
          .addImm(N.getOperand(2).getImm());
      N.eraseFromParent();
      ++NumMovea;
    } else {
      for (MachineOperand &MO : N.operands())
        if (MO.isReg() && MO.isUse()) MO.setIsKill(false);
      MBB.splice(T, &MBB, NI);
    }
    ++NumSunk;
    return true;
  }
  return false;
}

// Move a flag-neutral instruction from the top of the fall-through block in front of the branch T.
bool V810FlagStall::hoist(MachineBasicBlock &MBB, MachineBasicBlock::iterator T) {
  if (NoStallHoist || !MRI->tracksLiveness()) return false;
  if (std::next(T) != MBB.end()) return false;                            // T is the only terminator: the block falls through behind it
  if (T->getOpcode() != V810::Bcond || !T->getOperand(1).isMBB()) return false;
  MachineBasicBlock *TT = T->getOperand(1).getMBB();
  MachineBasicBlock *FT = MBB.getNextNode();
  if (!FT || FT == TT || !MBB.isSuccessor(FT) || FT->pred_size() != 1 || FT->isEHPad() || FT->hasAddressTaken()) return false;
  unsigned Seen = 0;
  for (MachineBasicBlock::iterator NI = FT->begin(); NI != FT->end() && Seen < StallWindow; ++NI) {
    MachineInstr &N = *NI;
    if (N.isDebugInstr()) continue;
    ++Seen;
    if (isBarrier(N)) break;
    const unsigned Opc = N.getOpcode();
    const bool Ld = isLoad(Opc);
    if (!(isPlainMove(Opc) || (Ld && StallSpecLoad))) continue;
    if (N.getFlag(MachineInstr::FrameSetup) || N.getFlag(MachineInstr::FrameDestroy)) continue;
    if (Ld && (N.hasOrderedMemoryRef() || N.memoperands_empty())) continue;
    Register D;
    SmallVector<Register, 2> U;
    bool Bad = false;
    for (const MachineOperand &MO : N.operands()) {
      if (!MO.isReg() || !MO.getReg()) continue;
      if (MO.getReg() == V810::SR5) { Bad = true; continue; }
      if (MO.isDef()) { if (D || MO.isDead()) Bad = true; D = MO.getReg(); }
      else if (MO.getReg() != V810::R0) U.push_back(MO.getReg());
    }
    if (Bad || !D || D == V810::R0 || MRI->isReserved(D)) continue;
    // dead on the taken path
    if (TT->isLiveIn(D)) continue;
    // independent of everything in front of it in FT
    bool OK = true;
    for (MachineBasicBlock::iterator I = FT->begin(); I != NI; ++I) {
      MachineInstr &X = *I;
      if (X.isDebugInstr()) continue;
      if (readsReg(X, D, TRI) || writesReg(X, D, TRI) || (Ld && X.mayStore())) { OK = false; break; }
      for (Register R : U)
        if (writesReg(X, R, TRI)) { OK = false; break; }
      if (!OK) break;
    }
    if (!OK) continue;
    for (MachineBasicBlock::iterator I = FT->begin(); I != NI; ++I)
      for (Register R : U) I->clearRegisterKills(R, TRI);
    for (MachineOperand &MO : N.operands())
      if (MO.isReg() && MO.isUse()) MO.setIsKill(false);
    MBB.splice(T, FT, NI);
    if (!FT->isLiveIn(D)) FT->addLiveIn(D);
    ++NumHoisted;
    return true;
  }
  return false;
}

bool V810FlagStall::runOnMachineFunction(MachineFunction &MF) {
  if (NoFlagStall || skipFunction(MF.getFunction())) return false;
  TRI = MF.getSubtarget().getRegisterInfo();
  TII = MF.getSubtarget().getInstrInfo();
  MRI = &MF.getRegInfo();
  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    MachineBasicBlock::iterator T = MBB.getFirstTerminator();
    if (T == MBB.end() || T->getOpcode() != V810::Bcond || !T->readsRegister(V810::SR5, TRI)) continue;
    if (T->getOperand(0).isImm() && (T->getOperand(0).getImm() == V810CC::CC_BR || T->getOperand(0).getImm() == V810CC::CC_NOP)) continue;
    if (T == MBB.begin()) continue;
    MachineBasicBlock::iterator P = std::prev(T);
    while (P->isDebugInstr() && P != MBB.begin()) --P;
    if (P->isDebugInstr() || !P->modifiesRegister(V810::SR5, TRI)) continue;   // no stall here
    if (sink(MBB, P, T) || hoist(MBB, T)) Changed = true;
  }
  return Changed;
}
