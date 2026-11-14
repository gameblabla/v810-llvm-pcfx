// Narrow i64 phis whose incoming values are all sign- (or all zero-) extensions of i32 values (or constants that fit):
//   %p = phi i64 [ sext %a, %bb1 ], [ sext %b, %bb2 ]   ->   %p32 = phi i32 [ %a, %bb1 ], [ %b, %bb2 ] ; %p = sext %p32
// SimplifyCFG's sinking of two `(int64_t)x * y` into one leaves such a phi as the operand of the 64-bit multiply; across a block
// boundary the DAG then sees two opaque 32-bit halves and expands a full 64x64 multiply (mulu + 2 mul + adds) instead of one
// 32x32->64 `mul`. The narrow phi also keeps one register live instead of two.
#include "V810.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
using namespace llvm;

#define DEBUG_TYPE "v810-narrow-phi"

static cl::opt<bool> NoNarrowPhi("v810-no-narrow-phi", cl::init(false), cl::Hidden,
                                 cl::desc("V810: keep i64 phis of extended i32 values"));

namespace {
struct V810NarrowPhi : public FunctionPass {
  static char ID;
  V810NarrowPhi() : FunctionPass(ID) {}
  StringRef getPassName() const override { return "V810 narrow i64 phis of extended i32 values"; }
  bool runOnFunction(Function &F) override;
};
char V810NarrowPhi::ID = 0;
} // namespace

FunctionPass *llvm::createV810NarrowPhiPass() { return new V810NarrowPhi(); }

bool V810NarrowPhi::runOnFunction(Function &F) {
  if (NoNarrowPhi || skipFunction(F))
    return false;
  bool Changed = false;
  Type *I32 = Type::getInt32Ty(F.getContext());
  for (BasicBlock &BB : F) {
    SmallVector<PHINode *, 4> Work;
    for (PHINode &P : BB.phis())
      if (P.getType()->isIntegerTy(64))
        Work.push_back(&P);
    for (PHINode *P : Work) {
      unsigned Kind = 0;                       // Instruction::SExt or ZExt
      bool OK = true;
      for (Value *V : P->incoming_values()) {
        if (auto *C = dyn_cast<CastInst>(V)) {
          unsigned Op = C->getOpcode();
          if ((Op != Instruction::SExt && Op != Instruction::ZExt) || !C->getSrcTy()->isIntegerTy(32) || (Kind && Kind != Op)) {
            OK = false;
            break;
          }
          Kind = Op;
        } else if (!isa<ConstantInt>(V)) {
          OK = false;
          break;
        }
      }
      if (!OK || !Kind)
        continue;
      for (Value *V : P->incoming_values())
        if (auto *C = dyn_cast<ConstantInt>(V))
          if (Kind == Instruction::SExt ? !C->getValue().isSignedIntN(32) : !C->getValue().isIntN(32))
            OK = false;
      if (!OK)
        continue;
      PHINode *N = PHINode::Create(I32, P->getNumIncomingValues(), P->getName() + ".n32", P->getIterator());
      for (unsigned I = 0, E = P->getNumIncomingValues(); I != E; ++I) {
        Value *V = P->getIncomingValue(I);
        Value *NV = isa<ConstantInt>(V) ? ConstantInt::get(I32, cast<ConstantInt>(V)->getValue().trunc(32))
                                        : cast<CastInst>(V)->getOperand(0);
        N->addIncoming(NV, P->getIncomingBlock(I));
      }
      Instruction *Ext = CastInst::Create((Instruction::CastOps)Kind, N, P->getType(), P->getName(), BB.getFirstInsertionPt());
      P->replaceAllUsesWith(Ext);
      P->eraseFromParent();
      Changed = true;
    }
  }

  // (1b) `r = urem (phi a, b), d` where `udiv a, d` / `udiv b, d` sit in the incoming blocks: InstCombine folded the two remainders
  // (before a loop and in its body) into one urem of a phi, which splits each remainder from its divide (two divu per iteration,
  // udiv_shl). Put a urem next to each divide again (one divu gives both) and phi the remainders.
  for (BasicBlock &BB : F)
    for (Instruction &I : llvm::make_early_inc_range(BB)) {
      unsigned RemOp = I.getOpcode();
      if ((RemOp != Instruction::URem && RemOp != Instruction::SRem) || !I.getType()->isIntegerTy(32))
        continue;
      auto *P = dyn_cast<PHINode>(I.getOperand(0));
      Value *D = I.getOperand(1);
      if (!P)
        continue;
      unsigned DivOp = RemOp == Instruction::URem ? Instruction::UDiv : Instruction::SDiv;
      DenseMap<BasicBlock *, Instruction *> DivIn;
      bool OK = true;
      for (unsigned K = 0, E = P->getNumIncomingValues(); K != E && OK; ++K) {
        Value *V = P->getIncomingValue(K);
        BasicBlock *In = P->getIncomingBlock(K);
        // the divide must dominate the incoming edge: in the incoming block or a few single-predecessor steps above it (preheader)
        SmallPtrSet<BasicBlock *, 4> Chain;
        for (BasicBlock *B = In; B && Chain.size() < 4 && Chain.insert(B).second; B = B->getSinglePredecessor())
          ;
        Instruction *Div = nullptr;
        if (!V->hasUseList()) { OK = false; break; }   // constants have no use list
        for (User *U : V->users())
          if (auto *UI = dyn_cast<Instruction>(U))
            if (UI->getOpcode() == DivOp && UI->getOperand(0) == V && UI->getOperand(1) == D && Chain.count(UI->getParent()))
              Div = UI;
        OK = Div && (!DivIn.count(In) || DivIn[In] == Div);
        DivIn[In] = Div;
      }
      if (!OK)
        continue;
      PHINode *Q = PHINode::Create(I.getType(), P->getNumIncomingValues(), I.getName() + ".pair", P->getParent()->begin());
      DenseMap<BasicBlock *, Instruction *> RemIn;
      for (unsigned K = 0, E = P->getNumIncomingValues(); K != E; ++K) {
        BasicBlock *In = P->getIncomingBlock(K);
        Instruction *&R = RemIn[In];
        if (!R) {
          Instruction *Div = DivIn[In];
          R = BinaryOperator::Create((Instruction::BinaryOps)RemOp, Div->getOperand(0), D, I.getName(), std::next(Div->getIterator()));
        }
        Q->addIncoming(R, In);
      }
      I.replaceAllUsesWith(Q);
      I.eraseFromParent();
      Changed = true;
    }

  // (2) `zext nneg i32 -> i64` feeding a 64-bit multiply whose other operand is sign-extended (or a small constant) is the same value
  // as a sext: make it one, so the product is one signed `mul` (mixed sext x zext has no single instruction).
  for (BasicBlock &BB : F)
    for (Instruction &I : BB) {
      if (I.getOpcode() != Instruction::Mul || !I.getType()->isIntegerTy(64))
        continue;
      for (unsigned K = 0; K < 2; ++K) {
        auto *Z = dyn_cast<ZExtInst>(I.getOperand(K));
        Value *O = I.getOperand(1 - K);
        if (!Z || !Z->hasNonNeg() || !Z->getSrcTy()->isIntegerTy(32))
          continue;
        // the other operand is a signed 32-bit value (sext, ashr by >= 32, ...) that is not also known non-negative
        bool OtherSigned = ComputeNumSignBits(O, F.getDataLayout()) > 32 && !isKnownNonNegative(O, F.getDataLayout());
        if (!OtherSigned)
          continue;
        auto *S = new SExtInst(Z->getOperand(0), Z->getType(), Z->getName() + ".s", I.getIterator());
        I.setOperand(K, S);
        Changed = true;
      }
    }

  // (3) Extensions i32 -> i64 used in other blocks: give each user block its own copy, so the DAG of the user (a 64-bit multiply)
  // sees the extension (one `mul`) and the i32 value, not two opaque halves, crosses the block boundary. Phi uses are left alone.
  SmallVector<CastInst *, 16> Exts;
  for (BasicBlock &BB : F)
    for (Instruction &I : BB)
      if (auto *C = dyn_cast<CastInst>(&I))
        if ((C->getOpcode() == Instruction::SExt || C->getOpcode() == Instruction::ZExt) && C->getSrcTy()->isIntegerTy(32) &&
            C->getType()->isIntegerTy(64))
          Exts.push_back(C);
  for (CastInst *C : Exts) {
    DenseMap<BasicBlock *, CastInst *> Copies;
    for (Use &U : llvm::make_early_inc_range(C->uses())) {
      auto *UI = dyn_cast<Instruction>(U.getUser());
      if (!UI || isa<PHINode>(UI) || UI->getParent() == C->getParent())
        continue;
      CastInst *&Copy = Copies[UI->getParent()];
      if (!Copy)
        Copy = CastInst::Create(C->getOpcode(), C->getOperand(0), C->getType(), C->getName(),
                                UI->getParent()->getFirstInsertionPt());
      U.set(Copy);
      Changed = true;
    }
    if (C->use_empty())
      C->eraseFromParent();
  }
  return Changed;
}
