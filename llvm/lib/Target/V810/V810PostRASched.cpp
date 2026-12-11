// V810 post-RA scheduling strategy: orders each scheduling region by a cycle simulation of the V810 pipeline as the
// PC-FX emulator (pcfxemu, Mednafen-derived, console-fitted) charges it, instead of the generic list scheduler with the
// latency-free machine model.
//
// The V810 has no load-use or result latency (register dependencies never stall); what an order changes is
//   - the shared `lastop` pairing chain: a load costs +1 right after a load, +2 after anything else, +0 right after
//     MUL/MULU/DIV/DIVU/FPU (they break the chain); a store costs +1 right after a store of the same size, an OUT +1
//     right after an OUT of the same size,
//   - the flag-use stall: a flag reader (Bcc, SETF, STSR) right behind a flag writer costs +2,
//   - posted RAM stores: a store occupies the DRAM 2 clk after issue (two-deep queue), and a load that finds a write in
//     flight waits for it plus a 2-clk turnaround,
//   - a RAM load within 3 clk of an I/O-bus write waits for the queued I/O writes (estimated),
//   - optionally the KING KRAM write latch: an OUT to the KRAM data port 0x604[r0] within the latch time of the
//     previous one waits (-v810-sched-kram-latch, 12 clk in the current emulator; 0 turns it off).
//   - DRAM page changes (2 KiB pages, +3 clk; a store's lands on its posted write), estimated from the base register: the
//     same base register (not redefined in between) and displacement bucket is the same page, the stack (r3) is another
//     page than anything else (-v810-sched-page-stack), two different base registers probably are
//     (-v810-sched-page-other).  Instruction fetch also moves the open page; that is not modelled.
//
// The search is a beam search over the region's dependence DAG (exact for small regions) on the simulated clock,
// including the cost of the instruction behind the region (e.g. the conditional branch that reads the flags).  A region
// keeps its original order unless the simulated clock gets strictly better, so the model never makes code slower.
#include "V810.h"
#include "V810InstrInfo.h"
#include "V810Subtarget.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineScheduler.h"
#include "llvm/CodeGen/ScheduleDAG.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include <algorithm>
using namespace llvm;

#define DEBUG_TYPE "v810-postra-sched"

STATISTIC(NumRegions, "regions the V810 post-RA scheduler looked at");
STATISTIC(NumReordered, "regions reordered by the V810 post-RA scheduler");
STATISTIC(NumClkSaved, "simulated clocks saved by the V810 post-RA scheduler (once per region, not per execution)");

static cl::opt<unsigned> BeamWidth("v810-sched-beam", cl::init(48), cl::Hidden,
                                   cl::desc("V810 post-RA scheduler: states kept per step of the beam search"));
static cl::opt<unsigned> MaxRegion("v810-sched-max-region", cl::init(400), cl::Hidden,
                                   cl::desc("V810 post-RA scheduler: larger regions keep their order"));
static cl::opt<unsigned> KRAMLatch("v810-sched-kram-latch", cl::init(12), cl::Hidden,
                                   cl::desc("V810 post-RA scheduler: KING KRAM write latch in CPU clocks for out.h/out.w to "
                                            "0x604[r0] (0: not modelled)"));
static cl::opt<unsigned> PageStack("v810-sched-page-stack", cl::init(3), cl::Hidden,
                                   cl::desc("V810 post-RA scheduler: estimated clocks of a DRAM page change between a stack "
                                            "access and another one (0: page changes not modelled)"));
static cl::opt<unsigned> PageOther("v810-sched-page-other", cl::init(2), cl::Hidden,
                                   cl::desc("V810 post-RA scheduler: estimated clocks of a DRAM page change between accesses "
                                            "through two different base registers"));
static cl::opt<unsigned> IOLoadWait("v810-sched-io-load-wait", cl::init(5), cl::Hidden,
                                    cl::desc("V810 post-RA scheduler: estimated wait of a RAM load within 3 clk of an I/O write"));

namespace {

// the emulator's lastop
enum LastOp : int8_t { LO_MULDIV = -1, LO_OTHER = 0, LO_LD, LO_ST_B, LO_ST_H, LO_ST_W, LO_IN, LO_OUT_B, LO_OUT_H, LO_OUT_W };

enum Kind : uint8_t { K_ALU, K_LD, K_ST, K_IN, K_OUT, K_MULDIV, K_NONE };

struct InstrInfo {
  Kind K = K_ALU;
  int8_t Op = LO_OTHER;     // lastop after it
  uint8_t Base = 1;         // base clocks
  bool WritesFlags = false;
  bool ReadsFlags = false;  // stalls behind a flag writer
  bool KRAMPort = false;    // OUT to the KRAM data port: waits on the latch
  bool StackPage = false;   // a load / store through r3
  uint32_t Page = 0;        // a load / store: which DRAM page it probably touches (0: not known)
};

struct SimState {
  int T = 0;
  int WrDone = -100, WrPrev = -100; // when the last / second to last posted RAM write completes
  int LastIO = -100;                // when the last I/O-bus write was issued
  int LastKRAM = -100;              // when the last KRAM-port write was issued
  uint32_t Page = 0;                // the open DRAM page, as far as known (0: not known)
  int8_t Op = LO_OTHER;
  bool Flags = false;
  bool StackPage = false;
};

static int pagePenalty(SimState &S, const InstrInfo &I) {
  if (!I.Page) return 0;
  int Pen = 0;
  if (S.Page && S.Page != I.Page) Pen = S.StackPage != I.StackPage ? (int)PageStack : (int)PageOther;
  if (!PageStack) Pen = 0;
  S.Page = I.Page;
  S.StackPage = I.StackPage;
  return Pen;
}

static void step(SimState &S, const InstrInfo &I) {
  if (I.K == K_NONE) return;
  if (I.ReadsFlags && S.Flags) S.T += 2;
  switch (I.K) {
  case K_LD: {
    int t = S.T + 1;
    if (t < S.WrDone) t = S.WrDone + 2;                               // write in flight: wait + turnaround
    t += pagePenalty(S, I);
    if (IOLoadWait && t - S.LastIO <= 3) t += IOLoadWait;              // queued I/O writes drain first
    if (S.Op >= 0) t += S.Op == LO_LD ? 1 : 2;
    S.T = t;
    break;
  }
  case K_ST: {
    int t = S.T + 1;
    if (t < S.WrPrev) t = S.WrPrev;                                    // two-deep write queue
    const int ws = std::max(t, S.WrDone);
    S.WrPrev = S.WrDone;
    S.WrDone = ws + 2 + pagePenalty(S, I);
    if (S.Op == I.Op) t += 1;
    S.T = t;
    break;
  }
  case K_OUT: {
    int t = S.T + 1;
    if (I.KRAMPort && KRAMLatch && t < S.LastKRAM + (int)KRAMLatch) t = S.LastKRAM + KRAMLatch;
    S.LastIO = t;
    if (I.KRAMPort) S.LastKRAM = t;
    if (S.Op == I.Op) t += 1;
    S.T = t;
    break;
  }
  default:
    S.T += I.Base;
    break;
  }
  S.Op = I.Op;
  S.Flags = I.WritesFlags;
}

// `out.h $0, 0x604[r0]` and friends written as inline asm (the usual way of writing a KING port in C)
static bool classifyAsm(const MachineInstr &MI, InstrInfo &I) {
  const char *S = MI.getOperand(InlineAsm::MIOp_AsmString).getSymbolName();
  if (!S) return false;
  StringRef A = StringRef(S).trim();
  if (A.empty()) { I.K = K_NONE; return true; }
  if (A.contains('\n') || A.contains(';')) return false;
  if (A.starts_with_insensitive("out.")) {
    char W = A.size() > 4 ? (char)tolower(A[4]) : 0;
    I.K = K_OUT;
    I.Op = W == 'b' ? LO_OUT_B : W == 'w' ? LO_OUT_W : LO_OUT_H;
    I.KRAMPort = W != 'b' && A.contains_insensitive("0x604[r0]");
    return true;
  }
  if (A.starts_with_insensitive("in.")) { I.K = K_IN; I.Op = LO_IN; I.Base = 3; return true; }
  return false;
}

static InstrInfo classify(const MachineInstr &MI, const TargetRegisterInfo *TRI) {
  InstrInfo I;
  if (MI.isDebugInstr() || MI.isKill() || MI.isImplicitDef() || MI.isCFIInstruction() || MI.isPosition()) {
    I.K = K_NONE;
    return I;
  }
  if (MI.isInlineAsm()) {
    if (!classifyAsm(MI, I)) { I.K = K_ALU; I.Base = 1; }
    return I;
  }
  switch (MI.getOpcode()) {
  case V810::LD_B: case V810::LD_H: case V810::LD_W: I.K = K_LD; I.Op = LO_LD; break;
  case V810::ST_B: I.K = K_ST; I.Op = LO_ST_B; break;
  case V810::ST_H: I.K = K_ST; I.Op = LO_ST_H; break;
  case V810::ST_W: I.K = K_ST; I.Op = LO_ST_W; break;
  case V810::IN_B: case V810::IN_H: case V810::IN_W: I.K = K_IN; I.Op = LO_IN; I.Base = 3; break;
  case V810::OUT_B: case V810::OUT_H: case V810::OUT_W: {
    I.K = K_OUT;
    I.Op = MI.getOpcode() == V810::OUT_B ? LO_OUT_B : MI.getOpcode() == V810::OUT_H ? LO_OUT_H : LO_OUT_W;
    // OUT r1, disp[r3]: operands (value, base, disp) as for stores
    if (MI.getOpcode() != V810::OUT_B && MI.getNumOperands() >= 3) {
      const MachineOperand &B = MI.getOperand(1), &D = MI.getOperand(2);
      I.KRAMPort = B.isReg() && B.getReg() == V810::R0 && D.isImm() && D.getImm() == 0x604;
    }
    break;
  }
  case V810::MUL: case V810::MULU: I.K = K_MULDIV; I.Op = LO_MULDIV; I.Base = 13; break;
  case V810::DIV: I.K = K_MULDIV; I.Op = LO_MULDIV; I.Base = 38; break;
  case V810::DIVU: I.K = K_MULDIV; I.Op = LO_MULDIV; I.Base = 36; break;
  case V810::ADDF_S: case V810::SUBF_S: case V810::MULF_S: case V810::DIVF_S: case V810::CMPF_S:
  case V810::CVT_SW: case V810::CVT_WS: case V810::TRNC_SW:
    I.K = K_MULDIV; I.Op = LO_MULDIV; I.Base = 10; break;
  case V810::CAXI: I.Base = 26; break;
  case V810::JMP: case V810::JR: case V810::JAL: I.Base = 3; break;
  default: break;
  }
  I.WritesFlags = MI.modifiesRegister(V810::SR5, TRI);
  if (MI.readsRegister(V810::SR5, TRI)) {
    if (MI.getOpcode() == V810::Bcond || MI.getOpcode() == V810::BcondLong) {
      const MachineOperand &CC = MI.getOperand(0);
      I.ReadsFlags = !(CC.isImm() && (CC.getImm() == V810CC::CC_BR || CC.getImm() == V810CC::CC_NOP));
    } else {
      I.ReadsFlags = true;
    }
  }
  return I;
}

class V810PostRAStrategy : public MachineSchedStrategy {
  ScheduleDAGMI *DAG = nullptr;
  const TargetRegisterInfo *TRI = nullptr;
  std::vector<unsigned> Order;
  unsigned Pos = 0;

  void computeOrder();

public:
  V810PostRAStrategy(const MachineSchedContext *) {}
  bool shouldTrackPressure() const override { return false; }
  void initialize(ScheduleDAGMI *D) override {
    DAG = D;
    TRI = D->TRI;
    Order.clear();
    Pos = 0;
  }
  void registerRoots() override { computeOrder(); }
  SUnit *pickNode(bool &IsTopNode) override {
    IsTopNode = true;
    if (Pos >= Order.size()) return nullptr;
    SUnit *SU = &DAG->SUnits[Order[Pos++]];
    assert(SU->isTopReady() && "V810 post-RA order breaks a dependence");
    return SU;
  }
  void schedNode(SUnit *, bool) override {}
  void releaseTopNode(SUnit *) override {}
  void releaseBottomNode(SUnit *) override {}
};

struct BeamState {
  SimState S;
  unsigned Disp = 0;              // sum of |position - original index|: tie break towards the original order
  unsigned Parent = ~0u, Pick = 0;
  std::vector<uint64_t> Done;
};

static bool better(const BeamState &A, const BeamState &B) {
  if (A.S.T != B.S.T) return A.S.T < B.S.T;
  const int PA = std::max(A.S.WrDone - A.S.T, 0) + std::max(A.S.LastKRAM + (int)KRAMLatch - A.S.T, 0);
  const int PB = std::max(B.S.WrDone - B.S.T, 0) + std::max(B.S.LastKRAM + (int)KRAMLatch - B.S.T, 0);
  if (PA != PB) return PA < PB;
  return A.Disp < B.Disp;
}

void V810PostRAStrategy::computeOrder() {
  std::vector<SUnit> &SUs = DAG->SUnits;
  const unsigned N = SUs.size();
  Order.resize(N);
  for (unsigned i = 0; i < N; ++i) Order[i] = i;
  if (N < 2 || N > MaxRegion) return;
  ++NumRegions;

  // SUnits are numbered in instruction order
  std::vector<InstrInfo> Info(N);
  for (unsigned i = 0; i < N; ++i) Info[i] = classify(*SUs[i].getInstr(), TRI);
  // DRAM page keys: base register, its generation (a legal order never moves an access across a write of its base), the
  // displacement's 2 KiB bucket or symbol
  if (PageStack) {
    DenseMap<unsigned, unsigned> Gen;
    for (unsigned i = 0; i < N; ++i) {
      const MachineInstr &MI = *SUs[i].getInstr();
      InstrInfo &I = Info[i];
      if ((I.K == K_LD || I.K == K_ST) && !MI.isInlineAsm()) {
        const unsigned BI = I.K == K_LD ? 1 : 0;
        if (MI.getNumOperands() > BI + 1 && MI.getOperand(BI).isReg()) {
          const Register B = MI.getOperand(BI).getReg();
          const MachineOperand &D = MI.getOperand(BI + 1);
          uint64_t H = hash_combine(B.id(), B == V810::R0 ? 0u : Gen.lookup(B.id()));
          if (D.isImm()) H = hash_combine(H, D.getImm() >> 11);
          else if (D.isGlobal()) H = hash_combine(H, D.getGlobal(), D.getOffset() >> 11);
          else if (D.isSymbol()) H = hash_combine(H, StringRef(D.getSymbolName()));
          else if (D.isCPI()) H = hash_combine(H, 1, D.getIndex());
          else if (D.isFI()) H = hash_combine(H, 2, D.getIndex() / 64);
          I.Page = (uint32_t)H | 1;
          I.StackPage = B == V810::R3;
        }
      }
      for (const MachineOperand &MO : MI.operands())
        if (MO.isReg() && MO.isDef() && MO.getReg().isPhysical())
          for (MCRegAliasIterator A(MO.getReg(), TRI, true); A.isValid(); ++A) ++Gen[(*A).id()];
    }
  }

  const unsigned W = (N + 63) / 64;
  std::vector<uint64_t> Pred(N * W, 0);
  for (unsigned i = 0; i < N; ++i)
    for (const SDep &D : SUs[i].Preds) {
      if (D.isWeak()) continue;
      const SUnit *P = D.getSUnit();
      if (P->isBoundaryNode() || P->NodeNum >= N) continue;
      Pred[i * W + P->NodeNum / 64] |= uint64_t(1) << (P->NodeNum % 64);
    }

  // state in front of the region: the instruction before it in the block
  SimState Entry;
  MachineBasicBlock *MBB = SUs[0].getInstr()->getParent();
  MachineBasicBlock::iterator Begin = DAG->begin(), End = DAG->end();
  if (Begin != MBB->begin()) {
    MachineBasicBlock::iterator P = std::prev(Begin);
    while (P != MBB->begin() && P->isDebugInstr()) --P;
    if (!P->isDebugInstr()) {
      InstrInfo PI = classify(*P, TRI);
      if (PI.K != K_NONE) {
        Entry.Op = PI.Op;
        Entry.Flags = PI.WritesFlags;
        if (PI.K == K_ST) Entry.WrDone = 2;
        if (PI.K == K_OUT) Entry.LastIO = 0;
        if (PI.KRAMPort) Entry.LastKRAM = 0;
        if (PI.K == K_LD || PI.K == K_ST) Entry.StackPage = PI.StackPage;   // its page key is not this region's
      }
    }
  }
  // the instruction behind the region pays for the state the region leaves
  InstrInfo Exit;
  Exit.K = K_NONE;
  {
    MachineBasicBlock::iterator E = End;
    while (E != MBB->end() && E->isDebugInstr()) ++E;
    if (E != MBB->end()) Exit = classify(*E, TRI);
  }
  auto finish = [&](SimState S) { step(S, Exit); return S.T; };

  // the original order
  int OrigT;
  {
    SimState S = Entry;
    for (unsigned i = 0; i < N; ++i) step(S, Info[i]);
    OrigT = finish(S);
  }

  // beam search, one instruction per step
  std::vector<BeamState> Beam(1), Next;
  Beam[0].S = Entry;
  Beam[0].Done.assign(W, 0);
  std::vector<std::vector<std::pair<unsigned, unsigned>>> History(N); // (parent index, pick) per step
  DenseMap<uint64_t, unsigned> Seen;
  const unsigned Width = std::max(1u, (unsigned)BeamWidth);
  for (unsigned Step = 0; Step < N; ++Step) {
    Next.clear();
    Seen.clear();
    for (unsigned b = 0; b < Beam.size(); ++b) {
      const BeamState &B = Beam[b];
      for (unsigned i = 0; i < N; ++i) {
        if (B.Done[i / 64] >> (i % 64) & 1) continue;
        bool Ready = true;
        for (unsigned w = 0; w < W && Ready; ++w)
          if (Pred[i * W + w] & ~B.Done[w]) Ready = false;
        if (!Ready) continue;
        BeamState C;
        C.S = B.S;
        step(C.S, Info[i]);
        C.Disp = B.Disp + (i > Step ? i - Step : Step - i);
        C.Parent = b;
        C.Pick = i;
        // merge states that schedule the same set and leave the same pipeline state
        uint64_t H = hash_combine(C.S.Op, C.S.Flags, std::max(C.S.WrDone - C.S.T, -1), std::max(C.S.WrPrev - C.S.T, -1),
                                  std::max(C.S.LastIO - C.S.T, -4), std::max(C.S.LastKRAM - C.S.T, -(int)KRAMLatch - 1),
                                  C.S.Page);
        for (unsigned w = 0; w < W; ++w) H = hash_combine(H, B.Done[w] | (w == i / 64 ? uint64_t(1) << (i % 64) : 0));
        auto It = Seen.find(H);
        if (It != Seen.end()) {
          if (better(C, Next[It->second])) {
            C.Done = B.Done;
            C.Done[i / 64] |= uint64_t(1) << (i % 64);
            Next[It->second] = std::move(C);
          }
          continue;
        }
        C.Done = B.Done;
        C.Done[i / 64] |= uint64_t(1) << (i % 64);
        Seen[H] = Next.size();
        Next.push_back(std::move(C));
      }
    }
    if (Next.empty()) return;                     // cannot happen with a DAG; keep the original order
    if (Next.size() > Width) {
      std::nth_element(Next.begin(), Next.begin() + Width, Next.end(), better);
      Next.resize(Width);
    }
    History[Step].clear();
    for (const BeamState &C : Next) History[Step].push_back({C.Parent, C.Pick});
    for (unsigned k = 0; k < Next.size(); ++k) Next[k].Parent = k;
    std::swap(Beam, Next);
  }
  // best final state, the exit instruction included
  unsigned Best = 0;
  int BestT = INT32_MAX;
  unsigned BestDisp = ~0u;
  for (unsigned k = 0; k < Beam.size(); ++k) {
    int T = finish(Beam[k].S);
    if (T < BestT || (T == BestT && Beam[k].Disp < BestDisp)) { BestT = T; BestDisp = Beam[k].Disp; Best = k; }
  }
  if (BestT >= OrigT) return;                      // keep the original order unless it is strictly better
  for (unsigned Step = N; Step-- > 0;) {
    Order[Step] = History[Step][Best].second;
    Best = History[Step][Best].first;
  }
  ++NumReordered;
  NumClkSaved += OrigT - BestT;
  LLVM_DEBUG(dbgs() << "V810 post-RA: " << printMBBReference(*MBB) << " region of " << N << ": " << OrigT << " -> " << BestT
                    << " clk\n");
}

} // namespace

ScheduleDAGInstrs *llvm::createV810PostRAScheduler(MachineSchedContext *C) {
  return new ScheduleDAGMI(C, std::make_unique<V810PostRAStrategy>(C), /*RemoveKillFlags=*/true);
}
