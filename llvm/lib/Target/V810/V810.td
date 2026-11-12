include "llvm/Target/Target.td"

def FeatureNintendo
  : SubtargetFeature<"nintendo", "IsNintendo", "true",
                     "Enable Nintendo instructions">;

def FeatureGPRelativeRAM
  : SubtargetFeature<"gprel", "EnableGPRelativeRAM", "true",
                     "Use gp-relative addressing for all values in RAM">;

def FeatureAppRegisters
  : SubtargetFeature<"app-regs", "EnableAppRegisters", "true",
                     "Allow r1, r2, r4, and r5 to be allocated if not otherwise used.">;

def FeatureNoIOMemOps
  : SubtargetFeature<"no-io-mem-ops", "NoIOMemOps", "true",
                     "Never select IN.x/OUT.x for ordinary memory accesses (on "
                     "PC-FX they address the I/O port space, not RAM)">;

def FeatureV830
  : SubtargetFeature<"v830", "IsV830", "true",
                     "Use the v830 instruction set">;

include "V810RegisterInfo.td"
include "V810CallingConv.td"
include "V810Schedule.td"
include "V810InstrInfo.td"

defm : RemapAllTargetPseudoPointerOperands<GenRegs>;

def V810InstrInfo : InstrInfo;

def V810AsmParser : AsmParser {
  let ShouldEmitMatchRegisterAltName = 1;
}

class Proc<string Name, list<SubtargetFeature> Features>
 : ProcessorModel<Name, V810Model, Features>;

def : Proc<"generic", []>;
def : Proc<"vb", [FeatureNintendo]>;

def V810AsmWriter : AsmWriter {
  string AsmWriterClassName  = "InstPrinter";
  int PassSubtarget = 1;
}

def V810 : Target {
  let InstructionSet = V810InstrInfo;
  let AssemblyParsers = [V810AsmParser];
  let AssemblyWriters = [V810AsmWriter];
}