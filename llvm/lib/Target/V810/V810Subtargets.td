def IsNintendo : Predicate<"Subtarget->isNintendo()">,
                 AssemblerPredicate<(all_of FeatureNintendo)>;

def IsV810 : Predicate<"!Subtarget->isV830()">,
             AssemblerPredicate<(all_of (not FeatureV830))>;

def IsV830 : Predicate<"Subtarget->isV830()">,
             AssemblerPredicate<(all_of FeatureV830)>;

def IsV830orNintendo : Predicate<"Subtarget->isV830() || Subtarget->isNintendo()">,
             AssemblerPredicate<(any_of FeatureNintendo, FeatureV830)>;

// IN.x/OUT.x are I/O-space instructions on the PC-FX, so they must not be used
// to implement plain loads/stores there (the Virtual Boy has no I/O space and
// treats them as memory accesses).  Selection-only predicates: the assembler
// must keep accepting IN/OUT for inline asm.
def HasIOMemOps : Predicate<"Subtarget->isNintendo()">;

def NoIOMemOps : Predicate<"!Subtarget->isNintendo()">;

