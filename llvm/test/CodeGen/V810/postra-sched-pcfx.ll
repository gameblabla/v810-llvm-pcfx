; RUN: llc < %s -mtriple=v810-unknown-pcfx -O2 | FileCheck %s
; RUN: llc < %s -mtriple=v810-unknown-pcfx -O2 -v810-postra-sched=generic | FileCheck %s -check-prefix=GENERIC
; The PC-FX post-RA scheduler (V810PostRASched.cpp) orders by the emulator's V810 pipeline model.

; A load right after a multiply skips the load issue penalty, and a second load right behind it pays 1, not 2.
define i32 @mulload(ptr noalias %a, i32 %x, i32 %y) {
; CHECK-LABEL: mulload:
; CHECK:       mul r8, r7
; CHECK-NEXT:  ld.w 0[r6], r8
; CHECK-NEXT:  ld.w 4[r6], r10
; CHECK-NEXT:  add r7, r8
; CHECK-NEXT:  add r8, r10
; GENERIC-LABEL: mulload:
; GENERIC:       ld.w 0[r6], r8
; GENERIC-NEXT:  add r7, r8
; GENERIC-NEXT:  ld.w 4[r6], r10
  %m = mul i32 %x, %y
  %p1 = getelementptr i32, ptr %a, i32 1
  %l0 = load i32, ptr %a
  %s0 = add i32 %m, %l0
  %l1 = load i32, ptr %p1
  %s1 = add i32 %s0, %l1
  ret i32 %s1
}

; Independent work goes between two writes to the KING KRAM data port (the write latch is busy ~12 clk after each).
define i32 @kram(i32 %a, i32 %b, i32 %x, i32 %y) {
; CHECK-LABEL: kram:
; CHECK:       out.h r6, 1540[r0]
; CHECK-NOT:   out.h
; CHECK:       shl 2, r10
; CHECK-NEXT:  xor r9, r10
; CHECK-NEXT:  add r8, r10
; CHECK-NEXT:  #APP
; CHECK-NEXT:  out.h r7, 1540[r0]
; GENERIC-LABEL: kram:
; GENERIC:       out.h r6, 1540[r0]
; GENERIC:       out.h r7, 1540[r0]
; GENERIC:       shl 2, r10
  call void asm sideeffect "out.h $0, 0x604[r0]", "r"(i32 %a)
  call void asm sideeffect "out.h $0, 0x604[r0]", "r"(i32 %b)
  %s = shl i32 %x, 2
  %t = xor i32 %s, %y
  %u = add i32 %t, %x
  ret i32 %u
}
