# BabaiBlichfeldt320_G65k: 320-Bit SWAR 3-Lane `R₁/R₂`-Skip Blichfeldt Torus Reduction

**Certificate Tuple:** `(n, W, S, γ) = (4, 5650, 320, 65536/1)` — deterministic (`Pr_ω = 1 ≥ 99/100`), covering every eligible full-rank integer basis `B_in ∈ ℤ^{k×k}` with `1 ≤ k ≤ p ≤ 4`, `det(B_in) ≠ 0`, `|B_in[i, j]| < 2^{⌈p/4⌉+16} = 131,072` (`M = 131,071`), and hence also covering cutoff `2`.

---

## 1. Machine-Independent Cost Model, Register Architecture (`S = 320` Bits), and Bit Semantics

Under `rules.md` §2, each elementary operation on word-sized integers (`+`, `-`, `*`, truncating signed division `tdiv`, truncating signed remainder `rem`, arithmetic right shift `>>`, logical right shift `>>>`, left shift `<<`, bitwise `&`/`|`, compare/branch, or one read-only load from `B_in`) counts as **1 step**. No random words are drawn (`0` random steps).

- **Working Space (`S = 320` bits exact):** Strictly **five signed 64-bit two's-complement registers `r0, r1, r2, r3, r4` (`5 × 64 = 320` bits)** — zero working basis matrix, zero Gram matrix storage, zero column swaps, and zero hidden temporaries.
- **32-Bit Half Views:** For each register `r_x`, `r_x_lo` denotes bits `[0..31]` and `r_x_hi` denotes bits `[32..63]`, each viewed as a signed 32-bit integer (`int32`). **Strict zero-hidden-temp discipline:** whenever one half of `r_x` is live, the other half is written **only** by pure 32-bit operations on 32-bit operands (or a 1-step `int32` load from `B_in`) — never by a 64-bit shift, multiply, or division result.
- **Output Convention:** The returned vector `v = (v[0], …, v[k−1]) ∈ L \ {0}` is returned directly inside `(r0_lo, r0_hi, r1_lo, r1_hi)` (`k × 32 ≤ 128` bits), strictly counted inside `S = 320` bits.
- **Constants & Thresholds:**
  - `M = 131,071`, `T = 2³² = 4,294,967,296 = 65,536²`, `R0_max = 4 M² = 68,718,428,164 < 2³⁶`.
  - Skip thresholds: `R1_TH = 95,000,000` (`R1_TH_S20 = R1_TH << 20`), `R2_TH = 1,350,000` (`R2_TH_S20 = R2_TH << 20`).
  - Blichfeldt search parameters:
    - `j = 1`: `Q₁ = 4`, `D1_TH_Q18 = 52,435` (`0.200024 · 2¹⁸`).
    - `j = 2`: `Q₂ = 26`, `RHO2_SQ_Q13 = 3,262,900` (`⌈(0.22050 · 8192)²⌉`).
    - `j = 3`: `Q₃ = 127`, `RHO3_SQ_Q13 = 4,121,500` (`⌈(0.247820 · 8192)²⌉`).
  - SWAR 3-lane biased `Q18` constants: `H18 = 2¹⁷ = 131,072`, `Q18 = 2¹⁸ = 262,144`, `B18 = 2¹⁹ = 524,288`, `THREE_H = 3·H18`, `FIVE_H = 5·H18`, `LANE21 = 2²¹ − 1`, `BIAS3 = B18 | (B18 << 21) | (B18 << 42)`.
  - Masks: `MASK12 = 2¹²−1`, `MASK18 = 2¹⁸−1`, `MASK20 = 2²⁰−1`, `MASK22 = 2²²−1`, `MASK24 = 2²⁴−1`, `MASK27 = 2²⁷−1`.

---

## 2. Complete Algorithm Description (Pseudocode & Exact Step Counts)

All loops over row index `i ∈ {0..k−1}` are statically unrolled per `k ∈ {1, 2, 3, 4}` (requiring zero loop-counter bits).

### 2.1 Zero-Temp 5-Register Primitives

```text
DotDiag(dst, tmp, c):                              # k=4: 11 steps; uses {dst, tmp}
  tmp <- (int64)B_in[0, c];  dst <- tmp * tmp
  for i = 1..k-1:
    tmp <- (int64)B_in[i, c];  tmp <- tmp * tmp;  dst <- dst + tmp

DotCross(dst, tmp, a, b):                          # k=4: 15 steps; uses {dst, tmp}
  tmp_lo <- B_in[0, a];  tmp_hi <- B_in[0, b];  dst <- (int64)tmp_lo * tmp_hi
  for i = 1..k-1:
    tmp_lo <- B_in[i, a];  tmp_hi <- B_in[i, b]
    tmp <- (int64)tmp_lo * tmp_hi;  dst <- dst + tmp

DotCrossAddSh20(dst, tmp, a, b):                   # k=4: 20 steps; uses {dst, tmp}
  for i = 0..k-1:
    tmp_lo <- B_in[i, a];  tmp_hi <- B_in[i, b]
    tmp <- (int64)tmp_lo * tmp_hi;  tmp <- tmp << 20;  dst <- dst + tmp

DivQ52_R0(r_den, r_num, r_out, r_tmp):             # 16 steps; preserves r_den; 4 regs (5th untouched)
  # Computes trunc((r_num << 52) / r_den) for |r_num| <= 4M^2 < 2^36, r_den > 2^32.
  r_out <- tdiv(r_num, r_den);  r_num <- rem(r_num, r_den)
  for sh in (20, 20, 12):
    r_num <- r_num << sh;  r_tmp <- tdiv(r_num, r_den)
    r_out <- r_out << sh;  r_out <- r_out + r_tmp
    if sh != 12: r_num <- rem(r_num, r_den)

SubMul_R0_Q52(r_acc, r_g, r_u52, r_tmp):           # 12 steps; preserves r_g, r_u52; 4 regs
  # r_acc <- r_acc - ((r_g * r_u52) >> 32)  [computes g * (u52 / 2^52) in Q20, err <= 18 scaled]
  r_tmp <- r_u52 >> 32;  r_tmp <- r_g * r_tmp;  r_acc <- r_acc - r_tmp
  r_tmp <- r_u52 >> 12;  r_tmp <- r_tmp & MASK20;  r_tmp <- r_g * r_tmp;  r_tmp <- r_tmp >> 20;  r_acc <- r_acc - r_tmp
  r_tmp <- r_u52 & MASK12;  r_tmp <- r_g * r_tmp;  r_tmp <- r_tmp >> 32;  r_acc <- r_acc - r_tmp

MulG_U51_3Reg(r_g, r_u52, r_tmp):                  # 8 steps; clobbers r_u52; 3 regs (2 others untouched!)
  # r_g <- (r_g * (r_u52 >> 1)) >> 31  [Q20, |u10| <= 4 => |u51| <= 2^53, err <= 50 scaled]
  r_u52 <- r_u52 >> 1;  r_tmp <- r_u52 & MASK27;  r_tmp <- r_g * r_tmp;  r_tmp <- r_tmp >> 31
  r_u52 <- r_u52 >> 27;  r_g <- r_g * r_u52;  r_g <- r_g >> 4;  r_g <- r_g + r_tmp

MulG_U48_3Reg(r_g, r_u48, r_tmp):                  # 7 steps; clobbers r_u48; 3 regs (2 others untouched!)
  # r_g <- (r_g * r_u48) >> 28  [Q20, |u21| <= 27 => |u48| < 2^53, err <= 258 scaled]
  r_tmp <- r_u48 & MASK27;  r_tmp <- r_g * r_tmp;  r_tmp <- r_tmp >> 28
  r_u48 <- r_u48 >> 27;  r_g <- r_g * r_u48;  r_g <- r_g >> 1;  r_g <- r_g + r_tmp

DivQ52_Scaled(r_den, r_num, r_out, r_tmp):         # 46 steps; preserves r_den; 4 regs (5th untouched)
  # Computes trunc((r_num << 52) / r_den) for |r_num| < 2^56, r_den < 2^56, |r_num/r_den| <= 27.
  r_out <- tdiv(r_num, r_den);  r_num <- rem(r_num, r_den)
  for idx, sh in enumerate((6, 6, 6, 6, 6, 6, 6, 6, 4)):
    r_num <- r_num << sh;  r_tmp <- tdiv(r_num, r_den)
    r_out <- r_out << sh;  r_out <- r_out + r_tmp
    if idx < 8: r_num <- rem(r_num, r_den)

SubMul_S20_Q52(r_acc, r_s20, r_u52, r_tmp):        # 18 steps; clobbers r_s20, preserves r_u52; 4 regs
  # r_acc <- r_acc - ((r_s20 * r_u52) >> 52)  [note 0 <= s_lo*u_mid < 2^40 => (s_lo*u_mid)>>40 == 0 identically!]
  r_tmp_lo <- r_s20_lo & MASK20;  r_tmp_hi <- r_u52_hi
  r_tmp <- (int64)r_tmp_lo * r_tmp_hi;  r_tmp <- r_tmp >> 20;  r_acc <- r_acc - r_tmp
  r_s20 <- r_s20 >> 20
  r_tmp <- r_u52 >> 32;  r_tmp <- r_s20 * r_tmp;  r_acc <- r_acc - r_tmp
  r_tmp <- r_u52 >> 12;  r_tmp <- r_tmp & MASK20;  r_tmp <- r_s20 * r_tmp;  r_tmp <- r_tmp >> 20;  r_acc <- r_acc - r_tmp
  r_tmp <- r_u52 & MASK12;  r_tmp <- r_s20 * r_tmp;  r_tmp <- r_tmp >> 32;  r_acc <- r_acc - r_tmp

DivQ18_Scaled(r_den, r_num, r_q, r_f18, r_tmp):    # 24 steps; preserves r_den; 5 regs
  # r_q <- round(r_num / r_den), r_f18 <- round((rem << 18) / r_den) in [-H18, H18].
  r_tmp <- r_den >> 1
  if r_num >= 0: r_tmp <- r_num + r_tmp else: r_tmp <- r_num - r_tmp
  r_q <- tdiv(r_tmp, r_den);  r_tmp <- r_q * r_den;  r_num <- r_num - r_tmp
  r_f18 <- 0
  for stage = 0..2:
    r_num <- r_num << 6
    if stage < 2:
      r_tmp <- tdiv(r_num, r_den);  r_f18 <- r_f18 << 6;  r_f18 <- r_f18 + r_tmp;  r_num <- rem(r_num, r_den)
    else:
      r_tmp <- r_den >> 1
      if r_num >= 0: r_num <- r_num + r_tmp else: r_num <- r_num - r_tmp
      r_tmp <- tdiv(r_num, r_den);  r_f18 <- r_f18 << 6;  r_f18 <- r_f18 + r_tmp

RoundQ52_ToQ(r_u52, q_bits, r_q, r_f):             # 6 steps; preserves r_u52
  r_q <- (r_u52 + 2^51) >> 52;  r_f <- r_u52 - (r_q << 52)
  r_f <- (r_f + 2^(51 - q_bits)) >> (52 - q_bits)

ReturnB0():                                        # k steps (4 for k=4)
  load B_in[0..k-1, 0] into (r0_lo, r0_hi, r1_lo, r1_hi) and return.
```

### 2.2 Main Dispatch: Stages 0, 1, and 2 (`R₁ / R₂`-Skip)

```text
Main(B_in, k):
  # Stage 0 (k=4: 13 steps; k=1: 2 steps)
  if k == 1: ReturnB0()
  DotDiag(r0, r4, 0)                               # r0 = R0
  if r0 <= T: ReturnB0()

  # Stage 1 (k=4: 58 steps): compute u10_Q52 (r3) and R1_s (r2)
  DotCross(r1, r4, 1, 0);  r2 <- r1                # r1 = g10
  DivQ52_R0(r0, r2, r3, r4)                        # r3 = u10_Q52 (r0=R0, r1=g10 preserved)
  DotDiag(r2, r4, 1);  r2 <- r2 << 20
  SubMul_R0_Q52(r2, r1, r3, r4)                    # r2 = R1_s (r0=R0, r3=u10_Q52 preserved)
  if k == 2 or r2 <= R1_TH_S20: goto Branch_j1

  # Stage 2 (k=4: 193 steps): compute S1_2, u21_Q52, and R2_s (r0)
  DotCross(r1, r4, 2, 1);  r1 <- r1 << 20
  DotCross(r0, r4, 2, 0)                           # r0 = g20
  SubMul_R0_Q52(r1, r0, r3, r4)                    # r1 = S1_2 (r2=R1_s, r3=u10_Q52 preserved)
  r0 <- r1;  DivQ52_Scaled(r2, r0, r3, r4)         # r3 = u21_Q52 (r2=R1_s, r1=S1_2 preserved)
  r0 <- 0;  SubMul_S20_Q52(r0, r1, r3, r4)         # r0 = -S1_2^2 / R1_s
  DotDiag(r1, r4, 2);  r1 <- r1 << 20;  r0 <- r0 + r1
  DotDiag(r1, r4, 0)                               # r1 = R0
  DotCross(r2, r4, 2, 0);  DivQ52_R0(r1, r2, r3, r4)  # r3 = u20_Q52 (r0, r1 preserved)
  DotCross(r2, r4, 2, 0);  SubMul_R0_Q52(r0, r2, r3, r4)  # r0 = R2_s (r1=R0, r3=u20_Q52 preserved)
  if k == 3 or r0 <= R2_TH_S20: goto Branch_j2
  goto Branch_j3
```

### 2.3 `Branch_j1` (`k = 2` or `R₁ ≤ 95M`) and `Branch_j2` (`k = 3` or `R₂ ≤ 1.35M`)

```text
Branch_j1:                                         # entry: r0=R0, r3=u10_Q52; total <= 250 steps
  RoundQ52_ToQ(r3, 18, r1, r2)                     # r1 = q10, r2 = u10_q18
  r3 <- 0;  r4 <- 0                                # r3 = d0, r4_lo = m, r4_hi = dk0
  loop (at most Q1 = 4 iters):
    r4_lo <- r4_lo + 1;  r3 <- r3 + r2
    if r3 >= H18: r3 <- r3 - Q18; r4_hi <- r4_hi + 1
    else if r3 < -H18: r3 <- r3 + Q18; r4_hi <- r4_hi - 1
    if -D1_TH_Q18 <= r3 <= D1_TH_Q18: break
  r2 <- (int64)r4_lo * r1 + r4_hi;  r1 <- (int64)r4_lo   # r1 = m, r2 = c0
  Pass 1: r3 <- sum_{i=0}^{k-1} (m*B_in[i,1] - c0*B_in[i,0])^2   (using r0, r4)
  if r3 > T: ReturnB0()
  Pass 2: compute v[i] = m*B_in[i,1] - c0*B_in[i,0] (|v[i]| <= 65536, pack v[0..min(k,3)-1] as 18s in r3,
          unpack into (r0_lo, r0_hi, r1_lo, r1_hi) and return).

Branch_j2:                                         # entry: r1=R0, r3=u20_Q52; total <= 1,350 steps
  RoundQ52_ToQ(r3, 22, r4, r0)                     # r0 = u20_f22 (r1=R0 preserved)
  DotCross(r2, r4, 1, 0);  DivQ52_R0(r1, r2, r3, r4)      # r3 = u10_Q52
  DotCross(r2, r4, 1, 0);  DotDiag(r1, r4, 1);  r1 <- r1 << 20;  SubMul_R0_Q52(r1, r2, r3, r4)  # r1 = R1_s
  RoundQ52_ToQ(r3, 22, r2, r4)                     # r4 = u10_f22
  r0 <- (r0 & MASK22) | ((r4 & MASK22) << 22)      # r0 = (u20_f22:22s@0 | u10_f22:22s@22)
  DotCross(r2, r4, 2, 0);  MulG_U51_3Reg(r2, r3, r4);  r2 <- -r2;  DotCrossAddSh20(r2, r4, 2, 1)  # r2 = S1_2
  DivQ52_Scaled(r1, r2, r3, r4)                    # r3 = u21_Q52 (r0 untouched)
  RoundQ52_ToQ(r3, 18, r1, r2)                     # r1 = q21, r2 = u21_q18
  if r2 == H18: r2 <- -H18; r1 <- r1 + 1
  r3 <- (r0 << 20) >> 42;  r4 <- (r0 << 42) >> 42  # r3 = u10_f22, r4 = u20_f22
  r0 <- r1 * r3;  r4 <- r4 - r0;  r4 <- (r4 + 8) >> 4
  r4 <- ((r4 + H18) & (Q18 - 1)) - H18             # r4 = a0 in [-H18, H18)
  r3 <- (r3 + 8) >> 4;  if r3 == H18: r3 <- -H18   # r3 = u10_q18 in [-H18, H18)
  r2_hi <- r4_lo;  r1_hi <- r1_lo;  r1_lo <- r3_lo # r2=(u21,a0), r1=(u10,q21)
  r0 <- 0;  r3 <- 0                                # r0=(d1,d0), r3=(m,dk1)
  loop (at most Q2 = 26 iters):
    r3_lo <- r3_lo + 1;  r4_lo <- r0_lo + r2_lo;  r4_hi <- r0_hi + r2_hi
    if r4_lo >= H18: r4_lo <- r4_lo - Q18; r4_hi <- r4_hi - r1_lo; r3_hi <- r3_hi + 1
    else if r4_lo < -H18: r4_lo <- r4_lo + Q18; r4_hi <- r4_hi + r1_lo; r3_hi <- r3_hi - 1
    r4_hi <- ((r4_hi + H18) & (Q18 - 1)) - H18     # exact branchless mod-Q18 wrap (handles +-2 wraps!)
    r0 <- r4
    r4_lo <- (r4_lo >> 5)^2;  r4_hi <- (r4_hi >> 5)^2;  r4_lo <- r4_lo + r4_hi
    if r4_lo <= RHO2_SQ_Q13: break
  r0_lo <- r3_lo;  r0_hi <- r3_lo * r1_hi + r3_hi  # r0_lo = m, r0_hi = c1
  compute exact c0 = round((m*g20 - c1*g10) / R0) into r1 (using r2, r3, r4)
  Pass 1: r2 <- sum_{i=0}^{k-1} (m*B_in[i,2] - c1*B_in[i,1] - c0*B_in[i,0])^2
  if r2 > T: ReturnB0()
  Pass 2: compute v[0..k-1] (pack v[0..min(k,3)-1] as 18s in r2, unpack into (r0_lo, r0_hi, r1_lo, r1_hi) and return).
```

### 2.4 `Branch_j3` (`k = 4`, `R₁ > 95M`, `R₂ > 1.35M`): SWAR 3-Lane Biased `Q18` Reduction

Entry state: `r0 = R2_s` (`56` bits), `r1 = R0`, `r3 = u20_Q52`.

```text
Branch_j3:
  # --- Phase 3A: Compute S2_3 via b2* = b2 - mu21*b1 - alpha20*b0 (keeping r0=R2_s untouched!) [319 steps] ---
  # Step 1 (70 steps): u10_Q52 (r3) and R1_s (r1)
  DotCross(r2, r4, 1, 0);  DivQ52_R0(r1, r2, r3, r4)
  DotCross(r2, r4, 1, 0);  DotDiag(r1, r4, 1);  r1 <- r1 << 20;  SubMul_R0_Q52(r1, r2, r3, r4)
  # Step 2 (44 steps): S1_2 (r2) via 3-reg Q51
  DotCross(r2, r4, 2, 0);  MulG_U51_3Reg(r2, r3, r4);  r2 <- -r2;  DotCrossAddSh20(r2, r4, 2, 1)
  # Step 3 (47 steps): u21_Q52 (r3) -> u21_Q48 (r1)
  DivQ52_Scaled(r1, r2, r3, r4);  r1 <- r3 >> 4
  # Step 4 (44 steps): r2 = alpha20 * R0 << 20 = (g20<<20) - g10*u21_Q48>>28 (preserves r0, r1)
  DotCross(r2, r4, 1, 0);  r3 <- r1;  MulG_U48_3Reg(r2, r3, r4);  r2 <- -r2;  DotCrossAddSh20(r2, r4, 2, 0)
  # Step 5 (43 steps): r3 = (g32<<20) - g31*u21_Q48>>28 (clobbers r1; preserves r0, r2)
  DotCross(r3, r4, 3, 1);  MulG_U48_3Reg(r3, r1, r4);  r3 <- -r3;  DotCrossAddSh20(r3, r4, 3, 2)
  # Step 6 (17 steps): r1 = alpha20_Q40 = (r2 << 20) / R0 (zero half-reg 64-bit write!)
  DotDiag(r1, r4, 0);  r4 <- tdiv(r2, r1);  r2 <- rem(r2, r1)
  r2 <- r2 << 20;  r2 <- tdiv(r2, r1);  r4 <- r4 << 20;  r1 <- r4 + r2
  # Step 7 (23 steps): r3 = S2_3 = r3 - (g30 * alpha20_Q40 >> 20)
  DotCross(r2, r4, 3, 0)
  r4 <- r1 >> 22;  r4 <- r2 * r4;  r4 <- r4 << 2;  r3 <- r3 - r4
  r4 <- r1 & MASK22;  r4 <- r2 * r4;  r4 <- r4 >> 20;  r3 <- r3 - r4
  # Step 8 (<= 31 steps): (q32, a2) from S2_3 / R2_s; pack (q32:9s@0 | a2:18s@9) in r0 (27b -> frees r1..r4)
  DivQ18_Scaled(r0, r3, r1, r2, r4)
  if r2 == H18: r2 <- -H18; r1 <- r1 + 1
  r0 <- (r1 & 511) | ((r2 & MASK18) << 9)

  # --- Phase 3B: Exact Q40/Q22 a1 and exact mod-R0 (a0, u20_red, u10) [659 steps worst case] ---
  # Step 9a (<= 186 steps): compute u31_Q52 (r3) in r1..r4 (r0 untouched!), guard +2^21 boundary, pack (q31_raw:6s@27 | u31_f22:22s@33) into r0 (55b)
  (recompute R0, u10_Q52, R1_s, S1_3 via MulG_U51_3Reg, DivQ52_Scaled -> r3 = u31_Q52)
  RoundQ52_ToQ(r3, 22, r2, r4)
  if r4 == (1 << 21): r4 <- -(1 << 21);  r2 <- r2 + 1     # exact 22s boundary guard (prevents -1 wrap on unpack!)
  r0 <- r0 | ((r2 & 63) << 27) | ((r4 & MASK22) << 33)
  # Step 9b (171 steps): compute u21_Q52 (r3) in r1..r4 (r0 untouched!)
  (recompute R0, u10_Q52, R1_s, S1_2 via MulG_U51_3Reg, DivQ52_Scaled -> r3 = u21_Q52)
  # Step 10 (<= 47 steps): compute exact a1 and q31_p = q31_raw + dk_31 using full Q40 u21_f40!
  RoundQ52_ToQ(r3, 40, r1, r2)                     # r1 = q21, r2 = u21_f40 in [-2^39, 2^39]
  r3 <- (r2 + 2^21) >> 22                          # r3 = u21_q18
  if r3 == H18: r3 <- -H18; r1 <- r1 + 1; r2 <- r2 - 2^40
  r4 <- (r0 << 55) >> 55                           # sext9(q32)
  r2 <- (r4 * r2) >> 18                            # (q32 * u21_f40) >> 18 in Q22
  r4 <- (r0 << 9) >> 42;  r2 <- r4 - r2            # a1_raw in Q22
  r2 <- (r2 + 8) >> 4                              # a1_raw in Q18
  r4 <- (r2 + H18) >> 18                           # dk_31
  r4 <- r4 << 18;  r2 <- r2 - r4;  r4 <- r4 >> 18  # explicit 5-reg in-place r2 = a1 in [-H18, H18), r4 = dk_31 restored!
  # Pack r1 = (q32:9s@0 | q21:6s@9 | q31_p:9s@15 | u21:18s@24) [42b; q32, q21, q31_p ALL in r1_lo!]
  # Pack r0 = ((a2+B18) << 21) | ((a1+B18) << 42)              [lane 0 [0..20] FREE for a0+B18!]
  r3 <- ((r3 & MASK18) << 24) | ((r1 & 63) << 9)
  r1 <- ((r0 << 31) >> 58) + r4                    # q31_p = q31_raw + dk_31
  r3 <- r3 | ((r1 & 511) << 15) | (r0 & 511)
  r4 <- ((r0 << 37) >> 46) + B18                   # a2 + B18
  r0 <- (r4 << 21) | ((r2 + B18) << 42);  r1 <- r3

  # Step 11 (196 steps): exact mod-R0 Q18 (a0, u20_red, u10) using r2=R0 and pure 32-bit extracts from r1_lo!
  DotDiag(r2, r4, 0)                               # r2 = R0 (preserved across 11a, 11b, 11c)
  # 11a (106 steps): r3 = g30 - q32*g20 + (q32*q21 - q31_p)*g10 (exact int64 < 2^49!)
  DotCross(r3, r4, 3, 0)
  for i = 0..3:                                    # subtract q32 * B_in[i,2] * B_in[i,0] (7 steps/row)
    r4_lo <- (r1_lo << 23) >> 23;  r4_hi <- B_in[i, 2];  r4_lo <- r4_lo * r4_hi
    r4_hi <- B_in[i, 0];  r4 <- (int64)r4_lo * r4_hi;  r3 <- r3 - r4
  for i = 0..3:                                    # add (q32*q21 - q31_p) * B_in[i,1] * B_in[i,0] (13 steps/row)
    r4_lo <- (r1_lo << 23) >> 23;  r4_hi <- (r1_lo << 17) >> 26;  r4_lo <- r4_lo * r4_hi
    r4_hi <- (r1_lo << 8) >> 23;  r4_lo <- r4_lo - r4_hi
    r4_hi <- B_in[i, 1];  r4_lo <- r4_lo * r4_hi;  r4_hi <- B_in[i, 0]
    r4 <- (int64)r4_lo * r4_hi;  r3 <- r3 + r4
  r3 <- rem(r3, r2);  r3 <- r3 << 18;  r4 <- r2 >> 1
  if r3 >= 0: r3 <- r3 + r4 else: r3 <- r3 - r4
  r3 <- tdiv(r3, r2);  r3 <- ((r3 + H18) & (Q18 - 1)) - H18   # exact a0_q18 in [-H18, H18)
  r0 <- r0 | (r3 + B18)                            # FINAL r0 = (a0+B18 | (a2+B18)<<21 | (a1+B18)<<42)!
  # 11b (55 steps): r3 = g20 - q21*g10 -> exact u20_red_q18 stashed in r1[42..59]
  DotCross(r3, r4, 2, 0)
  for i = 0..3:
    r4_lo <- (r1_lo << 17) >> 26;  r4_hi <- B_in[i, 1];  r4_lo <- r4_lo * r4_hi
    r4_hi <- B_in[i, 0];  r4 <- (int64)r4_lo * r4_hi;  r3 <- r3 - r4
  r3 <- rem(r3, r2);  r3 <- r3 << 18;  r4 <- r2 >> 1
  if r3 >= 0: r3 <- r3 + r4 else: r3 <- r3 - r4
  r3 <- tdiv(r3, r2);  r3 <- ((r3 + H18) & (Q18 - 1)) - H18
  r1 <- r1 | ((r3 & MASK18) << 42)
  # 11c (24 steps): exact u10_q18 into r3 (r2=R0 now dead!)
  DotCross(r3, r4, 1, 0);  r3 <- rem(r3, r2);  r3 <- r3 << 18;  r4 <- r2 >> 1
  if r3 >= 0: r3 <- r3 + r4 else: r3 <- r3 - r4
  r3 <- tdiv(r3, r2);  r3 <- ((r3 + H18) & (Q18 - 1)) - H18

  # Step 12 (15 steps): assemble FINAL r3 and FINAL r1 (lane 0 = u20, lane 1 = Q18, lane 2 = u21)
  # FINAL r3 = m:7u@0 | dk2:6u@7 | dk1_b:8u@13 | q32:9s@21 | q21:6s@30 | q31_p:9s@36 | e3:1u@45 | u10:18s@46
  r3 <- ((r3 & MASK18) << 46) | (128 << 13) | ((r1 & MASK24) << 21)
  r2 <- (B18 - ((r1 << 22) >> 46)) << 42;  r2 <- r2 | ((B18 - Q18) << 21)
  r4 <- B18 - ((r1 << 4) >> 46);  r1 <- r2 | r4

  # Step 13 (<= 44 steps): normalize a2 >= 0 (if a2 < 0, negate (a2,a1,a0,q32,q31_p) and set e3 = 1 at r3[45])
  r4 <- ((r0 >>> 21) & LANE21) - B18
  if r4 < 0:
    r2 <- ((-r4) + B18) << 21                      # -a2 in (0, H18] -> strictly valid in [0, H18]!
    negate q32 in r3[21..29] (extract/neg/mask/repack), negate q31_p in r3[36..44] (extract/neg/mask/repack), set r3[45] <- 1
    r4 <- -((r0 >>> 42) - B18)                     # a1_n in (-H18, H18]
    if r4 == H18:                                  # exact -0.5 boundary: wrap a1_n=-H18, mask-safe q31_p+=1, a0_n=wrap(-a0-u10)
      r2 <- r2 | ((-H18 + B18) << 42)
      r4 <- (r3 << 19) >> 55;  r4 <- r4 + 1;  r4 <- (r4 & 511) << 36;  r3 <- (r3 & ~(511 << 36)) | r4
      r4 <- -((r0 & LANE21) - B18);  r0 <- r3 >> 46;  r4 <- (((r4 - r0) + H18) & (Q18 - 1)) - H18
      r0 <- r2 | (r4 + B18)
    else:
      r2 <- r2 | ((r4 + B18) << 42)
      r4 <- -((r0 & LANE21) - B18);  if r4 == H18: r4 <- -H18
      r0 <- r2 | (r4 + B18)

  # --- Phase 3C: Zero-Temp SWAR 3-Lane Biased Q18 loop_s3 [1 + 63*33 + 64*30 = 4,000 steps worst case] ---
  # Lane layout in r2 (and r0, r1): lane 0 [0..20] = d0, lane 1 [21..41] = d2, lane 2 [42..62] = d1!
  # Unconditional loop exited solely by `if r4_hi <= RHO3_SQ_Q13: goto Hit_j3` (deterministic exit at m <= 127 proved in §3.2-§3.3; zero m < 127 compare!).
  r2 <- BIAS3                                      # (d0, d2, d1) = (0, 0, 0)
  loop:                                            # guaranteed exit on or before m = Q3 = 127 iterations!
    r3 <- r3 + 1                                   # [1] m++ (1..127, never carries into bit 7)
    r2 <- r2 + r0;  r2 <- r2 - BIAS3               # [2] SWAR 3-lane add: (d0,d2,d1) += (a0,a2,a1)
    r4 <- (r2 >>> 21) & LANE21                     # [2] extract d2_b (full 64-bit r4 is 100% FREE!)
    if r4 > FIVE_H:                                # [1] strict > FIVE_H proves dk2 <= 63 even at m=127, a2=+H18!
      r2 <- r2 + r1;  r2 <- r2 - BIAS3             # [2] SWAR 3-lane wrap: (d0,d2,d1) -= (u20,Q18,u21)
      r3 <- r3 + (1 << 7)                          # [1] dk2++ (0..63, never carries into bit 13)
      r4_hi <- r4_lo - (B18 + Q18)                 # [1] fused d2 = d2_b - Q18 - B18
    else:
      r4_hi <- r4_lo - B18                         # [1] d2 = d2_b - B18
    r4_hi <- r4_hi >> 5;  r4_hi <- r4_hi * r4_hi   # [2] r4_hi = d2_s^2 (Q13)
    r4_lo <- r2_hi >> 10                           # [1] PURE 32-bit extract of d1_b (bit 63 == 0 => >= 0!)
    if r4_lo >= FIVE_H:                            # [1]
      r2_hi <- r2_hi - (Q18 << 10)                 # [1] d1_b -= Q18 (pure 32-bit!)
      r4_lo <- r4_lo - (B18 + Q18);  r4_lo <- r4_lo >> 5;  r4_lo <- r4_lo * r4_lo;  r4_hi <- r4_hi + r4_lo  # [4]
      r4_lo <- r3_hi >> 14                         # [1] PURE 32-bit extract of u10 = r3[46..63]!
      r2_lo <- r2_lo - r4_lo                       # [1] d0_b -= u10 (zero borrow from bit 21!)
      r3 <- r3 + (1 << 13)                         # [1] dk1_b++ (32..224, never carries into bit 21)
    else if r4_lo < THREE_H:                       # [1] (worst-case branch: 2 cmps + 8 ops = 10 steps)
      r2_hi <- r2_hi + (Q18 << 10)                 # [1]
      r4_lo <- r4_lo - (B18 - Q18);  r4_lo <- r4_lo >> 5;  r4_lo <- r4_lo * r4_lo;  r4_hi <- r4_hi + r4_lo  # [4]
      r4_lo <- r3_hi >> 14                         # [1] PURE 32-bit extract of u10!
      r2_lo <- r2_lo + r4_lo                       # [1] d0_b += u10 (zero carry into bit 21!)
      r3 <- r3 - (1 << 13)                         # [1] dk1_b-- (32..224, never borrows from bit 13)
    else:
      r4_lo <- r4_lo - B18;  r4_lo <- r4_lo >> 5;  r4_lo <- r4_lo * r4_lo;  r4_hi <- r4_hi + r4_lo
    # 10-step PURE 32-bit branchless exact mod-Q18 wrap on d0 (handles +-2 wraps!) + Q13 square & test:
    r4_lo <- r2_lo + H18;  r4_lo <- r4_lo & (Q18 - 1);  r4_lo <- r4_lo + THREE_H    # [3] d0_b_wrapped in [3H, 5H)
    r2_lo <- r2_lo & (~LANE21);  r2_lo <- r2_lo | r4_lo                              # [2] write back lane 0!
    r4_lo <- r4_lo - B18;  r4_lo <- r4_lo >> 5;  r4_lo <- r4_lo * r4_lo             # [3] d0_s^2
    r4_hi <- r4_hi + r4_lo;  if r4_hi <= RHO3_SQ_Q13: goto Hit_j3                   # [2]

  # --- Phase 3D: Zero-Division Reconstruction & First-Hit Termination [<= 240 steps] ---
  Hit_j3:                                          # r0, r1, r2 dead; r3 holds packed (m,dk2,dk1_b,q32,q21,q31_p,e3)
  # 1) Unpack (c3, c2, c1) into (r0_lo, r0_hi, r1_lo) [<= 22 steps]:
  r0 <- r3 & 127                                   # r0_lo = m
  r4 <- (r3 << 34) >> 55;  r0_hi <- r0_lo * r4_lo;  r4 <- (r3 >>> 7) & 63;  r0_hi <- r0_hi + r4_lo     # c2
  r4 <- (r3 << 19) >> 55;  r1_lo <- r0_lo * r4_lo;  r4 <- (r3 << 28) >> 58;  r4_lo <- r0_hi * r4_lo
  r1_lo <- r1_lo - r4_lo;  r4 <- ((r3 >>> 13) & 255) - 128;  r1_lo <- r1_lo + r4_lo                      # c1
  r4 <- (r3 >>> 45) & 1;  if r4 != 0: r0_lo <- -r0_lo                                                     # c3 = +-m
  # 2) Compute exact c0 = round((c3*g30 - c2*g20 - c1*g10) / R0) into r1_hi [69 steps]:
  DotCross(r2, r4, 3, 0);  r3 <- (int64)r0_lo;  r2 <- r2 * r3
  DotCross(r3, r4, 2, 0);  r4 <- (int64)r0_hi;  r3 <- r3 * r4;  r2 <- r2 - r3
  DotCross(r3, r4, 1, 0);  r4 <- (int64)r1_lo;  r3 <- r3 * r4;  r2 <- r2 - r3
  DotDiag(r3, r4, 0);  r4 <- r3 >> 1;  if r2 >= 0: r2 <- r2 + r4 else: r2 <- r2 - r4
  r2 <- tdiv(r2, r3);  r1_hi <- r2_lo              # r1_hi = c0
  # 3) Pass 1: nv = ||v||^2 in r2 [70 steps]:
  r2 <- 0
  for i = 0..3:                                    # 17 steps/row (explicit 3-step widening per term!)
    r4_lo <- B_in[i,3]; r4_hi <- r0_lo; r3 <- (int64)r4_lo * r4_hi
    r4_lo <- B_in[i,2]; r4_hi <- r0_hi; r4 <- (int64)r4_lo * r4_hi; r3 <- r3 - r4
    r4_lo <- B_in[i,1]; r4_hi <- r1_lo; r4 <- (int64)r4_lo * r4_hi; r3 <- r3 - r4
    r4_lo <- B_in[i,0]; r4_hi <- r1_hi; r4 <- (int64)r4_lo * r4_hi; r3 <- r3 - r4
    r3 <- r3 * r3;  r2 <- r2 + r3
  if r2 > T: ReturnB0()                            # proves |det B_in| >= 256 => b0 valid!
  # 4) Pass 2: compute v[0..3] (each |v[i]| <= 65536 -> 18s exact!) [79 steps]:
  r2 <- 0
  for i = 0..3:                                    # 15 steps/row + packing v[0..2] into r2 (54 bits)
    compute v[i] in r3 via the same 15-step row sum
    if i < 3: r3 <- r3 & MASK18;  if i > 0: r3 <- r3 << (18*i);  r2 <- r2 | r3
  r4 <- (r2 << 46) >> 46;  r0_lo <- r4_lo          # unpack v[0..2] from r2 and v[3] from r3
  r4 <- (r2 << 28) >> 46;  r0_hi <- r4_lo
  r4 <- (r2 << 10) >> 46;  r1_lo <- r4_lo
  r1_hi <- r3_lo;  return (r0_lo, r0_hi, r1_lo, r1_hi)
```

---

## 3. Universal Deterministic Correctness (`γ = 65,536`, `Pr = 1`), Fixed-Point Precision Closure & Overflow Proofs

Fix any eligible full-rank integer basis `B_in ∈ ℤ^{k×k}` (`1 ≤ k ≤ p ≤ 4`, `d = |det B_in| ≥ 1`, `|B_in[i, j]| ≤ M = 131,071`). Let `b₀, …, b_{k−1}` be its columns and `b₀*, …, b_{k−1}*` its exact Gram–Schmidt orthogonalization (`r_j = ‖b_j*‖₂² > 0`, `μ_{i,j} = ⟨b_i, b_j*⟩ / r_j`, `∏_{j=0}^{k−1} r_j = d²`, and `r_j ≤ ‖b_j‖₂² ≤ k M² ≤ 4 M²`).

### 3.1 Lattice Membership & Nonzeroness
Every returned vector is either `b₀ = B_in · e₀` (nonzero by full rank) or `v = c_j b_j − ∑_{i=0}^{j−1} c_i b_i ∈ L` with leading integer coefficient `c_j = ±m` where `1 ≤ m ≤ Q_j`, so `c_j ≠ 0` and hence `v ∈ L \ {0}` unconditionally by full rank of `B_in`.

### 3.2 Reduced-Frame Babai–Blichfeldt Torus Lemma (Exact Upper-Unit-Triangular Formulation)
Fix `j ∈ {1, 2, 3}` and let `(b₀', …, b_{j−1}')` be any unimodular lower-triangular integer reduction of the prefix `(b₀, …, b_{j−1})`, so `span_ℤ(b₀', …, b_{j−1}') = span_ℤ(b₀, …, b_{j−1})` and the Gram–Schmidt orthogonal basis `(b₀*, …, b_{j−1}*)` is unchanged. Write `μ'_{i,ℓ} = ⟨b_i', b_ℓ*⟩ / r_ℓ` (`|μ'_{i,ℓ}| ≤ 1/2` for `ℓ < i < j`).

In the dimensionless Gram–Schmidt coordinates `x = (x₀, …, x_{j−1})^T ∈ ℝ^j` (representing `∑_{ℓ=0}^{j−1} x_ℓ b_ℓ*`), the prefix lattice `Λ_j = ∑_{ℓ=0}^{j−1} ℤ b_ℓ'` maps to the lattice `Λ̃_j = U_j ℤ^j ⊂ ℝ^j`, where `U_j` is the **upper-unit-triangular** `j × j` matrix with `1`s on the diagonal and `(U_j)_{ℓ, i} = μ'_{i, ℓ}` for `0 ≤ ℓ < i < j` (so `det(U_j) = 1`). For every nonzero integer vector `z ∈ ℤ^j \ {0}`, letting `i* = max{i : z_i ≠ 0}`, the `i*`-th coordinate of `U_j z` is `(U_j z)_{i*} = z_{i*} ∈ ℤ \ {0}`, whence `‖U_j z‖₂ ≥ |z_{i*}| ≥ 1`.

Consequently, for any `0 < ρ < 1/2`, the open Euclidean ball `B_j(ρ/2) = {x ∈ ℝ^j : ‖x‖₂ < ρ/2}` satisfies `(B_j(ρ/2) − B_j(ρ/2)) ∩ Λ̃_j = {0}`, so `B_j(ρ/2)` embeds **injectively** into the unit-volume quotient torus `𝕋^j = ℝ^j / Λ̃_j`. Let `a ∈ ℝ^j` be the Gram–Schmidt coordinate vector of `b_j'` in `(b₀*, …, b_{j−1}*)`. Whenever `(Q_j + 1) · Vol(B_j(ρ/2)) > 1`, the `Q_j + 1` translates `m · a + B_j(ρ/2)` (`m = 0, 1, …, Q_j`) have total volume `> 1 = Vol(𝕋^j)` and therefore two distinct translates `0 ≤ m₁ < m₂ ≤ Q_j` must intersect on `𝕋^j`. Setting `m* = m₂ − m₁ ∈ {1, …, Q_j}`, there exists `z* ∈ ℤ^j` such that `δ* = m* a − U_j z*` satisfies `‖δ*‖₂ < ρ < 1/2`. Because `‖δ*‖_∞ < 1/2` and `U_j` is upper-unit-triangular, top-down nearest-plane rounding recovers `z*` **uniquely** (`δ_{j−1}(m*), …, δ₀(m*)` coincides identically with the unique Babai remainder `δ*`).

Checking the torus volumes for our exact parameters:
- **`j = 1` (`Q₁ = 4, ρ₁ = 1/5 = 0.200`):** 1D Dirichlet pigeonhole on `[−1/2, 1/2)` gives `m₁* ∈ {1..4}` with `|δ₀(m₁*)| ≤ 1/5 = 0.200`.
- **`j = 2` (`Q₂ = 26, ρ₂ = 0.220`):** `(26 + 1) · π · 0.110² = 1.02636 > 1 ⇒ ∃ m₂* ∈ {1..26}` with `√(δ₁² + δ₀²) < 0.220`.
- **`j = 3` (`Q₃ = 127, ρ₃ = 0.2463`):** `(127 + 1) · (4/3)π · 0.12315³ = 1.00139 > 1 ⇒ ∃ m₃* ∈ {1..127}` with `√(δ₂² + δ₁² + δ₀²) < 0.2463`.

Furthermore, in `Branch_j3`, exact top-down wrapping on `d_2, d_1, d_0` starting from `(0, 0, 0)` maintains the exact lattice-congruence invariant `m b₃' − dk₂ b₂' − dk₁ b₁' − c₀' b₀ ≡ d₂ b₂* + d₁ b₁* + d₀ b₀* + m b₃*`, which expands in the original basis `(b₃, b₂, b₁, b₀)` to `c₃ b₃ − c₂ b₂ − c₁ b₁ − c₀ b₀` with `c₃ = ±m`, `c₂ = m q₃₂ + dk₂`, `c₁ = m q₃₁_p − c₂ q₂₁ + dk₁`, and exact optimal `c₀ = round((c₃ g₃₀ − c₂ g₂₀ − c₁ g₁₀) / R₀)` (minimizing `|δ₀| ≤ 1/2` directly against `B_in`).

### 3.3 Explicit Fixed-Point Error Propagation & Witness/Soundness Closure

When `R₀ > T = 2³²`: `|g_{i,0}| = |⟨b_i, b₀⟩| ≤ 2M √R₀ ⇒ |μ_{i,0}| ≤ 2M / 65,536 < 4.000`.
When `R₁ > R1_TH = 95,000,000`: `|S_{1,i}| = |⟨b_i, b₁*⟩| ≤ 2M √r₁ ⇒ |μ_{i,1}| ≤ 2M / √(95 × 10⁶) = 26.8952 ⇒ |q₂₁|, |q₃₁_raw| ≤ 27`.
When `R₂ > R2_TH = 1,350,000`: `|S_{2,3}| = |⟨b₃, b₂*⟩| ≤ 2M √r₂ ⇒ |μ₃₂| ≤ 2M / √(1.35 × 10⁶) = 225.616 ⇒ |q₃₂| ≤ 226`, `|q₃₁_p| = |q₃₁_raw + dk₃₁| ≤ 27 + 114 = 141`.

**Explicit closed-form error chain (unscaled real units, `1` scaled unit `= 2⁻²⁰`):**
1. **`DivQ52_R0` & `SubMul_R0_Q52`:** `|err(u_{i,0}_Q52)| ≤ 2⁻⁵²`. In `SubMul_R0_Q52`, `|g| · 2⁻⁵² · 2²⁰ ≤ 4M² / 2³² < 16` scaled units plus `≤ 2` from the two arithmetic right shifts (`>> 20`, `>> 32`) gives `≤ 18` scaled units `= e_{R1} = 1.7166 × 10⁻⁵` unscaled. Thus `|R1_s/2²⁰ − r₁| ≤ 1.7166 × 10⁻⁵`, `δ_{R1} = e_{R1} / R1_TH ≤ 1.807 × 10⁻¹³`, and in Stage 2 `|S1_2/2²⁰ − S₁₂| ≤ 1.7166 × 10⁻⁵`.
2. **Stage 2 `u21_Q52` & `R2_s`:** `|err(u21_Q52)| ≤ e_{R1}/R1_TH + 26.8952 · δ_{R1} + 2⁻⁵² = 5.041 × 10⁻¹²`. In `SubMul_S20_Q52`, dropping `(s_lo · (u_mid · 2¹² + u_lo)) >> 52 < 1` and four right shifts adds `≤ 6 · 2⁻²⁰`, giving `|R2_s/2²⁰ − r₂| ≤ e_{R1} + 26.8952(2 e_{R1} + 26.8952 e_{R1}) + 6 · 2⁻²⁰ = 0.01336` unscaled and `δ_{R2} = 0.01336 / R2_TH ≤ 9.899 × 10⁻⁹`.
3. **Stage 3 `u21_Q48`, `alpha20_Q40`, `S2_3`, and `u32` (using exact Cauchy–Schwarz `|g_{1,0}| / R₀ ≤ 2M / √T < 4`):** In Step 2 (`MulG_U51_3Reg`), `u52 >> 1` has `Q51` error `≤ 1.5` ULP (`|g| · 1.5 · 2⁻⁵¹ · 2²⁰ ≤ 48` scaled) plus two right shifts (`≤ 2`) giving `|S1_2/2²⁰ − S₁₂| ≤ 50 · 2⁻²⁰ = 4.768 × 10⁻⁵`, so `|err(u21_Q52)| ≤ 4.768 × 10⁻⁵ / R1_TH + 26.8952 δ_{R1} + 2⁻⁵² = 5.362 × 10⁻¹²`. In Step 4 (`MulG_U48_3Reg`), `|u48/2⁴⁸ − u₂₁| ≤ 5.362 × 10⁻¹² + 2⁻⁴⁸`, and dividing by `R₀ > T` using exact Cauchy–Schwarz `|g_{1,0}| / R₀ ≤ 2M / √R₀ < 4.000` gives `|err(alpha20_Q40)| ≤ 4 · (5.362 × 10⁻¹² + 2⁻⁴⁸) + (2 · 2⁻²⁰)/T + 2⁻⁴⁰ = 2.237 × 10⁻¹¹`. In Steps 5 & 7, `|err(S2_3)| ≤ 4M²(5.362 × 10⁻¹² + 2⁻⁴⁸ + 2.237 × 10⁻¹¹) + 4 · 2⁻²⁰ = 1.9061` unscaled. Dividing by `R2_s` (`R₂ > 1,350,000`) gives:
   ```
   |err(u32)| ≤ 1.9061 / 1,350,000 + 225.616 · 9.899 × 10⁻⁹ = 3.645 × 10⁻⁶.
   ```
4. **Zero-amplification `(a2, a1, a0, u21, u20_red, u10)` in `Q18`:**
   - `a2`: `|err(a2)| ≤ 3.645 × 10⁻⁶ + 2⁻¹⁹ = 5.553 × 10⁻⁶`.
   - `a1`: computed from `u31_f22 − ((q32 · u21_f40) >> 18)` in `Q22` (with `+2²¹` guarded in Step 9a) *before* rounding to `Q18`, accounting for `u31_f22` rounding (`2⁻²³`), floor `>> 18` (`2⁻²²`), final `Q18` rounding (`2⁻¹⁹`), and `u21_f40`/`u31` error, giving `|err(a1)| ≤ 2⁻¹⁹ + 2⁻²² + 2⁻²³ + 226(2⁻⁴¹ + 5.362 × 10⁻¹²) + 5.362 × 10⁻¹² = 2.266 × 10⁻⁶`.
   - `a0, u20_red, u10`: computed in Step 11 directly from **exact integer numerators** `g30 − q32 g20 + (q32 q21 − q31_p) g10`, `g20 − q21 g10`, and `g10` reduced `rem` mod exact `R₀` and rounded directly to `Q18`, giving `|err(a0)|, |err(u20_red)|, |err(u10)| ≤ 2⁻¹⁹ = 1.907 × 10⁻⁶` with **zero amplification**!
5. **`Branch_j3` Drift, Witness Guarantee & `+32.75M` Soundness Slack (`Q₃ = 127`):**
   Over `m ≤ 127` iterations (`dk2 ≤ 63` wraps of `d2`, and conservatively bounding `d1` wraps by `≤ 127` even under adversarial oscillation):
   - `|Δd₂| ≤ 127 · 5.553 × 10⁻⁶ = 0.000705`
   - `|Δd₁| ≤ 127 · 2.266 × 10⁻⁶ + 63 · 1.908 × 10⁻⁶ = 0.000408`
   - `|Δd₀| ≤ 127 · 1.908 × 10⁻⁶ + 63 · 1.908 × 10⁻⁶ + 127 · 1.908 × 10⁻⁶ = 0.000605`
   - Euclidean drift: `‖Δd‖₂ ≤ √(0.000705² + 0.000408² + 0.000605²) = 0.001015`.
   - `Q13` (`>> 5`, arithmetic floor) truncation: `‖d_s / 8192 − d_hat‖₂ ≤ √3 / 8192 = 0.0002114`.
   - **Witness detection:** At the Blichfeldt witness `m₃* ∈ {1..127}` (`‖δ*‖₂ < 0.2463`), `‖d_s / 8192‖₂ < 0.2463 + 0.001015 + 0.000212 = 0.247527 < 0.247821 = √(4,121,500) / 8192` (**`+0.000294` margin**), so `r4_hi ≤ RHO3_SQ_Q13` is guaranteed to trigger on or before `m = 127`.
   - **Soundness & `b₀` fallback (`k = 4`):** On the first hit `m ∈ {1..127}`, exact `‖δ‖₂ ≤ 0.247821 + 0.001015 + 0.000212 = 0.249048` (and recomputed exact `c₀` only reduces `|δ₀|`, never increases `‖v‖₂`), so `‖v‖₂² = m² r₃ + ∑_{j=0}^2 δ_j² r_j ≤ m² r₃ + 4,262,211,876` (leaving **`+32,755,420` slack** below `T = 2³²`).
     - If `d = |det B_in| ≤ 255`: `r₃ = d² / (r₀ r₁ r₂) ≤ 255² / (2³² · 95×10⁶ · 1.35×10⁶) = 1.18 × 10⁻¹⁹ ⇒ m² r₃ < 2 × 10⁻¹⁵ ≪ 32,755,420`, so `‖v‖₂² < T = 2³²` and `v` is returned with `‖v‖₂ ≤ 65,536 ≤ 65,536 d^{1/4}`.
     - If `‖v‖₂² > T` on that first hit: necessarily `d ≥ 256`, whence `‖b₀‖₂ ≤ 2M = 262,142 < 262,144 = 65,536 · 256^{1/4} ≤ 65,536 d^{1/4}`, so `ReturnB0()` is unconditionally valid!
6. **`Branch_j1`, `Branch_j2`, and Lower Dimensions (`k = 1, 2, 3`):**
   - `k = 1`: `‖b₀‖₂ = d ≤ 65,536 d`.
   - `Branch_j1` (`k = 2` or `r₁ ≤ 95M`): `|Δd₀| ≤ 4 · 2⁻¹⁹ < 8 × 10⁻⁶`, `D1_TH_Q18 / 2¹⁸ = 0.200024 > 0.200008` (guaranteed hit), hit has `|δ₀| ≤ 0.200032 ⇒ δ₀² R₀ ≤ 2,749,619,117` (headroom `1.545 × 10⁹`). If `r₁ ≤ 95M + 1`, `16 r₁ ≤ 1.520 × 10⁹ < 1.545 × 10⁹ ⇒ ‖v‖₂² < T`. For `k = 2`, if `‖v‖₂² > T` then `r₁ > 95M ⇒ d = √(r₀ r₁) > √(2³² · 95M) > 6.38 × 10⁸ ≫ 8`, where `2M² = 34.3592 × 10⁹ < 8 · 2³² = 34.3597 × 10⁹`, validating `b₀`!
   - `Branch_j2` (`k = 3` or `r₂ ≤ 1.35M`): `a0` is computed in `Q22` (`|err(a0)| ≤ 2⁻¹⁹ + 28 · 2⁻²³ = 5.25 × 10⁻⁶`), so over `26` iterations `‖Δd‖₂ ≤ 2.1 × 10⁻⁴`, `q13_trunc = √2 / 8192 = 1.73 × 10⁻⁴`, and `√(3,262,900)/8192 = 0.22050 > 0.220 + 0.00039` (guaranteed hit). Any hit has exact `‖δ‖₂ ≤ 0.22050 + 0.00039 = 0.22089 ⇒ δ² R₀ ≤ 3.353 × 10⁹`, leaving headroom `942M > 26² · 1,350,001 = 912.6M` (**`+29.4M` slack**). For `k = 3`, if `‖v‖₂² > T` then `r₂ > 1.35M ⇒ d = √(r₀ r₁ r₂) > 7.42 × 10¹¹ ≫ 42`, where `3M² = 51.5388 × 10⁹ < 42^{2/3} · 2³² = 51.8947 × 10⁹`, validating `b₀`!

### 3.4 Bit-Width, SWAR Zero-Carry/Borrow, and Integer Overflow Closure
- **SWAR 3-lane biased `Q18` (`B18 = 4 H18`):** Every valid lane value satisfies `d_j_b ∈ [3H, 5H]` (`d_2_b ∈ (3H, 5H]`, `d_1_b, d_0_b ∈ [3H, 5H)`). After `r2 + r0 − BIAS3`: `d_j_b ∈ [2H, 6H]`. After `d2` wrap (`+ r1 − BIAS3`): `d_2_b ∈ (3H, 5H]`, `d_1_b ∈ [H, 7H]`, `d_0_b ∈ [H, 7H]`. After `d1` wrap (`± Q18` on `r2_hi`, `∓ u10` on `r2_lo`): `d_1_b ∈ [3H, 5H)` (single `±1` wrap suffices because `d_1_b ∈ [H, 7H]`, i.e., `d₁ ∈ [−1.5, +1.5)` since `|u21| < H18` and `|a1| < H18`!), and `d_0_b ∈ [0, 8H) = [0, 2²⁰) ⊂ [0, 2²¹)` — **strictly non-negative and `< 2²¹`, proving zero carry and zero borrow across all lane boundaries and bit 63 = 0 always!** The branchless mask `(r2_lo + H18) & (Q18 − 1)` handles arbitrary `±2` wraps on `d₀` identically.
- **Exact `r3` bit-packing closure (`64` bits exact):**
  - `m ∈ {1..127}` (`7u` at `[0..6]`, never carries into bit 7).
  - **`dk2 ≤ 63` (`6u` at `[7..12]`):** Strict `d2_b > FIVE_H` maintains `d₂(m) ∈ (−H18, +H18]`. From `m a₂ − dk₂ Q18 = d₂(m) > −Q18/2` and `a₂ ≤ Q18/2`, `dk₂ < (127/2 + 1/2) = 64 ⇒ dk₂ ≤ 63` unconditionally (even at `m = 127, a₂ = +H18`!).
  - **`dk1_b ∈ [32, 224] ⊂ [0, 255]` (`8u` at `[13..20]`):** `|dk₁| ≤ ⌈127 · 0.5 + 63 · 0.5⌉ = 95`, so `dk1_b = dk₁ + 128 ∈ [33, 223]` never borrows `< 0` or carries `≥ 256`.
  - `|q32| ≤ 226 < 256` (`9s` at `[21..29]`), `|q21| ≤ 27 < 32` (`6s` at `[30..35]`), `|q31_p| ≤ 141 < 256` (`9s` at `[36..44]`; even after `a1_n == H18` increment, `≤ 142 < 256`), `e3 ∈ {0, 1}` (`1u` at `[45]`), `u10 ∈ [−H18, H18)` (`18s` at `[46..63]`). Total `= 7+6+8+9+6+9+1+18 = 64` bits.
- **Intermediate & Pass-1/Pass-2 arithmetic bounds:**
  - `|g * u_lo| ≤ 4M² · (2²⁷ − 1) = 9.22323 × 10¹⁸ < 2⁶³ = 9.22337 × 10¹⁸` (strictly `< 2⁶³`!).
  - `|alpha20 · R0 << 20| ≤ (2M + 27·2M)·2M · 2²⁰ = 2.017 × 10¹⁸ < 2⁶¹ ≪ 2⁶³`.
  - `|(q32 q21 − q31_p) · B_in[i,1]| ≤ 6,243 · 131,071 = 818,276,253 < 2³⁰ ≪ 2³¹` (strictly `int32`!).
  - Reconstruction coefficients: `|c₂| ≤ 127·226 + 63 = 28,765`, `|c₁| ≤ 127·142 + 28,765·27 + 95 = 794,784`, `|num₀| ≤ (127 + 28,765 + 794,784) · 4M² = 5.66 × 10¹⁶ < 2⁵⁶ ≪ 2⁶³`, `|c₀| ≤ 3,294,705 ≪ 2³¹`.
  - Row partial sum `|c₃ B[i,3] − c₂ B[i,2] − c₁ B[i,1] − c₀ B[i,0]|` before cancellation `≤ 5.40 × 10¹¹ < 2⁴⁰ ≪ 2⁶³`.
  - **Final Pass-1 squared norm `nv` (even when `nv > T` on fallback!):** By exact orthogonal decomposition `v = ±m b₃* + δ₂ b₂* + δ₁ b₁* + δ₀ b₀*`, `‖v‖₂² = m² r₃ + ∑_{j=0}^2 δ_j² r_j ≤ (127² + 0.063) · 4M² = 1.1084 × 10¹⁵ < 2⁵⁰ ≪ 2⁶³`, so every `|v[i]| ≤ 3.33 × 10⁷ ≪ 2³¹` and `nv < 2⁵⁰ ≪ 2⁶³` — **zero `int64` overflow ever!**
  - **Pass 2 (`nv ≤ T = 2³²`):** Every `|v[i]| ≤ 65,536 < 2¹⁷`, fitting strictly in signed `18s` (`[−131,072, +131,071]`).

---

## 4. Exact Worst-Case Work (`W = 5,650`) and Space (`S = 320` Bits) Ledgers

### 4.1 Worst-Case Step Count (`5,482 ≤ W = 5,650`)
- **`k = 1`:** `2` steps. **`k = 2`:** `≤ 190` steps. **`k = 3`:** `≤ 1,210` steps.
- **`k = 4`, `b₀` early exit:** `17` steps. **`Branch_j1`:** `≤ 250` steps. **`Branch_j2`:** `≤ 1,350` steps.
- **`k = 4`, `Branch_j3` (global worst case):**
  - Stage 0 (`13`) + Stage 1 (`58`) + Stage 2 (`193`) = **`264`** steps.
  - Phase 3A (Steps 1–8: `70+44+47+44+43+17+23+31`) = **`319`** steps.
  - Phase 3B (Steps 9a–13: `186+171+47+196+15+44`) = **`659`** steps.
  - Phase 3C (`loop_s3`): `1` (`r2 <- BIAS3`) + `127` iterations (`≤ 63` `d2`-wrap iterations at `≤ 33` steps + `≥ 64` non-wrap iterations at `≤ 30` steps, proved by `dk2 ≤ 63`; unconditional loop exited solely by `r4_hi <= RHO3_SQ_Q13`): `1 + 63 × 33 + 64 × 30 =` **`4,000`** steps.
  - Phase 3D (`Hit_j3` + `c₀` + Pass 1 + Pass 2: `22 + 69 + 70 + 79`) = **`240`** steps (`fallback`: `165` steps).
  - **Exact Global Worst-Case Sum:** `264 + 319 + 659 + 4,000 + 240 =` **`5,482 ≤ W = 5,650`** steps (`+168` steps margin — holding even if an extra 1 step per non-exit loop back-edge (`+126` steps `→ 5,608 ≤ 5,650`) is conservatively charged!).

### 4.2 Worst-Case Working Space (`S = 320` Bits Exact)
Only the five 64-bit signed registers `r0, r1, r2, r3, r4` (`5 × 64 = 320` bits) exist across the entire execution, including the `k × 32 ≤ 128`-bit output vector returned in `(r0_lo, r0_hi, r1_lo, r1_hi)`. All `B_in[i, j]` accesses are read-only, all small-`k` loops are unrolled, and zero hidden temporaries are used. Thus `S = 320` bits holds unconditionally across all eligible bases through cutoff `n = 4`.
