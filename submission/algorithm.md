# Block2Gauss832_G2: 13-Register (`S = 832` Bits) Unpacked-Basis 4-Band Block-2-Gauss L² + Zero-Straddle `Q15` Two-Sweep 4D Enumeration

**Certificate Tuple:** `(n, W, S, γ) = (4, 40600, 832, 2/1)` — deterministic (`Pr_ω = 1 ≥ 99/100`), covering every eligible full-rank integer basis `B_in ∈ ℤ^{k×k}` with `1 ≤ k ≤ p ≤ 4`, `det(B_in) ≠ 0`, `|B_in[i, j]| < 2^{⌈p/4⌉+16} = 131,072` (`M = 131,071`), and hence also covering cutoff `2`.

---

## 1. Machine-Independent Cost Model, Register Architecture (`S = 832` Bits), and Bit Semantics

Under `rules.md` §2, each elementary operation on word-sized integers (`+`, `-`, `*`, truncating signed division `tdiv`, arithmetic right shift `>>`, logical right shift `>>>`, left shift `<<`, bitwise `&`/`|`, compare/branch, register move, or one read-only load from `B_in`) counts as **1 step**. Zero random words are drawn (`0` random steps).

- **Working Space (`S = 832` bits exact):** Strictly **thirteen signed 64-bit two's-complement registers (`13 × 64 = 832` bits)** — zero hidden temporaries, zero stack frames, zero dynamic memory:
  - **`w0..w7` (`8 × 64 = 512` bits):** Unpacked `16 × int32` working basis `B[0..3][0..3]` stored two `int32` halves per 64-bit register (`w[2c].lo = B[c][0]`, `w[2c].hi = B[c][1]`, `w[2c+1].lo = B[c][2]`, `w[2c+1].hi = B[c][3]`).
  - **`w8, w9` (`2 × 64 = 128` bits):** Packed Gram–Schmidt state in Phase 2 (`w8 = (R0 | mu10)`, `w9 = (R1_s | R2_fp)`) and packed 16-bit-aligned `Q15` `μ`-matrix + enumeration loop state in Phase 3 (`P3.6`).
  - **`t0, t1, t2` (`3 × 64 = 192` bits):** Three full 64-bit scratch registers in Phase 2 & `P3.1`–`P3.3`; in `P3.6`, `t0` holds zero-straddle `(r0e, r2e, sw1 | r1e, r3e)`, `t1_lo` holds `(rem2 | rem1)`, `t1_hi` is pure 32-bit scratch, and `t2` is a 100% free full 64-bit scratch register.
- **32-Bit Half Views & Zero-Temp Discipline:** `reg_lo` denotes bits `[0..31]` and `reg_hi` denotes bits `[32..63]` viewed as signed `int32`. Whenever one half of a register is live, the other half is written only by pure 32-bit operations on 32-bit operands — never by a 64-bit shift, multiply, or division.
- **Output Convention:** The returned vector `v = (v[0], …, v[k−1]) ∈ L \ {0}` is returned directly as `k` signed `int32` coordinates (either directly from a column `B[c]` in `w[2c..2c+1]`, or written into `w0..w1` upon Phase 3 enumeration hit), strictly inside `S = 832` bits.
- **Explicit Bit Semantics:** `>>` is arithmetic right shift (sign-extending); `>>>` is logical right shift (zero-filling); `<<` on packed bit-fields is wrapping 64-bit (or 32-bit on halves) left shift; arithmetic `<<` on signed operands is proved overflow-free in §3.4.
- **Constants, Bands, & Thresholds:**
  - `M = 131,071`, `R_max = 4 M² = 68,718,428,164 < 2³⁶`.
  - Early-exit norm ceiling: `‖B[c]‖₂² ≤ 4` (`‖B[c]‖₂ ≤ 2 ≤ 2 · |det B_in|^{1/k}`).
  - Lovász parameters:
    - `State 1`: Exact 2D Gauss (`R1 < R0` ⇒ exit invariant `|μ₁₀| ≤ 1/2`, `r₁ ≥ (3/4) R₀`, `c₁ = 3/4`).
    - `State 2`: `δ₂ = 11/32 = 0.34375` (`proj1_2_s < ((w9 & MASK36) >> 5) * 11`).
    - `State 3`: `δ₃ = 5/16 = 0.3125` (`proj2_3_s < (R2_s >> 4) * 5`).
  - Four scaling bands `(s, p0, p1)` selected purely by control flow (`bm ∈ {0, 1, 2, 3}`, 0 data bits; `r0m = MASK36` and `m10_sh = 36` in `B0`, `r0m = MASK32` and `m10_sh = 32` in `B1..B3`):
    - **`B0`** (`r₁ > 2²²`): `s = 0, p0 = 25, p1 = 24` (`R0 < 2³⁶`, `R1_s < 2³⁶`).
    - **`B1`** (`2¹⁶ < r₁ ≤ 2²²`): `s = 11, p0 = 28, p1 = 24` (`R0 < 2²³`, `R1_s ≤ 2³³`).
    - **`B2`** (`2¹⁰ < r₁ ≤ 2¹⁶`): `s = 18, p0 = 30, p1 = 24` (`R0 < 2¹⁷`, `R1_s ≤ 2³⁴`).
    - **`B3`** (`3.75 ≤ r₁ ≤ 2¹⁰`): `s = 25, p0 = 31, p1 = 24` (`R0 < 2¹¹`, `R1_s ≤ 2³⁵`).
  - Phase 3 constants (`D₄` unit `2¹³ = 8,192`; `μ` in `Q15` = `2¹⁵ = 32,768`): `FAST_EXIT_R0E = 32,000` (`3.90625 · D₄`), `R2_INT = 11,850` (`1.44653 · D₄`).
  - Masks: `MASK36 = 2³⁶−1`, `MASK34 = 2³⁴−1`, `MASK32 = 2³²−1`, `MASK30 = 2³⁰−1`, `MASK26 = 2²⁶−1`, `MASK22 = 2²²−1`, `MASK21 = 2²¹−1`, `MASK17 = 2¹⁷−1`, `MASK16 = 2¹⁶−1`, `MASK14 = 2¹⁴−1`, `MASK12 = 2¹²−1`, `MASK6 = 63`, `MASK4 = 15`.

---

## 2. Complete Algorithm Description (Pseudocode & Exact Worst-Case Step Counts)

All loops over row index `r ∈ {0..k−1}` and all band specializations `bm ∈ {0, 1, 2, 3}` are statically unrolled (0 loop-counter or band-index data bits). Every operation names explicit register operands strictly inside `{w0..w9, t0, t1, t2}` with zero hidden temporaries.

### 2.1 Zero-Temp 13-Register Primitives

```text
Dot(a, b, dst, tmp):                               # k=4: 7 steps (k=2: 3, k=3: 5); uses {dst, tmp}
  dst <- (int64)B[a][0] * B[b][0]
  for r = 1..k-1:
    tmp <- (int64)B[a][r] * B[b][r];  dst <- dst + tmp

DotAdd(a, b, s, dst, tmp):                         # k=4: 12 steps (s>0), 8 steps (s=0); uses {dst, tmp}
  for r = 0..k-1:
    tmp <- (int64)B[a][r] * B[b][r]
    if s > 0: tmp <- tmp << s
    dst <- dst + tmp

SwapCols(a, b, tmp):                               # k>=3: 6 steps (2 x 64-bit word swaps via tmp); k=2: 3
  tmp <- w[2a]; w[2a] <- w[2b]; w[2b] <- tmp
  if k >= 3: tmp <- w[2a+1]; w[2a+1] <- w[2b+1]; w[2b+1] <- tmp

Cycle3Cols123(tmp):                                # k=4: 8 steps ((B[1],B[2],B[3]) <- (B[3],B[1],B[2]))
  tmp <- w[6]; w[6] <- w[4]; w[4] <- w[2]; w[2] <- tmp
  tmp <- w[7]; w[7] <- w[5]; w[5] <- w[3]; w[3] <- tmp

Shear1(dst_col, src_col, q_reg, tmp):              # k=4: 8 steps; uses {q_reg, tmp}
  for r = 0..k-1:
    tmp <- q_reg * (int64)B[src_col][r];  B[dst_col][r] <- (int32)(B[dst_col][r] - tmp)

Shear2_Packed_t0(dst_col):                         # k=4: 20 steps (5 ops/row incl. final store); t0_hi=q1, t0_lo=q0; uses t1 (64b acc), t2 (tmp)
  for r = 0..k-1:
    t2 <- (int64)t0_hi * B[1][r];  t1 <- (int64)B[dst_col][r] - t2
    t2 <- (int64)t0_lo * B[0][r];  t1 <- t1 - t2;  B[dst_col][r] <- (int32)t1

Shear3_Packed_t0():                                # k=4: 52 steps (13 ops/row incl. final store); t0=(q2:21s@42|q1:21s@21|q0:21s@0); t1 (acc), t2 (tmp)
  for r = 0..3:
    t2 <- (t0 << 1) >> 43;  t2 <- t2 * B[2][r];  t1 <- (int64)B[3][r] - t2
    t2 <- (t0 << 22) >> 43; t2 <- t2 * B[1][r];  t1 <- t1 - t2
    t2 <- (t0 << 43) >> 43; t2 <- t2 * B[0][r];  t1 <- t1 - t2;  B[3][r] <- (int32)t1

RoundDiv(num, den, tmp):                           # <= 6 steps; num <- round(num / den), preserves den
  tmp <- den >> 1
  if num >= 0: num <- tdiv(num + tmp, den) else: num <- tdiv(num - tmp, den)

ShiftScale(val, k):                                # <= 1 step (compile-time constant k per band)
  if k > 0: return val >> k  else if k < 0: return val << (-k)  else: return val

FP28_Round(val, tmp):                              # <= 36 steps; 0 <= val < 2^62 -> (e:6u<<22)|m:22u (exact <2^22, rel err <= 2^-22)
  if val < (1 << 22): return
  tmp <- 0
  for sh in (32, 16, 8, 4, 2, 1):
    if val >= (1 << (22 + sh)): val <- val >> sh;  tmp <- tmp + sh
  val <- (val + 1) >> 1;  tmp <- tmp + 1
  if val == (1 << 22): val <- val >> 1;  tmp <- tmp + 1
  val <- (tmp << 22) | val

FP28_DecodeHi(src, dst):                           # <= 5 steps (4 literal); decodes src[36..63] into dst = m << e (uses only dst!)
  dst_lo <- (int32)((src >>> 36) & MASK22);  dst_hi <- src_hi >>> 26   # pure 32-bit half write!
  dst <- (int64)dst_lo << dst_hi

Reduce01(col, bm):                                 # k=4: <= 56 steps (incl. 20-step Shear2); preserves w8=(R0|mu10), w9=(R1_s|R2_fp); uses {t0,t1,t2}
  Dot(col, 0, t0, t2);  Dot(col, 1, t1, t2)        # t0 = g_{col,0}, t1 = g_{col,1}
  t2 <- ShiftScale((w8 >> m10_sh) * t0, p0 - s)
  if s > 0: t1 <- t1 << s
  t1 <- t1 - t2                                    # t1 = S1_{col}_s; t0 = g_{col,0} still live!
  t2 <- (w9 & MASK36) >> 1
  if t1 >= 0: t1 <- t1 + t2 else: t1 <- t1 - t2
  t2 <- w9 & MASK36;  t1 <- tdiv(t1, t2)           # t1 = q1 (|q1| <= 180,785 < 2^18)
  t2 <- w8 & r0m;  t0 <- tdiv(t0 << p0, t2)        # t0 = mu_{col,0}_Qp0
  t2 <- t1 * (w8 >> m10_sh);  t0 <- ((t0 - t2) + (1 << (p0 - 1))) >> p0   # t0 = q0
  t0_hi <- (int32)t1;  Shear2_Packed_t0(col)       # t0_lo = q0, t0_hi = q1 (pure 32-bit write!)

Norm30(x_reg, e_reg):                              # <= 28 steps; 5 <= x_reg < 2^62 -> x_reg in [2^29, 2^30), e_reg += shift
  if x_reg < (1 << 14): x_reg <- x_reg << 16;  e_reg <- e_reg - 16
  if x_reg < (1 << 29): x_reg <- x_reg << 16;  e_reg <- e_reg - 16
  for sh in (16, 8, 4, 2, 1, 1):
    if x_reg >= (1 << (29 + sh)): x_reg <- x_reg >> sh;  e_reg <- e_reg + sh

ISqrt64(n_reg, x_reg, q_reg):                      # <= 29 steps; exact floor(sqrt(n_reg)) in x_reg for n_reg in [2^55, 2^63)
  x_reg <- 1 << 31
  for iter = 0..7: q_reg <- tdiv(n_reg, x_reg);  x_reg <- (x_reg + q_reg) >> 1
  q_reg <- tdiv(n_reg, x_reg);  if x_reg > q_reg: x_reg <- x_reg - 1
```

### 2.2 Phase 1 (`INIT`) & Phase 2 (4-Band Block-2-Gauss L²)

```text
Main(B_in, k):
  # INIT (k=4: 46 steps; k=1: 7 steps)
  dispatch on k in {1, 2, 3, 4} (binary tree, 5 steps); load B_in[0..k-1][0..k-1] into B (k^2 steps)
  if k == 1: return B[0][0]
  Dot(0, 0, w8, t2);  if w8 <= 4: return B[0][0..k-1]
  Dot(1, 1, w9, t2);  if w9 <= 4: return B[1][0..k-1]
  Dot(1, 0, t0, t2)                                # w8=R0, w9=R1_raw, t0=g10; enter State 1

State 1 (Exact 2D Gauss on B[0], B[1]):            # w8=R0, w9=R1_raw, t0=g10; t1, t2 BOTH FREE!
  loop:
    t2 <- w8 >> 1
    if t0 >= 0: t1 <- tdiv(t0 + t2, w8) else: t1 <- tdiv(t0 - t2, w8)  # q in t1
    Shear1(1, 0, t1, t2)                           # B[1] <- B[1] - q*B[0] (8 steps)
    # Exact algebraic Gram update (6 steps, zero hidden temps!):
    t2 <- t1 * w8;  t2 <- t0 - t2                  # t2 = g10_new
    t0 <- (t0 + t2) * t1;  w9 <- w9 - t0;  t0 <- t2
    if w9 <= 4: return B[1][0..k-1]                # ST1_EARLY (23 steps)
    if w9 >= w8:                                   # Exact 2D Gauss exit (r1 >= 0.75 * R0)!
      if k == 2: return B[0][0..1]
      # Band Selection (<= 17 steps -> ST1_DONE <= 41 steps):
      t1 <- tdiv(t0 << 25, w8);  t2 <- w9 - ((t1 * t0) >> 25)          # r1_est in t2
      if t2 > 65536:
        if t2 > 4194304: w9 <- t2;  w8 <- w8 | (t1 << 36);  goto State2_B0
        else: t1 <- tdiv(t0 << 28, w8);  w9 <- (w9 << 11) - ((t1 * t0) >> 17);  w8 <- w8 | (t1 << 32);  goto State2_B1
      else:
        if t2 > 1024: t1 <- tdiv(t0 << 30, w8);  w9 <- (w9 << 18) - ((t1 * t0) >> 12);  w8 <- w8 | (t1 << 32);  goto State2_B2
        else:         t1 <- tdiv(t0 << 31, w8);  w9 <- (w9 << 25) - ((t1 * t0) >> 6);   w8 <- w8 | (t1 << 32);  goto State2_B3
    SwapCols(0, 1, t1);  t1 <- w8; w8 <- w9; w9 <- t1                  # ST1_SWAP (33 steps)

State2_Bm (for bm in {0, 1, 2, 3}):                # Entry: w8=(R0|mu10), w9=R1_s
  Reduce01(2, bm)                                  # 56 steps
  Dot(2, 2, t2, t1);  if t2 <= 4: return B[2][0..k-1]                  # ST2_EARLY (66 steps)
  # Lovasz-2 (19 steps): keep g20 in t0, compute exact proj1_2_s in t2!
  Dot(2, 0, t0, t1);  t0 <- t0 << p0;  t1 <- w8 & r0m;  t1 <- tdiv(t0, t1);  t0 <- t0 >> p0  # t1 = mu20, restore t0 = g20!
  t1 <- ShiftScale(t0 * t1, p0 - s);  if s > 0: t2 <- t2 << s;  t2 <- t2 - t1  # t2 = proj1_2_s EXACT!
  t1 <- ((w9 & MASK36) >> 5) * 11
  if t2 < t1:                                      # ST2_SWAP (105 steps)
    SwapCols(1, 2, t1);  w8 <- w8 & r0m;  Dot(1, 1, w9, t2);  Dot(1, 0, t0, t2);  goto State1
  if k == 3: return B[0][0..2]                     # ST2_RET_K3 (<= 86 steps)
  # Exact R2_s = proj1_2_s(t2) - sub21 WITHOUT rounding proj1_2_s! (ST2_ADV total <= 201 steps):
  t0 <- -ShiftScale(t0 * (w8 >> m10_sh), p0 - s);  DotAdd(2, 1, s, t0, t1)     # t0 = S1_2_s
  t0 <- t0 << 24;  t1 <- w9 & MASK36;  t1 <- tdiv(t0, t1);  t0 <- t0 >> 24     # t1 = mu21_Q24, restore t0 = S1_2_s!
  t0 <- t2 - ((t0 * t1) >> 24)                                                 # t0 = EXACT R2_s!
  FP28_Round(t0, t1);  w9 <- (w9 & MASK36) | (t0 << 36)                # pack R2_fp (single FP28 round!)
  Reduce01(3, bm);  goto State3_Bm

State3_Bm (for bm in {0, 1, 2, 3}):                # Entry: w8=(R0|mu10), w9=(R1_s|R2_fp), |mu31|,|mu30|<=0.502
  ST3_STEP1:
  # 1) Pack (mu21_Q24:25s@26 | alpha20_Q24:26s@0) into w8 [32 steps]:
  Dot(2, 0, t0, t2);  Dot(2, 1, t1, t2)
  t2 <- ShiftScale(t0 * (w8 >> m10_sh), p0 - s);  if s > 0: t1 <- t1 << s;  t1 <- t1 - t2  # S1_2_s
  t1 <- tdiv(t1 << 24, w9 & MASK36);  t0 <- tdiv(t0 << 24, w8 & r0m)   # t1=mu21_Q24, t0=mu20_Q24
  t2 <- (t1 * (w8 >> m10_sh)) >> p0;  t0 <- t0 - t2;  w8 <- (t1 << 26) | (t0 & MASK26)
  # 2) Compute S2_3_s into t0 (all 3 temps t0,t1,t2 FREE!) [35 steps]:
  Dot(3, 0, t0, t2);  Dot(3, 1, t1, t2)
  t2 <- (w8 << 38) >> 38;  t0 <- -ShiftScale(t0 * t2, 24 - s)          # 24-s=-1 in B3 => left shift by 1!
  t2 <- w8 >> 26;          t1 <- ShiftScale(t1 * t2, 24 - s);  t0 <- t0 - t1
  DotAdd(3, 2, s, t0, t1)                                              # t0 = S2_3_s
  # 3) q2 = round(S2_3_s / R2_s) + |q2| > 1024 Pass-2 branch [15 steps]:
  FP28_DecodeHi(w9, t1);  RoundDiv(t0, t1, t2)                         # q2 in t0 (21s)
  if t0 > 1024 or t0 < -1024: goto ST3_BIG_Q2                          # pure control-flow Pass-2 (<= 2 hits!)
  # 4) q1, q0 & Shear3 [69 steps (incl. 52-step Shear3)]:
  t1 <- (-(t0 * (w8 >> 26)) + (1 << 23)) >> 24
  t2 <- (-(t0 * ((w8 << 38) >> 38)) + (1 << 23)) >> 24
  t0 <- (t0 << 42) | ((t1 & MASK21) << 21) | (t2 & MASK21)
  Shear3_Packed_t0()
  # 5) Restore w8 = (R0 | mu10) [18 steps]:
  Dot(0, 0, w8, t2);  Dot(1, 0, t0, t2);  t0 <- tdiv(t0 << p0, w8);  w8 <- w8 | (t0 << m10_sh)
  # 6a) Single S1_3_s + zero-mul +-B[1] fix + EXACT sub31 in t2 (NO FP28!) [36 steps]:
  Dot(3, 0, t0, t2);  Dot(3, 1, t1, t2)
  t2 <- ShiftScale(t0 * (w8 >> m10_sh), p0 - s);  if s > 0: t1 <- t1 << s;  t1 <- t1 - t2  # S1_3_old in t1
  t2 <- (w9 & MASK36) >> 1
  if t1 > t2: t1 <- t1 - (w9 & MASK36);  for r=0..3: B[3][r] <- B[3][r] - B[1][r]
  else if t1 < -t2: t1 <- t1 + (w9 & MASK36);  for r=0..3: B[3][r] <- B[3][r] + B[1][r]
  t0 <- w9 & MASK36;  t2 <- tdiv(t1 << 24, t0);  t2 <- (t1 * t2) >> 24 # EXACT sub31 in t2!
  # 6b) q0_fix (|q0_fix| <= 2) preserving sub31 in t2 [23 steps]:
  Dot(3, 0, t0, t1);  t1 <- (w8 & r0m) >> 1
  if t0 >= 0: t1 <- t0 + t1 else: t1 <- t0 - t1
  t0 <- w8 & r0m;  t1 <- tdiv(t1, t0);  Shear1(3, 0, t1, t0)           # sub31 SAFE in t2!
  # 7) Early exit ||B[3]||^2 <= 4 [9 steps -> ST3_EARLY = 238]:
  Dot(3, 3, t1, t0);  if t1 <= 4: return B[3][0..3]
  # 8) Lovasz-3 & Lovasz-2 (proj1_3_s in t0, proj2_3_s in t1!) [<= 35 steps -> ST3_TO_P3 <= 272]:
  Dot(3, 0, t0, t1);  t0 <- t0 << p0;  t1 <- w8 & r0m;  t1 <- tdiv(t0, t1);  t0 <- t0 >> p0
  t0 <- -ShiftScale(t0 * t1, p0 - s)
  DotAdd(3, 3, s, t0, t1)                                              # proj1_3_s EXACT in t0!
  t1 <- t0 - t2                                                        # proj2_3_s EXACT in t1!
  FP28_DecodeHi(w9, t2);  t2 <- (t2 >> 4) * 5                          # (5/16) * R2_s
  if t1 >= t2: goto Phase3_Bm                                          # ST3_TO_P3 (272 steps)
  t2 <- ((w9 & MASK36) >> 5) * 11                                      # (11/32) * R1_s
  if t0 < t2:                                                          # ST3_CYCLE (300 steps, s3++, s2++)
    Cycle3Cols123(t2);  w8 <- w8 & r0m;  Dot(1, 1, w9, t2);  Dot(1, 0, t0, t2);  goto State1
  FP28_Round(t1, t2);  w9 <- (w9 & MASK36) | (t1 << 36)                # pack new R2_fp!
  SwapCols(2, 3, t2);  goto ST3_STEP1                                  # ST3_SWAP (322 steps, w8 ALREADY valid!)

  ST3_BIG_Q2:                                                          # Pass-2 handler (<= 223 steps total/hit!)
    execute Step 4 (q1, q0, Shear3), Step 5 (restore w8=(R0|mu10)), Step 6a up to +-B[1] fix (skipping sub31),
    and Step 6b (Dot(3,0,t0,t2); t1<-w8&r0m; RoundDiv(t0,t1,t2); Shear1(3,0,t0,t2)), then `goto ST3_STEP1`.
```

### 2.3 Phase 3 (`P3.1`–`P3.6`: Exact `D₄` Normalization, `Q15` `μ`, & Zero-Straddle 13-Register Two-Sweep 4D Enumeration)

```text
Phase3_Bm (Entry: w8=(R0|mu10), w9=(R1_s|R2_fp), k=4):
  # P3.1: Compute exact R3_s -> pack w8=(R0:36u | R3_fp:28u), w9=(R1_s:36u | R2_fp:28u) [<= 253 steps]:
  1) Execute ST3 Steps 1–2 -> S2_3_s in t0 (67 steps); FP28_DecodeHi(w9, t1) (= R2_s in t1; w8 is dead, t2 is free):
     if t1 >= (1 << 46): t2 <- t1 >> 15;  w8 <- tdiv(t0, t2);  t0 <- (t0 >> 15) * w8       # 5 steps, |prod| < 2^59.2 << 2^63!
     else:               t2 <- t0 << 15;  w8 <- tdiv(t2, t1);  t0 <- (t0 * w8) >> 15       # 5 steps, |prod| < 2^61 << 2^63!
     FP28_Round(t0, t2); w8 <- t0 << 36 (sub32_fp in w8[36..63]).
  2) Compute R0 (t0), g10 (t1), mu10_Q24 = tdiv(t1<<24, t0) -> pack in w8[0..25] (preserving sub32_fp!).
  3) Compute S1_3_s using (t0,t1,t2) -> sub31 in t0 -> add FP28_DecodeHi(w8) into t2 (= sub31 + sub32 SAFE in t2!).
  4) Compute R0 into w8[0..35] (`Dot(0,0,w8,t1)`), compute proj1_3_s using (t0,t1), t0 <- proj1_3_s - t2 (= R3_s >= 5),
     FP28_Round(t0, t1); w8 <- w8 | (t0 << 36).

  # P3.2: Norm30 product + 2 x ISqrt64 + ComputeRe -> zero-straddle t0 [<= 429 steps]:
  1) t2 <- 0 (E_acc). For each of (w8&MASK36)<<s, w9&MASK36, FP28_DecodeHi(w9), FP28_DecodeHi(w8) into t0:
     Norm30(t0, t2); multiply into M_acc in t1 (keeping t1 in [2^29, 2^30), adjusting E_acc in t2).
  2) t0 <- t1 << (26 + (t2 & 3)) (N1 in [2^55, 2^59)); t2 <- (t2 >> 2) - 21 (E_d in [-29..20]);
     save E_d in w8[0..35] (R3_fp SAFE in w8[36..63]!).
     ISqrt64(t0, t1, t2) -> S1 in t1 (< 2^30); t0 <- t1 << 29; ISqrt64(t0, t1, t2) -> S2 in t1 (< 2^30).
     Pack w8 <- (w8 & ~MASK36) | ((E_d + 32) << 30) | S2  [S2:30u@0 | (E_d+32):6u@30 | R3_fp:28u@36].
  3) Helper ComputeRe(t0): t1 <- 0; Norm30(t0, t1); t2 <- w8 & MASK30; t0 <- tdiv(t0 << 30, t2);
     t2 <- 17 + (((w8 >>> 30) & 63) - 32) - t1; t0 <- (t2 >= 0 ? t0 >> t2 : t0 << (-t2)).
  4) Literal r1e-first order (ZERO recomputation, ZERO bit-field overlap!):
     - t0 <- w9 & MASK36; ComputeRe(t0); w9 <- (w9 & ~MASK36) | t0        # w9[0..16]=r1e, w9[36..63]=R2_fp
     - Dot(0,0,t0,t1); if s>0: t0<-t0<<s; ComputeRe(t0); if t0 <= 32000: return B[0][0..3]  # FAST EXIT!
     - w9 <- w9 | (t0 << 17)                                              # w9[17..33]=r0e (34 <= 36!)
     - FP28_DecodeHi(w9, t0); ComputeRe(t0); w9 <- (w9 & MASK34) | (t0 << 34)  # w9[34..47]=r2e
     - FP28_DecodeHi(w8, t0); ComputeRe(t0)                               # t0 = r3e
     - t1 <- ((w9>>>17)&MASK17) | (((w9>>>34)&MASK14)<<17); t2 <- (w9&MASK17) | (t0<<17); t0 <- t1 | (t2<<32).
     # NOW t0 IS FROZEN: t0_lo=(r0e:17u@0 | r2e:14u@17 | sw1:1u@31), t0_hi=(r1e:17u@32 | r3e:12u@49).

  # P3.3: Compute all 6 mu_{ij}_Q15 (16s aligned!) in {w8, w9, t1, t2} [<= 298 steps]:
  # Safe Q15 rounded division RDivQ15Safe(num, den, tmp): if den >= 2^46: round(num / (den >> 15)); else: round((num<<15)/den).
  1) Dot(0, 0, w9, t2) (= R0 exact!). Compute m10_Q15, m20_Q15, m30_Q15 via round((Dot(i,0)<<15)/w9) -> w8[0..15, 16..31, 48..63].
  2) Compute R1_Q15 = (Dot(1,1)<<15) - m10_Q15*Dot(1,0) into w9.
     Compute S1_2_Q15 -> m21_Q15 via RDivQ15Safe -> pack w8[32..47]. (w8 now holds ALL 4 aligned 16s: m10|m20|m21|m30!)
     Compute S1_3_Q15 -> m31_Q15 via RDivQ15Safe -> w9 <- m31_Q15 & MASK16 (R1_Q15 now dead!).
  3) Compute R2_Q15 from exact R0 = Dot(0,0,t1,t2) and r2e/r0e (if R0>=2^20: (tdiv(R0<<10,r0e)*r2e)<<5; else: tdiv((R0*r2e)<<15,r0e)),
     FP28_Round(t1, t2) -> w9 <- w9 | (t1 << 36) (w9[0..15]=m31_Q15, w9[36..63]=R2_Q15_fp!).
  4) Compute alpha20_Q15 = m20 - ((m21*m10)>>15) in t2, S2_3_Q15 = (g32<<15) - alpha20*g30 - m21*g31 in t1,
     splitting m21_Q15 = ((m21>>2)<<2) + (m21&3) row-by-row using ONLY t2 (bit-exact, |m21>>2|<=4154 => fits int32!).
  5) Compute m32_Q15 = RDivQ15Safe(S2_3_Q15, R2_Q15) in Q15 using ONLY {t1, t2} via double FP28_DecodeHi (zero 3rd temp!):
     FP28_DecodeHi(w9, t2)                                             # t2 = R2_Q15 (both t1=S2_3_Q15 and t2=R2_Q15 carry Q15!)
     if t2 >= (1 << 46):                                               # shift denominator down by 15 -> result in Q15!
       t2 <- t2 >> 16;  if t1 >= 0: t1 <- t1 + t2 else: t1 <- t1 - t2
       FP28_DecodeHi(w9, t2);  t2 <- t2 >> 15;  t1 <- tdiv(t1, t2)     # round(S2_3_Q15 / (R2_Q15 >> 15))
     else:                                                             # shift numerator up by 15 -> result in Q15!
       t1 <- t1 << 15;  t2 <- t2 >> 1;  if t1 >= 0: t1 <- t1 + t2 else: t1 <- t1 - t2
       FP28_DecodeHi(w9, t2);  t1 <- tdiv(t1, t2)                      # round((S2_3_Q15 << 15) / R2_Q15)
     pack w9 <- (w9 & MASK16) | ((t1 & MASK16) << 16).                 # w9_lo = (m31_Q15:16s | m32_Q15:16s), w9_hi = 0

  # P3.6: Zero-Straddle 13-Register Two-Sweep 4D Enumeration (Half-Space Symmetry) [<= 6,516 steps]:
  # Register Map (ZERO 32-bit boundary straddling; t1_lo=(rem2:14u@0 | rem1:14u@14); t1_hi=32b scratch; t2=64b scratch!):
  #   w8_lo: m10:16s@[0..15] | m20:16s@[16..31]      w8_hi: m21:16s@[32..47] | m30:16s@[48..63]
  #   w9_lo: m31:16s@[0..15] | m32:16s@[16..31]      w9_hi: x3:4u@[32..35] | x2:6s@[36..41] | x1:6s@[42..47] | rem3:14u@[48..61] | sw2:1u@[62]
  #   t0_lo: r0e:17u@[0..16] | r2e:14u@[17..30] | sw1:1u@[31]     t0_hi: r1e:17u@[32..48] | r3e:12u@[49..60]
  w9_hi <- 0                                                           # x3 = 0
  loop_x3:                                                             # guaranteed hit on x3 <= 6 (N3 <= 6)
    t1_hi <- w9_hi & MASK4;  t2_lo <- (t0_hi >>> 17) & MASK12          # x3, r3e
    t2_hi <- t1_hi * t1_hi;  t2 <- (int64)t2_hi * t2_lo                # cost3 < R2_INT = 11,850
    t2_lo <- R2_INT - t2_lo;  w9_hi <- (w9_hi & ~(MASK14<<16)) | (t2_lo<<16);  w9_hi <- w9_hi & ~(1<<30)  # rem3, sw2=0
    loop_sw2:
      t1_hi <- w9_hi & MASK4
      if t1_hi == 0: t2_lo <- 0
      else: t2_lo <- (-(t1_hi * (w9_lo >> 16)) + 16384) >> 15;  if (w9_hi & (1<<30)) != 0: t2_lo <- t2_lo - 1
      w9_hi <- (w9_hi & ~(MASK6<<4)) | ((t2_lo & MASK6)<<4)            # pack x2
      loop_x2:
        t2_lo <- (((w9_hi<<22)>>26) << 15) + (w9_hi & MASK4) * (w9_lo >> 16)   # d2 (pure 32b in t1_hi,t2_lo,t2_hi)
        t2 <- ((int64)t2_lo * t2_lo) >> 15;  t1_hi <- (t0_lo >>> 17) & MASK14;  t2 <- (t2 * t1_hi) >> 15  # cost2
        t1_hi <- (w9_hi >>> 16) & MASK14;  if t2 >= (int64)t1_hi: break_x2
        t1_lo <- t1_hi - t2_lo;  t0_lo <- t0_lo & 0x7FFFFFFF           # rem2 in t1_lo[0..13], sw1=0
        loop_sw1:
          if (w9_hi & 0x3FF) == 0: t2_lo <- 1
          else:
            t2_lo <- (-((w9_hi&MASK4)*((w9_lo<<16)>>16) + ((w9_hi<<22)>>26)*((w8_hi<<16)>>16)) + 16384) >> 15
            if t0_lo < 0: t2_lo <- t2_lo - 1                           # sw1 = sign bit of t0_lo!
          w9_hi <- (w9_hi & ~(MASK6<<10)) | ((t2_lo & MASK6)<<10)      # pack x1
          loop_x1:                                                     # t1_lo=(rem2|rem1) untouched by 64b ops!
            # d1 = (x1<<15) + x2*m21 + x3*m31 (pure 32b ops in t1_hi, t2_lo, t2_hi -> d1 in t2_lo)
            t2 <- ((int64)t2_lo * t2_lo) >> 15;  t1_hi <- t0_hi & MASK17;  t2 <- (t2 * t1_hi) >> 15  # cost1
            t1_hi <- t1_lo & MASK14;  if t2 >= (int64)t1_hi: break_x1
            t1_hi <- t1_hi - t2_lo;  t1_lo <- (t1_lo & MASK14) | (t1_hi << 14)  # pack rem1 in t1_lo[14..27]
            # s0 = x3*m30 + x2*m20 + x1*m10 -> x0 = (-s0+16384)>>15 -> d0 = (x0<<15)+s0 (pure 32b!)
            t2 <- ((int64)t2_lo * t2_lo) >> 15;  t1_hi <- t0_lo & MASK17;  t2 <- (t2 * t1_hi) >> 15  # cost0
            t1_hi <- (t1_lo >>> 14) & MASK14
            if t2 < (int64)t1_hi:                                      # HIT!
              recompute x0 into t0_lo (17 steps); reconstruct v = sum x_i B[i] (32 steps); return v
            step x1 (+1 if t0_lo >= 0 else -1) in w9_hi[10..15]
          if (w9_hi & 0x3FF) == 0 or t0_lo < 0: break_sw1 else: t0_lo <- t0_lo | (1<<31)
        step x2 (+1 if (w9_hi&(1<<30))==0 else -1) in w9_hi[4..9]
      if (w9_hi & MASK4) == 0 or (w9_hi & (1<<30)) != 0: break_sw2 else: w9_hi <- w9_hi | (1<<30)
    w9_hi <- w9_hi + 1                                                 # x3 += 1 (<= 7 < 15, no carry into bit 4!)
```

---

## 3. Universal Deterministic Correctness (`γ = 2`, `Pr = 1`), Fixed-Point Precision Closure & Overflow Proofs

Fix any eligible full-rank integer basis `B_in ∈ ℤ^{k×k}` (`1 ≤ k ≤ p ≤ 4`, `d = |det B_in| ≥ 1`, `|B_in[i, j]| ≤ M = 131,071`). Let `b₀, …, b_{k−1}` be the current working basis columns and `b₀*, …, b_{k−1}*` their exact Gram–Schmidt orthogonalization (`r_j = ‖b_j*‖₂² > 0`, `μ_{i,j} = ⟨b_i, b_j*⟩ / r_j`, `∏_{j=0}^{k−1} r_j = d²`).

### 3.1 Lattice Membership, Nonzeroness & Exact Unimodularity
All Phase 2 operations are integer column shears and unimodular column permutations (`SwapCols`, `Cycle3Cols123`), preserving `L = B_in ℤ^k` and full rank unconditionally. Every Phase 1/2 return outputs a basis column `B[c] ∈ L \ {0}`. In `P3.6`, half-space symmetry restricts `(x₃, x₂, x₁)` to `x₃ ≥ 1`, or `x₃ = 0 ∧ x₂ ≥ 1`, or `x₃ = x₂ = 0 ∧ x₁ ≥ 1`, so `(x₀, x₁, x₂, x₃) ∈ ℤ⁴ \ {0}` and `v = ∑ x_i B[i] ∈ L \ {0}` unconditionally by full rank.

### 3.2 Phase 2 Fixed-Point Error Closure (`η = 0.507`), Monotone-`R_max` Pass-2 Bound (`≤ 2`), & `k ∈ {1, 2, 3}` Guarantees
- **Norm monotonicity (`r_j ≤ 4M²`):** Size reductions preserve `r_j`; any swap `(j−1, j)` yields `r_{j−1}^{new} < r_{j−1}` and `r_j^{new} ≤ r_{j−1} ≤ 4M²`. With `η = 0.507`, every size-reduced column satisfies `‖B[c]‖₂ ≤ √(1 + 3 η²) · 2M ≤ 350,000`.
- **`State 1` Exact 2D Gauss (`c₁ = 3/4`):** Exact 64-bit integer arithmetic (`|q| ≤ 2M/√5 < 118,000`). Upon `w9 ≥ w8`, `|g₁₀| ≤ R₀/2`, `R₀ ≥ 5`, and `r₁ ≥ (3/4) R₀ ≥ 3.75`, so `R₀ ≤ (4/3) r₁` across all four bands:
  - `B0`: `r₁ > 2²²`, `R₀ < 2³⁶`, `R1_s < 2³⁶`, `|err(R1_s)| / R1_s ≤ (2/3) 2⁻²⁵ + 2⁻²² = 2.58 × 10⁻⁷`.
  - `B1` (`s=11, p0=28`): `R₀ < 2²³`, `2²⁷ < R1_s ≤ 2³³`, `|err(R1_s)| / R1_s ≤ 7.5 × 10⁻⁹`.
  - `B2` (`s=18, p0=30`): `R₀ < 2¹⁷`, `2²⁸ < R1_s ≤ 2³⁴`, `|err(R1_s)| / R1_s ≤ 3.8 × 10⁻⁹`.
  - `B3` (`s=25, p0=31`): `R₀ < 2¹¹`, `2²⁶.⁹ < R1_s ≤ 2³⁵`, `|err(R1_s)| / R1_s ≤ 8.3 × 10⁻⁹`.
- **`Reduce01` & `State 2` (`|μ_{c,1}| ≤ 0.5016`, `|μ_{c,0}| ≤ 0.5001`, `|err_lov2| ≤ 2.6 × 10⁻⁷ ≪ 2⁻¹⁰`):**
  With `‖B[c]‖₂ ≤ 350,000` and `R₀ ≤ (4/3) r₁`, `|err(S1_c_s) / R1_s| ≤ 9.72 × 10⁻⁵` (worst in `B3`) and `|q₁| · |err(R1_s)/R1_s| ≤ 180,785 · 8.3 × 10⁻⁹ = 1.5 × 10⁻³`, proving `|μ_{c,1}| ≤ 0.5016` and `|μ_{c,0}| ≤ 0.5001`. At Lovász-2, `|err(proj1_2_s)| / R1_s ≤ 2.58 × 10⁻⁷ ≪ ε_lov = 2⁻¹⁰`, so on `ST2_ADV`, `r₂ ≥ c₂ r₁` with **`c₂ = 11/32 − 2⁻¹⁰ − 0.507² = 0.085724`** and `r₂ ≥ 0.32146`. Because `proj1_2_s` stays **exact** in `t2` (no intermediate `FP28` round!), `R2_s = proj1_2_s − sub21` undergoes only a single `FP28` round (exact tight relative error `≤ 2⁻²² = 2.384 × 10⁻⁷` at `m = 2²¹`):
  - **`B0`:** `|err(R2_fp)| / r₂ ≤ (2.58 × 10⁻⁷ + 5.95 × 10⁻⁷) / c₂ + 2⁻²² = 1.019 × 10⁻⁵`.
  - **`B1..B3`:** `|err(R2_fp)| / r₂ ≤ (1.1 × 10⁻⁸ + 6.0 × 10⁻⁸) / c₂ + 2⁻²² = 1.067 × 10⁻⁶`.
- **`State 3` (`|μ₃₂'| < η = 0.507`), Merged `±B[1]` / `±q0_fix B[0]`, & Monotone-`R_max` Pass-2 Cap (`≤ 2` Global Hits):**
  With `B[3]` reduced against `(B[0], B[1])` (`|g₃₀| ≤ 0.668 r₁`, `|g₃₁| ≤ 1.007 r₁`), `|err(S2_3_s / r₂)| ≤ 3.0 × 10⁻⁵`.
  - **Normal path (`|q₂| ≤ 1,024`):**
    - `B0`: `r₂ ≥ c₂ · 2²² = 359,553 ⇒ |q₂| ≤ 350,000 / √359,553 = 583.7`, so `583.7 · 1.019 × 10⁻⁵ + 3 × 10⁻⁵ = 0.00598 ⇒` **`|μ₃₂'| ≤ 0.50598 < 0.507 = η`!**
    - `B1..B3`: `1,024 · 1.067 × 10⁻⁶ + 3 × 10⁻⁵ = 0.00112 ⇒` **`|μ₃₂'| ≤ 0.50112 < 0.507 = η`!**
  - **Big-`q₂` path (`|q₂| > 1,024`, `ST3_BIG_Q2`):** On Pass 1 (`|q₂| ≤ 350,000 / √0.32146 = 617,315 < 2²⁰`), `|q₂| · 1.067 × 10⁻⁶ ≤ 0.659 ⇒ |μ₃₂'| ≤ 1.159` (`|q₂^{(2)}| ≤ 2 ≤ 1,024` on Pass 2!). In Step 4, `|q₂ · err(mu21_Q24)| ≤ 617,315 · 2⁻²³ = 0.0736 ⇒ |μ₃₁'| ≤ 0.502 + 0.500 + 0.074 = 1.076 < 1.500`, proving **`|q₁_fix| ≤ 1`** (zero-multiply `±B[1]` restores `|μ₃₁'| ≤ 0.502`), and `|μ₃₀_mid| ≤ 1.87 < 2.500`, proving **`|q₀_fix| ≤ 2`** (Step 6b restores `|μ₃₀'| ≤ 0.501`). Looping back to `ST3_STEP1` closes `|μ₃₂''| ≤ 0.5001 < 0.507`.
  - **Global cap `≤ 2` on `ST3_BIG_Q2` hits:** Including post-swap `‖B[3]_pre‖₂² ≤ (1 + 2 η²) · 4M² = 1.5141 · 4M²`, Hit 1 forces `R₂^{(1)} ≤ 1.5141 · 4M² / 1,024.5² = 99,130`. If Hit 1 swaps (via `ST3_SWAP` or `ST3_CYCLE`), `R_max(t₁⁺) ≤ R₂^{(1)} / (c₁ c₂) = 15.554 R₂^{(1)}`, so every later `B[3]_pre` satisfies `‖B[3]_pre‖₂² ≤ 1.5141 · 15.554 R₂^{(m)} = 23.550 R₂^{(m)}`, forcing `R₂^{(m+1)} ≤ 23.550 R₂^{(m)} / 1,024.5² = R₂^{(m)} / 44,569`. Hence `R₂^{(2)} ≤ 99,130 / 44,569 = 2.224`, and a 3rd hit would require `R₂^{(3)} ≤ 2.224 / 44,569 = 4.99 × 10⁻⁵ < 0.3215 = r₂_min` — **impossible!** Thus at most **2** `ST3_BIG_Q2` hits occur globally.
  - **Lovász-3 & `Cycle3Cols123`:** `|err_lov3| ≤ 10⁻⁵ ≪ 2⁻¹⁰`, so on `ST3_TO_P3`, `r₃ ≥ c₃ r₂` with **`c₃ = 5/16 − 2⁻¹⁰ − 0.507² = 0.054474`**, `r₃ ≥ 0.01751`, and `R3_s ≥ 19,586 > 2¹⁴` across all four bands (`Norm30` never underflows). On `ST3_SWAP`, `proj2_3_s ≥ (11/32 − 0.507²) R1_s > 0.086 R1_s > 0`.
- **Lower dimensions `k ∈ {1, 2, 3}`:** `k = 1`: `‖b₀‖₂ = d < 2d`. `k = 2`: `‖b₀‖₂ / d^{1/2} ≤ (4/3)^{1/4} = 1.0746 < 2`. `k = 3`: `‖b₀‖₂ / d^{1/3} ≤ ((4/3)² / 0.085724)^{1/6} = 1.6577 < 2`. Early exit (`‖B[c]‖₂² ≤ 4`): `‖B[c]‖₂ ≤ 2 ≤ 2 d^{1/k}`.

### 3.3 Phase 3 Fixed-Point Error Closure (`Q15` `μ`), Completeness, Soundness & 4-Vertex Node Bounds
- **`P3.1` & `P3.2` (`r₀e..r₃e`):** `|err(R3_s)| / r₃ ≤ (6.5 × 10⁻⁵ + 6 × 10⁻⁶ + 1.6 × 10⁻⁵ + 2.4 × 10⁻⁷ · 3.3) / c₃ + 2⁻²² = 0.00162`. `Norm30` + `2 × ISqrt64` gives `|err(D₄)| / D₄ ≤ (1/4)(0.00162 + 1.02 × 10⁻⁵) + 10⁻⁶ = 0.000409`. Including `−1` floor truncation on `r_j_e`, `r_j_e / (8192 r_j / D₄) ∈ [1 − e_j⁻, 1 + e_j⁺]` with `e⁻ = (0.00045, 0.00046, 0.00095, 0.00605)` and `e⁺ = (0.00042, 0.00042, 0.00043, 0.00205)`.
- **Fast exit (`r0e ≤ 32,000`):** Proves `r₀ / D₄ ≤ (32,000/8,192)/0.99955 = 3.9080 < 4.0 ⇒ ‖b₀‖₂ / d^{1/4} ≤ 1.9769 < 2.0`. Non-fast-exit (`r0e ≥ 32,001`) proves `r₀ / D₄ ≥ (32,001/8,192)/1.00042 = 3.9047 > 3.9045`.
- **`P3.3` (`Q15` `μ` errors):** Using exact `R0`, exact `R1_Q15`, bit-exact 2-part `m21_Q15` split, and exact `D₄` cancellation in `R2_Q15 = R0 · r2e / r0e` (`rel err ≤ 5.5 × 10⁻⁴`):
  - `|err(m10)|, |err(m20)|, |err(m30)| ≤ 2⁻¹⁶ = 1.53 × 10⁻⁵`;
  - `|err(m21)|, |err(m31)| ≤ 0.674 · 2⁻¹⁶ + 2⁻¹⁶ = 2.56 × 10⁻⁵`;
  - `|err(alpha20)| ≤ 6.7 × 10⁻⁵`;
  - `|err(m32)| ≤ (0.674/c₂) · 6.7 × 10⁻⁵ + (1.007/c₂) · 2.56 × 10⁻⁵ + 0.507 · 5.5 × 10⁻⁴ + 2⁻¹⁶ = 1.12 × 10⁻³`.
- **Completeness (`R2_INT = 11,850`) & Soundness (`‖v‖₂ / d^{1/4} ≤ 1.215 ≪ 2.0`):**
  For the 4D Hermite shortest vector `v*` (`‖v*‖₂² / D₄ ≤ √2 = 1.41421`, `|x₃*| ≤ 6, |x₂*| ≤ 6, |x₁*| ≤ 8`), coordinate drifts `(|Δd₀|, |Δd₁|, |Δd₂|) ≤ (0.00031, 0.00031, 0.00673)` give weighted drift `‖Δd‖_r ≤ 0.00776`, bounding the computed cost of `v*` by `8192 · (2^{1/4} + 0.00776)² · 1.00205 = 11,760.1 < 11,850 = R2_INT` (**`+89.9` margin**), guaranteeing detection on `x₃ ≤ 6`. Conversely, `>> 15` floor truncation underestimates by at most `22` units, so any hit (`cost < 11,850`) satisfies true `‖v‖₂ / d^{1/4} ≤ √(11,872 / (8192 · 0.99395)) + 0.00776 = 1.2152 ≪ 2.0`.
- **Closed-form shift-invariant half-space enumeration node bounds (`N₃ ≤ 6, N₂ ≤ 25, N₁ ≤ 43`):**
  Let `R²_eff = 11,872 / 8,192 = 1.44922` (the maximum true `D₄`-normalized squared norm of any node passing `cost < 11,850` including the `≤ 22`-unit floor-truncation underestimate), and let `r̃_j = (1 − e_j⁻) r_j / D₄` (`j ∈ {0, 1, 2, 3}`) be the conservative lower bound on `r_j_e / 8,192`. By `r₀ r₁ r₂ r₃ = D₄⁴`, `r₀/D₄ ≥ U₀ = 3.9045`, and Lovász inequalities `r_j ≥ c_j r_{j−1}`, the nonnegative log-excess coordinates `y_j = ln(r_j / (c_j r_{j−1})) ≥ 0` (`j = 1, 2, 3`) satisfy `r₀/D₄ = (c₁³ c₂² c₃)^{−1/4} exp(−(3y₁ + 2y₂ + y₃)/4) ≥ U₀`, defining the compact 3-simplex:
  $$\Delta := \left\{(y_1, y_2, y_3) \in \mathbb{R}_{\ge 0}^3 : 3 y_1 + 2 y_2 + y_3 \le S_{\max} := 3\ln\frac{1}{c_1} + 2\ln\frac{1}{c_2} + \ln\frac{1}{c_3} - 4\ln U_0 = 3.23779\right\}.$$
  On the half-space enumeration tree (`{x₃ > 0} ∪ {x₃ = 0, x₂ > 0} ∪ {x₃ = x₂ = 0, x₁ > 0}`), we derive explicit, shift-invariant (valid for **all** centers `c₂(x₃), c₁(x₃, x₂)`) closed-form upper bounds `F₃, F₂, F₁`:
  1. **Depth-3 count `N₃` (live `x₃ ≥ 1`):** Every live `x₃ ≥ 1` obeys `r̃₃ x₃² < R²_eff`, so **`N₃ ≤ ⌊√(R²_eff / r̃₃)⌋ ≤ F₃(r̃) := √(R²_eff / r̃₃)`**.
  2. **Depth-2 count `N₂` (live `(x₃, x₂) ≠ (0, 0)`):** At `x₃ = 0`, half-space symmetry restricts to `x₂ ≥ 1` (`≤ √(R²_eff / r̃₂)` integers). For each `x₃ ∈ {1, …, N₃}`, the remaining budget `R'(x₃) = R²_eff − r̃₃ x₃²` admits an open interval of `x₂` of width `2√(R'(x₃)/r̃₂)`, containing at most `1 + 2√(R'(x₃)/r̃₂)` integers regardless of center shift `c₂(x₃)`. Since `√(R²_eff − r̃₃ t²)` is strictly decreasing on `[0, √(R²_eff/r̃₃)]`, its right-endpoint Riemann sum obeys `∑_{k=1}^{N₃} √(R²_eff − r̃₃ k²) ≤ ∫_0^{√(R²_eff/r̃₃)} √(R²_eff − r̃₃ t²) dt = (π/4) R²_eff / √r̃₃`, yielding:
     $$N_2 \le F_2(\tilde r) := \sqrt{\frac{R_{\mathrm{eff}}^2}{\tilde r_2}} + \sqrt{\frac{R_{\mathrm{eff}}^2}{\tilde r_3}} + \frac{\pi}{2}\frac{R_{\mathrm{eff}}^2}{\sqrt{\tilde r_2 \tilde r_3}}.$$
  3. **Depth-1 count `N₁` (live `(x₃, x₂, x₁) ≠ (0, 0, 0)`):** At `(x₃, x₂) = (0, 0)`, half-space symmetry gives `x₁ ≥ 1` (`≤ √(R²_eff / r̃₁)`). At `x₃ = 0, x₂ ≥ 1`, each `x₂` has `≤ 1 + 2√((R²_eff − r̃₂ x₂²)/r̃₁)` integers `x₁`, summing via the same quarter-ellipse integral to `≤ √(R²_eff/r̃₂) + (π/2) R²_eff / √(r̃₁ r̃₂)`. For each `x₃ ≥ 1`, summing `1 + 2√((R'(x₃) − r̃₂(x₂+c₂)²)/r̃₁)` over all live `x₂` contributes `1` per live `(x₃, x₂)` (which together with `√(R²_eff/r̃₂)` from `x₃=0` is at most `N₂ ≤ F₂(r̃)`), plus at most `2√(R'(x₃)/r̃₁)` from the closest `x₂` to `−c₂` plus the symmetric decreasing Riemann integral `∫_{−√(R'/r̃₂)}^{√(R'/r̃₂)} 2√((R' − r̃₂ u²)/r̃₁) du = π R'(x₃) / √(r̃₁ r̃₂)` from all remaining `x₂`. Summing both decreasing functions over `x₃ = 1..N₃` via `∑_{k=1}^{N₃} √(R²_eff − r̃₃ k²) ≤ (π/4) R²_eff / √r̃₃` and `∑_{k=1}^{N₃} (R²_eff − r̃₃ k²) ≤ ∫_0^{√(R²_eff/r̃₃)} (R²_eff − r̃₃ t²) dt = (2/3) (R²_eff)^{3/2} / √r̃₃` gives:
     $$N_1 \le F_1(\tilde r) := \frac{2\pi}{3}\frac{(R_{\mathrm{eff}}^2)^{3/2}}{\sqrt{\tilde r_1 \tilde r_2 \tilde r_3}} + \frac{\pi}{2} R_{\mathrm{eff}}^2\!\left(\frac{1}{\sqrt{\tilde r_1 \tilde r_3}} + \frac{1}{\sqrt{\tilde r_1 \tilde r_2}}\right) + \sqrt{\frac{R_{\mathrm{eff}}^2}{\tilde r_1}} + F_2(\tilde r).$$
  4. **Convexity & exact 4-vertex evaluation:** Because `ln r̃_j` is affine in `(y₁, y₂, y₃)`, every term of `F₃, F₂, F₁` has the form `C · exp(a · y)` with `C > 0`. Its Hessian `C · exp(a · y) a a^T ⪰ 0` is positive semidefinite everywhere, so `F₃, F₂, F₁` are **convex** on the compact 3-simplex `Δ` and therefore attain their global maxima at one of its 4 extreme vertices:
     - **`V0` (`y = (0, 0, 0)`):** `r̃ = (8.768, 6.576, 0.5635, 0.03054)` ⇒ `(F₃, F₂, F₁) = (6.89, 25.85, 43.44)` (**global maximum!**)
     - **`V1` (`y = (S_max/3, 0, 0)`):** `r̃ = (3.903, 8.613, 0.7380, 0.03999)` ⇒ `(F₃, F₂, F₁) = (6.02, 20.67, 33.11)`
     - **`V2` (`y = (0, S_max/2, 0)`):** `r̃ = (3.903, 2.927, 1.2659, 0.06861)` ⇒ `(F₃, F₂, F₁) = (4.60, 13.39, 27.60)`
     - **`V3` (`y = (0, 0, S_max)`):** `r̃ = (3.903, 2.927, 0.2508, 0.34629)` ⇒ `(F₃, F₂, F₁) = (2.05, 12.17, 25.04)`
     Taking integer floors proves **`N₃ ≤ 6`**, **`N₂ ≤ 25`**, and **`N₁ ≤ 43`** unconditionally!

### 3.4 Bit-Width & Overflow Closure
- `B[0..3][0..3]` (`int32`): all active columns `≤ 350,000` (transiently `≤ 575,000` after `ST3_BIG_Q2`), `≪ 2³¹`.
- Band `w8`/`w9` packing: `R1_s < 2³⁶` across all 4 bands, so `w9 = (R1_s:36u | R2_fp:28u)` is exact; `w8 = (R0 | mu10)` fits in `36 + 27 = 63 ≤ 64` (`B0`) and `23 + 32 = 55 ≤ 64` (`B1..B3`).
- `P3.2` `ISqrt64`: `E_acc ∈ [-29..163] ⇒ E_d = (E_acc >> 2) − 21 ∈ [-29..19] ⇒ E_d + 32 ∈ [3..51] < 64` (`6u` in `w8[30..35]`); `N₁ ∈ [2⁵⁵, 2⁵⁹)`, `N₂ ∈ [2⁵⁶.⁵, 2⁵⁸.⁵)`, `S₁, S₂ < 2³⁰` (`30u` in `w8[0..29]`).
- `P3.3` `m21_Q15` 2-part split: `|m21_Q15 >> 2| ≤ 4,154` and `|B[1][r]| ≤ 262,142 ⇒ |prod| ≤ 1.09 × 10⁹ < 2³¹` (`int32` exact!). `RDivQ15Safe` guards `den ≥ 2⁴⁶` so `num << 15` is always `< 2⁶¹ < 2⁶³`.
- `P3.6` zero-straddle fields: `r0e ≤ 73,000 < 2¹⁷`, `r1e ≤ 71,000 < 2¹⁷`, `r2e ≤ 10,800 < 2¹⁴`, `r3e ≤ 3,000 < 2¹²`, `x₃ ≤ 6 < 16` (`4u`, `x3+1` never carries into bit 4), `|x₂| ≤ 10 < 32` (`6s`), `|x₁| ≤ 17 < 32` (`6s`), `rem₃, rem₂, rem₁ < 11,850 < 16,384` (`14u`), `|d_j| < 2²⁰ ≪ 2³¹` (`int32` exact!), `d_j² < 2⁴⁰ ≪ 2⁶³`. Zero `int32`/`int64` overflow anywhere.

---

## 4. Exact Worst-Case Work (`W = 40,600`) and Space (`S = 832` Bits) Ledgers

### 4.1 Swap Caps & Exact 4-Sink Kirchhoff Worst-Case Step Count (`40,324 ≤ W = 40,600`)
- **Swap caps (`k = 4`):**
  - `State 1` Gauss–Lagrange theorem (every non-terminal swap drops `R₀` by `< 1/3`): `s₁_big ≤ ⌊log₃(4M²/5)⌋ = 21`, `s₁_small ≤ 1 + s₂`.
  - `State 2` (`D₂ = r₀ r₁ ≥ 18.75`, drop `≤ 11/32 + 2⁻¹⁰`): **`s₂ = 44`** (`45` on `ST1_EARLY`).
  - `State 3` (`D₃ = r₀ r₁ r₂ ≥ 5 · 3.75 · 0.32146 = 6.0274`, drop `≤ 5/16 + 2⁻¹⁰`): **`s₃ = 62`** (`63` on `ST1_EARLY`/`ST2_EARLY`).
- **Static worst-case per-state step counts (`k = 4`, with literal 5-op/row `Shear2_Packed_t0 = 20` and 13-op/row `Shear3_Packed_t0 = 52`):**
  `INIT = 46`, `ST1_EARLY = 23`, `ST1_SWAP = 33`, `ST1_DONE = 41`, `ST2_EARLY = 66`, `ST2_SWAP = 105`, `ST2_ADV = 201`, `ST3_EARLY = 238`, `ST3_TO_P3 = 272`, `ST3_CYCLE = 300`, `ST3_SWAP = 322`, `ST3_BIG_Q2 (Pass-2) = 223`.
- **Kirchhoff flow (`Δ_b = (201 + 300) − (105 + 322) = +74 > 0 ⇒ s₂_b = s₂, s₂_a = 0, s₃_a = s₃ − s₂`):**
  - **Sink 1 (`ST3_TO_P3`, dominant):**
    - Phase 2: `46 + 45·41 + 66·33 + 45·201 + 44·300 + 18·322 + 272 =` **`32,382`** steps.
    - Pass-2 (`≤ 2` global hits): `2 × 223 =` **`446`** steps.
    - Phase 3 Setup (`P3.1 = 253`, `P3.2 = 429`, `P3.3 = 298`): **`980`** steps.
    - Phase 3 Loop (`P3.6`, literal recount INCLUDING all `c1`/`c2` recomputations on `sw = 1` AND all loop back-edges, with `N₃ = 6, N₂ = 25, N₁ = 43`):
      `1` (`init`) + `(1+N₃)·15` (`x₃` outer) + `(1+2N₃)·(20+16)` (`sw₂` headers + `x₂` breaks) + `(1+N₂)·(16+12)` (`x₂` live) + `(1+2N₂)·(27+22)` (`sw₁` headers + `x₁` breaks) + `N₁·(22+40)` (`x₁` live) + `49` (`hit x₀ + 4-row recon`) = `1 + 105 + 468 + 728 + 2,499 + 2,666 + 49 =` **`6,516`** steps.
    - **Exact Global Worst-Case Sum:** `32,382 + 446 + 980 + 6,516 =` **`40,324 ≤ W = 40,600`** (`+276` steps headroom — holding even if an extra `+1` step per Phase-2 loop back-edge (`+173` steps → `40,497 ≤ 40,600`) is conservatively charged!).
  - **Early-exit sinks (with `+1` final pre-exit swap + `2` Pass-2 hits):** `ST1_EARLY ≤ 32,912`, `ST2_EARLY ≤ 32,743`, `ST3_EARLY ≤ 32,794` — all strictly `≪ 40,324 ≤ 40,600`.
  - **Lower dimensions:** `k = 1`: `7` steps; `k = 2`: `≤ 950` steps; `k = 3`: `≤ 9,600` steps.

### 4.2 Worst-Case Working Space (`S = 832` Bits Exact)
Only the thirteen 64-bit signed registers `w0..w7, w8, w9, t0, t1, t2` (`13 × 64 = 832` bits) exist across the entire execution, including the returned `k × 32 ≤ 128`-bit output vector. All `B_in` accesses are read-only, all small-`k` loops and band labels are statically unrolled, and zero hidden temporaries are used. Thus `S = 832` bits holds unconditionally through cutoff `n = 4`.
