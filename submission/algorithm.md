# BabaiBlichfeldt_G131k: 320-Bit Zero-Swap `R₁/R₂`-Skip Original-Frame 3D Blichfeldt Torus Reduction for Cutoff 4 (`γ = 131,072`)

This submission certifies the Hermite-SVP tuple **`(n, W, S, γ) = (4, 1300, 320, 131072/1)`** through cutoff `n = 4` (and therefore also covers cutoff `2`).

The algorithm **`BabaiBlichfeldt_G131k`** is **100% deterministic** (success probability `1 ≥ 99/100`), keeps the input basis `B_in` **strictly read-only** (zero modified basis storage, zero Gram cache, zero column swaps), and executes entirely inside **`5` signed 64-bit registers (`r0..r4` = `320` bits total, including the returned output vector `v[0..k-1]`)** within **`1,254 ≤ W = 1,300` elementary word-sized steps** on every eligible basis through cutoff `4`.

Its speed and 320-bit footprint come from four combined mechanisms:
1. **Direct `R₁ / R₂` threshold skipping:** Rather than running the `j = 1` and `j = 2` searches sequentially before `j = 3`, the algorithm computes `R₁` and `R₂` to `≤ 3` and `≤ 124` units of accuracy first (via 3-stage `Q40` division `DivQ40` and single-temp `SubMulQ40`) and branches directly into **at most one** Babai–Blichfeldt search dimension (`j = 1`, `j = 2`, or `j = 3`).
2. **First-hit termination without computing `R₃`:** In the 3D Blichfeldt search (`s₃ = 1..18`), any first ball hit (`d₂² + d₁² + d₀² ≤ 0.4815²`) either satisfies `‖v‖₂² ≤ 2³⁴` (returned immediately) or violates it, which immediately proves `r₃ > 2.38 × 10⁶` and `|det B_in| > 8.6 × 10¹⁶ ≫ 16`—justifying immediate return of `b₀` after **at most one** reconstruction.
3. **Zero-conflict `sext20` modular fractional test in `loop_s3`:** Inside `loop_s3`, `d₀` is computed modulo `2²⁰` using centered `u₁₀_f = sext20(u₁₀)` inside the two 32-bit halves `(r4_lo, r4_hi)` with `|q₁ · u₁₀_f| ≤ 1.57 × 10⁹ < 2³¹`, deferring the full 64-bit integer `q₀` to the single reconstruction outside the loop.
4. **Compact bit-packed 320-bit register file (`5 × int64`):** Every live coefficient, packed Gram–Schmidt field, loop counter `s₃`, and returned vector `v[0..k-1]` (`4 × int32 = 128` bits in `r0, r1`) fits strictly inside `r0..r4` with zero spill registers.

---

## 1. Input Domain, Cost Model, and Working Space (`S = 320` Bits)

For cutoff `n = 4`, every eligible basis `B_in ∈ ℤ^{k×k}` satisfies `1 ≤ k ≤ p ≤ 4`, `d = |det(B_in)| ≥ 1`, and `|B_in[r, c]| ≤ M = 131,071 = 2¹⁷ − 1`. Let `b_c = B_in[:, c]` denote column `c`, and define:

```
M          = 131,071
G          = 131,072 = 2^17
G2         = G^2 = 2^34 = 17,179,869,184       (squared-norm target)
B2, B3, B4 = 2*M^2, 3*M^2, 4*M^2               (B4 = 68,718,428,164 < 2^36)
R1_TH      = 2,380,000,000                     (k=4 skip threshold for j=1)
R2_TH      = 77,000,000                        (k=4 skip threshold for j=2)
Q2_K3      = 6,   RHO2_K3_SQ = 3,865,470       (floor((0.480 * 4096)^2))
Q2_K4      = 7,   RHO2_K4_SQ = 3,262,849       (floor((0.441 * 4096)^2))
Q3_K4      = 18,  RHO3_K4_SQ = 3,889,667       (floor((0.4815 * 4096)^2))
HALF18     = 2^17, HALF19 = 2^18, HALF20 = 2^19
```

### Cost Model
Under `rules.md`, each elementary operation on word-sized integers counts as **1 step**:
- `load` from read-only `B_in` into a register half: `1` step,
- integer arithmetic/bitwise/move (`add`, `sub`, `neg`, `mul`, `smull`, `tdiv`, `shl`, `sar`, `and`, `or`, `mov`): `1` step each (arithmetic right-shift `sar` performs floor division by `2^s`; `tdiv` performs truncating integer division toward zero; native signed 32-bit halves `rX_lo, rX_hi` widen into 64-bit ALU ops at 0 extra steps, whereas arbitrary signed bitfield extractions `sext_b` charge explicit `shl` + `sar` shift steps, `1` step if top-aligned, `2` steps otherwise),
- `cmp` (`1` step) and conditional branch `br` (`1` step) are counted separately (`2` steps per conditional branch), plus `1` step for an unconditional `jmp`/`goto`,
- `return`: `1` step.

All helpers (`Dot`, `DotAdd`, `RoundDiv`, `DivQ40`, `SubMulQ40`) are statically inlined (zero call-stack space), and the algorithm dispatches once at entry into `k`-specialized unrolled code paths (`main_k4`, `main_k3`, `main_k2`, `k = 1`) so fixed-count loops over `row = 0..k-1` incur zero loop-counter or branch overhead.

### Static Working Memory (`S = 320` Bits)
- **`r0, r1, r2, r3, r4`**: `5` signed 64-bit registers (`5 × 64 = 320` bits total). Each register is also addressable as two native signed 32-bit halves `rX_lo` (bits `0..31`) and `rX_hi` (bits `32..63`).
- **Output representation:** Every returned vector `v[0..k-1]` satisfies `|v[row]| ≤ G = 131,072 < 2¹⁸`, fitting strictly in signed `int32`, and is returned directly in `r0_lo, r0_hi, r1_lo, r1_hi` (`k ≤ 4` halves inside `r0, r1`; zero separate output allocation).
- **Peak working space at every instruction:** **`S = 320` bits**.

---

## 2. Concrete Algorithm (`BabaiBlichfeldt_G131k`)

### 2.1 Inlined 320-Bit Primitives

```
Helper Dot(c1, c2, dst, tmp):          # dst <- <b_{c1}, b_{c2}>, clobbers tmp
  # Unrolled for row = 0..k-1; on row 0 product writes directly to dst (no add).
  # If c1 == c2: load B_in[row, c1] into tmp_lo [1], smull(tmp_lo, tmp_lo) [1], add [1 for row>=1].
  #   Cost: 3k - 1 steps (k=4: 11, k=3: 8, k=2: 5).
  # If c1 != c2: load into tmp_lo [1] and tmp_hi [1], smull(tmp_lo, tmp_hi) [1], add [1 for row>=1].
  #   Cost: 4k - 1 steps (k=4: 15, k=3: 11, k=2: 7).

Helper DotAdd(c1, c2, acc, tmp):       # acc <- acc + <b_{c1}, b_{c2}>, clobbers tmp
  for row = 0 .. k-1:                  # unrolled per k
    tmp_lo <- B_in[row, c1]            # [1]
    tmp_hi <- B_in[row, c2]            # [1]
    tmp    <- smull(tmp_lo, tmp_hi)    # [1]
    acc    <- acc + tmp                # [1]
  # Cost: 4k steps (k=4: 16, k=3: 12).

Helper RoundDiv(num, den, dst, tmp):   # round-half-away-from-zero nearest int to num / den (den > 0)
  tmp <- den >> 1                      # [1]
  if num >= 0:                         # [2: cmp + br]
    tmp <- num + tmp                   # [1]
    goto rdiv_end                      # [1]
  else:
    tmp <- num - tmp                   # [1]
  rdiv_end:
  dst <- tdiv(tmp, den)                # [1]
  # Worst-case cost: 6 steps (pos arm: 6, neg arm: 5).

Helper DivQ40(num, den, dst, tmp):     # dst <- trunc((num << 40) / den); clobbers num (rem) and tmp
  # Requires |num| <= B4 < 2^36, den >= 2^31, |num/den| < 8.
  tmp <- tdiv(num, den)                # q0 [1]
  dst <- tmp << 20                     # [1]
  tmp <- tmp * den                     # [1]
  num <- num - tmp                     # rem0 (|rem0| < den) [1]
  num <- num << 20                     # |rem0 << 20| < 2^56 < 2^63 [1]
  tmp <- tdiv(num, den)                # q1 (|q1| < 2^20) [1]
  dst <- dst + tmp                     # [1]
  dst <- dst << 20                     # [1]
  tmp <- tmp * den                     # [1]
  num <- num - tmp                     # rem1 [1]
  num <- num << 20                     # [1]
  tmp <- tdiv(num, den)                # q2 (|q2| < 2^20) [1]
  dst <- dst + tmp                     # Q40 result, |err| < 2^-40 [1]
  # Exact cost: 13 steps.

Helper SubMulQ40(acc, u, x, tmp):      # acc <- acc - MulQ40(u, x), using 1 scratch reg tmp
  # Splits u = (u >> 20)*2^20 + (u & 0xFFFFF); requires |u| < 2^43, |x| < 2^36.
  tmp <- u >> 20                       # hi (|hi| < 2^23) [1]
  tmp <- tmp * x                       # |hi*x| < 2^59 < 2^63 [1]
  tmp <- tmp >> 20                     # [1]
  acc <- acc - tmp                     # [1]
  tmp <- u & 0xFFFFF                   # lo (0 <= lo < 2^20) [1]
  tmp <- tmp * x                       # |lo*x| < 2^56 < 2^63 [1]
  tmp <- tmp >> 20                     # [1]
  tmp <- tmp >> 20                     # [1]
  acc <- acc - tmp                     # [1]
  # Exact cost: 9 steps.

Helper ReturnCol0():                   # loads B_in[0..k-1, 0] into r0_lo, r0_hi, r1_lo, r1_hi
  for row = 0 .. k-1: load B_in[row, 0] into output half  # [k]
  return r0, r1 (first k int32 halves)                    # [1]
  # Cost: k + 1 steps (k=4: 5).
```

### 2.2 Entry Dispatch and Lower-Dimensional Specializations (`k = 1, 2, 3`)

```
Algorithm BabaiBlichfeldt_G131k(B_in, k):
  if k == 4: goto main_k4              # [2: cmp + br]
  if k == 3: goto main_k3              # [2]
  if k == 2: goto main_k2              # [2]
  # k = 1:
  r0_lo <- B_in[0, 0]                  # [1]
  return r0_lo                         # [1] (total k=1: 8 steps)

main_k2:
  Dot(0, 0, r0, r4)                    # r0 = R0 [5]
  if r0 <= G2: ReturnCol0()            # [2]
  Dot(1, 0, r1, r4)                    # r1 = ip10 [7]
  RoundDiv(r1, r0, r2, r4)             # r2 = q0 [6]
  # Reconstruct v = b1 - q0*b0 into r0_lo, r0_hi and accumulate ||v||^2 in r3:
  for row = 0 .. 1:
    r4_lo <- B_in[row, 0]; r4 <- r2 * r4_lo; r1_lo <- B_in[row, 1]
    r4_lo <- r1_lo - r4_lo             # (|v_row| <= 3*M < 2^19)
    store r4_lo into output half (r0_lo / r0_hi); accumulate smull(r4_lo, r4_lo) into r3
  if r3 <= G2: return r0_lo, r0_hi     # [2 + 1]
  ReturnCol0()                         # |det| >= 2 => b0 valid (total k=2 <= 42 steps)

main_k3:
  Dot(0, 0, r0, r4)                    # r0 = R0 [8]
  if r0 <= G2: ReturnCol0()            # [2]
  Dot(1, 0, r1, r4)                    # r1 = ip10 [11]
  RoundDiv(r1, r0, r2, r4)             # r2 = q0 [6]
  # Test s1 = 1 (preserving r0 = R0, r1 = ip10, r2 = q0): accumulate ||b1 - q0*b0||^2 in r3:
  for row = 0 .. 2:
    r4_lo <- B_in[row, 0]; r4_hi <- B_in[row, 1]
    r4_lo <- r4_hi - (r2_lo * r4_lo)   # |c| <= 3*M
    r4 <- smull(r4_lo, r4_lo); accumulate into r3
  if r3 <= G2:
    reconstruct b1 - q0*b0 into r0_lo, r0_hi, r1_lo; return r0_lo, r0_hi, r1_lo
  # Now r1 > G2 - B3/4 = 4,295,163,903 > 2^32. Compute u10_q25 -> r2, R1 -> r3:
  r2 <- tdiv(r1 << 25, r0)             # u10_q25 (|u10| < 2) [2]
  Dot(1, 1, r3, r4)                    # ||b1||^2 [8]
  r4 <- (r2 * r1) >> 25                # [2]
  r3 <- r3 - r4                        # r3 = R1 [1]
  Dot(2, 0, r1, r4)                    # r1 = ip20 [11]
  r4 <- tdiv(r1 << 19, r0)             # u20_q19 (s21) [2]
  r0 <- r2 >> 5                        # u10_q20 (s22) [1]
  r0 <- (r0 & 0x3FFFFF) | ((r4 & 0x1FFFFF) << 22)   # r0 = (u10_q20:22, u20_q19:21) [4]
  r1 <- -((r2 * r1) >> 25)             # -u10*ip20 [3]
  DotAdd(2, 1, r1, r4)                 # r1 = proj21 [12]
  r1 <- tdiv(r1 << 18, r3)             # r1 = u21_q18 (s22; R1 dead) [2]
  # 2D Blichfeldt search (Q2_K3 = 6, rho2_test = 0.480):
  r2 <- 1                              # s2 = 1..6 [1]
loop_k3:
  r4 <- r2 * r1; r3_lo <- (r4 + HALF18) >> 18       # q1 [3]
  r3_hi <- r3_lo << 18; r4_lo <- (r4_lo - r3_hi) >> 6   # d1s (Q12; r3_hi dead) [3]
  r3_hi <- r4_lo * r4_lo                            # ssq = d1s^2 [1]
  r4 <- (r0 << 21) >> 43                            # u20_q19 [2]
  r4_lo <- (r2_lo * r4_lo) << 1                     # 2*s2*u20 [2]
  r4_hi <- r0_lo << 12; r4_hi <- r4_hi >> 12        # u10_f = sext20(u10) strictly in r4_hi [2]
  r4_hi <- r3_lo * r4_hi                            # q1 * u10_f [1]
  r4 <- (int64)r4_lo - (int64)r4_hi; r4 <- (r4 << 44) >> 52   # d0s = sext20(r4_lo - r4_hi) >> 8 [3]
  r4_lo <- r4_lo * r4_lo; r3_hi <- r3_hi + r4_lo    # ssq += d0s^2 [2]
  if r3_hi <= RHO2_K3_SQ:
    # First hit: compute full q0 -> r3_hi (r1 dead!), reconstruct v into r0_lo, r0_hi, r1_lo, then ||v||^2 -> r4
    r4 <- (r0 << 21) >> 43; r4 <- (r4 * r2) << 1
    r1 <- (r0 << 42) >> 42; r1 <- (int64)r3_lo * r1; r4 <- r4 - r1
    r3_hi <- (int32)((r4 + HALF20) >> 20)           # q0
    for row = 0 .. 2:                               # uses r4_lo, r4_hi (r0, r1, r4 free!)
      r4_lo <- B_in[row, 2]; r4_lo <- r2_lo * r4_lo
      r4_hi <- B_in[row, 1]; r4_hi <- r3_lo * r4_hi; r4_lo <- r4_lo - r4_hi
      r4_hi <- B_in[row, 0]; r4_hi <- r3_hi * r4_hi
      (r0_lo / r0_hi / r1_lo) <- r4_lo - r4_hi      # direct write to output half
    r4 <- smull(r0_lo, r0_lo)                       # r2 dead -> use r2 as square tmp!
    r2 <- smull(r0_hi, r0_hi); r4 <- r4 + r2
    r2 <- smull(r1_lo, r1_lo); r4 <- r4 + r2
    if r4 <= G2: return r0_lo, r0_hi, r1_lo
    ReturnCol0()                                    # |det| >= 6 => b0 valid!
  r2 <- r2 + 1
  if r2 <= Q2_K3: goto loop_k3
  ReturnCol0()                         # (total k=3 <= 330 steps)
```

### 2.3 Dimension-4 Specialization (`main_k4`, Dominant Worst-Case Path)

```
main_k4:
  # === STAGE 0: R0 (13 steps) ===
  Dot(0, 0, r0, r4)                    # r0 = R0 [11]
  if r0 <= G2: ReturnCol0()            # [2] (exit: +5)

  # === STAGE 1: u10_q40 and R1 (51 steps) ===
  Dot(1, 0, r1, r4)                    # r1 = ip10 [15]
  r3 <- r1                             # copy ip10 [1]
  DivQ40(r3, r0, r2, r4)               # r2 = u10_q40 (r0=R0, r1=ip10 preserved) [13]
  Dot(1, 1, r3, r4)                    # r3 = ||b1||^2 [11]
  SubMulQ40(r3, r2, r1, r4)            # r3 = R1 (|err(R1)| <= 3) [9]
  if r3 <= R1_TH: goto branch_j1       # [2]

  # === STAGE 2: proj21, u21_q40, R2 (122 steps) ===
  # Live: r0 = R0, r2 = u10_q40, r3 = R1.
  Dot(2, 0, r1, r4)                    # r1 = ip20 [15]
  r4 <- ((r2 >> 20) * r1) >> 20        # hi*ip20 >> 20 [3]
  r2 <- (((r2 & 0xFFFFF) * r1) >> 20) >> 20  # lo*ip20 >> 40 (u10_q40 dead) [4]
  r2 <- -(r4 + r2)                     # -MulQ40(u10_q40, ip20) [2]
  DotAdd(2, 1, r2, r4)                 # r2 = proj21 (|err(proj21)| <= 3) [16]
  r0 <- r2                             # copy proj21 (R0 reloaded below) [1]
  DivQ40(r0, r3, r1, r4)               # r1 = u21_q40 (r2=proj21, r3=R1 preserved) [13]
  Dot(2, 2, r0, r4)                    # r0 = ||b2||^2 [11]
  SubMulQ40(r0, r1, r2, r4)            # r0 = ||b2||^2 - proj21^2 / R1 [9]
  r4 <- r1 >> 16                       # u21_q24 (s28) [1]
  r3 <- r3 | ((r4 & 0xFFFFFFF) << 36)  # r3 = (R1:u36 [0..35], u21_q24:s28 [36..63]) [3]
  Dot(0, 0, r1, r4)                    # r1 = R0 [11]
  Dot(2, 0, r2, r4)                    # r2 = ip20 [15]
  # Strict 5-reg 2-stage Q40 subtraction of ip20^2 / R0 from r0 (|err| <= 3) [16 steps]:
  r2 <- r2 << 20                       # lossless in-place shift (|ip20 << 20| < 2^56) [1]
  r4 <- tdiv(r2, r1)                   # q_hi [1]
  r4 <- r4 * r1                        # q_hi * R0 [1]
  r4 <- r2 - r4                        # rem (|rem| < R0 < 2^36) [1]
  r4 <- r4 << 20                       # [1]
  r4 <- tdiv(r4, r1)                   # q_lo [1]
  r2 <- r2 >> 20                       # ip20 restored losslessly [1]
  r4 <- r4 * r2                        # [1]
  r4 <- (r4 >> 20) >> 20               # [2]
  r0 <- r0 - r4                        # subtract low part [1]
  r4 <- r2 << 20; r4 <- tdiv(r4, r1)   # q_hi recomputed [2]
  r4 <- (r4 * r2) >> 20                # [2]
  r0 <- r0 - r4                        # r0 = R2 (|err(R2)| <= 124) [1]
  if r0 <= R2_TH: goto branch_j2       # [2]

  # === STAGE 3: u10/u20/u30/u31/u32 and register packing (152 steps) ===
  # Live: r0 = R2 (u36), r1 = R0 (u36), r2 = ip20, r3 = (R1:u36, u21_q24:s28).
  r4 <- tdiv(r2 << 25, r1)             # u20_q25 (s27; r2 dead after) [2]
  r0 <- r0 | ((r4 & 0x7FFFFFF) << 36)  # r0 = (R2:u36 [0..35], u20_q25:s27 [36..62]) [3]
  Dot(1, 0, r2, r4)                    # r2 = ip10 [15]
  r4 <- tdiv(r2 << 25, r1)             # u10_q25 (s27; r2 dead after) [2]
  r1 <- r1 | ((r4 & 0x7FFFFFF) << 36)  # r1 = (R0:u36 [0..35], u10_q25:s27 [36..62]) [3]
  Dot(3, 0, r2, r4)                    # r2 = ip30 [15]
  r4 <- r1 & 0xFFFFFFFFF               # R0 [1]
  r2 <- r2 << 25; r4 <- tdiv(r2, r4); r2 <- r2 >> 25   # r4 = u30_q25 (in-place lossless r2) [3]
  r1 <- (r1 << 1) >> 37                # r1 = u10_q25 (sext27; R0 dead) [2]
  r2 <- -((r1 * r2) >> 25)             # r2 = -u10*ip30 [3]
  r1 <- (r1 & 0x7FFFFFF) | ((r4 & 0x7FFFFFF) << 27)    # r1 = (u10_q25:s27, u30_q25:s27) [4]
  DotAdd(3, 1, r2, r4)                 # r2 = proj31 [16]
  r4 <- r3 & 0xFFFFFFFFF               # R1 [1]
  r2 <- r2 << 18; r4 <- tdiv(r2, r4); r2 <- r2 >> 18   # r4 = u31_q18 (in-place lossless r2) [3]
  r3 <- r3 >> 36                       # r3 = u21_q24 (top-aligned sar; R1 dead) [1]
  r2 <- -((r3 * r2) >> 24)             # r2 = -u21*proj31 [3]
  r3 <- r3 >> 6                        # r3 = u21_q18 (s22) [1]
  r3 <- (r3 & 0x3FFFFF) | (1 << 22) | ((r4 & 0x3FFFFF) << 42)  # (u21:22, s3=1:8, u31:22) [5]
  DotAdd(3, 2, r2, r4)                 # r2 = <b3, b2> - u21*proj31 [16]
  # Subtract 4-row ((u20_q25 * B_in[row,3]) >> 13) * B_in[row,0] >> 12 using ONLY r4 [36 steps]:
  for row = 0 .. 3:                    # unrolled (9 steps/row)
    r4 <- (r0 << 1) >> 37              # u20_q25 (s27 fits in r4_lo) [2]
    r4_hi <- B_in[row, 3]              # [1]
    r4    <- smull(r4_lo, r4_hi) >> 13 # |u20_q25 * B3| >> 13 < 2^30 (fits in r4_lo) [2]
    r4_hi <- B_in[row, 0]              # [1]
    r4    <- smull(r4_lo, r4_hi) >> 12 # [2]
    r2    <- r2 - r4                   # [1]
  # Now r2 = proj32. Compute u32_q19 -> r2_lo:
  r4 <- r0 & 0xFFFFFFFFF               # R2 [1]
  r2 <- tdiv(r2 << 19, r4)             # r2_lo = u32_q19 (|u32_q19| < 2^25 < 2^31) [2]
  # Pack r0 = (u10_q20:s22 [0..21], u20_q19:s21 [22..42], u30_q19:s21 [43..63]) [14 steps]:
  r0 <- (r0 << 1) >> 43                # u20_q19 (merged sar 37+6; R2 dead) [2]
  r4 <- (r1 << 37) >> 42               # u10_q20 (merged sar 37+5) [2]
  r0 <- (r4 & 0x3FFFFF) | ((r0 & 0x1FFFFF) << 22)      # [4]
  r4 <- (r1 << 10) >> 43               # u30_q19 (merged sar 37+6) [2]
  r0 <- r0 | ((r4 & 0x1FFFFF) << 43)   # [3]
  r1 <- r3                             # r1 = (u21_q18 [0..21], s3=1 [22..29], u31_q18 [42..63]) [1]

  # === STAGE 4: 3D Blichfeldt loop_s3 (s3 = 1..18; 47 steps/miss, 42 steps/hit) ===
  # Live: r0=(u10_q20, u20_q19, u30_q19), r1=(u21_q18, s3, u31_q18),
  #       r2=(u32_q19:lo, q2:hi), r3=(q1:lo, ssq:hi), r4=scratch.
loop_s3:
  r3_lo <- (int32)((r1 >> 22) & 0xFF)  # r3_lo = s3 [2]
  # Coordinate 2 (d2, q2) [7 steps]:
  r4    <- smull(r3_lo, r2_lo)         # t2 = s3 * u32_q19 (|t2| <= 2.82e8 < 2^31, fits in r4_lo) [1]
  r2_hi <- (int32)((r4 + HALF19) >> 19)# q2 -> r2_hi [2]
  r3_hi <- r2_hi << 19; r4_lo <- (r4_lo - r3_hi) >> 7  # d2s (Q12; r3_hi dead, |q2<<19| < 2^29) [3]
  r3_hi <- r4_lo * r4_lo               # ssq = d2s^2 -> r3_hi [1]
  # Coordinate 1 (d1, q1) [13 steps]:
  r4    <- r1 >> 42                    # u31_q18 (top-aligned sar) [1]
  r3_lo <- r3_lo * r4_lo               # s3 * u31_q18 (< 2^26, fits in r3_lo) [1]
  r4    <- (r1 << 42) >> 42            # u21_q18 (sext22) [2]
  r4    <- (int64)r3_lo - smull(r2_hi, r4_lo)          # t1 = s3*u31 - q2*u21 (|t1| < 7.85e8 < 2^31) [2]
  r3_lo <- (int32)((r4 + HALF18) >> 18)# q1 -> r3_lo [2]
  r4_hi <- r3_lo << 18; r4_lo <- (r4_lo - r4_hi) >> 6  # d1s (Q12 strictly in r4_lo/r4_hi) [3]
  r4_lo <- r4_lo * r4_lo; r3_hi <- r3_hi + r4_lo       # ssq += d1s^2 [2]
  # Coordinate 0 (d0 via sext20 strictly inside r4_lo / r4_hi) [18 steps]:
  r4_lo <- (int32)((r1 >> 22) & 0xFF)  # s3 [2]
  r4_hi <- (int32)(r0 >> 43)           # u30_q19 (top-aligned sar) [1]
  r4_lo <- r4_lo * r4_hi               # s3 * u30_q19 (< 2^25) [1]
  r4_hi <- (int32)(r0 >> 22); r4_hi <- r4_hi << 11; r4_hi <- r4_hi >> 11  # u20_q19 strictly in r4_hi [3]
  r4_hi <- r2_hi * r4_hi; r4_lo <- (r4_lo - r4_hi) << 1   # 2*(s3*u30 - q2*u20) (< 1.17e9, int32!) [3]
  r4_hi <- r0_lo << 12; r4_hi <- r4_hi >> 12           # u10_f = sext20(u10) strictly in r4_hi [2]
  r4_hi <- r3_lo * r4_hi               # q1 * u10_f (<= 1.57e9 < 2^31, int32!) [1]
  r4    <- (int64)r4_lo - (int64)r4_hi; r4 <- (r4 << 44) >> 52  # d0s = sext20(r4_lo-r4_hi) >> 8 [3]
  r4_lo <- r4_lo * r4_lo; r3_hi <- r3_hi + r4_lo       # ssq += d0s^2 [2]
  if r3_hi <= RHO3_K4_SQ: goto hit_s3  # [2]
  r1    <- r1 + (1 << 22)              # s3++ [1]
  r4    <- (r1 >> 22) & 0xFF           # [2]
  if r4 <= Q3_K4: goto loop_s3         # [2] (total miss iter: 2+7+13+18+2+5 = 47 steps)
  ReturnCol0()                         # unreachable by Blichfeldt (safety fallback)

hit_s3:                                # FIRST BALL HIT ONLY (73 steps worst case)
  # Compute full int64 q0 -> r3_hi (ssq dead!), move s3 -> r2_lo (u32, r1 dead!) [15 steps]:
  r2_lo <- (int32)((r1 >> 22) & 0xFF)  # r2_lo = s3 (r1 is now dead!) [2]
  r1    <- r0 >> 43; r4 <- smull(r2_lo, r1_lo)         # s3 * u30_q19 [2]
  r1    <- (r0 << 21) >> 43            # u20_q19 [2]
  r1    <- smull(r2_hi, r1_lo); r4 <- (r4 - r1) << 1   # 2*(s3*u30 - q2*u20) [3]
  r1    <- (r0 << 42) >> 42            # full u10_q20 (sext22) [2]
  r1    <- (int64)r3_lo * r1; r4 <- r4 - r1            # full t0 [2]
  r3_hi <- (int32)((r4 + HALF20) >> 20)# r3_hi = q0 [2]
  # Reconstruct v = s3*b3 - q2*b2 - q1*b1 - q0*b0 directly into r0, r1 (r0, r1, r4 free!) [44 steps]:
  for row = 0 .. 3:                    # unrolled (11 steps/row: 4 loads + 4 muls + 3 subs)
    r4_lo <- B_in[row, 3]; r4_lo <- r2_lo * r4_lo      # s3 * b3[row] [2]
    r4_hi <- B_in[row, 2]; r4_hi <- r2_hi * r4_hi; r4_lo <- r4_lo - r4_hi   # [3]
    r4_hi <- B_in[row, 1]; r4_hi <- r3_lo * r4_hi; r4_lo <- r4_lo - r4_hi   # [3]
    r4_hi <- B_in[row, 0]; r4_hi <- r3_hi * r4_hi      # [2]
    (r0_lo / r0_hi / r1_lo / r1_hi) <- r4_lo - r4_hi   # direct write to output half [1]
  # Compute ||v||^2 into r4 using r2 as tmp (r2, r3 dead!) [7 steps]:
  r4 <- smull(r0_lo, r0_lo)
  r2 <- smull(r0_hi, r0_hi); r4 <- r4 + r2
  r2 <- smull(r1_lo, r1_lo); r4 <- r4 + r2
  r2 <- smull(r1_hi, r1_hi); r4 <- r4 + r2
  if r4 <= G2: return r0, r1           # [2 + 1]
  ReturnCol0()                         # First hit failed => |det| > 8.6e16 >> 16 => b0 valid! [5]

branch_j1:                             # R1_hat <= R1_TH => s1 in {1, 2} GUARANTEED <= G2
  RoundDiv(r1, r0, r2, r4)             # r2 = q0 for s1 = 1 (r0=R0, r1=ip10 preserved) [6]
  # Check ||b1 - q0*b0||^2 in r3 using r4_lo, r4_hi [23 steps]:
  for row = 0 .. 3:
    r4_lo <- B_in[row, 0]; r4_hi <- B_in[row, 1]
    r4_lo <- r4_hi - (r2_lo * r4_lo); r4 <- smull(r4_lo, r4_lo); accumulate into r3
  if r3 <= G2:                         # [2]
    reconstruct b1 - q0*b0 directly into r0, r1 [16]; return r0, r1 [1]
  # s1 = 2 GUARANTEED ||2*b1 - q0_2*b0||^2 <= G2:
  r1 <- r1 << 1; RoundDiv(r1, r0, r2, r4)  # r2 = q0_2 [7]
  reconstruct 2*b1 - q0_2*b0 directly into r0, r1 [20]; return r0, r1 [1]
  # (Total k=4 branch_j1 <= 2 + 13 + 51 + 65 = 131 steps)

branch_j2:                             # R2_hat <= R2_TH => first hit in s2 = 1..7 GUARANTEED <= G2
  # Live: r1 = R0, r2 = ip20, r3 = (R1:u36, u21_q24:s28); r0 (R2) is dead.
  r0 <- tdiv(r2 << 19, r1)             # u20_q19 [2]
  Dot(1, 0, r2, r4)                    # r2 = ip10 [15]
  r4 <- tdiv(r2 << 20, r1)             # u10_q20 [2]
  r0 <- (r4 & 0x3FFFFF) | ((r0 & 0x1FFFFF) << 22)      # r0 = (u10_q20:22, u20_q19:21) [4]
  r1 <- (r3 >> 36) >> 6                # r1 = u21_q18 (s22) [2]
  r2 <- 1                              # s2 = 1..7 [1]
loop_j2:                               # 27 steps/miss, 24 steps/hit (at most 7 iters)
  r4 <- r2 * r1; r3_lo <- (r4 + HALF18) >> 18
  r3_hi <- r3_lo << 18; r4_lo <- (r4_lo - r3_hi) >> 6; r3_hi <- r4_lo * r4_lo
  r4 <- (r0 << 21) >> 43; r4_lo <- (r2_lo * r4_lo) << 1
  r4_hi <- r0_lo << 12; r4_hi <- r4_hi >> 12; r4_hi <- r3_lo * r4_hi
  r4 <- (int64)r4_lo - (int64)r4_hi; r4 <- (r4 << 44) >> 52
  r4_lo <- r4_lo * r4_lo; r3_hi <- r3_hi + r4_lo
  if r3_hi <= RHO2_K4_SQ:
    # FIRST HIT GUARANTEED ||v||^2 <= G2! Compute full q0 -> r3_hi (r1 dead!), reconstruct directly into r0, r1:
    r4 <- (r0 << 21) >> 43; r4 <- (r4 * r2) << 1
    r1 <- (r0 << 42) >> 42; r1 <- (int64)r3_lo * r1; r4 <- r4 - r1
    r3_hi <- (int32)((r4 + HALF20) >> 20)
    for row = 0 .. 3:                  # 8 steps/row * 4 = 32 steps
      r4_lo <- B_in[row, 2]; r4_lo <- r2_lo * r4_lo
      r4_hi <- B_in[row, 1]; r4_hi <- r3_lo * r4_hi; r4_lo <- r4_lo - r4_hi
      r4_hi <- B_in[row, 0]; r4_hi <- r3_hi * r4_hi
      (r0_lo / r0_hi / r1_lo / r1_hi) <- r4_lo - r4_hi
    return r0, r1                      # [1]
  r2 <- r2 + 1
  if r2 <= Q2_K4: goto loop_j2
  ReturnCol0()                         # unreachable by Blichfeldt (total branch_j2 <= 445 steps)
```

---

## 3. Correctness, Torus-Volume Witness Existence, and Fixed-Point Error Closure (`γ = 131,072`, `Pr = 1`)

### 3.1 Lattice Membership, Nonzeroness, and Determinant-Threshold Fallback

- **Lattice membership & nonzeroness:** Every returned vector is either `b₀ = B_in[:, 0]` or an integer combination `s_j b_j − ∑_{i < j} q_i b_i` with `s_j ≥ 1`. Because `B_in` has full rank (`det B_in ≠ 0`), its columns are linearly independent, so `s_j ≥ 1` guarantees `v ∈ L \ {0}` (and `b₀ ≠ 0`).
- **Determinant thresholds (when `b₀` already satisfies `‖b₀‖₂ ≤ G · d^{1/k}`):**
  - `k = 1`: `‖b₀‖₂ = d ≤ 131,072 · d`.
  - `k = 2`: `‖b₀‖₂² ≤ B2 = 2 M² < 2 · G2`. Hence for any `d ≥ 2`, `‖b₀‖₂² < 2 G2 ≤ G2 · d`, so `b₀` already succeeds. Only **`d = 1`** can fail `b₀`.
  - `k = 3`: `‖b₀‖₂² ≤ B3 = 3 M² < 3 · G2`. Since `3^{3/2} = 5.196 < 6`, for any `d ≥ 6`, `‖b₀‖₂² < 6^{2/3} G2 ≤ G2 · d^{2/3}`, so `b₀` already succeeds. Only **`d ≤ 5`** can fail `b₀`.
  - `k = 4`: `‖b₀‖₂² ≤ B4 = 4 M² < 4 · G2`. Since `4² = 16`, for any `d ≥ 16`, `‖b₀‖₂² < 4 G2 ≤ G2 · d^{1/2}`, so `b₀` already succeeds. Only **`d ≤ 15`** can fail `b₀`.
- **Early exit `R0 ≤ G2`:** Since `d ≥ 1`, `‖b₀‖₂ ≤ G ≤ G · d^{1/k}` immediately.

### 3.2 Blichfeldt Torus-Volume Lemma in the Original Gram–Schmidt Frame

Let `b₀*, …, b_{k-1}*` be the exact Gram–Schmidt orthogonalization of `b₀, …, b_{k-1}` with `r_j = ‖b_j*‖₂² ≤ B_k` and exact coefficients `μ_{ji} = ⟨b_j, b_i*⟩ / r_i`. For `j ∈ {1, 2, 3}`, let `M_j ∈ ℝ^{j×j}` be the unit lower-triangular matrix with `(M_j)_{ab} = μ_{ab}` (`a > b`). Every nonzero `M_j z` (`z ∈ ℤ^j \ {0}`) has `‖M_j z‖₂ ≥ 1` (at its first nonzero index `i`, `|(M_j z)_i| = |z_i| ≥ 1`), and `det(M_j) = 1`.

Consequently, for any `0 < ρ < 1`, the open Euclidean ball `U_j(ρ/2)` embeds **injectively** into the unit-volume torus `𝕋_j = ℝ^j / M_j ℤ^j`. Let `x_j = (μ_{j,0}, …, μ_{j,j-1})^T ∈ ℝ^j`, and choose `Q_j ∈ ℕ` with `(Q_j + 1) · Vol(U_j(ρ/2)) > 1` (equivalently `Q_j · Vol(U_j(ρ/2)) > 1` suffices with strict inequality; in fact `Q_j + 1` points `0, x_j, …, Q_j x_j` already give `Q_j + 1` translates of `U_j(ρ/2)` in `𝕋_j`). By the pigeonhole principle on `𝕋_j`, two distinct multiples `0 ≤ a < b ≤ Q_j` have overlapping balls, so `s_j = b − a ∈ {1, …, Q_j}` satisfies `‖s_j x_j − M_j q‖₂ < ρ` for some integer vector `q = (q₀, …, q_{j-1})^T ∈ ℤ^j`.

Because `M_j` is unit lower-triangular and **every** Blichfeldt search in this algorithm uses a radius `ρ < 1/2` (`ρ₂ = 0.478 < 1/2` for `k = 3`, `ρ₂ = 0.440 < 1/2` and `ρ₃ = 0.474 < 1/2` for `k = 4`), every coordinate of the witness vector `w = s_j x_j − M_j q` satisfies `|w_i| < 1/2`. Therefore `q` **is uniquely the exact top-down Babai nearest-plane rounding** of `s_j x_j`, and the Babai remainder `d = w` satisfies `‖d‖₂ < ρ`!

- **Exact orthogonal norm of `v = s_j b_j − ∑_{i < j} q_i b_i`:**
  ```
  ‖v‖₂² = ∑_{i=0}^{j-1} d_i² r_i + s_j² r_j ≤ ‖d‖₂² · B_k + s_j² r_j.
  ```

### 3.3 Complete Dimension-by-Dimension & Fixed-Point Error Closure

1. **`k = 2`:** If `R0 > G2`, `d = 1` implies `r₁ = 1 / R0 < 2^{-34}`. Exact `RoundDiv` gives `|d₀| ≤ 1/2`, so `‖v‖₂² ≤ R0 / 4 + r₁ ≤ B2 / 4 + 1 < G2 / 2 + 1 < G2`. Hence failure of `‖v‖₂² ≤ G2` forces `d ≥ 2`, where `b₀` is valid.
2. **`k = 3`:** If `R0 > G2` and `s₁ = 1` fails (`‖b₁ − q₀ b₀‖₂² > G2`), then `r₁ > G2 − B3 / 4 = 4,295,163,903`, so `|μ_{i,1}| ≤ √(B3 / r₁) ≤ 3.464`. In `Q25`, `|err(R₁)| ≤ 1 + 2^{-25} B3 = 1,537`, `|err(proj₂₁)| ≤ 1,537`, and `|err(u₂₁_q18)| ≤ 2^{-18} + (1,537 + 3.464 · 1,537) / (r₁ − 1,537) = 5.41 × 10^{-6}`. Over `s₂ ∈ {1, …, 6}`, `|q₁| ≤ 22`, so `|Δd₁| ≤ 6 · 5.41 × 10^{-6} = 3.25 × 10^{-5}` and `|Δd₀| ≤ 6 · 2^{-19} + 22 · 2^{-20} = 3.24 × 10^{-5}`. Including `Q12` truncation (`2^{-12} = 2.44 × 10^{-4}` per axis), `‖Δd‖₂ ≤ 0.000392`. Since `π (0.478/2)² = 0.17945 > 1/6`, an exact witness with `‖d‖₂ < 0.478 < 1/2` exists and triggers `‖d_s‖₂ ≤ 0.480` (`0.478 + 0.000392 < 0.480`). Conversely, any triggering `s₂ ≤ 6` has exact `‖d‖₂ ≤ 0.4804`, so `‖v‖₂² ≤ 0.4804² B3 + 36 r₂ = 11.894 × 10⁹ + 36 r₂`. If `d ≤ 5`, `r₂ ≤ 25 / (G2 · r₁) < 4 × 10^{-19}`, giving `‖v‖₂² < 12 × 10⁹ < G2`. Conversely, if the **first** hit fails `‖v‖₂² ≤ G2`, then `36 r₂ > 5.28 × 10⁹ ⇒ r₂ > 1.46 × 10⁸ ⇒ d = √(r₀ r₁ r₂) > 10¹⁴ ≫ 5`, so returning `b₀` immediately is 100% sound.
3. **`k = 4` Stage 1 (`R1_TH = 2,380,000,000`):**
   - `DivQ40` has `|err(u₁₀_q40)| < 2^{-40}`. `SubMulQ40` has truncation error `≤ 2`, so **`|err(R₁)| ≤ 2 + 2^{-40} B4 = 2.063 ≤ 3`**.
   - **If `R1_hat ≤ R1_TH` (`branch_j1`):** True `r₁ ≤ 2,380,000,003`. By 1D Dirichlet on `s₁ ∈ {1, 2}`, one of `s₁ ∈ {1, 2}` has `|d₀| ≤ 1/3`, giving `‖v‖₂² ≤ B4 / 9 + 4 r₁ ≤ 7.6354 × 10⁹ + 9.5200 × 10⁹ = 17.1554 × 10⁹ < 17.1799 × 10⁹ = G2` (`+2.45 × 10⁷` margin). Thus `s₁ = 1` or `s₁ = 2` is guaranteed to succeed.
   - **If `R1_hat > R1_TH`:** True **`r₁ ≥ r_{1,\min} = 2,379,999,997`**, giving **`|μ_{i,1}| ≤ 2 M / √r_{1,\min} = 5.3734`**.
4. **`k = 4` Stage 2 (`R2_TH = 77,000,000`):**
   - `|err(proj₂₁)| ≤ 3`, so `|err(u₂₁_q40)| ≤ 2^{-40} + (3 + 5.3734 · 3) / R1_TH = 8.04 × 10^{-9}`. Using `|proj₂₁| ≤ 2 M √r₁` (cancelling `√r₁`):
     ```
     |err(R₂)| ≤ 2 + 2^{-40} B4 + (3 · 5.3734 + 3 · B4 / r_{1,\min}) / (1 − 3/r_{1,\min}) + 5.3734 · 3 + 3 = 123.92 ≤ 124.
     ```
   - **If `R2_hat ≤ R2_TH` (`branch_j2`, `Q₂ = 7`):** True `r₂ ≤ 77,000,124`. Since `π (0.440/2)² = 0.15205 > 1/7 = 0.14286`, an exact witness with `‖d‖₂ < 0.440 < 1/2` exists in `s₂ ∈ {1, …, 7}`. Over `s₂ ≤ 7`, `|q₁| ≤ 39`, `|Δd₁| ≤ 7 · (2^{-18} + 8.04 × 10^{-9}) = 2.68 × 10^{-5}`, `|Δd₀| ≤ 7 · 2^{-19} + 39 · 2^{-20} = 5.06 × 10^{-5}`, and with `Q12` truncation `‖Δd‖₂ ≤ 0.000401`. Thus the exact witness triggers `‖d_s‖₂ ≤ 0.441` (`0.440 + 0.000401 < 0.441`), and ANY triggering witness has exact `‖d‖₂ ≤ 0.44141`, yielding:
     ```
     ‖v‖₂² ≤ 0.44141² · B4 + 49 · 77,000,124 = 13.389 × 10⁹ + 3.773 × 10⁹ = 17.162 × 10⁹ < 17.1799 × 10⁹ = G2.
     ```
     Hence the **very first** ball hit in `branch_j2` is mathematically guaranteed to satisfy `‖v‖₂² ≤ G2` (zero norm check needed).
   - **If `R2_hat > R2_TH`:** True **`r₂ ≥ r_{2,\min} = 76,999,876`**, giving **`|μ₃₂| ≤ 2 M / √r_{2,\min} = 29.874`**.
5. **`k = 4` Stage 3–4 (`Q₃ = 18`, `ρ₃_ex = 0.4740 < 1/2`, `ρ₃_test = 0.4815`):**
   - `|err(proj₃₁)| ≤ 1 + 2^{-25} B4 = 2,049`; `|err(u₃₁_q18)| ≤ 2^{-18} + (2,049 + 5.3734 · 3) / R1_TH = 4.69 × 10^{-6}`.
   - In the 4-row `u₂₀_q25` subtraction, each row's `>> 13` truncation (`≤ 1`) times `|B_in[row,0]| ≤ M` shifted `>> 12` adds `≤ M / 4096 + 1 = 33.0`, so `|err(u₂₀ · ip₃₀)| ≤ 4 · 33.0 + 2^{-25} B4 = 2,180`.
   - `|err(proj₃₂)| ≤ 1 + (2^{-24} + 8.04 × 10^{-9}) B4 + 5.3734 · 2,049 + 2,180 = 17,839`.
   - `|err(u₃₂_q19)| ≤ 2^{-19} + (17,839 + 29.874 · 124) / R2_TH = 2.817 × 10^{-4}`.
   - Over `s₃ ∈ {1, …, 18}`: `|q₂| ≤ ⌈18 · 29.874 + 0.5 + 18 · 2.817 × 10^{-4}⌉ = 539`, `|q₁| ≤ ⌈(18 + 539) · 5.3734 + 1⌉ = 2,994`:
     - `|Δd₂| ≤ 18 · 2.817 × 10^{-4} = 0.005070`,
     - `|Δd₁| ≤ 18 · 4.69 × 10^{-6} + 539 · (2^{-18} + 8.04 × 10^{-9}) = 0.002145`,
     - `|Δd₀| ≤ (18 + 539) · 2^{-19} + 2,994 · 2^{-20} = 0.003918`.
   - Including `Q12` shift truncation (`2^{-12} = 0.00024414` on each axis), **`‖Δd‖₂ ≤ 0.007160`**.
   - **Self-healing modular `sext20` identity:** Because `u₁₀_f = sext20(u₁₀)` differs from `u₁₀` by an exact integer multiple of `2²⁰`, `((s₃ u₃₀ − q₂ u₂₀) << 1) − q₁ u₁₀_f ≡ t₀ (mod 2²⁰)`, so `sext20(r4_lo − r4_hi)` is bit-for-bit identical to `t₀ − (q₀ << 20) ∈ [−2¹⁹, 2¹⁹)`.
   - **Existence:** `(4/3) π (0.4740 / 2)³ = 0.055761 > 1/18 = 0.055556`. Hence an exact witness `s₃ ∈ {1, …, 18}` with `‖d‖₂ < 0.4740 < 1/2` exists, and its computed norm satisfies `‖d_s‖₂ < 0.4740 + 0.007160 = 0.48116 < 0.4815`, so `loop_s3` is **guaranteed** to branch to `hit_s3` on or before `s₃ = 18`!
   - **Soundness of first-hit exit:** Any `s₃ ≤ 18` entering `hit_s3` has exact `‖d‖₂ ≤ 0.4815 + 0.007160 = 0.48866`, so `‖d‖₂² B4 ≤ 16.409 × 10⁹ < G2 − 7.70 × 10⁸`.
     - If `d ≤ 15`: `r₃ = d² / (r₀ r₁ r₂) ≤ 225 / (G2 · r_{1,\min} · r_{2,\min}) < 10^{-25}`, so `‖v‖₂² ≤ 16.409 × 10⁹ + 1 < G2` and `hit_s3` returns `v`.
     - If `‖v‖₂² > G2` on this first hit: `18² r₃ > 7.70 × 10⁸ ⇒ r₃ > 2.37 × 10⁶ ⇒ d = √(r₀ r₁ r₂ r₃) > 8.65 × 10¹⁶ ≫ 16`, proving `b₀` satisfies `‖b₀‖₂ ≤ 2 M < G · d^{1/4}`! Thus returning `b₀` immediately is 100% sound.

### 3.4 Bit-Width & Overflow Bounds (Every Register Stays Strictly in Range)

- **Unsigned 36-bit norms:** Before threshold branches, approximate `R1_hat ∈ [−2, B4 + 3]` and `R2_hat ∈ [−123, B4 + 124]` (non-positive values branch cleanly to `branch_j1` / `branch_j2`, where `R1` / `R2` are dead). Whenever packed into unsigned `u36` (after passing `> R1_TH` / `> R2_TH`), `R0 ∈ (G2, B4]`, `R1_hat ∈ (R1_TH, B4 + 3]`, and `R2_hat ∈ (R2_TH, B4 + 124]` all lie strictly in `[1, 2³⁶ − 1]` (`2³⁶ = 68,719,476,736 > B4 + 124`, `> 10⁶` margin).
- **Signed packed `u` fields:**
  - `|u_{i,0}| < 2`: `Q25` fits in `s27` (`< 2²⁶`), `Q20` in `s22` (`< 2²¹`), `Q19` in `s21` (`< 2²⁰`).
  - `|u_{i,1}| ≤ 5.374`: `Q24` fits in `s28` (`< 9.02 × 10⁷ < 2²⁷`), `Q18` in `s22` (`< 1.41 × 10⁶ < 2²¹`).
  - `|u₃₂| ≤ 29.88`: `Q19` fits in `s32` (`< 1.57 × 10⁷ ≪ 2³¹`).
- **`int32` halves in `loop_s3` & reconstruction:**
  - `|t₂| = |s₃ · u₃₂_q19| ≤ 2.82 × 10⁸ < 2³¹`, `|q₂ << 19| ≤ 2.83 × 10⁸ < 2³¹`.
  - `|s₃ · u₃₁_q18| ≤ 18 · 1.41 × 10⁶ = 2.54 × 10⁷ ≪ 2³¹`, `|t₁| ≤ 7.85 × 10⁸ < 2³¹`, `|q₁ << 18| ≤ 7.85 × 10⁸ < 2³¹`.
  - `|2 (s₃ u₃₀_q19 − q₂ u₂₀_q19)| ≤ 2 (18 + 539) · 2²⁰ = 1.168 × 10⁹ < 2³¹`.
  - `|q₁ · u₁₀_f| ≤ 2,994 · 2¹⁹ = 1.570 × 10⁹ < 2³¹` (widened to `int64` before subtraction `(int64)r4_lo − (int64)r4_hi`).
  - Reconstruction intermediates: `|s₃ b₃| + |q₂ b₂| + |q₁ b₁| + |q₀ b₀| ≤ (18 + 539 + 2,994 + 7,103) · 131,071 = 1.40 × 10⁹ < 2³¹` (since `|q₀| ≤ 2(18 + 539) + 2 · 2,994 + 1 = 7,103`).
- **`int64` intermediates:** `|ip << 25| ≤ B4 · 2²⁵ = 2.31 × 10¹⁸ < 2⁶³ / 4`; `|u₁₀_q40 >> 20| · B4 < 2²¹ · 2³⁶ = 2⁵⁷ ≪ 2⁶³`; `|u₂₁_q24 · proj₃₁| ≤ 9.02 × 10⁷ · B4 = 6.20 × 10¹⁸ < 2⁶³` (`1.49×` headroom); failing first-hit squared norm `‖v‖₂² ≤ ((18 + 539 + 2,994 + 7,103) √B4)² = 7.80 × 10¹⁸ < 2⁶³ − 1 = 9.22 × 10¹⁸` (`1.18×` headroom).

---

## 4. Exact Worst-Case Step Count (`1,254 ≤ W = 1,300`)

Summing every instruction in §2.3 on the dominant path (`k = 4`, Stages 0–3, `17` misses in `loop_s3`, hit on `s₃ = 18`, full `q₀` + reconstruction + norm check + `ReturnCol0` fallback):

| Phase | Exact Step Breakdown | Steps |
| :--- | :--- | :---: |
| Entry dispatch | `if k == 4: goto main_k4` | `2` |
| Stage 0 (`R0`) | `Dot(0,0)` (`11`) + `if r0 <= G2` (`2`) | `13` |
| Stage 1 (`R1`) | `Dot(1,0)` (`15`) + `mov` (`1`) + `DivQ40` (`13`) + `Dot(1,1)` (`11`) + `SubMulQ40` (`9`) + `if r3 <= R1_TH` (`2`) | `51` |
| Stage 2 (`R2`) | `Dot(2,0)` (`15`) + `MulQ40` (`9`) + `DotAdd(2,1)` (`16`) + `mov` (`1`) + `DivQ40` (`13`) + `Dot(2,2)` (`11`) + `SubMulQ40` (`9`) + pack `u21_q24` (`4`) + `Dot(0,0)` (`11`) + `Dot(2,0)` (`15`) + strict 5-reg 2-stage `Q40` sub (`16`) + `if r0 <= R2_TH` (`2`) | `122` |
| Stage 3 (`u30..u32` + pack) | `u20_q25`+pack (`5`) + `ip10`+`u10_q25`+pack (`20`) + `ip30`+`u30_q25`+`-u10*ip30`+pack (`28`) + `DotAdd(3,1)` (`16`) + `u31_q18`+`-u21*proj31`+pack (`14`) + `DotAdd(3,2)` (`16`) + 4-row `u20*a*b` (`36`) + `u32_q19` (`3`) + pack `r0, r1` (`14`) | `152` |
| `loop_s3` (`17` misses) | `17 × (2 [s3] + 7 [d2] + 13 [d1] + 18 [d0] + 2 [test] + 5 [inc+cmp+br]) = 17 × 47` | `799` |
| `loop_s3` (`s₃ = 18` hit) | `2 + 7 + 13 + 18 + 2` | `42` |
| `hit_s3` + fallback | full `q0` (`15`) + 4-row recon (`44`) + `‖v‖₂²` (`7`) + `if r4 <= G2` (`2`) + `ReturnCol0` (`5`) | `73` |
| **Total `k = 4` (`j = 3`)** | **`2 + 13 + 51 + 122 + 152 + 799 + 42 + 73`** | **`1,254`** |

All other paths are strictly shorter:
- `k = 4, j = 0` (`R0 ≤ G2`): `2 + 13 + 5 = 20` steps.
- `k = 4, j = 1` (`branch_j1`): `≤ 2 + 13 + 51 + 65 = 131` steps.
- `k = 4, j = 2` (`branch_j2`, at most `7` iters): `≤ 2 + 13 + 51 + 122 + 26 + 6(27) + 24 + 45 = 445` steps.
- `k = 3` (`Q₂ = 6`): `≤ 330` steps; `k = 2`: `≤ 42` steps; `k = 1`: `8` steps.

Therefore, on **every** eligible basis through cutoff `n = 4`, `BabaiBlichfeldt_G131k` deterministically returns a nonzero lattice vector `v ∈ L \ {0}` with `‖v‖₂ ≤ 131,072 · |det(B_in)|^{1/k}` within **`1,254 ≤ W = 1,300` elementary steps** (`+46` steps margin) and **`S = 320` bits** of working space.
