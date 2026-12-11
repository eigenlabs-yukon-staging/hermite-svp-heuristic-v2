# UnpackedFast_G1k: 1,056-Bit Zero-Pack Asymmetric `Q5/Q27/Q22` Direct-Label Lazy-GS L² for Cutoff 4 (`γ = 1,024`)

This submission certifies the Hermite-SVP tuple **`(n, W, S, γ) = (4, 7500, 1056, 1024/1)`** through cutoff `n = 4` (and therefore also covers cutoff `2`).

The algorithm **`UnpackedFast_G1k`** is **100% deterministic** (success probability `1 ≥ 99/100`), holds the working `4 × 4` basis in **`16` unpacked signed 32-bit registers (`512` bits — zero bit-packing, zero shift/mask overhead)** with zero Gram-matrix cache, uses an **asymmetric zero-split fixed-point scheme** (exact unscaled integer `R0`, `Q5`-scaled `R1, R2`, `Q27` coefficients `mu10, mu20`, and `Q22` coefficient `mu21` — **zero `SplitMul`, zero Pass-2 cleanup, zero Phase-3 enumeration**), and terminates strictly within **`7,433 ≤ W = 7,500` elementary word-sized steps** and **`S = 1,056` bits** of working space on every eligible basis through cutoff `4`.

---

## 1. Input Domain, Cost Model, and Working Space (`S = 1,056` Bits)

For cutoff `n = 4`, every eligible basis `B_in ∈ ℤ^{k×k}` satisfies `1 ≤ k ≤ p ≤ 4`, `d = |det(B_in)| ≥ 1`, and `|B_in[r, c]| ≤ M = 131,071 = 2^{17} − 1`. Let:

```
M      = 131,071
D₁     = 4 · M² = 68,718,428,164
T      = 1,024² = 2²⁰ = 1,048,576            (early-exit squared-norm threshold)
th     = T + 1   = 1,048,577                 (active column squared-norm lower bound)
Q_SH   = 5                                   (2^5 = 32; Q5 scaling for R1, R2, S1, S2, proj2, proj3)
MU0    = 27                                  (2^27 = 134,217,728; Q27 scaling for mu10, mu20, mu30)
MU1    = 22                                  (2^22 = 4,194,304; Q22 scaling for mu21, mu31; MU0 - Q_SH = 22)
δ      = (δ₁, δ₂, δ₃) = (1/2, 11/32, 17/64)  (tiered Lovász schedule)
```

### Cost Model
Under `rules.md`, each elementary operation on word-sized integers counts as **1 step**:
- `load` from read-only `B_in` into a register: `1` step,
- integer arithmetic/bitwise/move (`add`, `sub`, `mul`, `smull`, `tdiv`, `shl`, `sar`, `mov`): `1` step each (native signed 32-bit registers feed 64-bit ALU ops directly without extra sign-extension steps, identical to `smull`),
- `cmp` (`1` step) and conditional branch `br` (`1` step) are counted separately (`2` steps per conditional branch), plus `1` step for an unconditional jump `jmp` / `goto`,
- `return`: `1` step.

All helpers (`Dot`, `RoundDiv`, `Swap`, `Shear1`, `Shear2`, `Shear3`) are statically inlined (zero call-stack space), and the algorithm dispatches once at entry into `k`-specialized unrolled code paths (`main_k4`, `main_k3`, `main_k2`, `k = 1`) so all fixed-count loops over `r = 0 .. k-1` incur zero loop-counter or branch overhead.

### Static Working Memory (`S = 1,056` Bits)
- **`B[0..3][0..3]`**: `16` unpacked signed 32-bit registers (`16 × 32 = 512` bits), holding the `k` active basis columns `b₀, …, b_{k-1}` and serving directly as the return buffer (zero separate output allocation).
- **`R0, R1, R2`**: `3` signed 64-bit registers (`3 × 64 = 192` bits) holding exact unscaled `R0 = ‖B[0]‖₂²` and `Q5`-scaled Gram–Schmidt squared norms `R1, R2`.
- **`mu10, mu20, mu21`**: `3` signed 32-bit registers (`3 × 32 = 96` bits) holding `Q27` signed `mu10, mu20` and `Q22` signed `mu21`.
- **`t0, t1, t2, t3`**: `4` signed 64-bit scratch registers (`4 × 64 = 256` bits), each also addressable as two signed 32-bit halves `tX_lo`, `tX_hi`.
- **Total peak working memory at every instruction:** `512 + 192 + 96 + 256 = 1,056` bits (`S = 1,056`).

---

## 2. Concrete Algorithm (`UnpackedFast_G1k`)

### 2.1 Unpacked Register-to-Register Primitives

```
Helper Dot(c1, c2, dst, tmp):          # computes <B[c1], B[c2]> -> dst (clobbers tmp)
  dst <- smull(B[c1][0], B[c2][0])
  for r = 1 .. k-1:                    # unrolled per k
    tmp <- smull(B[c1][r], B[c2][r])
    dst <- dst + tmp
  # k=4 cost: 4 smull + 3 add = 7 steps (k=3: 5, k=2: 3).

Helper RoundDiv(num, den, dst_half, tmp):   # round-half-away-from-zero nearest int to num / den
  tmp <- den >> 1                      # [1]
  if num >= 0:                         # [2: cmp + br]
    tmp <- num + tmp                   # [1]
    goto rdiv_div                      # [1]
  else:
    tmp <- num - tmp                   # [1]
  rdiv_div:
  dst_half <- (int32)tdiv(tmp, den)    # [1]
  # Worst-case cost (pos arm): 6 steps (neg arm: 5 steps). Preserves num (if num != tmp) and den.

Helper Swap(c1, c2):                   # swaps columns B[c1] <-> B[c2] using t3_lo
  for r = 0 .. k-1:                    # unrolled per k
    t3_lo <- B[c1][r]; B[c1][r] <- B[c2][r]; B[c2][r] <- t3_lo
  # k=4 cost: 12 steps (k=3: 9, k=2: 6).

Helper Shear1(q0):                     # B[1] <- B[1] - q0 * B[0], using t3_lo
  for r = 0 .. k-1:
    t3_lo <- q0 * B[0][r]; B[1][r] <- B[1][r] - t3_lo
  # k=4 cost: 8 steps.

Helper Shear2(q1, q0):                 # B[2] <- B[2] - q1 * B[1] - q0 * B[0], using t3_lo
  for r = 0 .. k-1:
    t3_lo <- q1 * B[1][r]; B[2][r] <- B[2][r] - t3_lo
    t3_lo <- q0 * B[0][r]; B[2][r] <- B[2][r] - t3_lo
  # k=4 cost: 16 steps.

Helper Shear3(q2, q1, q0):             # B[3] <- B[3] - q2*B[2] - q1*B[1] - q0*B[0], using t3_lo
  for r = 0 .. 3:
    t3_lo <- q2 * B[2][r]; B[3][r] <- B[3][r] - t3_lo
    t3_lo <- q1 * B[1][r]; B[3][r] <- B[3][r] - t3_lo
    t3_lo <- q0 * B[0][r]; B[3][r] <- B[3][r] - t3_lo
  # k=4 cost: 24 steps.
```

### 2.2 Direct-Label Lazy-GS L² State Machine (Asymmetric `Q5 / Q27 / Q22`)

```
Algorithm UnpackedFast_G1k(B_in, k):

  # --- TOP-LEVEL DIMENSION DISPATCH (selects k-specialized unrolled code path) ---
  if k == 4: goto main_k4              # [2: cmp + br]
  if k == 3: goto main_k3              # [2]
  if k == 2: goto main_k2              # [2]
  B[0][0] <- B_in[0, 0]                # k = 1 [1]
  return B[0][0..0]                    # [1] (total k=1: 8 steps)

  # Specialized k=4 code path (main_k2 and main_k3 are the identical k-unrolled
  # specializations, returning B[0][0..1] upon passing Lovasz-1 in state_1 for k=2,
  # and returning B[0][0..2] upon passing Lovasz-2 in state_2 for k=3):
main_k4:
  # --- INIT (k=4 total including entry dispatch: 2 + 16 + 7 + 2 = 27 steps) ---
  for c = 0 .. 3, r = 0 .. 3:          # 16 unrolled loads [16]
    B[c][r] <- B_in[r, c]
  Dot(0, 0, R0, t1)                    # R0 = ||B[0]||^2 (exact integer) [7]
  if R0 <= T: return B[0][0..3]        # [2] (early exit: +1 ret)
  # Fall through directly into state_1:

state_1:
  Dot(1, 0, t0, t3)                    # t0 = g10 = <B[1], B[0]> [7]
  RoundDiv(t0, R0, t2_lo, t3)          # t2_lo = q0 [6]
  Shear1(t2_lo)                        # B[1] -= q0 * B[0] [8]
  Dot(1, 1, t1, t3)                    # t1 = ||B[1]||^2 [7]
  if t1 <= T: return B[1][0..3]        # [2] (ST1_EARLY = 31)
  t3 <- R0 >> 1                        # [1]
  if t1 < t3:                          # Lovasz-1 (delta_1 = 1/2 exact integer test) [2]
    Swap(0, 1)                         # [12]
    R0 <- t1                           # [1]
    goto state_1                       # [1] (ST1_SWAP = 47)
  # Advance to state_2: exact g10' = t0 - q0 * R0, Q27 mu10, Q5 R1
  t3 <- (int64)t2_lo * R0              # [1]
  t0 <- t0 - t3                        # exact <B[1], B[0]> after shear [1]
  t3 <- t0 << 27                       # [1]
  mu10 <- (int32)tdiv(t3, R0)          # Q27 mu10 [1]
  t3 <- ((int64)mu10 * t0) >> 22       # Q5 (mu10 * g10') (27 - 5 = 22!) [2]
  R1 <- (t1 << 5) - t3                 # Q5 R1 [2] (ST1_ADV = 41; falls through to state_2)

state_2:
  Dot(2, 0, t0, t3)                    # t0 = g20 (int) [7]
  Dot(2, 1, t1, t3)                    # t1 = g21 (int) [7]
  t3 <- ((int64)mu10 * t0) >> 22       # Q5 (mu10 * g20) [2]
  t1 <- (t1 << 5) - t3                 # t1 = Q5 S1 [2]
  RoundDiv(t1, R1, t2_lo, t3)          # t2_lo = q1 (both Q5) [6]
  t3 <- ((int64)mu10 * R0) >> 27       # approx g10 (int) [2]
  t3 <- (int64)t2_lo * t3              # q1 * g10_approx [1]
  t0 <- t0 - t3                        # t0 = g20' (int) [1]
  RoundDiv(t0, R0, t2_hi, t3)          # t2_hi = q0 [6]
  Shear2(t2_lo, t2_hi)                 # simultaneous shear B[2] -= q1*B[1] + q0*B[0] [16]
  Dot(2, 0, t0, t3)                    # fresh exact t0 = g20_new [7]
  Dot(2, 2, t1, t3)                    # t1 = ||B[2]||^2 (int) [7]
  if t1 <= T: return B[2][0..3]        # [2] (ST2_EARLY = 67)
  t3 <- t0 << 27                       # [1]
  mu20 <- (int32)tdiv(t3, R0)          # Q27 mu20 [1]
  t3 <- ((int64)mu20 * t0) >> 22       # Q5 (mu20 * g20_new) [2]
  t2 <- (t1 << 5) - t3                 # t2 = Q5 proj2 (t1 = ||B[2]||^2 preserved!) [2]
  t3 <- (R1 * 11) >> 5                 # (11/32) * R1 (Q5) [2]
  if t2 < t3:                          # Lovasz-2 (delta_2 = 11/32) [2]
    Swap(1, 2)                         # [12]
    mu10 <- mu20                       # [1]
    R1 <- t2                           # [1]
    goto state_m1                      # t1 = ||B[1]||^2 ALREADY LIVE! [1] (ST2_SWAP = 91)
  # Advance to state_3: compute Q22 mu21, Q5 R2 (t0 = g20_new, t2 = Q5 proj2; t1, t3 free)
  Dot(2, 1, t1, t3)                    # fresh exact t1 = g21_new [7]
  t3 <- ((int64)mu10 * t0) >> 22       # Q5 [2]
  t1 <- (t1 << 5) - t3                 # t1 = Q5 S1_new [2]
  t3 <- t1 << 22                       # [1]
  mu21 <- (int32)tdiv(t3, R1)          # Q22 mu21 [1]
  t3 <- ((int64)mu21 * t1) >> 22       # Q5 [2]
  R2 <- t2 - t3                        # Q5 R2 [1] (ST2_ADV = 92; falls through to state_3)

state_3:
  Dot(3, 0, t0, t3)                    # t0 = g30 (int) [7]
  Dot(3, 1, t1, t3)                    # t1 = g31 (int) [7]
  Dot(3, 2, t2, t3)                    # t2 = g32 (int) [7]
  t3 <- ((int64)mu10 * t0) >> 22       # Q5 [2]
  t1 <- (t1 << 5) - t3                 # t1 = Q5 S1 [2]
  t3 <- ((int64)mu20 * t0) >> 22       # Q5 [2]
  t2 <- (t2 << 5) - t3                 # Q5 [2]
  t3 <- ((int64)mu21 * t1) >> 22       # Q5 [2]
  t2 <- t2 - t3                        # t2 = Q5 S2 [1]
  RoundDiv(t2, R2, t2_lo, t3)          # t2_lo = q2 (both Q5) [6]
  t3 <- ((int64)mu21 * R1) >> 22       # Q5 [2]
  t3 <- (int64)t2_lo * t3              # Q5 [1]
  t1 <- t1 - t3                        # t1 = Q5 S1' [1]
  RoundDiv(t1, R1, t2_hi, t3)          # t2_hi = q1 (both Q5) [6]
  t3 <- ((int64)mu20 * R0) >> 27       # approx g20 (int) [2]
  t3 <- (int64)t2_lo * t3              # [1]
  t0 <- t0 - t3                        # [1]
  t3 <- ((int64)mu10 * R0) >> 27       # approx g10 (int) [2]
  t3 <- (int64)t2_hi * t3              # [1]
  t0 <- t0 - t3                        # t0 = g30'' (int) [1]
  RoundDiv(t0, R0, t1_lo, t3)          # t1_lo = q0 [6]
  Shear3(t2_lo, t2_hi, t1_lo)          # simultaneous shear B[3] -= q2*B[2]+q1*B[1]+q0*B[0] [24]
  Dot(3, 0, t0, t3)                    # fresh exact t0 = g30_new [7]
  Dot(3, 3, t1, t3)                    # t1 = ||B[3]||^2 (int) [7]
  if t1 <= T: return B[3][0..3]        # [2] (ST3_EARLY = 103)
  # Overwrite dead mu20, mu21 directly with Q27 mu30, Q22 mu31 (t1 = ||B[3]||^2 preserved!):
  t3 <- t0 << 27                       # [1]
  mu20 <- (int32)tdiv(t3, R0)          # Q27 mu30 -> mu20 [1]
  t3 <- ((int64)mu20 * t0) >> 22       # Q5 [2]
  t2 <- (t1 << 5) - t3                 # t2 = Q5 proj2 (t1 = ||B[3]||^2 STILL LIVE!) [2]
  # Compute Q5 S1_new = (<B[3], B[1]> << 5) - ((mu10 * g30_new) >> 22) into t0 using ONLY t3 [14 steps]:
  t0 <- ((int64)mu10 * t0) >> 22       # [2] (g30_new dead after this!)
  t3 <- smull(B[3][0], B[1][0]) << 5   # [2]
  t0 <- t3 - t0                        # [1]
  for r = 1 .. 3:                      # unrolled [9]
    t3 <- smull(B[3][r], B[1][r]) << 5 # [2]
    t0 <- t0 + t3                      # [1]  (t0 = Q5 S1_new; total = 14 steps)
  t3 <- t0 << 22                       # [1]
  mu21 <- (int32)tdiv(t3, R1)          # Q22 mu31 -> mu21 [1]
  t3 <- ((int64)mu21 * t0) >> 22       # Q5 [2]
  t0 <- t2 - t3                        # t0 = Q5 proj3 (t1, t2 STILL LIVE!) [1]
  t3 <- (R2 * 17) >> 6                 # (17/64) * R2 (Q5) [2]
  if t0 < t3:                          # Lovasz-3 (delta_3 = 17/64) [2]
    Swap(2, 3)                         # [12]
    R2 <- t0                           # [1] (mu20 = mu30, mu21 = mu31 ALREADY WRITTEN!)
    goto state_m2                      # t1 = ||B[2]||^2, t2 = Q5 proj2 ALREADY LIVE! [1] (ST3_SWAP = 145)
  return B[0][0..3]                    # [1] (ST3_RET = 132)

state_m1:                              # Entered from swap12: t1 = ||B[1]||^2, mu10, R1 LIVE!
  t3 <- R0 >> 1                        # [1]
  if t1 < t3:                          # Lovasz-1 [2]
    Swap(0, 1)                         # [12]
    R0 <- t1                           # [1]
    goto state_1                       # [1] (M1_SWAP = 17)
  goto state_2                         # [1] (M1_ADV = 4)

state_m2:                              # Entered from swap23: t1 = ||B[2]||^2, t2 = Q5 proj2, mu20, mu21, R2 LIVE!
  t3 <- (R1 * 11) >> 5                 # [2]
  if t2 < t3:                          # Lovasz-2 [2]
    Swap(1, 2)                         # [12]
    mu10 <- mu20                       # [1]
    R1 <- t2                           # [1]
    goto state_m1                      # t1 = ||B[1]||^2 STILL LIVE! [1] (M2_SWAP = 19)
  goto state_3                         # [1] (M2_ADV = 5)
```

---

## 3. Correctness, Asymmetric `Q5/Q27/Q22` Error Closure, and Overflow Bounds (`γ = 1,024`, `Pr = 1`)

### 3.1 Lattice Membership and Nonzeroness
Every column operation is a swap or integer shear (`GL_k(ℤ)` unimodular right-multiplication), so `B` always generates `L = B_in ℤ^k` with `|det B| = d ≥ 1`, guaranteeing every returned column belongs to `L \ {0}`.

### 3.2 Exact `r₀ / r₁ / r₂`-Cancelling Asymmetric Error Closure & Length Guarantee

Let `b₀*, …, b_{k-1}*` be the exact Gram–Schmidt orthogonalization of `B` with exact squared norms `r_j = ‖b_j*‖₂² ≤ D₁` and coefficients `μ_{ji} = ⟨b_j, b_i*⟩ / r_i`. Set:

```
η     = 0.512
ε_lov = 2^{-13} = 1.220703 × 10^{-4}
e₀    = 2^{-27} = 7.450581 × 10^{-9}   (Q27 truncation unit for mu10, mu20, mu30)
e₁    = 2^{-22} = 2.384186 × 10^{-7}   (Q22 truncation unit for mu21, mu31)
u_tr  = 2^{-5}  = 0.03125              (1 ulp in Q5 in real units)
c₁ = 1/2   − η² − ε_lov = 0.23773393,
c₂ = 11/32 − η² − ε_lov = 0.08148393,
c₃ = 17/64 − η² − ε_lov = 0.00335893.
```

1. **Normal-termination length guarantee:** At normal termination, `r₁ ≥ c₁ r₀`, `r₂ ≥ c₂ r₁`, `r₃ ≥ c₃ r₂`, and `∏ r_j = d²`:
   - `k = 1`: `‖B[0]‖₂ = d^{1/1} ≤ 1,024 · d^{1/1}`.
   - `k = 2`: `‖B[0]‖₂ / d^{1/2} ≤ c₁^{-1/4} = 1.4322 ≪ 1,024`.
   - `k = 3`: `‖B[0]‖₂ / d^{1/3} ≤ (c₁² c₂)^{-1/6} = 2.4517 ≪ 1,024`.
   - `k = 4`: `‖B[0]‖₂ / d^{1/4} ≤ (c₁³ c₂² c₃)^{-1/8} = 6.5377 ≪ 1,024`.
   On any early exit (`‖B[c]‖₂² ≤ T = 2²⁰`), `‖B[c]‖₂ ≤ 1,024 ≤ 1,024 · d^{1/k}` since `d ≥ 1`.

2. **Active prefix floors and Lovász ratios (before any division by `R₀, R₁, R₂`):**
   - `r₀ ≥ th = 1,048,577`.
   - Whenever `state_2:` or `state_3:` executes, `‖b₁‖₂² = r₁ + μ₁₀² r₀ ≥ th`, `|μ₁₀| ≤ η`, and Lovász-1 passed (`r₁ + μ₁₀² r₀ ≥ ⌊r₀/2⌋ ≥ (1/2) r₀ − 1/2`). Since `ε_lov · r₀ ≥ 128 > 1/2`, we have both **`r₁ ≥ (1 − 2η²) th − η² = 498,820.39 > 498,820 = r_{1,\min}`** and **`r₀ < r₁ / c₁`**.
   - Whenever `state_3:` executes (via `state_2 → state_3` or `state_3 → swap23 → state_m2 → state_3`), Lovász-2 passed, giving both **`r₂ ≥ c₂ · 498,820 = 40,645.81 > 40,645 = r_{2,\min}`** and **`r₁ < r₂ / c₂`, `r₀ < r₂ / (c₁ c₂)`**.
   - Under simultaneous shears with `|μ_{ji}| ≤ η` and `r_j ≤ D₁`:
     `‖b₀‖₂ ≤ B₀_max = 262,142`, `‖b₁‖₂ ≤ ⌈√(1 + η²) B₀_max⌉ = 294,504`, `‖b₂‖₂ ≤ ⌈√(1 + 2η²) B₀_max⌉ = 323,646`, `‖b₃‖₂ ≤ ⌈√(1 + 3η²) B₀_max⌉ = 350,373`.

3. **Exact `r₀ / r₁ / r₂`-cancelling asymmetric error closure (zero cross-swap accumulation):**
   Every write to `(mu10, R1)` and `(mu20, mu21, R2)`—including `state_3 → swap23 → state_m2 (no swap) → state_3`—recomputes directly from fresh exact integer dot products and exact `R0`, so errors never compound across swaps. Measuring `R1, R2, S1, S2, proj2, proj3` in real units (stored value divided by `2⁵ = 32`, with shift truncation `≤ u_tr = 2^{-5}`):
   - **`mu10`, `R1`:** `g₁₀` is exact (`|g₁₀| ≤ η r₀`), so `|err(μ₁₀)| ≤ e₀` and `|err(R₁)| ≤ e₀ η r₀ + u_tr`. Dividing by `r₁` using `r₀ < r₁ / c₁`:
     ```
     rel_{R₁} = |err(R₁)| / r₁ ≤ (e₀ η) / c₁ + u_tr / r_{1,\min} = 7.870 × 10^{-8}.
     ```
   - **`mu20`, `mu21`, `R2`:** Fresh `g₂₀` is exact (`|err(μ₂₀)| ≤ e₀`, `|err(proj₂)| ≤ e₀ η r₀ + u_tr`), and fresh `g₂₁` gives `|err(S₁_new)| ≤ e₀ η r₀ + u_tr`. Dividing by `R₁_hat ≥ r₁ (1 − rel_{R₁})` cancels `r₁`:
     ```
     |err(μ₂₁)| ≤ e₁ + (1 + η) rel_{R₁} / (1 − rel_{R₁}) = 3.575 × 10^{-7}.
     ```
     Since `|S₁_new| ≤ η r₁`, dividing `|err(R₂)|` by `r₂` using `r₀ < r₂ / (c₁ c₂)` and `r₁ < r₂ / c₂` cancels `r₀, r₁, r₂`:
     ```
     rel_{R₂} = |err(R₂)| / r₂ ≤ (e₀ η)/(c₁ c₂) + (η/c₂)(|err(μ₂₁)| + rel_{R₁}) + (|err(μ₂₁)| rel_{R₁})/c₂ + 2 u_tr / r_{2,\min} = 4.475 × 10^{-6}.
     ```
   - **Single-pass size-reduction closure (`|μ_{ji}'| ≤ η = 0.512`):**
     - `state_1:` `g₁₀` and `R₀` are exact (`|μ₁₀'| ≤ 0.5000 < η`).
     - `state_2:` `|q₁| ≤ ⌈B₂_max / √r_{1,\min} + η⌉ = 459`. Using `|g₂₀| ≤ B₂_max √r₀` and `√r₀ / r₁ < 1 / √(c₁ r_{1,\min})`, `|err(S₁) / r₁| ≤ e₀ B₂_max / √(c₁ r_{1,\min}) + u_tr / r_{1,\min} = 7.065 × 10^{-6}`, giving `|err(S₁ / R₁_hat)| ≤ 4.32 × 10^{-5}` (`|μ₂₁'| ≤ 0.50005 < η`) and `|err(g₂₀' / R₀)| ≤ 459 (e₀ + 1 / th) = 4.42 × 10^{-4}` (`|μ₂₀'| ≤ 0.50045 < η`).
     - `state_3:` `|q₂| ≤ ⌈B₃_max / √r_{2,\min} + η⌉ = 1,739`, `|q₁| ≤ ⌈B₃_max / √r_{1,\min} + q₂ η + η⌉ = 1,387`, `|q₀| ≤ ⌈B₃_max / √th + (q₂ + q₁) η + η⌉ = 1,944`. Using `|g₃₀| ≤ B₃_max √r₀`, `|S₁| ≤ B₃_max √r₁`, `√r₀ / r₂ < 1 / √(c₁ c₂ r_{2,\min})`, and `√r₁ / r₂ < 1 / √(c₂ r_{2,\min})`:
       ```
       |err(S₁)| / r₁ ≤ e₀ B₃_max / √(c₁ r_{1,\min}) + u_tr / r_{1,\min} = 7.643 × 10^{-6},
       |err(S₂)| / r₂ ≤ (1 + η)(e₀ B₃_max / √(c₁ c₂ r_{2,\min}) + u_tr / r_{2,\min})
                        + |err(μ₂₁)| · (B₃_max / √(c₂ r_{2,\min}) + 7.643 × 10^{-6} / c₂) + u_tr / r_{2,\min} = 2.319 × 10^{-3},
       |err(S₂ / R₂_hat)| ≤ (2.319 × 10^{-3} + 1,739 · rel_{R₂}) / (1 − rel_{R₂}) = 1.0101 × 10^{-2}.
       ```
       Hence **`|μ₃₂'| ≤ 0.5 + 0.010101 = 0.510101 < 0.512 = η`**! Likewise, because `((mu21 * R1_hat) >> 22) / R1_hat` cancels `R₁_hat` against the denominator, `|err(S₁' / R₁_hat)| ≤ (7.643 × 10^{-6} + 1,387 rel_{R₁}) / (1 − rel_{R₁}) + 1,739 (|err(μ₂₁)| + e₁ + u_tr / (r_{1,\min}(1 − rel_{R₁}))) = 1.262 × 10^{-3}` (`|μ₃₁'| ≤ 0.50127 < η`) and `|err(g₃₀'' / R₀)| ≤ (1,739 + 1,387)(e₀ + 1 / th) = 3.005 × 10^{-3}` (`|μ₃₀'| ≤ 0.50301 < η`).
   - **Lovász test precision (including floor-shift `≤ u_tr` on `>> 5` / `>> 6`):**
     - Lovász-1 (`t1 < R0 >> 1`) is **bit-exact** (`err = 0`).
     - Lovász-2 (`proj2 < (R1 * 11) >> 5`): `err_lov2 ≤ (e₀ η / c₁ + 2 u_tr / r_{1,\min}) + (11/32) rel_{R₁} = 1.684 × 10^{-7} ≪ ε_lov = 1.221 × 10^{-4}`.
     - Lovász-3 (`proj3 < (R2 * 17) >> 6`): `err_lov3 ≤ (rel_{R₂} + u_tr / r_{2,\min}) + (17/64) rel_{R₂} = 6.433 × 10^{-6} ≪ ε_lov = 1.221 × 10^{-4}` (**`19.0×` margin**).

### 3.3 Negative-`proj` Cascade (Guaranteed Positive Denominators)

Suppose a swap writes a tiny or non-positive `Q5` `proj` into `R1` or `R2`:
- **After `swap12 → state_m1:`:** `R1 ← proj2 = (t1 << 5) − ((mu20 · g20_new) >> 22)` and `t1 = ‖b₁_new‖₂² ≥ th`. In real units, if `proj2 / 32 < 0.23 · R0`, then `t1 < (0.23 + η² + e₀ η) R0 + u_tr = 0.49215 R0 + 0.032 < R0 >> 1` (since `0.00785 R0 ≥ 8,231 ≫ 1`), so **`state_m1:` unconditionally triggers `swap01 → state_1:`**, overwriting `R0 ← t1` without ever reading `R1`. Conversely, if `state_m1:` advances to `state_2:`, `t1 ≥ R0 >> 1` guarantees exact `r₁ ≥ r_{1,\min} = 498,820` and `R1 / 32 ≥ r₁ (1 − rel_{R₁}) > 498,819 > 0`.
- **After `swap23 → state_m2:`:** `R2 ← proj3 = proj2 − ((mu31 · S1_new) >> 22)`. In real units, if `proj3 / 32 < 0.080 · (R1 / 32)`, then `proj2 / 32 < (0.080 + η² + 2.5 × 10^{-7})(R1 / 32) + 2 u_tr = 0.34215 (R1 / 32) + 0.063 < ((R1 * 11) >> 5) / 32` (since `(11/32 − 0.34215) r_{1,\min} ≥ 798 ≫ 1`), so **`state_m2:` unconditionally triggers `swap12 → state_m1:`**, overwriting `R1 ← proj2` without ever reading `R2`. Conversely, if `state_m2:` advances to `state_3:`, `proj2 ≥ (R1 * 11) >> 5` guarantees exact `r₂ ≥ r_{2,\min} = 40,645` and `R2 / 32 ≥ r₂ (1 − rel_{R₂}) > 40,644 > 0`.

### 3.4 Overflow Bounds (Every Register Stays Strictly in Range)

- **`int32` basis & shears:** `|B[c][r]| ≤ 350,373 < 2^{19}`; max shear intermediate `|B[3][r]| + |q₂| B₂_max + |q₁| B₁_max + |q₀| B₀_max ≤ 350,373 + 1,739(323,646) + 1,387(294,504) + 1,944(262,142) = 1,481,251,863 < 2^{31} = 2,147,483,647` (`1.45×` headroom in `int32`).
- **`int32` `mu10, mu20` (`Q27`) and `mu21` (`Q22`):** `|μ_{i,0}| ≤ ⌊0.512 · 2^{27}⌋ = 68,719,476 ≪ 2^{31}` (`31×` headroom); `|μ_{i,1}| ≤ ⌊0.512 · 2^{22}⌋ = 2,147,483 ≪ 2^{31}` (`1,000×` headroom).
- **`int64` shifts & products:**
  - `|g_{i,0} << 27| ≤ η D₁ · 2^{27} = 4.723 × 10^{18} < 2^{63}` (`1.95×` headroom),
  - `|S₁_new << 22| ≤ (η D₁ + 263) · 2⁵ · 2^{22} = 4.723 × 10^{18} < 2^{63}` (`1.95×` headroom, including `|err(S₁_new)| ≤ 263` real units),
  - `|mu_{i,0} · g₃₀| ≤ 68,719,476 · (B₃_max B₀_max) = 6.312 × 10^{18} < 2^{63}` (`1.46×` headroom),
  - `|mu₂₁ · S₁_q5| ≤ 2,147,483 · (B₃_max B₀_max + 685) · 32 = 6.312 × 10^{18} < 2^{63}` (`1.46×` headroom, including `|err(S₁)| ≤ 685` real units),
  - `|17 · R2| ≤ 17 · 32 D₁ = 3.74 × 10^{13} ≪ 2^{63}`.

---

## 4. Determinant Floors, Exact Swap Caps, and 4-Sink Kirchhoff Work Bound (`7,433 ≤ W = 7,500`)

### 4.1 Exact Swap Caps (`s₁ ≤ 15`, `s₂ ≤ 21/22`, `s₃ ≤ 26/27`)

1. **`s₁ ≤ 15` unconditionally (exact integer recurrence):** `R₀` starts at `≤ D₁ = 68,718,428,164`. Every `swap01` requires `t1 ≥ th = 1,048,577` and `t1 < R₀ >> 1`, so `R₀' ≤ ⌊R₀/2⌋ − 1`. Iterating `x ↦ ⌊x/2⌋ − 1` from `68,718,428,164`:
   - after `15` swaps: `2,097,118 ≥ th`,
   - after `16` swaps: `1,048,558 < 1,048,577 = th`.
   A 16th `swap01` is impossible on **every** path, so **`s₁ ≤ 15` unconditionally**.
2. **`s₂ ≤ 21` normal (`≤ 22` on State-1/2 early exit):** `D₂ = r₀ r₁` starts at `≤ D₁² = 4.72222 × 10^{21}`. Before any `swap12` (and at normal termination), `r₀ r₁ ≥ (1 − η²) th² = 0.737856 · th² = 8.11283 × 10^{11} = D_{2,\min}`. Each `swap12` multiplies `D₂` by `≤ δ₂ + ε_lov = 11/32 + 2^{-13} = 0.34387207`. Since `D₁² / D_{2,\min} = 5.8207 × 10^9` satisfies `(0.34387207)^{-21} = 5.4408 × 10^9 < 5.8207 × 10^9 < 1.5822 × 10^{10} = (0.34387207)^{-22}`, at most **`s₂ ≤ 21`** swaps occur when `D₂` ends `≥ D_{2,\min}` (normal and State-3 early exit), and at most **`s₂ ≤ 22`** before an early exit in State 1/2.
3. **`s₃ ≤ 26` normal (`≤ 27` on early exit) via elementary 3-case `D₃` floor:** Normalize `a = r₀ / th ≥ 1`, `b = r₁ / th ≥ max(c₁ a, 1 − η² a)`, `c = r₂ / th ≥ max(c₂ b, 1 − η²(a + b))`. For any `S ≥ 3.0` and `a + b ≥ S`, setting `a_crit = S / (1 + c₁)`:
   - if `a ≥ a_crit`, `b ≥ c₁ a` yields `a b ≥ c₁ a_crit²` and `a b² ≥ c₁² a_crit³`;
   - if `1 ≤ a < a_crit`, `b ≥ S − a` yields `a b ≥ min(S − 1, c₁ a_crit²) = c₁ a_crit²` and `a b² ≥ a(S − a)² ≥ min((S − 1)², c₁² a_crit³) = c₁² a_crit³` (since `d/da[a(S − a)²] = (S − a)(S − 3a)` is `> 0` on `[1, S/3]` and `< 0` on `[S/3, a_crit]`, and `(S − 1)² > 5 > c₁² a_crit³`).
   Splitting on `S₁ = 3.25` and `S₂ = 3.56`:
   - **Case 1 (`a + b ≤ 3.25`):** `a b ≥ 0.737856` and `c ≥ 1 − 0.262144 · 3.25 = 0.148032 ⇒ a b c ≥ 0.109226`.
   - **Case 2 (`3.25 < a + b ≤ 3.56`):** `a b ≥ c₁ (3.25 / 1.23773393)² = 1.63909` and `c ≥ 1 − 0.262144 · 3.56 = 0.066767 ⇒ a b c ≥ 0.109437`.
   - **Case 3 (`a + b > 3.56`):** `a b² ≥ c₁² (3.56 / 1.23773393)³ = 1.34477 ⇒ a b c ≥ c₂ · 1.34477 = 0.109577`.
   Thus **`D₃ ≥ 0.10922 · th³ = 1.25922 × 10^{17} = D_{3,\min}`** holds before every `swap23` and at normal termination. Since `D₁³ / D_{3,\min} = 2.5770 × 10^{15}` satisfies `(17/64 + 2^{-13})^{-26} = 9.2007 × 10^{14} < 2.5770 × 10^{15} < 3.4622 × 10^{15} = (17/64 + 2^{-13})^{-27}`, we have **`s₃ ≤ 26` at normal termination** and **`s₃ ≤ 27` on any early exit**.

### 4.2 Exact 4-Sink Kirchhoff Flow Conservation (`7,433 ≤ W = 7,500`)

Block costs for `k = 4` (verified instruction-by-instruction in §2.2):
```
Init = 27
ST1_SWAP = 47,   ST1_ADV = 41,   ST1_EARLY = 31,   M1_SWAP = 17,   M1_ADV = 4
ST2_SWAP = 91,   ST2_ADV = 92,   ST2_EARLY = 67,   M2_SWAP = 19,   M2_ADV = 5
ST3_SWAP = 145,  ST3_RET = 132,  ST3_EARLY = 103
```

Let `s₁ = a₁ + b₁` (`a₁` from `ST1_SWAP`, `b₁` from `M1_SWAP`), `s₂ = a₂ + b₂` (`a₂` from `ST2_SWAP`, `b₂` from `M2_SWAP`), and `s₃` from `ST3_SWAP`, with `0 ≤ b₁ ≤ min(s₁, s₂)` and `0 ≤ b₂ ≤ min(s₂, s₃)`. Kirchhoff node conservation yields exact linear step totals in `(s₁, s₂, s₃, b₁, b₂)` with marginal coefficients `Δ_{b₁} = −47 + 41 + 17 − 4 = +7 > 0` and `Δ_{b₂} = −91 + 92 + 19 − 5 = +15 > 0` (maximized at `b₁ = s₁`, `b₂ = s₂`, giving swap weights `w₁ = 54`, `w₂ = 110`, `w₃ = 150`):
- **Normal `k = 4` (`ST3_RET`, `s₁ ≤ 15, s₂ ≤ 21, s₃ ≤ 26`):**
  `W = (27 + 41 + 92 + 132) + 15(54) + 21(110) + 26(150) = 292 + 810 + 2,310 + 3,900 = 7,312 ≤ 7,500`.
- **State-3 early exit (`ST3_EARLY`, `s₁ ≤ 15, s₂ ≤ 21, s₃ ≤ 27`, conservative DOMINANT SINK):**
  `W = (27 + 41 + 92 + 103) + 15(54) + 21(110) + 27(150) = 263 + 810 + 2,310 + 4,050 = 7,433 ≤ 7,500` (`+67` steps margin!).
- **State-2 early exit (`ST2_EARLY`, `s₁ ≤ 15, s₂ ≤ 22, s₃ ≤ 27`):**
  `W = (27 + 41 + 67) + 15(54) + 22(110) + 27(150) = 135 + 810 + 2,420 + 4,050 = 7,415 ≤ 7,500`.
- **State-1 early exit (`ST1_EARLY`, `s₁ ≤ 15, s₂ ≤ 22, s₃ ≤ 27`):**
  `W = (27 + 31) + 15(54) + 22(110) + 27(150) = 58 + 810 + 2,420 + 4,050 = 7,338 ≤ 7,500`.
- **Lower dimensions:** `k = 3` (`s₃ = 0, s₂ ≤ 22, s₁ ≤ 15`): `≤ 3,360` steps; `k = 2` (`s₂ = s₃ = 0, s₁ ≤ 15`): `≤ 840` steps; `k = 1` / Init early exit: `≤ 28` steps.

Therefore, on **every** eligible basis through cutoff `n = 4`, `UnpackedFast_G1k` deterministically returns a nonzero lattice vector `v ∈ L \ {0}` with `‖v‖₂ ≤ 1,024 · |det(B_in)|^{1/k}` within **`7,433 ≤ W = 7,500` elementary steps** and **`S = 1,056` bits** of working space.
