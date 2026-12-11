# UnpackedFast_G65k: 1,056-Bit Zero-Pack `16 × int32` Simultaneous-Shear Direct-Label Lazy-GS L² for Cutoff 4 (`γ = 65,536`)

This submission certifies the Hermite-SVP tuple **`(n, W, S, γ) = (4, 2200, 1056, 65536/1)`** through cutoff `n = 4` (and therefore also covers cutoff `2`).

The algorithm **`UnpackedFast_G65k`** is **100% deterministic** (success probability `1 ≥ 99/100`), holds the working `4 × 4` basis in **`16` unpacked signed 32-bit registers (`512` bits — zero bit-packing, zero shift/mask overhead)** with zero Gram-matrix cache, uses **unscaled (`Q_SH = 0`) Gram–Schmidt norms** with **`Q25` (`MU_SH = 25`) single-product fixed-point arithmetic** (zero `SplitMul`, zero Pass-2 cleanup, zero Phase-3 enumeration), and terminates strictly within **`2,103 ≤ W = 2,200` elementary word-sized steps** and **`S = 1,056` bits** of working space on every eligible basis through cutoff `4`.

---

## 1. Input Domain, Cost Model, and Working Space (`S = 1,056` Bits)

For cutoff `n = 4`, every eligible basis `B_in ∈ ℤ^{k×k}` satisfies `1 ≤ k ≤ p ≤ 4`, `d = |det(B_in)| ≥ 1`, and `|B_in[r, c]| ≤ M = 131,071 = 2^{17} − 1`. Let:

```
M     = 131,071
D₁    = 4 · M² = 68,718,428,164
T     = 65,536² = 2³² = 4,294,967,296        (early-exit squared-norm threshold)
th    = T + 1   = 4,294,967,297              (active column squared-norm lower bound)
MU_SH = 25                                   (2^25 = 33,554,432; Q25 scaling for mu)
δ     = (δ₁, δ₂, δ₃) = (1/2, 5/16, 17/64)    (tiered Lovász schedule)
```

### Cost Model
Under `rules.md`, each elementary operation on word-sized integers counts as **1 step**:
- `load` from read-only `B_in` into a register: `1` step,
- integer arithmetic/bitwise/move (`add`, `sub`, `mul`, `smull`, `tdiv`, `shl`, `sar`, `mov`): `1` step each (native signed 32-bit registers feed 64-bit ALU ops directly without extra sign-extension steps, identical to `smull`),
- `cmp` (`1` step) and conditional branch `br` (`1` step) are counted separately (`2` steps per conditional branch), plus `1` step for an unconditional jump `jmp` / `goto`,
- `return`: `1` step.

All helpers (`Dot`, `RoundDiv`, `Swap`, `Shear1`, `Shear2`, `Shear3`) are statically inlined (zero call-stack space), and the algorithm dispatches once at entry into `k`-specialized unrolled code paths (`main_k4`, `main_k3`, `main_k2`, `k = 1`) so all fixed-count loops over `r = 0 .. k-1` incur zero loop-counter or branch overhead.

### Static Working Memory (`S = 1,056` Bits)
- **`B[0..3][0..3]`**: `16` unpacked signed 32-bit registers (`16 × 32 = 512` bits), holding the `k` active basis columns `b₀, …, b_{k-1}`. Because every output is an active basis column `B[c][0..k-1]`, `B` also serves directly as the return buffer (zero separate output allocation).
- **`R0, R1, R2`**: `3` signed 64-bit registers (`3 × 64 = 192` bits) holding unscaled (`Q_SH = 0`) Gram–Schmidt squared norms.
- **`mu10, mu20, mu21`**: `3` signed 32-bit registers (`3 × 32 = 96` bits) holding `Q25` signed Gram–Schmidt coefficients.
- **`t0, t1, t2, t3`**: `4` signed 64-bit scratch registers (`4 × 64 = 256` bits), each also addressable as two signed 32-bit halves `tX_lo`, `tX_hi`.
- **Total peak working memory at every instruction:** `512 + 192 + 96 + 256 = 1,056` bits (`S = 1,056`).

---

## 2. Concrete Algorithm (`UnpackedFast_G65k`)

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

### 2.2 Direct-Label Lazy-GS L² State Machine

```
Algorithm UnpackedFast_G65k(B_in, k):

  # --- TOP-LEVEL DIMENSION DISPATCH (selects k-specialized unrolled code path) ---
  if k == 4: goto main_k4              # [2: cmp + br]
  if k == 3: goto main_k3              # [2]
  if k == 2: goto main_k2              # [2]
  B[0][0] <- B_in[0, 0]                # k = 1 [1]
  return B[0][0..0]                    # [1] (total k=1: 8 steps)

  # Specialized k=4 code path (main_k2 and main_k3 are the identical k-unrolled
  # specializations, returning B[0][0..1] upon passing Lovasz-1 in state_1/m1 for k=2,
  # and returning B[0][0..2] upon passing Lovasz-2 in state_2/m2 for k=3):
main_k4:
  # --- INIT (k=4 total including entry dispatch: 2 + 16 + 7 + 2 = 27 steps) ---
  for c = 0 .. 3, r = 0 .. 3:          # 16 unrolled loads [16]
    B[c][r] <- B_in[r, c]
  Dot(0, 0, R0, t1)                    # R0 = ||B[0]||^2 [7]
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
  # Advance to state_2: exact g10' = t0 - q0 * R0, mu10, R1
  t3 <- (int64)t2_lo * R0              # [1]
  t0 <- t0 - t3                        # exact <B[1], B[0]> after shear [1]
  t3 <- t0 << 25                       # [1]
  mu10 <- (int32)tdiv(t3, R0)          # Q25 mu10 [1]
  t3 <- ((int64)mu10 * t0) >> 25       # [2]
  R1 <- t1 - t3                        # [1] (ST1_ADV = 40; falls through to state_2)

state_2:
  Dot(2, 0, t0, t3)                    # t0 = g20 [7]
  Dot(2, 1, t1, t3)                    # t1 = g21 [7]
  t3 <- ((int64)mu10 * t0) >> 25       # [2]
  t1 <- t1 - t3                        # t1 = S1 [1]
  RoundDiv(t1, R1, t2_lo, t3)          # t2_lo = q1 [6]
  t3 <- ((int64)mu10 * R0) >> 25       # approx g10 [2]
  t3 <- (int64)t2_lo * t3              # q1 * g10_approx [1]
  t0 <- t0 - t3                        # t0 = g20' [1]
  RoundDiv(t0, R0, t2_hi, t3)          # t2_hi = q0 [6]
  Shear2(t2_lo, t2_hi)                 # simultaneous shear B[2] -= q1*B[1] + q0*B[0] [16]
  Dot(2, 0, t0, t3)                    # fresh exact t0 = g20_new [7]
  Dot(2, 2, t1, t3)                    # t1 = ||B[2]||^2 [7]
  if t1 <= T: return B[2][0..3]        # [2] (ST2_EARLY = 66)
  t3 <- t0 << 25                       # [1]
  mu20 <- (int32)tdiv(t3, R0)          # Q25 mu20 [1]
  t3 <- ((int64)mu20 * t0) >> 25       # [2]
  t2 <- t1 - t3                        # t2 = proj2 (t1 = ||B[2]||^2 preserved!) [1]
  t3 <- (R1 * 5) >> 4                  # (5/16) * R1 [2]
  if t2 < t3:                          # Lovasz-2 [2]
    Swap(1, 2)                         # [12]
    mu10 <- mu20                       # [1]
    R1 <- t2                           # [1]
    goto state_m1                      # t1 = ||B[1]||^2 ALREADY LIVE! [1] (ST2_SWAP = 89)
  # Advance to state_3: compute mu21, R2 (t0 = g20_new, t2 = proj2; t1, t3 free)
  Dot(2, 1, t1, t3)                    # fresh exact t1 = g21_new [7]
  t3 <- ((int64)mu10 * t0) >> 25       # [2]
  t1 <- t1 - t3                        # t1 = S1_new [1]
  t3 <- t1 << 25                       # [1]
  mu21 <- (int32)tdiv(t3, R1)          # Q25 mu21 [1]
  t3 <- ((int64)mu21 * t1) >> 25       # [2]
  R2 <- t2 - t3                        # [1] (ST2_ADV = 89; falls through to state_3)

state_3:
  Dot(3, 0, t0, t3)                    # t0 = g30 [7]
  Dot(3, 1, t1, t3)                    # t1 = g31 [7]
  Dot(3, 2, t2, t3)                    # t2 = g32 [7]
  t3 <- ((int64)mu10 * t0) >> 25       # [2]
  t1 <- t1 - t3                        # t1 = S1 [1]
  t3 <- ((int64)mu20 * t0) >> 25       # [2]
  t2 <- t2 - t3                        # [1]
  t3 <- ((int64)mu21 * t1) >> 25       # [2]
  t2 <- t2 - t3                        # t2 = S2 [1]
  RoundDiv(t2, R2, t2_lo, t3)          # t2_lo = q2 [6]
  t3 <- ((int64)mu21 * R1) >> 25       # [2]
  t3 <- (int64)t2_lo * t3              # [1]
  t1 <- t1 - t3                        # t1 = S1' [1]
  RoundDiv(t1, R1, t2_hi, t3)          # t2_hi = q1 [6]
  t3 <- ((int64)mu20 * R0) >> 25       # [2]
  t3 <- (int64)t2_lo * t3              # [1]
  t0 <- t0 - t3                        # [1]
  t3 <- ((int64)mu10 * R0) >> 25       # [2]
  t3 <- (int64)t2_hi * t3              # [1]
  t0 <- t0 - t3                        # t0 = g30'' [1]
  RoundDiv(t0, R0, t1_lo, t3)          # t1_lo = q0 [6]
  Shear3(t2_lo, t2_hi, t1_lo)          # simultaneous shear B[3] -= q2*B[2]+q1*B[1]+q0*B[0] [24]
  # mu20 and mu21 are now DEAD (either overwritten on swap23 or we return B[0] immediately!)
  Dot(3, 0, t0, t3)                    # fresh exact t0 = g30_new [7]
  Dot(3, 3, t1, t3)                    # t1 = ||B[3]||^2 [7]
  if t1 <= T: return B[3][0..3]        # [2] (ST3_EARLY = 101)
  t3 <- t0 << 25                       # [1]
  mu20 <- (int32)tdiv(t3, R0)          # mu30 written directly into dead mu20 [1]
  Dot(3, 1, t2, t3)                    # fresh exact t2 = g31_new [7]
  t3 <- ((int64)mu10 * t0) >> 25       # [2]
  t2 <- t2 - t3                        # t2 = S1_new [1]
  t3 <- t2 << 25                       # [1]
  mu21 <- (int32)tdiv(t3, R1)          # mu31 written directly into dead mu21 [1]
  t3 <- ((int64)mu20 * t0) >> 25       # [2]
  t0 <- t1 - t3                        # t0 = proj2 (t1 = ||B[3]||^2 preserved!) [1]
  t3 <- ((int64)mu21 * t2) >> 25       # [2]
  t2 <- t0 - t3                        # t2 = proj3 [1]
  t3 <- (R2 * 17) >> 6                 # (17/64) * R2 [2]
  if t2 < t3:                          # Lovasz-3 [2]
    Swap(2, 3)                         # [12]
    R2 <- t2                           # [1]
    t2 <- t0                           # t2 = proj2 for state_m2 (t1 = ||B[2]||^2 preserved!) [1]
    goto state_m2                      # [1] (ST3_SWAP = 139)
  return B[0][0..3]                    # normal termination! [1] (ST3_RET = 125)

state_m1:                              # entered ONLY from swap12; t1 = ||B[1]||^2 > T live!
  t3 <- R0 >> 1                        # [1]
  if t1 < t3:                          # Lovasz-1 [2]
    Swap(0, 1)                         # [12]
    R0 <- t1                           # [1]
    goto state_1                       # [1] (M1_SWAP = 17)
  goto state_2                         # [1] (M1_ADV = 4)

state_m2:                              # entered ONLY from swap23; t1 = ||B[2]||^2 > T, t2 = proj2 live!
  t3 <- (R1 * 5) >> 4                  # [2]
  if t2 < t3:                          # Lovasz-2 [2]
    Swap(1, 2)                         # [12]
    mu10 <- mu20                       # [1]
    R1 <- t2                           # [1]
    goto state_m1                      # t1 = ||B[1]||^2 STILL LIVE! [1] (M2_SWAP = 19)
  goto state_3                         # [1] (M2_ADV = 5)
```

---

## 3. Correctness, Fixed-Point Error Closure, and Negative-`proj` Cascade

### 3.1 Lattice Membership, Nonzeroness, and Active Norm Monotonicity

Every transformation on `B` is either an exact integer column shear `B[j] ← B[j] − ∑_{i<j} q_i B[i]` or a column swap `B[j−1] ↔ B[j]` (exact unimodular integer operations, verified overflow-free in §3.4). Thus `B` remains a full-rank basis of `L = B_in · ℤ^k` at every step, and every returned column `B[c]` satisfies `v ∈ L \ {0}`.

Let `r_j = ‖b_j*‖₂²` denote the exact Gram–Schmidt squared norms of the current basis `B`. Initially `r_j ≤ ‖b_j‖₂² ≤ D₁`. Column shears leave all `r_j` invariant, and a swap `(j−1, j)` yields `r_{j−1}' = r_j + μ_{j,j−1}² r_{j−1} < r_{j−1}` and `r_j' = r_{j−1} (r_j / r_{j−1}') ≤ r_{j−1}`. Hence **`max_j r_j ≤ D₁` holds monotonically throughout execution**.

### 3.2 Active Prefix Floors, Error Closure, and Normal-Termination Length Bound

Set **`η = 0.5015`** (`η² = 0.25150225`), **`ε_lov = 2^{-13} = 1.2207 × 10^{-4}`**, and `e_tr = 2^{-25} = 2.9802 × 10^{-8}`:
```
c₁ = 1/2   − η² − ε_lov = 0.24837568,
c₂ = 5/16  − η² − ε_lov = 0.06087568,
c₃ = 17/64 − η² − ε_lov = 0.01400068.
```

1. **Normal-termination length guarantee:** At normal termination, `r₁ ≥ c₁ r₀`, `r₂ ≥ c₂ r₁`, `r₃ ≥ c₃ r₂`, and `∏ r_j = d²`:
   - `k = 1`: `‖B[0]‖₂ = d^{1/1} ≤ 65,536 · d^{1/1}`.
   - `k = 2`: `‖B[0]‖₂ / d^{1/2} ≤ c₁^{-1/4} = 1.4165 ≪ 65,536`.
   - `k = 3`: `‖B[0]‖₂ / d^{1/3} ≤ (c₁² c₂)^{-1/6} = 2.5364 ≪ 65,536`.
   - `k = 4`: `‖B[0]‖₂ / d^{1/4} ≤ (c₁³ c₂² c₃)^{-1/8} = 5.787 ≪ 65,536`.
   On any early exit (`‖B[c]‖₂² ≤ T = 2³²`), `‖B[c]‖₂ ≤ 65,536 ≤ 65,536 · d^{1/k}` since `d ≥ 1`.

2. **Active prefix floors (inductive invariant before any division by `R₀, R₁, R₂`):**
   - `r₀ ≥ th = 4,294,967,297`.
   - Whenever `state_2:` or `state_3:` executes, `‖b₁‖₂² = r₁ + μ₁₀² r₀ ≥ th`, `|μ₁₀| ≤ η`, and Lovász-1 passed (`r₁ + μ₁₀² r₀ ≥ ⌊r₀/2⌋ ≥ (1/2) r₀ − 1/2`, exact integer test!). Hence `r₁ ≥ max(th − η² r₀, (1/2 − η²) r₀ − 1/2) ≥ (1 − 2η²) th − η² = 2,134,579,419 > 2,134,051,852 = r_{1,\min}`.
   - Whenever `state_3:` executes, Lovász-2 passed, so `r₂ ≥ c₂ r₁ ≥ c₂ r_{1,\min} = 129,911,857 = r_{2,\min}`.
   - Under simultaneous shears with `|μ_{ji}| ≤ η` and `r_j ≤ D₁`:
     `‖b₀‖₂ ≤ B₀_max = 262,142`, `‖b₁‖₂ ≤ √(1 + η²) B₀_max = 293,260`, `‖b₂‖₂ ≤ √(1 + 2η²) B₀_max = 321,379`, `‖b₃‖₂ ≤ √(1 + 3η²) B₀_max = 347,228`.

3. **Exact `r₁`-cancelling `Q25` fixed-point error closure (zero cross-swap accumulation):**
   Because every write to `(mu10, R1)` and `(mu20, mu21, R2)`—including the `state_3 → swap23 → state_m2 (no swap) → state_3` path—recomputes directly from fresh exact integer dot products and exact `R0`, rounding errors never compound across swaps:
   - **`mu10`, `R1`:** `g₁₀` is exact, so `|err(μ₁₀)| ≤ e_tr`. Since `|g₁₀| ≤ η R₀ ≤ η D₁ = 3.446 × 10^{10}`, `|err(R₁)| ≤ e_tr · (η D₁) + 1 = 1,028.06 ≤ 1,029`, giving **`rel_{R₁} ≤ 1,029 / r_{1,\min} = 4.822 × 10^{-7}`**.
   - **`mu20`, `mu21`, `R2`:** Fresh `g₂₀` is exact, so `|err(μ₂₀)| ≤ e_tr` and `|err(proj₂)| ≤ 1,029`. In `state_2:` Advance, fresh `g₂₁` gives `|err(S₁_new)| ≤ 1,029`. As a function of `r₁`, `|err(μ₂₁)| ≤ e_tr + (1,029 / r₁ + η · 1,029 / r₁) / (1 − rel_{R₁})`. Because `|S₁_new| ≤ η r₁`, the product `|err(μ₂₁)| · |S₁_new|` cancels `r₁` exactly (including the second-order `|err(μ₂₁)| · |err(S₁_new)| < 0.001` term):
     ```
     |err(R₂)| ≤ 1,029 + [η e_tr D₁ + η(1 + η)·1,029 / (1 − rel_{R₁})] + η·1,029 + 1 + 0.01 ≤ 3,348,
     rel_{R₂}  ≤ 3,348 / r_{2,\min} = 2.577 × 10^{-5}.
     ```
   - **Single-pass size-reduction closure (`|μ_{ji}'| ≤ η = 0.5015`):**
     - `state_1:` `g₁₀` and `R₀` are exact (`|μ₁₀'| ≤ 0.5000 < η`).
     - `state_2:` `|q₁| ≤ ⌈B₂_max / √r_{1,\min}⌉ = 7`; `|err(S₁)| ≤ e_tr (B₂_max B₀_max) + 1 = 2,513`; `|err(S₁ / R₁_hat)| ≤ 2,513 / r_{1,\min} + 7 · rel_{R₁} = 4.56 × 10^{-6}` (`|μ₂₁'| ≤ 0.500005 < η`); `|err(g₂₀' / R₀)| ≤ 7 · (e_tr D₁ + 1) / th = 3.34 × 10^{-6}` (`|μ₂₀'| ≤ 0.500004 < η`).
     - `state_3:` `|q₂| ≤ ⌈B₃_max / √r_{2,\min}⌉ = 31`, `|q₁| ≤ 24`, `|q₀| ≤ 35`. Using `|S₁| ≤ B₃_max √r₁` for exact `r₁` cancellation:
       ```
       |err(S₂)| ≤ (e_tr B₃_max B₀_max + 1) + [e_tr B₃_max B₀_max + (1+η)·1,029·(B₃_max/√r_{1,\min})/(1 − rel_{R₁})]
                   + η(e_tr B₃_max B₀_max + 1) + 1  ≤  18,425,
       |err(S₂ / R₂_hat)| ≤ 18,425 / r_{2,\min} + 31 · rel_{R₂} / (1 − rel_{R₂}) = 9.41 × 10^{-4}.
       ```
       Hence **`|μ₃₂'| ≤ 0.5 + 9.41 × 10^{-4} = 0.500941 < 0.5015 = η`**! Likewise, because `((mu21 * R1_hat) >> 25) / R1_hat` cancels `R1_hat` against the denominator (`q₂(e_tr + 1,030 / R₁_hat) + |err(S₁)| / R₁_hat + q₁ rel_{R₁} = 2.88 × 10^{-5}`), `|err(S₁' / R₁_hat)| ≤ 3.5 × 10^{-5}` (`|μ₃₁'| ≤ 0.50004 < η`) and `|err(g₃₀'' / R₀)| ≤ 3.0 × 10^{-5}` (`|μ₃₀'| ≤ 0.50003 < η`).
   - **Lovász test precision (including floor-shift `≤ 1` on `>> 4` / `>> 6`):**
     - Lovász-1 (`t1 < R0 >> 1`) is **bit-exact** (`err = 0`).
     - Lovász-2 (`proj2 < (R1 * 5) >> 4`): `err_lov2 ≤ (1,029 + 1) / r_{1,\min} + (5/16) rel_{R₁} = 6.333 × 10^{-7} ≪ ε_lov = 1.221 × 10^{-4}`.
     - Lovász-3 (`proj3 < (R2 * 17) >> 6`): `|err(proj₃)| ≤ 3,348`, so `err_lov3 ≤ (3,348 + 1) / r_{2,\min} + (17/64) rel_{R₂} = 3.263 × 10^{-5} ≪ ε_lov = 1.221 × 10^{-4}` (**`3.7×` margin**).

### 3.3 Negative-`proj` Cascade (Guaranteed Positive Denominators)

Suppose a swap writes a tiny or non-positive `proj` into `R1` or `R2`:
- **After `swap12 → state_m1:`:** `R1 ← proj2 = t1 − ((mu20 · g20_new) >> 25)` and `t1 = ‖b₁_new‖₂² ≥ th`. If `proj2 < 0.24 · R0`, then `t1 < 0.24 R0 + η² R0 + 1,029 < 0.492 R0 < R0 >> 1`, so **`state_m1:` unconditionally triggers `swap01 → state_1:`**, overwriting `R0 ← t1` without ever reading `R1`. Conversely, if `state_m1:` advances to `state_2:`, `t1 ≥ R0 >> 1` guarantees `R1 ≥ r_{1,\min} = 2.134 × 10^9 > 0`.
- **After `swap23 → state_m2:`:** `R2 ← proj3 = proj2 − ((mu31 · S1_new) >> 25)`. If `proj3 < 0.060 · R1`, then `proj2 < 0.060 R1 + η² R1 + 2,319 < 0.312 R1 < (R1 * 5) >> 4`, so **`state_m2:` unconditionally triggers `swap12 → state_m1:`**, overwriting `R1 ← proj2` without ever reading `R2`. Conversely, if `state_m2:` advances to `state_3:`, `proj2 ≥ (R1 * 5) >> 4` guarantees `R2 ≥ r_{2,\min} = 1.299 × 10^8 > 0`.

### 3.4 Overflow Bounds (Every Register Stays Strictly in Range)

- **`int32` basis & shears:** `|B[c][r]| ≤ 347,228 < 2^{19}`; max shear intermediate `|B[3][r]| + |q₂| B₂_max + |q₁| B₁_max + |q₀| B₀_max ≤ 3.48e5 + 31(3.22e5) + 24(2.94e5) + 35(2.63e5) = 2.66 × 10^7 ≪ 2^{31}` (`80×` headroom in `int32`).
- **`int32` `mu10, mu20, mu21`:** `|μ| ≤ 0.5015 · 2^{25} = 16,827,548 ≪ 2^{31}` (`127×` headroom).
- **`int64` shifts & products:** `|t0 << 25| ≤ η D₁ · 2^{25} = 1.156 × 10^{18} ≪ 2^{63}` (`7.98×` headroom); `|mu · g| ≤ 1.683 × 10^7 · (B₃_max B₀_max) = 1.532 × 10^{18} ≪ 2^{63}` (`6.02×` headroom); `|17 · R2| ≤ 17 D₁ = 1.17 × 10^{12} ≪ 2^{63}`.

---

## 4. Determinant Floors, Exact Swap Caps, and 4-Sink Kirchhoff Work Bound (`2,103 ≤ W = 2,200`)

### 4.1 Exact Swap Caps (`s₁ ≤ 3`, `s₂ ≤ 5/6`, `s₃ ≤ 7/8`)

1. **`s₁ ≤ 3` unconditionally (exact integer recurrence):** `R₀` starts at `≤ D₁ = 68,718,428,164`. Every `swap01` requires `t1 ≥ th = 4,294,967,297` (since `t1 ≤ T` exits early) and `t1 < R₀ >> 1`, so `R₀' ≤ ⌊R₀/2⌋ − 1`:
   `68,718,428,164 → 34,359,214,081 → 17,179,607,039 → 8,589,803,518 → 4,294,901,758 < th`.
   A 4th `swap01` is impossible on **every** path (normal or early exit), so **`s₁ ≤ 3` unconditionally**.
2. **`s₂ ≤ 5` normal (`≤ 6` on State-1/2 early exit):** `D₂ = r₀ r₁` starts at `≤ D₁² = 4.72222 × 10^{21}`. Before any `swap12` (and at normal termination), Lovász-1 holds with `r₀ ≥ th`, so `r₀ r₁ ≥ min_{a ≥ 1} a · max(c₁ a, 1 − η² a) · th² = (1 − η²) th² = 0.748497 · th² = 1.38073 × 10^{19} = D_{2,\min}`. Each `swap12` multiplies `D₂` by `≤ δ₂ + ε_lov = 5/16 + 2^{-13} = 0.31262207`. Since `D₁² / D_{2,\min} = 342.01 < (0.31262207)^{-6} = 1,071.2` and `> (0.31262207)^{-5} = 334.9`, at most **`s₂ ≤ 5`** swaps occur when `D₂` ends `≥ D_{2,\min}` (normal and State-3 early exit), and at most **`s₂ ≤ 6`** when the final `swap12` drops `D₂` below `D_{2,\min}` before an early exit in State 1/2.
3. **`s₃ ≤ 7` normal (`≤ 8` on early exit) via elementary 3-case `D₃` floor:** Normalize `a = r₀ / th ≥ 1`, `b = r₁ / th ≥ max(c₁ a, 1 − η² a)`, `c = r₂ / th ≥ max(c₂ b, 1 − η²(a + b))`. Notice that for any `S ≥ 3.0` and `a + b ≥ S`, setting `a_crit = S / (1 + c₁)`:
   - if `a ≥ a_crit`, `b ≥ c₁ a` yields `a b ≥ c₁ a_crit²` and `a b² ≥ c₁² a_crit³`;
   - if `1 ≤ a < a_crit`, `b ≥ S − a` yields `a b ≥ min(S − 1, c₁ a_crit²) = c₁ a_crit²` and `a b² ≥ a(S − a)² ≥ min((S − 1)², c₁² a_crit³) = c₁² a_crit³` (since `d/da[a(S − a)²] = (S − a)(S − 3a)` is `> 0` on `[1, S/3]` and `< 0` on `[S/3, a_crit]`, so the minimum on `[1, a_crit]` occurs at an endpoint, and `a(S − a)²` at `a = 1` exceeds `5 > c₁² a_crit³`).
   Splitting on `S₁ = 3.41` and `S₂ = 3.755`:
   - **Case 1 (`a + b ≤ 3.41`):** `a b ≥ 0.748497` and `c ≥ 1 − 0.25150225 · 3.41 = 0.142377 ⇒ a b c ≥ 0.10657`.
   - **Case 2 (`3.41 < a + b ≤ 3.755`):** `a b ≥ c₁ (3.41 / 1.248376)² = 1.85296` and `c ≥ 1 − 0.25150225 · 3.755 = 0.055609 ⇒ a b c ≥ 0.10304`.
   - **Case 3 (`a + b > 3.755`):** `a b² ≥ c₁² (3.755 / 1.248376)³ = 1.67890 ⇒ a b c ≥ c₂ · 1.67890 = 0.10220`.
   Thus **`D₃ ≥ 0.10220 · th³ = 8.0971 × 10^{27} = D_{3,\min}`** holds before every `swap23` and at normal termination! Since `D₁³ / D_{3,\min} = 40,076.4 < (17/64 + 2^{-13})^{-8} = 40,202.4`, we have **`s₃ ≤ 7` at normal termination** and **`s₃ ≤ 8` on any early exit**.

### 4.2 Exact 4-Sink Kirchhoff Flow Conservation (`2,103 ≤ W = 2,200`)

Block costs for `k = 4` (verified instruction-by-instruction in §2.2):
```
Init = 27
ST1_SWAP = 47,   ST1_ADV = 40,   ST1_EARLY = 31,   M1_SWAP = 17,   M1_ADV = 4
ST2_SWAP = 89,   ST2_ADV = 89,   ST2_EARLY = 66,   M2_SWAP = 19,   M2_ADV = 5
ST3_SWAP = 139,  ST3_RET = 125,  ST3_EARLY = 101
```

Let `s₁ = a₁ + b₁` (`a₁` from `ST1_SWAP`, `b₁` from `M1_SWAP`), `s₂ = a₂ + b₂` (`a₂` from `ST2_SWAP`, `b₂` from `M2_SWAP`), and `s₃` from `ST3_SWAP`, with `0 ≤ b₁ ≤ min(s₁, s₂)` and `0 ≤ b₂ ≤ min(s₂, s₃)`. Kirchhoff node conservation yields exact linear step totals in `(s₁, s₂, s₃, b₁, b₂)` with marginal coefficients `Δ_{b₁} = −47 + 40 + 17 − 4 = +6 > 0` and `Δ_{b₂} = −89 + 89 + 19 − 5 = +14 > 0` (hence maximized at `b₁ = s₁`, `b₂ = s₂`):
- **Normal `k = 4` (`ST3_RET`, `s₁ ≤ 3, s₂ ≤ 5, s₃ ≤ 7`):**
  `W = (27 + 40 + 89 + 125) + 3(40 + 17 − 4) + 5(4 + 89 + 19 − 5) + 7(5 + 139)`
  `= 281 + 3(53) + 5(107) + 7(144) = 281 + 159 + 535 + 1,008 = 1,983 ≤ 2,200`.
- **State-3 early exit (`ST3_EARLY`, `s₁ ≤ 3, s₂ ≤ 5, s₃ ≤ 8`, DOMINANT SINK):**
  `W = (27 + 40 + 89 + 101) + 3(53) + 5(107) + 8(144) = 257 + 159 + 535 + 1,152 = 2,103 ≤ 2,200` (`+97` steps margin!).
- **State-2 early exit (`ST2_EARLY`, `s₁ ≤ 3, s₂ ≤ 6, s₃ ≤ 8`):**
  `W = (27 + 40 + 66) + 3(53) + 6(107) + 8(144) = 133 + 159 + 642 + 1,152 = 2,086 ≤ 2,200` (even conservatively allowing `s₂ = 6`).
- **State-1 early exit (`ST1_EARLY`, `s₁ ≤ 3, s₂ ≤ 6, s₃ ≤ 8`):**
  `W = (27 + 31) + 3(53) + 6(107) + 8(144) = 58 + 159 + 642 + 1,152 = 2,011 ≤ 2,200`.
- **Lower dimensions:** `k = 3` (`s₃ = 0, s₂ ≤ 6, s₁ ≤ 3`): `≤ 860` steps; `k = 2` (`s₂ = s₃ = 0, s₁ ≤ 3`): `≤ 185` steps; `k = 1` / Init early exit: `≤ 28` steps.

Therefore, on **every** eligible basis through cutoff `n = 4`, `UnpackedFast_G65k` deterministically returns a nonzero lattice vector `v ∈ L \ {0}` with `‖v‖₂ ≤ 65,536 · |det(B_in)|^{1/k}` within **`2,103 ≤ W = 2,200` elementary steps** and **`S = 1,056` bits** of working space.
