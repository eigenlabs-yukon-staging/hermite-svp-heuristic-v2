# UnpackedFast_G4k: 1,056-Bit Zero-Pack `16 × int32` Simultaneous-Shear Direct-Label Lazy-GS L² for Cutoff 4 (`γ = 4,096`)

This submission certifies the Hermite-SVP tuple **`(n, W, S, γ) = (4, 5400, 1056, 4096/1)`** through cutoff `n = 4` (and therefore also covers cutoff `2`).

The algorithm **`UnpackedFast_G4k`** is **100% deterministic** (success probability `1 ≥ 99/100`), holds the working `4 × 4` basis in **`16` unpacked signed 32-bit registers (`512` bits — zero bit-packing, zero shift/mask overhead)** with zero Gram-matrix cache, uses **unscaled (`Q_SH = 0`) Gram–Schmidt norms** with **`Q25` (`MU_SH = 25`) single-product fixed-point arithmetic** (zero `SplitMul`, zero Pass-2 cleanup, zero Phase-3 enumeration), and terminates strictly within **`5,341 ≤ W = 5,400` elementary word-sized steps** and **`S = 1,056` bits** of working space on every eligible basis through cutoff `4`.

---

## 1. Input Domain, Cost Model, and Working Space (`S = 1,056` Bits)

For cutoff `n = 4`, every eligible basis `B_in ∈ ℤ^{k×k}` satisfies `1 ≤ k ≤ p ≤ 4`, `d = |det(B_in)| ≥ 1`, and `|B_in[r, c]| ≤ M = 131,071 = 2^{17} − 1`. Let:

```
M     = 131,071
D₁    = 4 · M² = 68,718,428,164
T     = 4,096² = 2²⁴ = 16,777,216            (early-exit squared-norm threshold)
th    = T + 1   = 16,777,217                 (active column squared-norm lower bound)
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

## 2. Concrete Algorithm (`UnpackedFast_G4k`)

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
Algorithm UnpackedFast_G4k(B_in, k):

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
  Dot(3, 0, t0, t3)                    # fresh exact t0 = g30_new [7]
  Dot(3, 3, t1, t3)                    # t1 = ||B[3]||^2 [7]
  if t1 <= T: return B[3][0..3]        # [2] (ST3_EARLY = 101)
  # Overwrite dead mu20, mu21 directly with mu30, mu31 (t1 = ||B[3]||^2 preserved!):
  t3 <- t0 << 25                       # [1]
  mu20 <- (int32)tdiv(t3, R0)          # mu30 -> mu20 [1]
  t3 <- ((int64)mu20 * t0) >> 25       # [2]
  t2 <- t1 - t3                        # t2 = proj2 (t1 = ||B[3]||^2 STILL LIVE!) [1]
  # Compute S1_new = <B[3], B[1]> - ((mu10 * g30_new) >> 25) into t0 using ONLY t3 [10 steps]:
  t0 <- ((int64)mu10 * t0) >> 25       # [2] (g30_new dead after this!)
  t3 <- smull(B[3][0], B[1][0])        # [1]
  t0 <- t3 - t0                        # [1]
  for r = 1 .. 3:                      # unrolled [6]
    t3 <- smull(B[3][r], B[1][r])      # [1]
    t0 <- t0 + t3                      # [1]  (t0 = S1_new; total = 10 steps)
  t3 <- t0 << 25                       # [1]
  mu21 <- (int32)tdiv(t3, R1)          # mu31 -> mu21 [1]
  t3 <- ((int64)mu21 * t0) >> 25       # [2]
  t0 <- t2 - t3                        # t0 = proj3 (t1 = ||B[3]||^2, t2 = proj2 STILL LIVE!) [1]
  t3 <- (R2 * 17) >> 6                 # (17/64) * R2 [2]
  if t0 < t3:                          # Lovasz-3 [2]
    Swap(2, 3)                         # [12]
    R2 <- t0                           # [1] (mu20 = mu30, mu21 = mu31 ALREADY WRITTEN!)
    goto state_m2                      # t1 = ||B[2]||^2, t2 = proj2 ALREADY LIVE! [1] (ST3_SWAP = 138)
  return B[0][0..3]                    # [1] (ST3_RET = 125)

state_m1:                              # Entered from swap12: t1 = ||B[1]||^2, mu10, R1 LIVE!
  t3 <- R0 >> 1                        # [1]
  if t1 < t3:                          # Lovasz-1 [2]
    Swap(0, 1)                         # [12]
    R0 <- t1                           # [1]
    goto state_1                       # [1] (M1_SWAP = 17)
  goto state_2                         # [1] (M1_ADV = 4)

state_m2:                              # Entered from swap23: t1 = ||B[2]||^2, t2 = proj2, mu20, mu21, R2 LIVE!
  t3 <- (R1 * 5) >> 4                  # [2]
  if t2 < t3:                          # Lovasz-2 [2]
    Swap(1, 2)                         # [12]
    mu10 <- mu20                       # [1]
    R1 <- t2                           # [1]
    goto state_m1                      # t1 = ||B[1]||^2 STILL LIVE! [1] (M2_SWAP = 19)
  goto state_3                         # [1] (M2_ADV = 5)
```

---

## 3. Correctness, Fixed-Point Error Closure, and Overflow Bounds (`γ = 4,096`, `Pr = 1`)

### 3.1 Lattice Membership and Nonzeroness
Every column operation is either a swap `B[i] ↔ B[j]` or an integer shear `B[i] ← B[i] − q B[j]` (`i ≠ j`), i.e., right-multiplication of `B` by unimodular integer matrices in `GL_k(ℤ)`. Thus at every step the columns of `B` form a basis of the exact input lattice `L = B_in ℤ^k`, preserving `|det B| = d ≥ 1` and guaranteeing every returned column `B[c]` belongs to `L \ {0}`.

### 3.2 Exact `r₀ / r₁ / r₂`-Cancelling `Q25` Error Closure & Length Guarantee

Let `b₀*, …, b_{k-1}*` be the exact Gram–Schmidt orthogonalization of the active basis `B`, with exact squared norms `r_j = ‖b_j*‖₂² ≤ D₁` and exact coefficients `μ_{ji} = ⟨b_j, b_i*⟩ / r_i`. Set:

```
η     = 0.5065
ε_lov = 2^{-13} = 1.220703 × 10^{-4}
e_tr  = 2^{-25} = 2.980232 × 10^{-8}
c₁ = 1/2   − η² − ε_lov = 0.24333568,
c₂ = 5/16  − η² − ε_lov = 0.05583568,
c₃ = 17/64 − η² − ε_lov = 0.00896068.
```

1. **Normal-termination length guarantee:** At normal termination, `r₁ ≥ c₁ r₀`, `r₂ ≥ c₂ r₁`, `r₃ ≥ c₃ r₂`, and `∏ r_j = d²`:
   - `k = 1`: `‖B[0]‖₂ = d^{1/1} ≤ 4,096 · d^{1/1}`.
   - `k = 2`: `‖B[0]‖₂ / d^{1/2} ≤ c₁^{-1/4} = 1.4238 ≪ 4,096`.
   - `k = 3`: `‖B[0]‖₂ / d^{1/3} ≤ (c₁² c₂)^{-1/6} = 2.5909 ≪ 4,096`.
   - `k = 4`: `‖B[0]‖₂ / d^{1/4} ≤ (c₁³ c₂² c₃)^{-1/8} = 6.3009 ≪ 4,096`.
   On any early exit (`‖B[c]‖₂² ≤ T = 2²⁴`), `‖B[c]‖₂ ≤ 4,096 ≤ 4,096 · d^{1/k}` since `d ≥ 1`.

2. **Active prefix floors and Lovász ratios (inductive invariant before any division by `R₀, R₁, R₂`):**
   - `r₀ ≥ th = 16,777,217`.
   - Whenever `state_2:` or `state_3:` executes, `‖b₁‖₂² = r₁ + μ₁₀² r₀ ≥ th`, `|μ₁₀| ≤ η`, and Lovász-1 passed (`r₁ + μ₁₀² r₀ ≥ ⌊r₀/2⌋ ≥ (1/2) r₀ − 1/2`, exact integer test). Since `ε_lov · r₀ ≥ 2,048 > 1/2`, we have both the absolute floor **`r₁ ≥ (1 − 2η²) th − η² = 8,169,086.75 > 8,169,086 = r_{1,\min}`** and the ratio **`r₀ < r₁ / c₁`**.
   - Whenever `state_3:` executes (via either `state_2 → state_3` or `state_3 → swap23 → state_m2 → state_3`), Lovász-2 passed, giving both **`r₂ ≥ c₂ r₁ ≥ c₂ · 8,169,086 = 456,126.47 > 456,126 = r_{2,\min}`** and **`r₁ < r₂ / c₂`, `r₀ < r₂ / (c₁ c₂)`**.
   - Under simultaneous shears with `|μ_{ji}| ≤ η` and `r_j ≤ D₁`:
     `‖b₀‖₂ ≤ B₀_max = 262,142`, `‖b₁‖₂ ≤ ⌈√(1 + η²) B₀_max⌉ = 293,850`, `‖b₂‖₂ ≤ ⌈√(1 + 2η²) B₀_max⌉ = 322,455`, `‖b₃‖₂ ≤ ⌈√(1 + 3η²) B₀_max⌉ = 348,721`.

3. **Exact `r₀ / r₁ / r₂`-cancelling `Q25` fixed-point error closure (zero cross-swap accumulation):**
   Every write to `(mu10, R1)` and `(mu20, mu21, R2)`—including the `state_3 → swap23 → state_m2 (no swap) → state_3` path, whose formula for `R2 ← proj3` is algebraically identical to `state_2:` Advance—recomputes directly from fresh exact integer dot products and exact `R0`, so errors never compound across swaps:
   - **`mu10`, `R1`:** `g₁₀` is exact (`|g₁₀| ≤ η r₀`), so `|err(μ₁₀)| ≤ e_tr` and `|err(R₁)| ≤ e_tr · η r₀ + 1`. Dividing by `r₁` and applying `r₀ < r₁ / c₁` cancels `r₀` and `r₁`:
     ```
     rel_{R₁} = |err(R₁)| / r₁ ≤ (e_tr η) / c₁ + 1 / r_{1,\min} = 1.845 × 10^{-7}.
     ```
   - **`mu20`, `mu21`, `R2`:** Fresh `g₂₀` is exact, so `|err(μ₂₀)| ≤ e_tr` and `|err(proj₂)| ≤ e_tr η r₀ + 1`. Fresh `g₂₁` gives `|err(S₁_new)| ≤ e_tr η r₀ + 1`, so dividing by `R₁_hat ≥ r₁ (1 − rel_{R₁})` cancels `r₁`:
     ```
     |err(μ₂₁)| ≤ e_tr + (1 + η) rel_{R₁} / (1 − rel_{R₁}) = 3.077 × 10^{-7}.
     ```
     Because `|S₁_new| ≤ η r₁`, dividing `|err(R₂)| ≤ |err(proj₂)| + |err(μ₂₁)| (η r₁ + |err(S₁_new)|) + η |err(S₁_new)| + 1` by `r₂` and applying `r₀ < r₂ / (c₁ c₂)`, `r₁ < r₂ / c₂` cancels `r₀, r₁, r₂` identically:
     ```
     rel_{R₂} = |err(R₂)| / r₂ ≤ (e_tr η)/(c₁ c₂) + (η/c₂)(|err(μ₂₁)| + rel_{R₁}) + (|err(μ₂₁)| rel_{R₁})/c₂ + 2/r_{2,\min} = 9.960 × 10^{-6}.
     ```
   - **Single-pass size-reduction closure (`|μ_{ji}'| ≤ η = 0.5065`):**
     - `state_1:` `g₁₀` and `R₀` are exact (`|μ₁₀'| ≤ 0.5000 < η`).
     - `state_2:` `|q₁| ≤ ⌈B₂_max / √r_{1,\min}⌉ = 113`. Since `|g₂₀| ≤ B₂_max √r₀` and `√r₀ / r₁ < 1 / √(c₁ r_{1,\min})`, `|err(S₁) / r₁| ≤ e_tr B₂_max / √(c₁ r_{1,\min}) + 1 / r_{1,\min} = 6.94 × 10^{-6}`, giving `|err(S₁ / R₁_hat)| ≤ 2.78 × 10^{-5}` (`|μ₂₁'| ≤ 0.50003 < η`) and `|err(g₂₀' / R₀)| ≤ 113 (e_tr + 1 / th) = 1.02 × 10^{-5}` (`|μ₂₀'| ≤ 0.50002 < η`).
     - `state_3:` `|q₂| ≤ ⌈B₃_max / √r_{2,\min} + η⌉ = 517`, `|q₁| ≤ ⌈B₃_max / √r_{1,\min} + q₂ η + η⌉ = 385`, `|q₀| ≤ ⌈B₃_max / √th + (q₂ + q₁) η + η⌉ = 543`. Using `|g₃₀| ≤ B₃_max √r₀`, `|S₁| ≤ B₃_max √r₁`, `√r₀ / r₂ < 1 / √(c₁ c₂ r_{2,\min})`, and `√r₁ / r₂ < 1 / √(c₂ r_{2,\min})`:
       ```
       |err(S₁)| / r₁ ≤ e_tr B₃_max / √(c₁ r_{1,\min}) + 1 / r_{1,\min} = 7.50 × 10^{-6},
       |err(S₂)| / r₂ ≤ (1 + η)(e_tr B₃_max / √(c₁ c₂ r_{2,\min}) + 1 / r_{2,\min})
                        + |err(μ₂₁)| · (B₃_max / √(c₂ r_{2,\min}) + 7.50 × 10^{-6} / c₂) + 1 / r_{2,\min} = 8.767 × 10^{-4},
       |err(S₂ / R₂_hat)| ≤ (8.767 × 10^{-4} + 517 · rel_{R₂}) / (1 − rel_{R₂}) = 6.026 × 10^{-3}.
       ```
       Hence **`|μ₃₂'| ≤ 0.5 + 0.006026 = 0.506026 < 0.5065 = η`**! Likewise, because `((mu21 * R1_hat) >> 25) / R1_hat` cancels `R₁_hat` against the denominator, `|err(S₁' / R₁_hat)| ≤ (7.50 × 10^{-6} + 385 rel_{R₁}) / (1 − rel_{R₁}) + 517 (|err(μ₂₁)| + e_tr + 1 / (r_{1,\min}(1 − rel_{R₁}))) = 3.163 × 10^{-4}` (`|μ₃₁'| ≤ 0.50032 < η`) and `|err(g₃₀'' / R₀)| ≤ (517 + 385)(e_tr + 1 / th) = 8.07 × 10^{-5}` (`|μ₃₀'| ≤ 0.50009 < η`).
   - **Lovász test precision (including floor-shift `≤ 1` on `>> 4` / `>> 6`):**
     - Lovász-1 (`t1 < R0 >> 1`) is **bit-exact** (`err = 0`).
     - Lovász-2 (`proj2 < (R1 * 5) >> 4`): `err_lov2 ≤ (e_tr η / c₁ + 2 / r_{1,\min}) + (5/16) rel_{R₁} = 3.645 × 10^{-7} ≪ ε_lov = 1.221 × 10^{-4}`.
     - Lovász-3 (`proj3 < (R2 * 17) >> 6`): `err_lov3 ≤ (rel_{R₂} + 1 / r_{2,\min}) + (17/64) rel_{R₂} = 1.480 × 10^{-5} ≪ ε_lov = 1.221 × 10^{-4}` (**`8.25×` margin**).

### 3.3 Negative-`proj` Cascade (Guaranteed Positive Denominators)

Suppose a swap writes a tiny or non-positive `proj` into `R1` or `R2`:
- **After `swap12 → state_m1:`:** `R1 ← proj2 = t1 − ((mu20 · g20_new) >> 25)` and `t1 = ‖b₁_new‖₂² ≥ th`. If `proj2 < 0.24 · R0`, then `t1 < (0.24 + η² + e_tr η) R0 + 1 = 0.49655 R0 + 1 < R0 >> 1` (since `0.00345 R0 ≥ 57,881 ≫ 1`), so **`state_m1:` unconditionally triggers `swap01 → state_1:`**, overwriting `R0 ← t1` without ever reading `R1`. Conversely, if `state_m1:` advances to `state_2:`, `t1 ≥ R0 >> 1` guarantees `R1 ≥ r_{1,\min} = 8,169,086 > 0`.
- **After `swap23 → state_m2:`:** `R2 ← proj3 = proj2 − ((mu31 · S1_new) >> 25)`. If `proj3 < 0.055 · R1`, then `proj2 < (0.055 + η² + 2.5 × 10^{-7}) R1 + 2 = 0.31155 R1 + 2 < (R1 * 5) >> 4` (since `(0.3125 − 0.31155) R1 ≥ 7,760 ≫ 2`), so **`state_m2:` unconditionally triggers `swap12 → state_m1:`**, overwriting `R1 ← proj2` without ever reading `R2`. Conversely, if `state_m2:` advances to `state_3:`, `proj2 ≥ (R1 * 5) >> 4` guarantees exact `r₂ ≥ r_{2,\min} = 456,126` and rounded `R2 ≥ r₂ (1 − rel_{R₂}) > 456,121 > 0`.

### 3.4 Overflow Bounds (Every Register Stays Strictly in Range)

- **`int32` basis & shears:** `|B[c][r]| ≤ 348,721 < 2^{19}`; max shear intermediate `|B[3][r]| + |q₂| B₂_max + |q₁| B₁_max + |q₀| B₀_max ≤ 3.49e5 + 517(3.23e5) + 385(2.94e5) + 543(2.63e5) = 4.23 × 10⁸ ≪ 2^{31}` (`5.08×` headroom in `int32`).
- **`int32` `mu10, mu20, mu21`:** `|μ| ≤ ⌊0.5065 · 2^{25}⌋ = 16,995,319 ≪ 2^{31}` (`126×` headroom).
- **`int64` shifts & products:** `|t0 << 25| ≤ η D₁ · 2^{25} = 1.168 × 10^{18} ≪ 2^{63}` (`7.90×` headroom); `|mu · g| ≤ 1.700 × 10^7 · (B₃_max B₀_max) = 1.554 × 10^{18} ≪ 2^{63}` (`5.94×` headroom); `|17 · R2| ≤ 17 D₁ = 1.17 × 10^{12} ≪ 2^{63}`.

---

## 4. Determinant Floors, Exact Swap Caps, and 4-Sink Kirchhoff Work Bound (`5,341 ≤ W = 5,400`)

### 4.1 Exact Swap Caps (`s₁ ≤ 11`, `s₂ ≤ 14/15`, `s₃ ≤ 20/21`)

1. **`s₁ ≤ 11` unconditionally (exact integer recurrence):** `R₀` starts at `≤ D₁ = 68,718,428,164`. Every `swap01` requires `t1 ≥ th = 16,777,217` (since `t1 ≤ T` exits early) and `t1 < R₀ >> 1`, so `R₀' ≤ ⌊R₀/2⌋ − 1`. Iterating `x ↦ ⌊x/2⌋ − 1` from `68,718,428,164`:
   - after `11` swaps: `33,553,918 ≥ th`,
   - after `12` swaps: `16,776,958 < 16,777,217 = th`.
   A 12th `swap01` is impossible on **every** path (normal or early exit), so **`s₁ ≤ 11` unconditionally**.
2. **`s₂ ≤ 14` normal (`≤ 15` on State-1/2 early exit):** `D₂ = r₀ r₁` starts at `≤ D₁² = 4.72222 × 10^{21}`. Before any `swap12` (and at normal termination), Lovász-1 holds with `r₀ ≥ th`, so `r₀ r₁ ≥ (1 − η²) th² = 0.743458 · th² = 2.09265 × 10^{14} = D_{2,\min}`. Each `swap12` multiplies `D₂` by `≤ δ₂ + ε_lov = 5/16 + 2^{-13} = 0.31262207`. Since `D₁² / D_{2,\min} = 2.2566 × 10^7` satisfies `(0.31262207)^{-14} = 1.1742 × 10^7 < 2.2566 × 10^7 < 3.7558 × 10^7 = (0.31262207)^{-15}`, at most **`s₂ ≤ 14`** swaps occur when `D₂` ends `≥ D_{2,\min}` (normal and State-3 early exit), and at most **`s₂ ≤ 15`** when the final `swap12` drops `D₂` below `D_{2,\min}` before an early exit in State 1/2.
3. **`s₃ ≤ 20` normal (`≤ 21` on early exit) via elementary 3-case `D₃` floor:** Normalize `a = r₀ / th ≥ 1`, `b = r₁ / th ≥ max(c₁ a, 1 − η² a)`, `c = r₂ / th ≥ max(c₂ b, 1 − η²(a + b))`. For any `S ≥ 3.0` and `a + b ≥ S`, setting `a_crit = S / (1 + c₁)`:
   - if `a ≥ a_crit`, `b ≥ c₁ a` yields `a b ≥ c₁ a_crit²` and `a b² ≥ c₁² a_crit³`;
   - if `1 ≤ a < a_crit`, `b ≥ S − a` yields `a b ≥ min(S − 1, c₁ a_crit²) = c₁ a_crit²` and `a b² ≥ a(S − a)² ≥ min((S − 1)², c₁² a_crit³) = c₁² a_crit³` (since `d/da[a(S − a)²] = (S − a)(S − 3a)` is `> 0` on `[1, S/3]` and `< 0` on `[S/3, a_crit]`, so the minimum occurs at an endpoint, and `(S − 1)² > 5 > c₁² a_crit³`).
   Splitting on `S₁ = 3.41` and `S₂ = 3.71`:
   - **Case 1 (`a + b ≤ 3.41`):** `a b ≥ 0.743458` and `c ≥ 1 − 0.25654225 · 3.41 = 0.125191 ⇒ a b c ≥ 0.09307`.
   - **Case 2 (`3.41 < a + b ≤ 3.71`):** `a b ≥ c₁ (3.41 / 1.24333568)² = 1.83037` and `c ≥ 1 − 0.25654225 · 3.71 = 0.048228 ⇒ a b c ≥ 0.088275`.
   - **Case 3 (`a + b > 3.71`):** `a b² ≥ c₁² (3.71 / 1.24333568)³ = 1.57315 ⇒ a b c ≥ c₂ · 1.57315 = 0.087837 > 0.08783`.
   Thus **`D₃ ≥ 0.08783 · th³ = 4.14766 × 10^{20} = D_{3,\min}`** holds before every `swap23` and at normal termination. Since `D₁³ / D_{3,\min} = 7.8238 × 10^{11}` satisfies `(17/64 + 2^{-13})^{-20} = 3.2406 × 10^{11} < 7.8238 × 10^{11} < 1.2194 × 10^{12} = (17/64 + 2^{-13})^{-21}`, we have **`s₃ ≤ 20` at normal termination** and **`s₃ ≤ 21` on any early exit**.

### 4.2 Exact 4-Sink Kirchhoff Flow Conservation (`5,341 ≤ W = 5,400`)

Block costs for `k = 4` (verified instruction-by-instruction in §2.2):
```
Init = 27
ST1_SWAP = 47,   ST1_ADV = 40,   ST1_EARLY = 31,   M1_SWAP = 17,   M1_ADV = 4
ST2_SWAP = 89,   ST2_ADV = 89,   ST2_EARLY = 66,   M2_SWAP = 19,   M2_ADV = 5
ST3_SWAP = 138,  ST3_RET = 125,  ST3_EARLY = 101
```

Let `s₁ = a₁ + b₁` (`a₁` from `ST1_SWAP`, `b₁` from `M1_SWAP`), `s₂ = a₂ + b₂` (`a₂` from `ST2_SWAP`, `b₂` from `M2_SWAP`), and `s₃` from `ST3_SWAP`, with `0 ≤ b₁ ≤ min(s₁, s₂)` and `0 ≤ b₂ ≤ min(s₂, s₃)`. Kirchhoff node conservation yields exact linear step totals in `(s₁, s₂, s₃, b₁, b₂)` with marginal coefficients `Δ_{b₁} = −47 + 40 + 17 − 4 = +6 > 0` and `Δ_{b₂} = −89 + 89 + 19 − 5 = +14 > 0` (hence maximized at `b₁ = s₁`, `b₂ = s₂`):
- **Normal `k = 4` (`ST3_RET`, `s₁ ≤ 11, s₂ ≤ 14, s₃ ≤ 20`):**
  `W = (27 + 40 + 89 + 125) + 11(53) + 14(107) + 20(143) = 281 + 583 + 1,498 + 2,860 = 5,222 ≤ 5,400`.
- **State-3 early exit (`ST3_EARLY`, `s₁ ≤ 11, s₂ ≤ 14, s₃ ≤ 21`, conservative DOMINANT SINK):**
  `W = (27 + 40 + 89 + 101) + 11(53) + 14(107) + 21(143) = 257 + 583 + 1,498 + 3,003 = 5,341 ≤ 5,400` (`+59` steps margin!).
- **State-2 early exit (`ST2_EARLY`, `s₁ ≤ 11, s₂ ≤ 15, s₃ ≤ 21`):**
  `W = (27 + 40 + 66) + 11(53) + 15(107) + 21(143) = 133 + 583 + 1,605 + 3,003 = 5,324 ≤ 5,400`.
- **State-1 early exit (`ST1_EARLY`, `s₁ ≤ 11, s₂ ≤ 15, s₃ ≤ 21`):**
  `W = (27 + 31) + 11(53) + 15(107) + 21(143) = 58 + 583 + 1,605 + 3,003 = 5,249 ≤ 5,400`.
- **Lower dimensions:** `k = 3` (`s₃ = 0, s₂ ≤ 15, s₁ ≤ 11`): `≤ 2,290` steps; `k = 2` (`s₂ = s₃ = 0, s₁ ≤ 11`): `≤ 620` steps; `k = 1` / Init early exit: `≤ 28` steps.

Therefore, on **every** eligible basis through cutoff `n = 4`, `UnpackedFast_G4k` deterministically returns a nonzero lattice vector `v ∈ L \ {0}` with `‖v‖₂ ≤ 4,096 · |det(B_in)|^{1/k}` within **`5,341 ≤ W = 5,400` elementary steps** and **`S = 1,056` bits** of working space.
