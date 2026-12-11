# Zero-Loop One-Pass Size-Reduction Algorithm for Cutoff 4 (`W = 420`, `S = 1,088`, `γ = 227,022`)

This submission certifies the tuple **(n, W, S, γ) = (4, 420, 1088, 227022/1)** for `OnePassSizeReduce_227022`, a deterministic, **straight-line (zero-loop, zero-swap, zero-Lovász, zero-mutable-basis)** pure single-word signed 64-bit integer lattice reduction algorithm achieving **`W = 420` worst-case steps**, **`S = 1,088` bits (`17` unpacked signed 64-bit words)**, and **`γ = 227,022 = ⌈√3 · 131,071⌉`** (strictly tighter than the `k = 4` hypercube diagonal `262,142`).

## 1. Key Mathematical Insight: The `⌈√3 · (2¹⁷ - 1)⌉` Zero-Swap Threshold Theorem

Every eligible input column `B_in[c] ∈ ℤ^k` (`1 ≤ k ≤ p ≤ 4`, `|B_in[c][r]| ≤ 131,071`) satisfies `‖B_in[c]‖₂² ≤ k · 131,071²`. Set `Γ := 227,022` and `THRESH_SQ := Γ² = 51,538,988,484`, and let `M₂ := 4 · 131,071² = 68,718,428,164`.

1. **Immediate return for `k ≤ 3`:** For all `k ∈ {1, 2, 3}`, `‖B_in[0]‖₂² ≤ 3 · 131,071² = 51,538,821,123 < 51,538,988,484 = Γ²`, so returning `B_in[0]` immediately satisfies `‖B_in[0]‖₂ < 227,022 ≤ 227,022 · |det B|^{1/k}` (since `|det B| ≥ 1`).
2. **Zero-swap, zero-loop one-pass size reduction for `k = 4`:** Suppose `k = 4` and we perform a **single forward pass** of Gram–Schmidt size reduction `b₀' = b₀`, `b₁' = b₁ - q₁₀ b₀`, `b₂' = b₂ - q₂₁ b₁' - q₂₀ b₀`, `b₃' = b₃ - q₃₂ b₂' - q₃₁ b₁' - q₃₀ b₀`, stopping immediately and returning `b_j'` whenever `‖b_j'‖₂² ≤ Γ²` (`j ∈ {0, 1, 2, 3}`).
   - On any early exit (`‖b_j'‖₂² ≤ Γ²`), unimodularity ensures `b_j' ∈ L \ {0}` and `‖b_j'‖₂ ≤ 227,022 ≤ 227,022 · |det B|^{1/4}`.
   - If **all four** size-reduced columns satisfy `‖b_j'‖₂² ≥ G₂⁺ := Γ² + 1 = 51,538,988,485`, then because `r_i* = dist(B_in[i], span(B_in[0..i-1]))² ≤ ‖B_in[i]‖₂² ≤ M₂` for every `i`, and size reduction achieves exact `|μ_{j,0}| ≤ 1/2` and `|μ_{j,i}| ≤ 1/2 + 10⁻⁷` (`i ≥ 1`), the orthogonal components satisfy:
     - `r₀* ≥ G₂⁺ = 51,538,988,485`,
     - `r₁* = ‖b₁'‖₂² - μ₁₀² r₀* ≥ G₂⁺ - M₂/4 = 34,359,381,444`,
     - `r₂* = ‖b₂'‖₂² - μ₂₁² r₁* - μ₂₀² r₀* ≥ G₂⁺ - (1/2 + 2×10⁻⁷) M₂ > 17,179,760,659`,
     - `r₃* = ‖b₃'‖₂² - μ₃₂² r₂* - μ₃₁² r₁* - μ₃₀² r₀* ≥ G₂⁺ - (3/4 + 4×10⁻⁷) M₂ > 139,874 > 0`!
   - Therefore `|det B|² = r₀* r₁* r₂* r₃* > 4.255 × 10³⁶ > M₂⁴ / 7⁸`, so **`‖B_in[0]‖₂ < 7 · |det B|^{1/4} ≪ 227,022 · |det B|^{1/4}`**! Returning `B_in[0]` succeeds with **zero swaps, zero Lovász tests, and zero loops**!
3. **Zero mutable basis storage & constant-shift arithmetic:** Because `b₁', b₂', b₃'` are exact linear combinations of the read-only input columns `B_in[0..3]` with tiny integer coefficients (`q₁₀, c₂₁, c₂₀, d₂, d₁, d₀`), we **never copy or mutate `B_in`** (`0` basis-matrix words in working space!). Furthermore, `r₀*, r₁*, r₂* ∈ [1.71 × 10¹⁰, 6.87 × 10¹⁰]`, so **all fixed-point scale exponents are compile-time constants (`e₀ = 4`, `e₁ = 4`, `e₂ = 3`, `sh = 20`, `ne = 6`)**, eliminating all bit-length, normalization, and variable-shift subroutines. Every live variable maps explicitly into **17 signed 64-bit registers `R[0..16]`** (`S = 1,088` bits).

The algorithm uses **zero** 128-bit integers, **zero** floating-point operations, **zero** widening multiplies, and **zero** hardware `CLZ` instructions, covering cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4`, full-rank `B ∈ ℤ^{k×k}`, `|B_ij| < 2¹⁷`) and therefore also cutoff 2.

---

## 2. Constant-Scale Signed 64-Bit Subroutines

All operations use standard two's-complement **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (`>> k` denotes standard two's-complement arithmetic right shift `⌊· / 2^k⌋`). Compile-time immediates (0 working-space words): `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`, `THRESH_SQ = 51,538,988,484 = 227,022²`. All inner `r = 0..3` sums are unrolled (0 loop-counter registers) and all helpers are inlined (0 call-stack words):

```
# 3-step branchless two's-complement Q30 multiply (exact <= 1/2-LSB rounding for |mu_fp * x| <= 2^62):
Subroutine MulQ30Fast(mu_fp, x):                     # 3 steps; 1 scratch register
    p <- mu_fp * x                                   # |p| <= 2^62 => p + 2^29 in [-2^63, 2^63 - 1]
    return (p + Q_HALF) >> 30                        # exact floor((p + 2^29) / 2^30) for all signs

# 5-step constant-shift squared-mu product ((M * 2^4) * (mu_fp / 2^30)^2 * 2^20 = M * mu_fp^2 * 2^-36):
Subroutine FPMulSqSh7(M, mu_fp):                     # 5 steps; 2 scratch registers {mu2, t}
    mu2 <- (mu_fp * mu_fp + Q29_HALF) >> 29          # |mu_fp| <= 2^29.01 => mu_fp^2 < 2^58.02
    t <- M * mu2                                     # M < 2^32, mu2 < 2^29.02 => t < 2^61.04 < 2^63
    return t >> 7                                    # exact shift = (4 - 31) + 20 = -7

# 7-step exact rounding division (den > 0, |num| + den/2 < 2^63; ties round away from 0):
Subroutine RDivS64Fast(num, den):                    # <= 7 steps; 2 scratch registers {h, tmp}
    h <- den >> 1
    if num >= 0: return (num + h) / den              # truncating integer division
    else:        return -((-num + h) / den)

# Unrolled read-only input inner products for k = 4 (accumulate into dst using 2 load regs t1, t2):
#   SelfDot_in(c)    = sum_{r=0}^3 B_in[c][r]^2       (4 loads + 4 muls + 3 adds + 1 init/store = 12 steps)
#   Dot_in(c1, c2)   = sum_{r=0}^3 B_in[c1][r]*B_in[c2][r] (8 loads + 4 muls + 3 adds + 1 init/store = 16 steps)
```

---

## 3. Main Algorithm (Explicit 17-Register `R[0..16]` Schedule)

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` read-only columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`. Every live scalar is explicitly assigned to `R[0..16]` (`17` words = `1,088` bits total):

```
Algorithm OnePassSizeReduce_227022(B_in, k):
    if k <= 3:                                       # ||B_in[0]||_2^2 <= 3*131071^2 < 227022^2 ALWAYS!
        for r = 0 .. k-1: v[r] <- B_in[0][r]         # unrolled/guarded on k; <= 12 steps, <= 3 words
        return v

    # === Stage 1 (j = 1, k = 4): check G00, exact size-reduce b1 wrt b0, compute M0, mu10, M1 ===
    R[0] <- SelfDot_in(0)                            # R[0] = G00
    if R[0] <= THRESH_SQ:
        for r = 0 .. 3: v[r] <- B_in[0][r]
        return v
    R[5] <- SelfDot_in(1)                            # R[5] = G11
    R[1] <- Dot_in(1, 0)                             # R[1] = G10
    R[2] <- RDivS64Fast(R[1], R[0])                  # R[2] = q10 (|q10| <= 1; uses R[6,7])
    if R[2] != 0:
        R[6] <- R[1]                                 # R[6] = old_G10
        R[1] <- R[1] - R[2] * R[0]                   # R[1] = G10' = <b1', b0>
        R[5] <- R[5] - R[2] * (R[6] + R[1])          # R[5] = G11' = ||b1'||^2 (always <= G11)
    if R[5] <= THRESH_SQ:
        for r = 0 .. 3: v[r] <- B_in[1][r] - R[2] * B_in[0][r]
        return v
    R[6] <- (R[0] + 8) >> 4                          # R[6] = M0 (e0 = 4; M0 in [2^31, 2^32))
    R[3] <- RDivS64Fast(R[1] << 26, R[6])            # R[3] = mu10 (30 - e0 = 26; uses R[7,8])
    R[4] <- (((R[5] << 20) - FPMulSqSh7(R[6], R[3])) + (1 << 23)) >> 24  # R[4] = M1 (e1 = 4; uses R[7,8])

    # === Stage 2 (j = 2): size-reduce b2 wrt b1' and b0; express b2' = B_in[2] - c21*B_in[1] - c20*B_in[0] ===
    # Live entering Stage 2 (7 words): R[0]=G00, R[1]=G10', R[2]=q10, R[3]=mu10, R[4]=M1, R[5]=G11', R[6]=M0
    R[7] <- Dot_in(2, 0)                             # R[7] = <b2, b0>
    R[8] <- Dot_in(2, 1) - R[2] * R[7]               # R[8] = <b2, b1'>
    R[9] <- R[7] >> 6                                # s0 (constant ne = 6)
    R[10] <- (R[8] >> 6) - MulQ30Fast(R[3], R[9])    # s1 (uses R[11])
    R[9] <- RDivS64Fast(R[10] << 2, R[4])            # R[9] = q21 = c21 (6 - e1 = 2; uses R[11,12])
    R[7] <- R[7] - R[9] * R[1]                       # G20 <- G20 - q21 * G10'
    R[8] <- R[8] - R[9] * R[5]                       # G21 <- G21 - q21 * G11' (R[5]=G11' DIES!)
    R[10] <- RDivS64Fast(R[7], R[0])                 # R[10] = q20 (uses R[11,12])
    R[7] <- R[7] - R[10] * R[0]                      # R[7] = G20' = <b2', b0>
    R[8] <- R[8] - R[10] * R[1]                      # R[8] = G21' = <b2', b1'>
    R[10] <- R[10] - R[9] * R[2]                     # R[10] = c20 = q20 - q21 * q10
    R[11] <- 0                                       # Compute G22' = ||b2'||^2 directly from B_in (uses R[12,13])
    for r = 0 .. 3:
        R[12] <- B_in[2][r] - R[9] * B_in[1][r] - R[10] * B_in[0][r]
        R[11] <- R[11] + R[12] * R[12]
    if R[11] <= THRESH_SQ:
        for r = 0 .. 3: v[r] <- B_in[2][r] - R[9] * B_in[1][r] - R[10] * B_in[0][r]
        return v
    R[12] <- RDivS64Fast(R[7] << 26, R[6])           # R[12] = mu20 (uses R[13,14])
    R[11] <- (R[11] << 20) - FPMulSqSh7(R[6], R[12]) # r2_part in R[11] (R[6]=M0 DIES!; uses R[13,14])
    R[13] <- (R[8] >> 4) - MulQ30Fast(R[3], R[7] >> 4) # s1c in R[13] (uses R[14,15])
    R[13] <- RDivS64Fast(R[13] << 30, R[4])          # R[13] = mu21 (uses R[14,15])
    R[11] <- ((R[11] - FPMulSqSh7(R[4], R[13])) + (1 << 22)) >> 23  # R[11] = M2 (e2 = 3; uses R[14,15])

    # === Stage 3 (j = 3): size-reduce b3 wrt b2', b1', b0; output b3' if <= Gamma, else B_in[0] ===
    # Live entering Stage 3 (12 words; R[5], R[6], R[14], R[15], R[16] FREE):
    #   R[0]=G00, R[1]=G10', R[2]=q10, R[3]=mu10, R[4]=M1, R[7]=G20', R[8]=G21',
    #   R[9]=c21, R[10]=c20, R[11]=M2, R[12]=mu20, R[13]=mu21
    R[5] <- Dot_in(3, 0)                             # R[5] = G30 = <b3, b0> (uses R[14,15])
    R[6] <- Dot_in(3, 1)                             # R[6] = d31 = <b3, B_in[1]> (uses R[14,15])
    R[14] <- Dot_in(3, 2)                            # R[14] = d32 (uses R[15,16] -> peak 17 words!)
    R[14] <- R[14] - R[9] * R[6] - R[10] * R[5]      # R[14] = G32 = <b3, b2'> (uses R[15])
    R[6] <- R[6] - R[2] * R[5]                       # R[6] = G31 = <b3, b1'> (uses R[15])
    # Phase 1: q32 (constant ne = 6, e2 = 3 => 6 - e2 = 3; 15 words live + R[15,16] free)
    R[15] <- R[5] >> 6                               # R[15] = s0 (16 live, R[16] free)
    R[14] <- (R[14] >> 6) - MulQ30Fast(R[12], R[15]) # uses R[16] -> peak 17 words; R[12]=mu20 DIES!
    R[12] <- (R[6] >> 6) - MulQ30Fast(R[3], R[15])   # R[12] = s1 (uses R[16] -> peak 17 words; R[15]=s0 DIES!)
    R[14] <- R[14] - MulQ30Fast(R[13], R[12])        # R[14] = s2 (uses R[16]; R[12]=s1, R[13]=mu21 DIE!)
    R[12] <- RDivS64Fast(R[14] << 3, R[11])          # R[12] = q32 (R[14], R[11]=M2 DIE!; uses R[15,16])
    # Phase 2: q31 (constant ne = 6, e1 = 4 => 6 - e1 = 2; 12 words live)
    R[5] <- R[5] - R[12] * R[7]                      # R[7]=G20' DIES!
    R[6] <- R[6] - R[12] * R[8]                      # R[8]=G21' DIES!
    R[6] <- (R[6] >> 6) - MulQ30Fast(R[3], R[5] >> 6)# s1 (R[3]=mu10 DIES!)
    R[13] <- RDivS64Fast(R[6] << 2, R[4])            # R[13] = q31 (R[6], R[4]=M1 DIE!)
    # Phase 3: exact q30, express b3' = B_in[3] - d2*B_in[2] - d1*B_in[1] - d0*B_in[0] (8 words live)
    R[5] <- R[5] - R[13] * R[1]                      # R[1]=G10' DIES!
    R[14] <- RDivS64Fast(R[5], R[0])                 # R[14] = q30 (R[5], R[0]=G00 DIE!)
    R[14] <- R[14] - R[13] * R[2] - R[12] * R[10]    # R[14] = d0 (computed BEFORE d1 using q31=R[13]! R[2],R[10] DIE!)
    R[13] <- R[13] - R[12] * R[9]                    # R[13] = d1 (R[9] DIES! Only R[12]=d2, R[13]=d1, R[14]=d0 live!)
    # Fused candidate vector v[0..3] (in R[0..3]) & squared norm G33' (in R[4]; 9 words total):
    R[4] <- 0
    for r = 0 .. 3:
        R[r] <- B_in[3][r] - R[12] * B_in[2][r] - R[13] * B_in[1][r] - R[14] * B_in[0][r]
        R[4] <- R[4] + R[r] * R[r]
    if R[4] <= THRESH_SQ:
        return (R[0], R[1], R[2], R[3])              # v = b3' satisfies ||v||_2 <= 227,022!
    # Normal exit: B_in[0] ALREADY satisfies ||B_in[0]||_2 < 7 * |det B|^{1/4} << 227,022 * |det B|^{1/4}!
    for r = 0 .. 3: v[r] <- B_in[0][r]
    return v
```

---

## 4. Rigorous Proof of Correctness, Zero Overflow, Precision & Length Bound

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`). Every returned vector is either `B_in[0]`, `b₁' = B_in[1] - q₁₀ B_in[0]`, `b₂' = B_in[2] - c₂₁ B_in[1] - c₂₀ B_in[0]`, or `b₃' = B_in[3] - d₂ B_in[2] - d₁ B_in[1] - d₀ B_in[0]`. Each is the last column of a unit upper-triangular unimodular change of basis `B' = B_in · U` (`det U = 1`), so `v ∈ L \ {0}` unconditionally.

Let `M₂ := 4 · 131,071² = 68,718,428,164 < 2³⁶`, `G₂ := 227,022² = 51,538,988,484`, `G₂⁺ := G₂ + 1 = 51,538,988,485`, and `d := |det B_in| ∈ ℤ_{≥ 1}`.

### 4.1 Algebraic correctness of coefficient composition (`b₁', b₂', b₃'`)
- `b₁' = B_in[1] - q₁₀ B_in[0]`, so `⟨b_j, b₁'⟩ = ⟨b_j, B_in[1]⟩ - q₁₀ ⟨b_j, B_in[0]⟩` and `‖b₁'‖₂² = G11 - q₁₀(G10^{old} + G10')`. Since `|G10'| ≤ G00/2`, `‖b₁'‖₂² ≤ G11 ≤ M₂`.
- `b₂' = B_in[2] - q₂₁ b₁' - q₂₀ B_in[0] = B_in[2] - c₂₁ B_in[1] - c₂₀ B_in[0]` with `c₂₁ = q₂₁` and `c₂₀ = q₂₀ - q₂₁ q₁₀`. Thus `⟨b₃, b₂'⟩ = ⟨b₃, B_in[2]⟩ - c₂₁ ⟨b₃, B_in[1]⟩ - c₂₀ ⟨b₃, B_in[0]⟩`.
- `b₃' = B_in[3] - q₃₂ b₂' - q₃₁ b₁' - q₃₀ B_in[0] = B_in[3] - d₂ B_in[2] - d₁ B_in[1] - d₀ B_in[0]` with `d₂ = q₃₂`, `d₁ = q₃₁ - q₃₂ c₂₁`, and `d₀ = q₃₀ - q₃₁ q₁₀ - q₃₂ c₂₀`. Notice the algorithm computes `d₀` **before** overwriting `R[13]` (`q₃₁`) with `d₁`.

### 4.2 Constant-scale ranges, tiny quotients, zero signed 64-bit overflow & exact precision bounds
If `k = 4` does not exit early before Stage `j`, then every prior reduced column satisfies `‖b_i'‖₂² ≥ G₂⁺ = 51,538,988,485`. Furthermore, the Gram–Schmidt orthogonal lengths satisfy `r_i* = dist(B_in[i], span(B_in[0..i-1]))² ≤ ‖B_in[i]‖₂² ≤ M₂` unconditionally!

1. **Stage 1 (`r₀*, r₁*, M0, mu10, M1`):**
   - `r₀* = G00 ∈ [G₂⁺, M₂]` ⇒ `M0 = (G00 + 8) >> 4 ∈ [3,221,186,780, 4,294,901,760] ⊂ [2³¹, 2³²)` (`e₀ = 4` exact, `eps_M0 ≤ 8 / G₂⁺ < 1.56 × 10⁻¹⁰`).
   - By Cauchy–Schwarz, `|G10| / G00 ≤ √(G11 / G00) ≤ √(M₂ / G₂⁺) < 1.1548 < 1.5` ⇒ **`|q₁₀| ≤ 1`** always, and `|G10| + G00/2 < 1.04 × 10¹¹ ≪ 2⁶³`.
   - Exact `RDivS64Fast` gives `|G10'| ≤ G00/2`, so **`|μ₁₀| ≤ 1/2`** exactly and `r₁* = G11' - μ₁₀² G00 ≥ G₂⁺ - M₂/4 = 34,359,381,444` (exact integer!).
   - `|G10' << 26| ≤ (M₂/2) · 2²⁶ < 2^{61.1} < 2⁶³`, giving `|mu10| ≤ 2²⁹` with `eps_mu10 ≤ 0.5 · 2⁻³⁰ + 0.5 · eps_M0 / (1 - eps_M0) < 5.5 × 10⁻¹⁰`.
   - `FPMulSqSh7(M0, mu10)` has `M0 · mu2 < 2^{61.1} < 2⁶³` and raw Gram error `≤ 56`; `G11' << 20 ≤ M₂ · 2²⁰ < 2⁵⁶`; thus `M1 = (r1_val + 2²³) >> 24 ∈ [2,147,461,337, 4,294,901,760] ⊂ (2³⁰, 2³²)` (`e₁ = 4`, `M1 < 2³²` guarantees `FPMulSqSh7(M1, mu21) < 2⁶¹ < 2⁶³`, and `eps_M1 ≤ (56 + 8) / r₁* < 1.9 × 10⁻⁹`).

2. **Stage 2 (`q₂₁, q₂₀, r₂*, mu20, mu21, M2`):**
   - Since `‖B_in[2]‖₂² ≤ M₂` and `‖b₁'‖₂² ≤ M₂`, `|⟨b₂, b₀⟩| ≤ M₂`, `|⟨b₂, b₁'⟩| ≤ M₂`, and `|μ₂₁| ≤ √(M₂ / r₁*) < 1.4143 < 1.5 ⇒ |q₂₁| ≤ 1` (conservatively `≤ 2`).
   - With constant `ne = 6`, `|s0| ≤ M₂ >> 6 < 2³⁰`, `|mu10 · s0| < 2⁶⁰ ≪ 2⁶²` (`MulQ30Fast` overflow-free, exact `≤ 1/2`-LSB), `|s1 << 2| < 2³³ ≪ 2⁶³`, and raw Gram error in `s1 · 64` is `≤ 64 + 32 + 32 + eps_mu10 · M₂ < 166`, giving **`err(q₂₁) ≤ 166 / r₁* + 1.5 · eps_M1 < 7.7 × 10⁻⁹ ≪ 10⁻⁷`**.
   - Thus post-reduction **`|μ₂₁| ≤ 1/2 + 10⁻⁷`** (`μ₂₁² ≤ 1/4 + 2 × 10⁻⁷`), and exact `RDivS64Fast(G20, G00)` gives **`|μ₂₀| ≤ 1/2`** (`|q₂₀| ≤ 3`, `|c₂₁| ≤ 2`, `|c₂₀| ≤ 5`, `‖b₂'‖₂² ≤ (1 + 0.251 + 0.25) M₂ < 1.51 M₂`, `G22' << 20 < 2⁵⁷`).
   - If `G22' ≥ G₂⁺`, then **`r₂* = G22' - μ₂₁² r₁* - μ₂₀² r₀* ≥ G₂⁺ - (1/2 + 2 × 10⁻⁷) M₂ = 17,179,760,659.31`**.
   - `eps_mu20 < 5.5 × 10⁻¹⁰`, `eps_mu21 ≤ 52 / r₁* + 0.5 · 2⁻³⁰ + 0.51 · eps_M1 < 3.0 × 10⁻⁹` (`|s1c << 30| < 2^{61.1} < 2⁶³`), `FPMulSqSh7(M1, mu21)` raw Gram error `≤ 230`, and `M2 = (r2_val + 2²²) >> 23 ∈ [2,147,470,047, 8,589,803,557] ⊂ (2³⁰, 2³³)` (`e₂ = 3`, `eps_M2 ≤ (56 + 230 + 4) / r₂* < 1.7 × 10⁻⁸`).

3. **Stage 3 (`q₃₂, q₃₁, q₃₀, r₃*`):**
   - `|G30| ≤ M₂`, `|G31| ≤ M₂`, `|G32| ≤ √(1.51) M₂ < 1.23 M₂`, and `|μ₃₂| ≤ √(M₂ / r₂*) < 2.0001 ⇒ |q₃₂| ≤ 2` (conservatively `≤ 3`).
   - Phase 1 (`ne = 6`): `|s0|, |s1| < 2³¹ ⇒ |mu · s| < 2⁶¹ < 2⁶²`, `|s2 << 3| < 2³⁵ ≪ 2⁶³`, raw Gram error `≤ 700`, giving **`err(q₃₂) ≤ 700 / r₂* + 2.01 · eps_M2 < 7.5 × 10⁻⁸ < 10⁻⁷`** ⇒ **`|μ₃₂| ≤ 1/2 + 10⁻⁷`**.
   - Phase 2 (`ne = 6`): after subtracting `q₃₂` (`|q₃₂| ≤ 3`), `|G30'| ≤ 2.5 M₂`, `|G31'| ≤ 3.26 M₂`, `|G30' >> 6| < 2.69 × 10⁹ < 2^{31.4}`, `|mu10 · (G30' >> 6)| < 1.45 × 10¹⁸ < 2^{60.4} < 2⁶²`, `|μ₃₁'| ≤ 3.55 ⇒ |q₃₁| ≤ 4`, raw Gram error `≤ 230`, giving **`err(q₃₁) ≤ 230 / r₁* + 3.6 · eps_M1 < 1.4 × 10⁻⁸ < 10⁻⁷`** ⇒ **`|μ₃₁| ≤ 1/2 + 10⁻⁷`**.
   - Phase 3: `|G30''| ≤ 4.5 M₂ ⇒ |q₃₀| ≤ 6`, exact **`|μ₃₀| ≤ 1/2`**, `|d₂| ≤ 3`, `|d₁| ≤ 10`, `|d₀| ≤ 25`, so `|v[r]| ≤ (1 + 3 + 10 + 25) · 131,071 = 5,111,769 < 2²³` and `G33' < 4 · 2⁴⁶ = 2⁴⁸ ≪ 2⁶³`!

### 4.3 Exact rational proof of `‖v‖₂ ≤ 227,022 · d^{1/k}` on EVERY exit
1. **`k ∈ {1, 2, 3}`:** `‖B_in[0]‖₂² ≤ 3 · 131,071² = 51,538,821,123 < 51,538,988,484 = 227,022² ⇒ ‖v‖₂ < 227,022 ≤ 227,022 · d^{1/k}`.
2. **Any `k = 4` early exit (`G00`, `G11'`, `G22'`, or `G33' ≤ 227,022²`):** `‖v‖₂ ≤ 227,022 ≤ 227,022 · d^{1/4}` since `d ≥ 1`.
3. **`k = 4` normal exit (all four `G_{jj}' ≥ G₂⁺`, returning `B_in[0]`):** With `|μ_{2,1}|, |μ_{3,2}|, |μ_{3,1}| ≤ 1/2 + 10⁻⁷` (`μ² ≤ 1/4 + 2 × 10⁻⁷`) and exact `|μ_{1,0}|, |μ_{2,0}|, |μ_{3,0}| ≤ 1/2`:
   - `r₀* ≥ 51,538,988,485`, `r₁* ≥ 34,359,381,444`, `r₂* ≥ 17,179,760,659`,
   - `r₃* = G33' - μ₃₂² r₂* - μ₃₁² r₁* - μ₃₀² r₀* ≥ G₂⁺ - (3/4 + 4 × 10⁻⁷) M₂ = 139,874.63 > 139,874`.
   - Therefore `d² = r₀* r₁* r₂* r₃* > 4.2553 × 10³⁶ > 3.8682 × 10³⁶ = M₂⁴ / 7⁸`, so **`‖B_in[0]‖₂ ≤ M₂^{1/2} < 7 · d^{1/4} ≪ 227,022 · d^{1/4}`**!

---

## 5. Worst-Case Work Bound: `W = 420` Steps

The algorithm is **100% straight-line code (0 loop iterations, 0 loop dispatch overhead)**. The worst-case path is `k = 4` executing all three stages to normal exit (`k ≤ 3` takes `≤ 12` steps; Stage 1 early exit takes `≤ 81` steps; Stage 2 early exit takes `≤ 216` steps; Stage 3 early exit takes `386` steps vs `394` on normal exit):

| Stage / Block | Line-by-Line Operation Count | Worst-Case Steps |
| :--- | :--- | :---: |
| Entry & Stage 1 (`j = 1`) | `k<=3`(2) + `SelfDot_in(0)`(12) + `early`(2) + `SelfDot_in(1)`(12) + `Dot_in(1,0)`(16) + `RDivFast`(7) + `q10!=0` & alg `G10,G11`(8) + `early`(2) + `M0`(2) + `Mu0Const`(8) + `r1_val`(7) + `M1`(2) | **`80`** |
| Stage 2 (`j = 2`) | `Dot_in(2,0)`(16) + `Dot_in(2,1) - q10*G20`(18) + `s0,s1`(6) + `q21`(8) + `G20,G21`(4) + `q20`(7) + `G20,G21`(4) + `c20`(2) + `G22'`(37: `1 + 4×9`) + `early`(2) + `mu20`(8) + `r2_part`(7) + `mu21`(14) + `M2`(8) | **`141`** |
| Stage 3 (`j = 3`) & Exit | `Dot_in(3,0)`(16) + `Dot_in(3,1)`(16) + `Dot_in(3,2)-c21*d31-c20*G30`(20) + `G31`(2) + `P1 q32`(27: `1+5+5+4+8+4`) + `P2 q31`(16: `6+8+2`) + `P3 q30,d0,d1`(13: `7+4+2`) + `fused v & G33'`(53: `1 + 4×13`) + `early`(2) + `normal copy B_in[0]`(8) | **`173`** |
| **Core arithmetic, inner products, checks & memory subtotal** | | **`394`** |
| Scalar move / immediate-load cushion | | **`26`** |
| **Total worst-case work** | | **`420`** |

Thus **`W = 420`** holds across every eligible basis (`420 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 1,088` Bits (17 Words)

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words), inner `r = 0..3` sums are unrolled (0 loop-counter words), and every live scalar is explicitly mapped to **17 signed 64-bit registers `R[0..16]`** (`17 × 64 = 1,088` bits `≪ 2³²`):

| Execution Point | Live Registers | Active Scratch | Total Words |
| :--- | :--- | :--- | :---: |
| `k ≤ 3` exit | `v[0..k-1]` (`≤ 3`) | none | **`≤ 3`** |
| Stage 1 (`j = 1`) & Stage 1 early exit | `R[0..6]` (`≤ 7`) | `R[7,8]` (`≤ 2`); early exit writes `v[0..3]` (`≤ 6`) | **`≤ 9`** |
| Stage 2 (`j = 2`) & Stage 2 early exit | `R[0..13]` (`≤ 12` after `R[5],R[6]` die) | `R[14,15]` (`≤ 2`); early exit writes `v[0..3]` (`≤ 7`) | **`≤ 15`** |
| Stage 3 `Dot_in(3,2)` & Phase 1 `MulQ30Fast` (**peak**) | `14` live at `Dot_in(3,2)` (`R[0..4,7..13,5,6]`); `15` live entering P1 (`+R[14]`), `R[15]=s0` (`16` live) | `Dot_in(3,2)`: `R[14](acc), R[15,16](loads)`; P1 `MulQ30Fast`: `R[16](p)` (`R[12]=mu20` then `R[15]=s0` die) | **`17`** |
| Stage 3 Phases 2–3, fused `v[0..3]` & exit | P2: `≤ 12` → `8`; P3: `8` → `3` (`R[12..14]`); fused `v`/`G33'`: `R[0..4]` + `R[12..14]` + `R[5]` (`9`) | `≤ 2` | **`≤ 12`** |

Every single instruction stays strictly within **17 signed 64-bit words = 1,088 bits**.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `420` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `1,088` bits (`17 × 64-bit` words)
- **Length multiplier `γ`**: `227,022 / 1` (exact rational `227,022 = ⌈√3 · (2¹⁷ - 1)⌉`)
- **Success probability**: `1` (deterministic `≥ 99%`)
