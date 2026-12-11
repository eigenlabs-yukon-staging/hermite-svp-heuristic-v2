# Sub-5,000-Step Constant-Shift Early-Stopping Gram-Permuted Single-Word 64-Bit L² Reduction (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 4900, 2688, 65536/1)** for `EarlyStopConstShiftL2_65k`, a deterministic, pure single-word signed 64-bit integer lattice reduction algorithm that **breaks the `5,000`-step barrier at `γ = 65,536`** within **`S = 2,688` bits (`42` signed 64-bit words)**. It combines:

1. **Early-stopping potential truncation at `Γ = 65,536 = 2¹⁶` (`THRESH_SQ = 2³²`) with threshold-optimized asymmetric Lovász bounds `δ = (22/32, 12/32, 9/32)` (`11/16, 3/8, 9/32`):** Whenever any basis column satisfies `‖b_i‖₂² ≤ 2³²`, the algorithm terminates immediately and returns `b_i` (`‖b_i‖₂ ≤ 65,536 ≤ 65,536 · |det B|^{1/k}`). Maintaining `‖b_i‖₂² ≥ G₂⁺ := 2³² + 1` throughout the loop bounds exact integer potential floors `d₁ ≥ G₂⁺`, `d₂ ≥ ⌈7 (G₂⁺)²/16⌉`, and `d₃ ≥ ⌈(7/16)² (123/1000) (G₂⁺)³⌉`, truncating exact swap counts to **`T₁ ≤ 7, T₂ ≤ 7, T₃ ≤ 10`** (`44` outer iterations total). On normal exit, `b₀ = B[perm[0]]` itself satisfies `‖b₀‖₂ < 3.60 · |det B|^{1/k} ≪ 65,536 · |det B|^{1/k}`, eliminating the final argmin scan.
2. **Compile-time constant-scale fixed-point arithmetic (zero bit-length or normalization routines):** Because `G₂⁺ = 2³² + 1` keeps `r₀* ∈ [2³², 2³⁶)`, `r₁* ∈ [2^{30.8}, 2³⁶)`, and `r₂* ∈ [2^{27.7}, 2³⁶)` throughout the loop, **all scale exponents are compile-time constants (`e₀ = 4`, `e₁ = 4`, `e₂ = 0`, `sh = 20`, `ne₁ = 6`, `ne₂ = 8`)**! This eliminates `BitLen64`, `CoarseBitLen4`, `CoarseBitLen5`, `CoarseSh56`, `NormFP32FromLen`, `NormFP32Hi8`, `SubTermAligned`, `DivInt`, `LovaszCmpFast`, the `L`-decrement `while` loop, and the `3` persistent exponent words `e₀, e₁, e₂`, leaving only three tiny scalar primitives (`MulQ30Fast` = `3` steps, `FPMulSqSh7` = `5` steps, `RDivS64Fast` = `7` steps) and `3`-step one-line Lovász comparisons!
3. **Complete symmetric Gram cache + column-permutation index (`42` words = `2,688` bits):** Maintaining all `10` Gram entries `G00..G33` algebraically eliminates 100% of `Dot`/`SelfDot` calls inside the reduction loop, while `perm[0..3]` replaces 16-step column swaps with 3-step scalar swaps (`37` persistent words + `≤ 5` scratch words = `42` words).

The algorithm uses **zero** 128-bit integers, **zero** floating-point operations, **zero** widening multiplies, and **zero** hardware `CLZ` instructions, covering cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4`, full-rank `B ∈ ℤ^{k×k}`, `|B_ij| < 2¹⁷`) and therefore also cutoff 2.

---

## 1. Constant-Scale Signed 64-Bit Subroutines

All operations use standard two's-complement **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (`>> k` denotes standard two's-complement arithmetic right shift `⌊· / 2^k⌋`). Compile-time immediates (0 working-space words): `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`, `THRESH_SQ = 4,294,967,296 = 2³²`. All inner vector kernels (`SelfDot`, `Dot`, `VecSubMul1`, `VecSubMul2Norm`, `VecSubMul3Norm`, copy) are unrolled/guarded on `k` (zero loop-counter words) and all helpers are inlined (zero stack words):

```
# 3-step branchless two's-complement Q30 multiply (exact <= 1/2-LSB rounding for |mu_fp * x| <= 2^62):
Subroutine MulQ30Fast(mu_fp, x):                     # 3 steps; 1 scratch word
    p <- mu_fp * x                                   # |p| <= 2^62 => p + 2^29 in [-2^63, 2^63 - 1]
    return (p + Q_HALF) >> 30                        # exact floor((p + 2^29) / 2^30) for all signs

# 5-step constant-shift squared-mu product ((M * 2^4) * (mu_fp / 2^30)^2 * 2^20 = M * mu_fp^2 * 2^-36):
Subroutine FPMulSqSh7(M, mu_fp):                     # 5 steps; 2 scratch words {mu2, t}
    mu2 <- (mu_fp * mu_fp + Q29_HALF) >> 29          # |mu_fp| <= 2^29.01 => mu_fp^2 < 2^58.02
    t <- M * mu2                                     # M < 2^32, mu2 < 2^29.02 => t < 2^61.04 < 2^63
    return t >> 7                                    # exact shift = (4 - 31) + 20 = -7

# 7-step exact rounding division (den > 0, |num| + den/2 < 2^63; ties round away from 0):
Subroutine RDivS64Fast(num, den):                    # <= 7 steps; 2 scratch words {h, tmp}
    h <- den >> 1
    if num >= 0: return (num + h) / den              # truncating integer division
    else:        return -((-num + h) / den)

# 8-step constant-e0=4 Q30 mu_j0 computation (called only after |lam| <= G00 / 2 < 2^35.01):
Subroutine Mu0Const(lam, M0):                        # <= 8 steps; 2 scratch words
    return RDivS64Fast(lam << 26, M0)                # 30 - e0 = 26; |lam << 26| < 2^61.1 < 2^63

# 14-step constant-e1=4 Q30 mu_j1 computation (called only after size reduction wrt b0, b1):
Subroutine Mu1Const(lam0, lam1, mu10, M1):           # <= 14 steps; 3 scratch words {s0c, s1c, tmp}
    s0c <- lam0 >> 4
    s1c <- (lam1 >> 4) - MulQ30Fast(mu10, s0c)       # |s1c| < 2^31.1 => |s1c << 30| < 2^61.1 < 2^63
    return RDivS64Fast(s1c << 30, M1)
```

---

## 2. Main Algorithm

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`.

Persistent working state (`37` signed 64-bit words): mutable basis `B[0..3][0..3]` (`16` words), complete Gram matrix `G00, G11, G10, G22, G20, G21, G33, G30, G31, G32` (`10` words), permutation `perm[0..3]` (`4` words), and constant-scale GS cache + state `M0, M1, M2, mu10, mu20, mu21, state` (`7` words). Scratch never exceeds `5` words (`rnew_val` carries from `j = 3` swap into `state == -2` when all other scratch words are dead), giving peak **`42` words = `2,688` bits**:

```
Algorithm EarlyStopConstShiftL2_65k(B_in, k):
    if k == 1:
        v[0] <- B_in[0][0]; return v

    # Setup: copy B_in -> B, init perm, compute initial Gram entries with early-stop checks (<= 2^32):
    for c = 0 .. k-1:
        perm[c] <- c
        for r = 0 .. k-1: B[c][r] <- B_in[c][r]
    G00 <- sum_{r=0}^{k-1} B[0][r]^2
    if G00 <= THRESH_SQ:
        for r = 0 .. k-1: v[r] <- B[0][r]
        return v
    G11 <- sum_{r=0}^{k-1} B[1][r]^2
    if G11 <= THRESH_SQ:
        for r = 0 .. k-1: v[r] <- B[1][r]
        return v
    G10 <- sum_{r=0}^{k-1} B[1][r] * B[0][r]
    if k > 2:
        G22 <- sum_{r=0}^{k-1} B[2][r]^2
        if G22 <= THRESH_SQ:
            for r = 0 .. k-1: v[r] <- B[2][r]
            return v
        G20 <- sum_{r=0}^{k-1} B[2][r] * B[0][r]
        G21 <- sum_{r=0}^{k-1} B[2][r] * B[1][r]
    if k > 3:
        G33 <- sum_{r=0}^{3} B[3][r]^2
        if G33 <= THRESH_SQ:
            for r = 0 .. 3: v[r] <- B[3][r]
            return v
        G30 <- sum_{r=0}^{3} B[3][r] * B[0][r]
        G31 <- sum_{r=0}^{3} B[3][r] * B[1][r]
        G32 <- sum_{r=0}^{3} B[3][r] * B[2][r]

    M0 <- (G00 + 8) >> 4                             # constant e0 = 4 (2 steps!)
    M1 <- 0; M2 <- 0; mu10 <- 0; mu20 <- 0; mu21 <- 0; state <- 1

    while state < k:                                 # Invariant: G00, G11, (G22, G33) >= 2^32 + 1
        if state == 1 or state == -1:
            if state == 1:
                q <- RDivS64Fast(G10, G00)
                if q != 0:
                    c1 <- perm[1]; c0 <- perm[0]
                    for r = 0 .. k-1: B[c1][r] <- B[c1][r] - q * B[c0][r]
                    old_G10 <- G10; G10 <- G10 - q * G00
                    G11 <- G11 - q * (old_G10 + G10)
                    if G11 <= THRESH_SQ:
                        for r = 0 .. k-1: v[r] <- B[c1][r]
                        return v
                    if k > 2: G21 <- G21 - q * G20
                    if k > 3: G31 <- G31 - q * G30
            if (G11 << 5) < 22 * G00:                # Exact Lovasz j = 1: delta_1 = 22/32 = 11/16
                swap(perm[0], perm[1]); swap(G00, G11)
                if k > 2: swap(G20, G21)
                if k > 3: swap(G30, G31)
                M0 <- (G00 + 8) >> 4                 # 2-step constant-e0 update (no L-loop!)
                state <- 1
            else:
                if k > 2:                            # 1 -> 2 transition (constant e1 = 4, sh = 20):
                    mu10 <- Mu0Const(G10, M0)
                    r1_val <- (G11 << 20) - FPMulSqSh7(M0, mu10)
                    M1 <- (r1_val + (1 << 23)) >> 24
                state <- 2

        elif state == 2 or state == -2:
            if state == 2:
                # Constant ne1 = 6 size reduction for j = 2:
                s0 <- G20 >> 6; s1 <- (G21 >> 6) - MulQ30Fast(mu10, s0)
                q1 <- RDivS64Fast(s1 << 2, M1)       # 6 - e1 = 2
                G20 <- G20 - q1 * G10; G21 <- G21 - q1 * G11
                q0 <- RDivS64Fast(G20, G00)
                G20 <- G20 - q0 * G00; G21 <- G21 - q0 * G10
                G22 <- 0                             # Fused VecSubMul2Norm (direct into dead G22; 4 scratch)
                for r = 0 .. k-1:
                    x <- B[perm[2]][r] - q1 * B[perm[1]][r] - q0 * B[perm[0]][r]
                    B[perm[2]][r] <- x; G22 <- G22 + x * x
                if G22 <= THRESH_SQ:
                    c2 <- perm[2]
                    for r = 0 .. k-1: v[r] <- B[c2][r]
                    return v
                if k > 3: G32 <- G32 - q1 * G31 - q0 * G30
                mu20 <- Mu0Const(G20, M0)
                mu21 <- Mu1Const(G20, G21, mu10, M1)
                rnew_val <- (G22 << 20) - FPMulSqSh7(M0, mu20)
            # Constant-shift Lovasz j = 2 (delta_2 = 12/32 = 3/8, k_sh = e1 + 20 - 5 = 19):
            if rnew_val < ((12 * M1) << 19):
                swap(perm[1], perm[2]); swap(G11, G22); swap(G10, G20)
                if k > 3: swap(G31, G32)
                state <- -1
            else:
                if k == 4:                           # 2 -> 3 transition (constant e2 = 0, sh = 20):
                    r2_val <- rnew_val - FPMulSqSh7(M1, mu21)
                    M2 <- (r2_val + (1 << 19)) >> 20 # integer approximation to r2*
                state <- 3

        else:                                        # state == 3 (k == 4)
            # Phase 1: q2 using constant ne1 = 6, e2 = 0 (6 - e2 = 6):
            s0 <- G30 >> 6
            s1 <- (G31 >> 6) - MulQ30Fast(mu10, s0)
            s2 <- ((G32 >> 6) - MulQ30Fast(mu20, s0)) - MulQ30Fast(mu21, s1)
            q2 <- RDivS64Fast(s2 << 6, M2)
            G30 <- G30 - q2 * G20; G31 <- G31 - q2 * G21

            # Phase 2: q1 using constant ne2 = 8, e1 = 4 (8 - e1 = 4):
            s0 <- G30 >> 8
            s1 <- (G31 >> 8) - MulQ30Fast(mu10, s0)
            q1 <- RDivS64Fast(s1 << 4, M1)
            G30 <- G30 - q1 * G10; G31 <- G31 - q1 * G11

            # Phase 3: exact q0, algebraic G32, fused VecSubMul3Norm (direct into dead G33; 5 scratch), early stop:
            q0 <- RDivS64Fast(G30, G00)
            G30 <- G30 - q0 * G00; G31 <- G31 - q0 * G10
            G32 <- G32 - q2 * G22 - q1 * G21 - q0 * G20
            G33 <- 0
            for r = 0 .. 3:
                x <- B[perm[3]][r] - q2 * B[perm[2]][r] - q1 * B[perm[1]][r] - q0 * B[perm[0]][r]
                B[perm[3]][r] <- x; G33 <- G33 + x * x
            if G33 <= THRESH_SQ:
                c3 <- perm[3]
                for r = 0 .. 3: v[r] <- B[c3][r]
                return v

            # Phase 4: mu20/mu21 (speculatively for swap), constant-shift Lovasz j = 3 (delta_3 = 9/32, k_sh = 15):
            mu20 <- Mu0Const(G30, M0)
            mu21 <- Mu1Const(G30, G31, mu10, M1)
            r2c_val <- (G33 << 20) - FPMulSqSh7(M0, mu20)
            rnew_val_3 <- r2c_val - FPMulSqSh7(M1, mu21)
            if rnew_val_3 < ((9 * M2) << 15):        # k_sh = e2 + 20 - 5 = 15
                swap(perm[2], perm[3])
                swap(G22, G33); swap(G20, G30); swap(G21, G31)
                rnew_val <- r2c_val                  # carries into state == -2
                state <- -2
            else:
                state <- 4

    # Normal exit (state == k): b0 = B[perm[0]] itself satisfies ||b0||_2 < 3.60 * |det B|^{1/k} << 65,536 * |det B|^{1/k}!
    c0 <- perm[0]
    for r = 0 .. k-1: v[r] <- B[c0][r]
    return v
```

---

## 3. Correctness, Potential Truncation, Precision, Zero-Overflow & Length Proof

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`), and every column operation is a unimodular integer shear or swap preserving `L = B_in · ℤ^k` and `|det B| = d ≥ 1`, so any returned column satisfies `v ∈ L \ {0}`.

Let `N_max := 4 · 131,071² = 68,718,428,164 < 2³⁶`, `G₂ := 2³² = 4,294,967,296`, `G₂⁺ := G₂ + 1 = 4,294,967,297`, and `d_i := det(B_i^T B_i) ∈ ℤ_{≥ 1}` (`d₁ = r₀*`, `d₂ = r₀* r₁*`, `d₃ = r₀* r₁* r₂*`).

### 3.1 Exact Gram maintenance & exact truncated swap counts `T₁ ≤ 7, T₂ ≤ 7, T₃ ≤ 10`
- **Gram & norm invariants:** `G_{ij} = ⟨b_i, b_j⟩` holds identically at Setup, after every algebraic Gram update and direct `∑ x²` norm update (`G22`/`G33`), and across every permutation swap. Throughout the loop, Setup and every shear check `G_{ii} ≤ 2³²` before any swap, maintaining `G_{ii} ≥ G₂⁺ = 4,294,967,297` for all `0 ≤ i < k`. Initial `r_i* ≤ ‖b_i‖₂² ≤ N_max`, and swaps strictly contract `r_{j-1}*` while preserving `r_j* ≤ r_{j-1}*^{old} ≤ N_max`, so `r_i* ≤ N_max` for all `i` throughout. Hence `G00, G11 ≤ N_max`, pre-reduction `G22 ≤ N_max`, post-`j=2` `G22 < 1.51 N_max`, pre-`j=3` `G33 < 1.51 N_max`, and post-`j=3` `G33 < 1.76 N_max`.
- **Exact truncated swap bounds:**
  1. **`T₁ ≤ 7` (`δ₁ = 22/32`):** Each `j = 1` swap satisfies `32 d₁^{new} < 22 d₁ ⇒ d₁^{(t)} ≤ ⌊(22 d₁^{(t-1)} - 1)/32⌋` with post-swap `d₁^{(t)} ≥ G₂⁺`. From `d₁^{(0)} ≤ N_max`: `d₁^{(7)} ≤ 4,988,639,653 ≥ G₂⁺`, **`d₁^{(8)} ≤ 3,429,689,761 ≤ G₂`** ⇒ **`T₁ ≤ 7`**.
  2. **`T₂ ≤ 7` (`δ₂ = 12/32 = 3/8`):** Before swap `T₂`, `(b₀, b₁)` passed `j = 1` with exact `|μ₁₀| ≤ 1/2`, so `r₁* ≥ (22/32 - 1/4) r₀* = (7/16) r₀*`, giving `d₂^{(T₂-1)} ≥ f₂ := ⌈7 (G₂⁺)²/16⌉ = 8,070,450,536,006,025,217`. Each `j = 2` swap contracts `d₂` by `< 3/8 + 2⁻¹⁶ = 24,577/65,536` (Section 3.2 proves Lovász relative error `< 1.4 × 10⁻⁸ ≪ 2⁻¹⁶`). From `d₂^{(0)} ≤ N_max²`: `d₂^{(6)} ≤ 13,135,302,150,230,301,515 ≥ f₂`, **`d₂^{(7)} ≤ 4,925,938,735,141,145,634 < f₂`** ⇒ **`T₂ ≤ 7`**.
  3. **`T₃ ≤ 10` (`δ₃ = 9/32`):** Before swap `T₃`, `(b₀, b₁, b₂)` passed `j = 1, 2` with `|μ₂₁*| ≤ 501/1000` (Section 3.2 proves `err(q₁) < 10⁻⁷ ≪ 1/1000`), so `r₂* ≥ (3/8 - 2⁻¹⁶ - (501/1000)²) r₁* > (123/1000) r₁*`, giving `d₃^{(T₃-1)} ≥ f₃ := ⌈(7/16)² (123/1000) (G₂⁺)³⌉ = 1,865,266,155,496,120,087,307,379,278`. Each `j = 3` swap contracts `d₃` by `< 9/32 + 2⁻¹⁶ = 18,433/65,536` (Lovász relative error `< 5.2 × 10⁻⁷ ≪ 2⁻¹⁶`). From `d₃^{(0)} ≤ N_max³`: `d₃^{(9)} ≤ 3,574,904,819,682,399,585,713,843,184 ≥ f₃`, **`d₃^{(10)} ≤ 1,005,496,529,254,236,931,815,540,640 < f₃`** ⇒ **`T₃ ≤ 10`**.

### 3.2 Constant-scale precision (with exact `r₀*`-cancellation) & zero signed 64-bit overflow
Throughout the loop `r₀* ≥ G₂⁺ = 4,294,967,297`, `r₁* ≥ (7/16) r₀* > 1,879,048,192`, and `r₂* ≥ (7/16)(123/1000) r₀* > 231,122,927`:
- **Exact constant scales & `r₀*`-cancelled error bounds:**
  - `M0 = (G00 + 8) >> 4 ∈ [268,435,456, 4,294,901,760] ⊂ [2²⁸, 2³²)` (`e₀ = 4`, `|16 M0 - r₀*| ≤ 8 ⇒ eps_M0 ≤ 8 / r₀*`).
  - `mu10`, `mu20`: `|G_{j0}| ≤ r₀*/2`, so `eps_mu0 ≤ 0.5 · 2⁻³⁰ + 4.01 / r₀*`. In `FPMulSqSh7(M0, mu)`, `r₀*` cancels: raw Gram error is `≤ 6.02 + 7.0 × 10⁻¹⁰ r₀*`. Dividing by `r₁* ≥ (7/16) r₀*` gives **`eps_M1 ≤ 14.02 / r₁* + 1.60 × 10⁻⁹ < 9.1 × 10⁻⁹`**, `M1 ∈ (2²⁶, 2³²)` (`e₁ = 4`), and **`Lovász j = 2 rel err < 1.4 × 10⁻⁸ ≪ 2⁻¹⁶`**.
  - `mu21`: `eps_mu21 ≤ 34.01 / r₁* + 5.4 × 10⁻¹⁰ + 0.5 · 2⁻³⁰ + 0.51 · eps_M1 < 2.4 × 10⁻⁸`. In `FPMulSqSh7(M1, mu21)`, dividing combined raw error by `r₂* ≥ (123/1000) r₁*` gives **`eps_M2 < 2.6 × 10⁻⁷`**, `M2 ∈ (2²⁷, 2³⁶)` (`e₂ = 0`), and **`Lovász j = 3 rel err < 5.2 × 10⁻⁷ ≪ 2⁻¹⁶`**.
  - `j = 2` (`ne₁ = 6`): `err(q₁) < 1.4 × 10⁻⁷ ≪ 1/1000 ⇒ |μ₂₁*| ≤ 501/1000`.
  - `j = 3` Phase 1 (`ne₁ = 6`, `|q₂| ≤ 23`): `err(q₂) < 1.0 × 10⁻⁵ ≪ 1/1000 ⇒ |μ₃₂*| ≤ 501/1000`.
  - `j = 3` Phase 2 (`ne₂ = 8`, `|q₁| ≤ 20`): `err(q₁) < 3.0 × 10⁻⁶ ≪ 1/1000 ⇒ |μ₃₁*| ≤ 501/1000`.
- **Zero signed 64-bit overflow:**
  - Quotients: `j = 1`: `|q| ≤ 4`; `j = 2`: `|q₁| ≤ 8, |q₀| ≤ 37`; `j = 3`: `|q₂| ≤ 23, |q₁| ≤ 20, |q₀| ≤ 27`.
  - `MulQ30Fast`: in `j = 2` and `j = 3` P1 (`ne₁ = 6`), `|G_{3j}| < 1.51 N_max < 1.04 × 10¹¹ ⇒ |s| < 2³¹ ⇒ |μ · s| < 2^{60.1} < 2⁶²`; in `j = 3` P2 (`ne₂ = 8`), `|G30'| ≤ 12.83 N_max < 8.82 × 10¹¹ ⇒ (|G30'| >> 8) · 2²⁹ < 1.85 × 10¹⁸ < 2^{61} < 2⁶²`.
  - `FPMulSqSh7`: `M0, M1 < 2³²`, `mu2 < 2^{29.02} ⇒ M · mu2 < 2^{61.1} < 2⁶³`.
  - `Mu0Const` (`|lam << 26| < 2^{61.1}`), `Mu1Const` (`|s1c << 30| < 2^{61.1}`), `RDivS64Fast(s2 << 6, M2)` (`< 2³⁸`), `RDivS64Fast(s1 << 4, M1)` (`< 2³⁷`): all `≪ 2⁶³`.
  - Constant-shift Lovász RHS: `(12 · M1) << 19 < 2.71 × 10¹⁶ ≪ 2⁶³` and `(9 · M2) << 15 < 2.03 × 10¹⁶ ≪ 2⁶³` (both strictly positive, so any `rnew_val ≤ 0` automatically evaluates `< RHS` to `true`).
  - `VecSubMul2Norm`/`VecSubMul3Norm`: `|x| < 71 · 3.5 × 10⁵ < 2.5 × 10⁷ < 2²⁵ ⇒ G33 < 2⁵² ≪ 2⁶³`; `G11 << 20`, `G22 << 20`, `G33 << 20 < 2⁵⁷`.

### 3.3 Exact length guarantee `‖v‖₂ ≤ 65,536 · d^{1/k}` on EVERY exit
1. **`k = 1`:** `v = [B_in[0][0]]` has `‖v‖₂ = d ≤ 65,536 · d`.
2. **Any early exit (`G_{ii} ≤ 2³²` at Setup or after `j ∈ {1, 2, 3}`):** `‖v‖₂ ≤ 2¹⁶ = 65,536 ≤ 65,536 · d^{1/k}` since `d ≥ 1`.
3. **Normal exit (`state == k`, returning `b₀ = B[perm[0]]`):** With `c₁ = 7/16`, `c₂ = 123/1000`, and `c₃ = 9/32 - 2⁻¹⁶ - (501/1000)² > 3/100`:
   - `k = 2`: `‖b₀‖₂ ≤ c₁^{-1/4} d^{1/2} < 1.24 · d^{1/2} ≪ 65,536 · d^{1/2}`.
   - `k = 3`: `‖b₀‖₂ ≤ (c₁² c₂)^{-1/6} d^{1/3} < 1.87 · d^{1/3} ≪ 65,536 · d^{1/3}`.
   - `k = 4`: `‖b₀‖₂ ≤ (c₁³ c₂² c₃)^{-1/8} d^{1/4} < 3.60 · d^{1/4} ≪ 65,536 · d^{1/4}`.

---

## 4. Worst-Case Work Bound: `W = 4,900` Steps

The worst case is `k = 4` running to normal exit (any early exit copies `v` in `9` steps vs `11` on normal exit and skips remaining iterations). With `T₁ ≤ 7, T₂ ≤ 7, T₃ ≤ 10`, flow conservation yields `8` `j = 1` full, `7` `j = 1` fast, `8` `1 → 2` & `j = 2` full, `10` `j = 2` fast, and `11` `2 → 3` & `j = 3` full (**`44` outer iterations total**). Actual outer-loop dispatch is ≤ `8` steps/iteration; we budget **12 steps/iteration** (`528` steps) including `+4` steps/iteration of scalar cushion:

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (`k==1`(1) + `32` copy `B` + `4` `perm` + `4×(SelfDot+early)(56)` + `6×Dot(96)` + `2`(guards) + `7`(init) + `2`(`M0`)) | `200` | `1` | `200` |
| `j = 1` full (`1` + `RDivFast(7)` + `1` + `VSM1(22)` + `6`(alg `G10,G11`) + `2`(early) + `6`(`G21,G31`) + `4`(Lov1)) | `49` | `8` | `392` |
| `j = 1` fast (`2` + `4`(Lov1)) | `6` | `7` | `42` |
| `j = 1` swap (`3`(`perm`) + `3`(`G00/11`) + `8`(`G20/21,G30/31`) + `2`(`M0`) + `1`(`state`)) | `17` | `7` | `119` |
| `1 → 2` transition (`k>2`(1) + `Mu0Const(8)` + `1` + `FPMulSqSh7(5)` + `1` + `2`(`M1`) + `1`(`state`)) | `19` | `8` | `152` |
| `j = 2` full (`1` + `2`(shifts) + `4`(s1) + `8`(q1) + `4` + `7`(q0) + `4` + `57`(VSM2N w/ `perm`) + `2`(early) + `5`(G32) + `22`(Mu0/1) + `7`(rnew) + `4`(Lov2)) | `127` | `8` | `1,016` |
| `j = 2` fast (`2` + `4`(Lov2)) | `6` | `10` | `60` |
| `j = 2` swap (`3`(`perm`) + `6`(`G11/22,G10/20`) + `4`(`k>3,G31/32`) + `1`(`state`)) | `14` | `7` | `98` |
| `2 → 3` transition (`k==4`(1) + `FPMulSqSh7(5)` + `1` + `2`(`M2`) + `1`(`state`)) | `10` | `11` | `110` |
| `j = 3` full (`P1 q2(27)` + `P2 q1(18)` + `P3 RDivFast+G32+VSM3N w/ perm+early(92)` + `P4 Mu0/1+r2c+rnew+Lov3(39)`) | `176` | `11` | `1,936` |
| `j = 3` swap (`3`(`perm`) + `9`(`G22/33,G20/30,G21/31`) + `1`(`rnew`) + `1`(`state`)) | `14` | `10` | `140` |
| Final exit (`1`(`state<-4`) + `1`(loop exit) + `1`(`c0`) + `8`(copy `B[c0]` to `v`)) | `11` | `1` | `11` |
| **Core arithmetic, Gram updates, swaps, checks & memory subtotal** | | | **`4,276`** |
| Outer loop dispatch (≤ 8/iter) + residual scalar load/spill cushion (+4/iter) (`44` iterations × `12` steps) | | | **`528`** |
| **Total worst-case work** | | | **`4,804 ≤ 4,900`** |

Thus **`W = 4,900`** holds with `96` steps of additional margin beyond the `528`-step overhead (`4,900 ≪ 2⁴⁸`).

---

## 5. Worst-Case Working Space Bound: `S = 2,688` Bits (42 Words)

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words), inner vector loops are unrolled/guarded on `k` (0 loop-counter words), and compile-time immediates require 0 words. Live state never exceeds **42 signed 64-bit words = 2,688 bits** (`2,688 ≪ 2³²`):

| Execution Site | Live Persistent (`37` words) | Explicit Scratch Words (`≤ 5` words) | Total Words |
| :--- | :---: | :--- | :---: |
| Setup & `j = 1` (`RDivFast`, `VSM1`, `1 → 2`) | `B(16), G(10), perm(4), GS+st(7)` | `VSM1`: `q, c1, c0, old_G10/tmp1, tmp2` (`5`); `1→2`: `r1_val, mu2, t, h` (`4`) | **`42`** |
| `j = 2` full (`s1`, `q1`, `q0`, `VSM2N`, `Mu1`, `Lov2`) | `37` persistent | `VSM2N`: `q1, q0, x, tmp1, tmp2` (`5`, direct into dead `G22`, loading `perm` on the fly); all other `j=2` sites `≤ 4` | **`42`** |
| `j = 2` fast (`state == -2`) & `2 → 3` | `37` persistent | `state == -2`: `rnew_val` (carried) + `rhs` (`2`); `2→3`: `rnew_val, r2_val, mu2, t` (`4`) | **`41`** |
| `j = 3` Phase 1 (`q2`) & Phase 2 (`q1`) | `37` persistent | P1: `s0, s1, s2, tmp` (`4`); P2: `q2, s0, s1, tmp` (`4`) | **`41`** |
| `j = 3` Phase 3 (`q0`, `G32`, `VecSubMul3Norm`) | `37` persistent | `RDivFast`: `q2, q1, q0, h, tmp` (`5`); **`VSM3N` (peak)**: `q2, q1, q0, x, tmp` (`5`, direct into dead `G33`, loading `perm` on the fly, `rnew_val` dead) | **`42`** |
| `j = 3` Phase 4 (`Mu0/1`, `r2c`, `rnew_3`, `Lov3`) & swap | `37` persistent | `r2c_val, rnew_val_3, mu2, t` (`4`; on swap, `r2c_val` carries as `rnew_val`) | **`41`** |
| Any early exit or normal exit (`7` GS/st + `10` G dead) | `B(16), perm(4)` (`20`) | `c_out, v[0..3]` (`5`) | **`25`** |

Peak working space is strictly **42 signed 64-bit words = 2,688 bits**.

---

## 6. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `4,900` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `2,688` bits (`42 × 64-bit` words)
- **Length multiplier `γ`**: `65,536 / 1` (exact rational `65,536 = 2¹⁶`)
- **Success probability**: `1` (deterministic `≥ 99%`)
