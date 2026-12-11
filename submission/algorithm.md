# Zero-Shift Single-Product Lazy-GS L² Reduction (`ZeroShiftL2_G4k`) — Certificate `(4, 8100, 2368, 4096/1)`

This submission certifies the tuple **`(n, W, S, γ) = (4, 8100, 2368, 4096/1)`** for the
deterministic, pure signed 64-bit integer algorithm **`ZeroShiftL2_G4k`**. It covers
every eligible integer basis through cutoff `n = 4` (every actual dimension `k` and
precision `p` with `1 ≤ k ≤ p ≤ 4`, `det(B) ≠ 0`, `|B[i, j]| < 2^{⌈p/4⌉+16} = 131,072`)
and therefore also covers cutoff `n = 2`.

## Architectural Overview

When targeting `γ = 4,096 = 2¹²`, early stopping whenever any working basis column
satisfies `‖bᵢ‖₂² ≤ 2²⁴ = 16,777,216` keeps every surviving prefix Gram–Schmidt squared
norm large: `r₀ ≥ 2²⁴ + 1`, `r₁ ≥ 6.11 × 10⁶`, and `r₂ ≥ 6.87 × 10⁵`. `ZeroShiftL2_G4k`
exploits this floor with four clean simplifications in **pure signed 64-bit
two's-complement integer arithmetic** (`int64`, zero floating point, zero 128-bit
buffers, zero bit-packing):

1. **Zero-shift (`Q_SH = 0`) raw integer Gram–Schmidt norms:** Because `r₀, r₁, r₂` all
   exceed `6.87 × 10⁵ > 2¹⁹·³`, Gram–Schmidt squared norms `R₁, R₂` are maintained
   directly in raw integer units (and `R₀ = G[0][0]` requires no separate register).
2. **2-step `MulQ23` and 8-step single-regime `FracQ23`:** Using fixed scale `MU_SH = 23`
   (`2²³`), every intermediate product `|μ · S|` stays strictly `< 2⁶¹·¹⁴ < 2⁶³` and every
   reduced numerator `|S << 23|` stays `< 2⁵⁸·⁰⁴ < 2⁶³`. Thus `MulQ23(mu, S) = (mu * S) >> 23`
   costs only `2` steps (no 30-bit split!) and `FracQ23(S, R) = CDivRound(S << 23, R)`
   costs only `8` steps (single scaling regime, one hardware division!).
3. **Fresh post-reduction `S1`, zero Pass-2, zero big-`q` fallback, and 47-swap potential
   truncation:** Every shear quotient satisfies `|q| ≤ 1,504`, while the exact factor
   cancellation `|qᵢ| · ‖bᵢ‖₂ ≤ 6.30 × 10⁶` keeps every bilinear Gram product
   `|q² G[i][i]| < 2⁴⁵·¹⁸ ≪ 2⁶³` unconditionally (zero big-`q` fallback branch!). A
   single size-reduction pass guarantees `|μ| ≤ 0.5068 < η = 0.5080` (`η² < 0.2581`, zero
   Pass-2 loop!). With asymmetric low-δ thresholds `δ = (13/32, 11/32, 9/32)` and proven
   determinant floors `f₁, f₂, f₃`, the entire reduction executes at most **`T₁ ≤ 9, T₂ ≤ 16,
   T₃ ≤ 22` (`47` swaps total!)**.
4. **Lazy GS + negative-state reuse + compact 37-word schedule (`S = 2,368` bits):**
   `μ_{j,j-1}` and `Rⱼ` are computed only on advance `j → j + 1`, negative states
   `state ∈ {-1, -2}` reuse reduced columns and `μ, R` with zero redundant size-reduction,
   and direct unrolled swaps eliminate any permutation table (`37` unpacked `int64` words).

---

## 1. Fixed-Point Primitives and Unrolled Helpers (`int64`)

Every variable is a signed 64-bit two's-complement integer (`[-2⁶³, 2⁶³ - 1]`). Shifts
`<<`, `>>` are mathematical two's-complement shifts; `/` is integer division toward zero.
Constants: `THRESH_SQ = 2²⁴ = 16,777,216`, `MU_SH = 23`.

```
Primitive CDivRound(num, den):            # den > 0; |num| + den/2 < 2^63; <= 7 steps
    if num >= 0: return (num + (den >> 1)) / den
    else:        return -((-num + (den >> 1)) / den)

Primitive MulQ23(mu, S):                  # |mu| <= 0.508*2^23, |S| < 2^39.11; 2 steps!
    return (mu * S) >> 23                 # |mu * S| < 2^61.14 < 2^63

Primitive FracQ23(S, R):                  # |S| <= 0.509*R, R < 2^36; 8 steps (single scaling regime)
    return CDivRound(S << 23, R)          # |S << 23| < 2^58.04 < 2^63 (only sign branch inside CDivRound)
```

All inner loops over `0..k-1` are statically unrolled for the active dimension `k ≤ 4`.
Because the Gram matrix `G` is stored solely as its `10`-word symmetric lower triangle
`G[0..9]` (`G[i][j]` for `0 ≤ j ≤ i < k`), `G[t][j]` and `G[j][t]` denote the same word
(mirror updates are zero-cost aliases):

```
Helper ShearCol(j, i, q):                 # Unrolled pure bilinear update (|q| <= 1504); 19 steps (k=4)
    # 4 coordinate updates in B (8 steps):
    B[j][r] <- B[j][r] - q * B[i][r]      for r = 0 .. k-1
    # Diagonal + 3 off-diagonal Gram updates (5 + 6 = 11 steps; zero |q| branch!):
    G[j][j] <- G[j][j] - q * (2 * G[j][i] - q * G[i][i])
    G[j][t] <- G[j][t] - q * G[i][t]; G[t][j] <- G[j][t]   for t in {0..k-1} \ {j}

Helper SwapCols(a, b):                    # Unrolled direct swap in B and G; 21 steps (k=4)
    swap(B[a][r], B[b][r])                for r = 0 .. k-1               # 12 steps
    swap(G[a][a], G[b][b])                                               # 3 steps
    swap(G[a][t], G[b][t])                for t in {0..k-1} \ {a, b}     # 6 steps (mirror updated)
```

---

## 2. Complete Algorithm `ZeroShiftL2_G4k(B_in, k)`

**Input (read-only):** Dimension `k ∈ {1, 2, 3, 4}` and eligible full-rank integer basis
`B_in ∈ ℤ^{k×k}` with `|B_in[c][r]| ≤ 131,071`.
**Output:** Nonzero lattice vector `v ∈ L = B_in · ℤ^k` with `‖v‖₂ ≤ 4,096 · |det B_in|^{1/k}`.

```
Algorithm ZeroShiftL2_G4k(B_in, k):
    if k == 1:
        return [B_in[0][0]]               # ||v||_2 = d <= 4096 * d

    # --- Initialization (unrolled for active k in {2, 3, 4}) ---
    Copy B_in into B[0..k-1][0..k-1]
    Compute exact symmetric Gram matrix G[i][j] = <B[i], B[j]> for 0 <= j <= i < k
    for i = 0 .. k-1 (unrolled):
        if G[i][i] <= 16777216:           # Early stop: ||B[i]||_2 <= 4096 <= 4096 * d^(1/k)
            return B[i]

    state <- 1

    # --- Main Zero-Shift Lazy-GS L^2 Loop (delta = (13/32, 11/32, 9/32)) ---
    while true:
        if state == 1:
            if |G[1][0]| > (G[0][0] >> 1):
                q <- CDivRound(G[1][0], G[0][0])        # Guaranteed |q| >= 1
                ShearCol(1, 0, q)
                if G[1][1] <= 16777216: return B[1]
            if (G[1][1] << 5) < 13 * G[0][0]:           # Exact delta_1 = 13/32 Lovasz test
                SwapCols(0, 1)
                state <- 1
            else:
                if k == 2: return B[0]
                mu10 <- FracQ23(G[1][0], G[0][0])
                R1 <- G[1][1] - MulQ23(mu10, G[1][0])
                state <- 2

        else if state == -1:                            # From j=2 swap: b_1 reduced, mu10 & R1 live
            if (G[1][1] << 5) < 13 * G[0][0]:
                SwapCols(0, 1)
                state <- 1
            else:
                state <- 2

        else if state == 2:
            S1 <- G[2][1] - MulQ23(mu10, G[2][0])
            changed <- false
            if |S1| > (R1 >> 1) + (R1 >> 10):
                q <- CDivRound(S1, R1); changed <- true
                ShearCol(2, 1, q)
            if |G[2][0]| > (G[0][0] >> 1) + (G[0][0] >> 10):
                q <- CDivRound(G[2][0], G[0][0]); changed <- true
                ShearCol(2, 0, q)
            if changed and G[2][2] <= 16777216: return B[2]
            mu20 <- FracQ23(G[2][0], G[0][0])
            proj2 <- G[2][2] - MulQ23(mu20, G[2][0])
            if (proj2 << 5) < 11 * R1:                  # delta_2 = 11/32 Lovasz test
                SwapCols(1, 2)
                mu10 <- mu20; R1 <- proj2
                state <- -1
            else:
                if k == 3: return B[0]
                S1 <- G[2][1] - MulQ23(mu10, G[2][0])
                mu21 <- FracQ23(S1, R1)
                R2 <- proj2 - MulQ23(mu21, S1)
                state <- 3

        else if state == -2:                            # From j=3 swap: b_2 reduced, mu20, mu21, R2 live
            proj2 <- G[2][2] - MulQ23(mu20, G[2][0])
            if (proj2 << 5) < 11 * R1:
                SwapCols(1, 2)
                mu10 <- mu20; R1 <- proj2
                state <- -1
            else:
                state <- 3

        else:                                           # state == 3 (k == 4 only)
            S1 <- G[3][1] - MulQ23(mu10, G[3][0])
            S2 <- G[3][2] - MulQ23(mu20, G[3][0]) - MulQ23(mu21, S1)
            changed <- false
            if |S2| > (R2 >> 1) + (R2 >> 10):
                q <- CDivRound(S2, R2); changed <- true
                ShearCol(3, 2, q)
                S1 <- G[3][1] - MulQ23(mu10, G[3][0])
            if |S1| > (R1 >> 1) + (R1 >> 10):
                q <- CDivRound(S1, R1); changed <- true
                ShearCol(3, 1, q)
            if |G[3][0]| > (G[0][0] >> 1) + (G[0][0] >> 10):
                q <- CDivRound(G[3][0], G[0][0]); changed <- true
                ShearCol(3, 0, q)
            if changed and G[3][3] <= 16777216: return B[3]
            S1 <- G[3][1] - MulQ23(mu10, G[3][0])       # Fresh from post-reduction exact G[3][0], G[3][1]!
            mu30 <- FracQ23(G[3][0], G[0][0])
            mu31 <- FracQ23(S1, R1)
            proj3 <- G[3][3] - MulQ23(mu30, G[3][0]) - MulQ23(mu31, S1)
            if (proj3 << 5) < 9 * R2:                   # delta_3 = 9/32 Lovasz test
                SwapCols(2, 3)
                mu20 <- mu30; mu21 <- mu31; R2 <- proj3
                state <- -2
            else:
                return B[0]                             # Normal exit: ||B[0]||_2 <= 6.07 d^(1/4) << 4096 d^(1/4)
```

---

## 3. Correctness, Overflow Safety, Precision, and `γ = 4,096` Guarantee

Fix any eligible basis `B_in ∈ ℤ^{k×k}` with `1 ≤ k ≤ p ≤ 4`, `det(B_in) ≠ 0`, and
`|B_in[c][r]| ≤ M = 131,071`. The algorithm is purely deterministic (success probability
`1 ≥ 99/100`) and covers cutoff `2` by inclusion.

### 3.1 Lattice Membership and Nonzeroness
Every `ShearCol(j, i, q)` (`j ≠ i`, `q ∈ ℤ`) and `SwapCols(a, b)` is a unimodular column
operation (`det = ±1`), so `B` remains a full-rank integer basis of `L = B_in · ℤ^k`
with `|det B| = d = |det B_in| ≥ 1`. Every exit returns a column `B[i]` of `B`, which is
therefore a nonzero vector in `L`.

### 3.2 Precision (`η = 0.5080`, `η² = 0.258064 < 0.2581`), Single-Pass Sufficiency, and Zero 64-Bit Overflow
Let `D₁ = 4 M² = 68,718,428,164 < 2³⁶` and `G₂⁺ = 2²⁴ + 1 = 16,777,217`.
1. **Gram–Schmidt norm invariance (`rᵢ ≤ D₁`):** Initially `rᵢ ≤ ‖bᵢ‖₂² ≤ D₁`. Every
   Lovász swap keeps `r_{j-1}^{\text{new}} = \text{proj}_j < r_{j-1}^{\text{old}}` and
   `r_j^{\text{new}} = r_{j-1}^{\text{old}} r_j^{\text{old}} / \text{proj}_j ≤ r_{j-1}^{\text{old}}`,
   so `max_i r_i ≤ D₁ < 2³⁶` throughout.
2. **Large positive floors (`r₀, r₁, r₂`):** While no early stop has occurred, every
   column satisfies `G[i][i] ≥ G₂⁺ = 16,777,217`. With `η = 0.5080` (`η² = 0.258064 < 0.2581`)
   and Lovász rounding margin `2⁻¹²`:
   - `c₁ = 13/32 - 0.2581 = 0.14815`,
   - `c₂ = 11/32 - 0.2581 - 2⁻¹² = 0.085405859375`,
   - `c₃ = 9/32 - 0.2581 - 2⁻¹² = 0.022905859375`.
   Because `G[1][1] = r₁ + μ₁₀² r₀ ≥ G₂⁺` and `r₁ ≥ c₁ r₀`, minimizing
   `max(c₁ r₀, G₂⁺ - η² r₀)` over `r₀ ≥ G₂⁺` yields
   - `r₀ ≥ G₂⁺ = 16,777,217` (`> 2²⁴`),
   - `r₁ ≥ (c₁ / (c₁ + η²)) · G₂⁺ = 6,118,263.9` (`> 2²²·⁵⁴`),
   and similarly `G[2][2] = r₂ + μ₂₀² r₀ + μ₂₁² r₁ ≥ G₂⁺` with `r₁ ≥ c₁ r₀` and `r₂ ≥ c₂ r₁`
   gives `min max(c₂ r₁, G₂⁺ - η²(r₀ + r₁))` at `r₀ = r₁ / c₁ = 3.2363 G₂⁺ ≥ G₂⁺`:
   - `r₂ ≥ (c₂ / (c₂ + η² + η² / c₁)) · G₂⁺ = 687,011.9` (`> 2¹⁹·³⁹`).
3. **Single-pass size reduction (`|μ| ≤ 0.5080`) & bounded `|q| ≤ 1,504`:**
   - Every reduced column satisfies `‖bⱼ‖₂ ≤ B_max = √(1 + 3 · 0.2581) · 2 M = 349,181`,
     `‖b₁‖₂ / √r₁ ≤ C₁ = √(1 + 0.2581 / c₁) = 1.6559`, and
     `‖b₂‖₂ / √r₂ ≤ C₂ = √(1 + 0.2581(1/c₂ + 1/(c₁ c₂))) = 4.9417`.
   - In `state == 3`, before reduction `|q₂| ≤ ⌊B_max / √r₂_min + η⌋ = 421`. After
     `ShearCol(3, 2, q₂)`, `‖b₃'‖₂ ≤ (1 + η + C₂) · B_max = 2.252 × 10⁶`, giving
     `|q₁| ≤ ⌊2.252 × 10⁶ / √r₁_min + η⌋ = 911`. After `ShearCol(3, 1, q₁)`,
     `‖b₃''‖₂ ≤ (1 + C₁) · 2.252 × 10⁶ + η · B_max = 6.159 × 10⁶`, giving
     `|q₀| ≤ ⌊6.159 × 10⁶ / √r₀_min + η⌋ = 1,504`. Thus **`|q| ≤ 1,504` everywhere**.
   - Because `S1 <- G[3][1] - MulQ23(mu10, G[3][0])` is recomputed **fresh** from exact
     post-reduction `G[3][0], G[3][1]` (where `|G[3][0]| ≤ η r₀`), `mu30`, `mu31`, and
     `proj3` depend *only* on exact `G[3][*]`, `G[0][0]`, `R1`, and `mu10` — never on prior
     `R2, mu20, mu21`. Thus fixed-point errors never accumulate across `state == -2` /
     `j = 3` swaps. Directly from `|mu10/2²³ - μ₁₀| ≤ 0.5 · 2⁻²³` and the floors `r₁_min, r₂_min`:
     - `|R1 - r₁| / r₁ ≤ (0.5 · 2⁻²³ · η) / c₁ + 1 / r₁_min ≤ 3.68 × 10⁻⁷`,
     - `|mu21/2²³ - μ₂₁| ≤ 0.5 · 2⁻²³ + ((0.5 · 2⁻²³ · η) / c₁ + 1 / r₁_min + η · 3.68 × 10⁻⁷) / (1 - 3.68 × 10⁻⁷) ≤ 6.15 × 10⁻⁷`,
     - `|R2 - r₂| / r₂ ≤ ((0.5 · 2⁻²³ · η)(1 + η + 6.2 × 10⁻⁷)) / (c₁ c₂) + (6.15 × 10⁻⁷ · η) / c₂ + 2.51 / r₂_min ≤ 1.092 × 10⁻⁵`.
   - Including the denominator-error term `(|s₂|/r₂) · |R2 - r₂| / R2` (with `|s₂|/r₂ ≤ B_max / √r₂_min = 421.28`),
     the single-pass error in `S₂/R₂` is at most `(1.226 × 10⁻³ + 4.597 × 10⁻³) / (1 - 1.092 × 10⁻⁵) = 5.823 × 10⁻³`,
     keeping post-reduction `|μ₃₂| ≤ 0.5 + 2⁻¹⁰ + 5.823 × 10⁻³ = 0.50680 < 0.5080`.
     Similarly, for `q₁` on `b₃'` (`|s₁'|/r₁ ≤ 2.252 × 10⁶ / √r₁_min = 910.49`), `|S₁'/R₁ - μ₃₁| ≤ 4.77 × 10⁻⁴`
     (`|μ₃₁| ≤ 0.50146 < 0.5080`), and `q₀` uses exact integers (`|μ₃₀| ≤ 0.50098 < 0.5080`).
     Hence **zero Pass-2 iterations are ever needed**.
4. **Zero 64-bit signed overflow everywhere (with exact `√rᵢ` cancellation in `ShearCol`):**
   - Mid-pass `MulQ23(mu10, G[3][0]')`: `|G[3][0]'| ≤ 2.252 × 10⁶ · 262,142 = 5.904 × 10¹¹ < 2³⁹·¹¹`,
     so `|mu10 · G[3][0]'| ≤ ⌈0.5080 · 2²³⌉ · 5.904 × 10¹¹ < 2⁶¹·¹⁴ < 2⁶³` (`1.86` bits headroom).
   - Reduced `FracQ23(S, R)`: `|S << 23| ≤ 0.509 · D₁ · 2²³ < 2⁵⁸·⁰⁴ ≪ 2⁶³`.
   - Bilinear `ShearCol`: Because `‖bᵢ‖₂ ≤ Cᵢ √rᵢ` (`C₀ = 1`), the `√rᵢ` factors cancel
     identically in `|qᵢ| · ‖bᵢ‖₂`:
     - `|q₂| · ‖b₂‖₂ ≤ (C₂ + η) B_max = 1.903 × 10⁶ ⇒ q₂² G[2][2] ≤ 3.63 × 10¹² < 2⁴¹·⁷³`,
     - `|q₁| · ‖b₁‖₂ ≤ C₁ · ‖b₃'‖₂ + η B_max = 3.907 × 10⁶ ⇒ q₁² G[1][1] ≤ 1.53 × 10¹³ < 2⁴³·⁸⁰`,
     - `|q₀| · ‖b₀‖₂ ≤ ‖b₃''‖₂ + η · 2 M = 6.293 × 10⁶ ⇒ q₀² G[0][0] ≤ 3.96 × 10¹³ < 2⁴⁵·¹⁸`.
     Likewise `|2 q₀ G[3][0]''| ≤ 7.75 × 10¹³ < 2⁴⁶·¹⁴ ≪ 2⁶³` and
     `G[3][3]'' ≤ (6.159 × 10⁶)² < 2⁴⁵·¹² ≪ 2⁶³`. Hence **zero big-`q` fallback is ever needed**.
   - Lovász shifts: `|proj << 5| ≤ 32 · 1.7743 · D₁ < 2⁴¹·⁸⁴ ≪ 2⁶³`.
5. **Lovász accuracy and positive-denominator invariant (`R1, R2 > 0` whenever divided by):**
   - `j = 1` test `(G₁₁ << 5) < 13 · G₀₀` is **exact integer** (`δ₁ = 13/32`).
   - `j = 2` boundary error: `|proj2/R1 - proj2_exact/r₁| ≤ 4.98 × 10⁻⁷ ≪ 2⁻¹² = 2.44 × 10⁻⁴`,
     giving `δ₂^{\text{eff}} = 1409/4096`.
   - `j = 3` boundary error (with fresh `S1` from post-reduction `G[3][0], G[3][1]`):
     `|proj3 - proj3_exact| / r₂` obeys the same `1.092 × 10⁻⁵` bound as `|R2 - r₂| / r₂`,
     so `|proj3/R2 - proj3_exact/r₂| ≤ 1.41 × 10⁻⁵ ≪ 2⁻¹² = 2.44 × 10⁻⁴`,
     giving `δ₃^{\text{eff}} = 1153/4096`.
   - **Why `proj2 ≤ 0` or `proj3 ≤ 0` can never reach `CDivRound`/`FracQ23`:** When `det(B)`
     is very small, `MulQ23` rounding can make `proj2 ≤ 0` (meaning `proj2_exact ≤ 9.0 × 10⁻⁸ r₀`,
     since `|proj2 - proj2_exact| ≤ 0.5 · 2⁻²³ · η r₀ + 1`) or `proj3 ≤ 0` (meaning
     `proj3_exact ≤ 1.1 × 10⁻⁶ r₁`, since `proj3` subtracts only `r₀`- and `r₁`-scaled terms
     and `r₀ / r₁ ≤ 1 / c₁`). Because `<< 5` is a mathematical signed shift (`32 · proj ≤ 0`),
     any `proj3 ≤ 0` immediately triggers `SwapCols(2, 3)` and enters `state == -2`, where the
     swapped column satisfies `proj2_exact = proj3_exact + μ₃₁² r₁ ≤ (1.1 × 10⁻⁶ + 0.2581) r₁ < (11/32 - 2⁻¹²) r₁`,
     so `state == -2` **must** swap `(1, 2)` and enter `state == -1` (discarding the
     non-positive `R2` before `state == 3` is ever re-entered). Likewise, any `proj2 ≤ 0`
     immediately triggers `SwapCols(1, 2)` and enters `state == -1`, where
     `G[1][1] = proj2_exact + μ₂₀² r₀ ≤ (9.0 × 10⁻⁸ + 0.2581) r₀ < (13/32) r₀`, so
     `state == -1` **must** swap `(0, 1)` and enter `state == 1` (discarding the non-positive
     `R1`, which is freshly recomputed on advance to `state == 2` only after `G[1][1] ≥ (13/32) G[0][0]`
     guarantees `R1 > 6.1 × 10⁶`). Hence every `CDivRound`/`FracQ23` call strictly
     receives `den > 0`.

### 3.3 Proof of `‖v‖₂ ≤ 4,096 · d^{1/k}` on Every Exit Path
- **`k = 1`:** `‖v‖₂ = |B_in[0][0]| = d ≤ 4,096 · d`.
- **Early stop (`G[i][i] ≤ 2²⁴`):** `‖B[i]‖₂ ≤ 4,096 ≤ 4,096 · d^{1/k}` since integer `d ≥ 1`.
- **Normal exit (`k ∈ {2, 3, 4}`):** The reduced basis satisfies `r₁ ≥ c₁ r₀`, `r₂ ≥ c₂ r₁`,
  `r₃ ≥ c₃ r₂`, so:
  - `k = 2`: `d² = r₀ r₁ ≥ c₁ r₀² ⇒ ‖b₀‖₂ / d^{1/2} ≤ c₁^{-1/4} = 1.62 < 4,096`,
  - `k = 3`: `d² = r₀ r₁ r₂ ≥ c₁² c₂ r₀³ ⇒ ‖b₀‖₂ / d^{1/3} ≤ (c₁² c₂)^{-1/6} = 2.86 < 4,096`,
  - `k = 4`: `d² = r₀ r₁ r₂ r₃ ≥ c₁³ c₂² c₃ r₀⁴ ⇒ ‖b₀‖₂ / d^{1/4} ≤ (c₁³ c₂² c₃)^{-1/8} = 6.07 ≪ 4,096`.

---

## 4. Worst-Case Swap Bounds (`T₁ ≤ 9, T₂ ≤ 16, T₃ ≤ 22`)

Let `D₁ = 4 M² = 68,718,428,164`, `D₂ = D₁²`, `D₃ = D₁³`, and `G₂⁺ = 2²⁴ + 1 = 16,777,217`.
Whenever no early stop has occurred, `G[i][i] ≥ G₂⁺` for all `i`:

1. **`f₁ = G₂⁺ = 16,777,217`:** Because `G[1][1] ≥ G₂⁺` is verified immediately before
   every `j = 1` swap, `d₁ = G[0][0] ≥ G₂⁺` holds **both before and after** every `j = 1`
   swap. Exact `j = 1` contraction `13/32`:
   `D₁ · (13/32)¹⁰ = 8.414 × 10⁶ < 1.678 × 10⁷ = f₁ ⇒` **`T₁ ≤ 9`** (10 swaps is impossible).
2. **`f₂ = ⌈0.7419 · (G₂⁺)²⌉ = 2.08827 × 10¹⁴`:**
   Before any `j = 2` swap, `r₀ ≥ G₂⁺` and `r₁ ≥ max(c₁ r₀, G₂⁺ - 0.2581 r₀)`. On
   `[G₂⁺, (32/13) G₂⁺]`, the concave quadratic `r₀(G₂⁺ - 0.2581 r₀)` attains its minimum at
   `r₀ = G₂⁺`, giving `0.7419 (G₂⁺)²` (vs. `0.8977 (G₂⁺)²` at `r₀ = (32/13) G₂⁺`); for
   `r₀ ≥ (32/13) G₂⁺`, `d₂ ≥ c₁ r₀² ≥ 0.8977 (G₂⁺)²`. Thus `d₂ ≥ f₂` holds before every
   `j = 2` swap. Contraction `1409/4096`:
   `D₂ · (1409/4096)¹⁶ = 1.815 × 10¹⁴ < 2.088 × 10¹⁴ = f₂ ⇒` **`T₂ ≤ 16`** (17 swaps is impossible).
3. **`f₃ = ⌈0.05673 · (G₂⁺)³⌉ = 2.67895 × 10²⁰`:**
   Set `uᵢ = rᵢ / G₂⁺`. Before any `j = 3` swap, `u₀ ≥ 1`, `u₀ u₁ ≥ 0.7419`, `u₁ ≥ c₁ u₀`,
   and `u₂ ≥ max(c₂ u₁, 1 - 0.2581(u₀ + u₁))`. Split at `u₀ + u₁ = 3.5782`:
   - If `u₀ + u₁ ≤ 3.5782`: `u₂ ≥ 1 - 0.2581 · 3.5782 = 0.07647 ⇒ u₀ u₁ u₂ ≥ 0.7419 · 0.07647 = 0.056731`.
   - If `u₀ + u₁ > 3.5782`: with `u₀^* = 3.5782 / (1 + c₁) = 3.11649`, for `u₀ ≥ u₀^*`,
     `u₀ u₁ u₂ ≥ c₂ c₁² (u₀^*)³ = 0.056740`; for `1 ≤ u₀ < u₀^*`, `c₂ u₀ (3.5782 - u₀)²`
     is minimized on `[1, 3.11649]` at `u₀ = 3.11649` (`0.056740`, vs. `0.5677` at `u₀ = 1`).
   Thus `d₃ ≥ f₃` holds before every `j = 3` swap. Contraction `1153/4096`:
   `D₃ · (1153/4096)²² = 2.510 × 10²⁰ < 2.679 × 10²⁰ = f₃ ⇒` **`T₃ ≤ 22`** (23 swaps is impossible).

**Exact state visit counts (`k = 4` worst case):**
- `state == +1`: `1 + T₁ ≤ 10`; `state == -1`: `T₂ ≤ 16`;
- `state == +2`: `1 + T₂ ≤ 17`; `state == -2`: `T₃ ≤ 22`;
- `state == +3`: `1 + T₃ ≤ 23`.
Total swaps: `9 + 16 + 22 = 47`. Total outer-loop iterations: `V_tot ≤ 10 + 16 + 17 + 22 + 23 = 88`.

---

## 5. Worst-Case Work Bound: `W = 8,100` Steps

All `37` working words are register-resident (only the initial `16` reads of `B_in` incur
memory loads), and **every** elementary word-sized operation (`add, sub, mul, div, shl,
shr, abs, cmp, br, mov`) — including separate `cmp` and `br` steps — is counted explicitly:
- **Primitives:** `CDivRound = 7`, `MulQ23 = 2`, `FracQ23 = 8`, `ShearCol = 19` (unrolled
  pure bilinear, zero `|q|` branch), `SwapCols = 21` (unrolled direct swap).

| Component | Exact Separate-`cmp`/`br` Worst-Case Formula (`k = 4`) | Steps |
| :--- | :--- | ---: |
| Initialization | `16` loads + `10 × 7` dots + `8` early checks + `state` + `k`-disp | `101` |
| `j = 1` (`+1, -1`, swaps, adv) | `10 × 36` (`+1`: SR1+Lov) `+ 16 × 5` (`-1`: Lov + `state<-2`) `+ 9 × 22` (swaps) `+ 10 × 14` (adv GS + `k==2`) | `778` |
| `j = 2` (`+2, -2`, swaps, adv) | `17 × 89` (`+2`: SR2+Lov) `+ 22 × 8` (`-2`: proj2+Lov + `state<-3`) `+ 16 × 24` (swaps) `+ 17 × 17` (adv GS + `k==3`) | `2,362` |
| `j = 3` (`+3`, swaps) | `23 × 145` (`+3`: SR3 + fresh `S1` + proj3 + Lov) `+ 22 × 25` (swaps) | `3,885` |
| Loop dispatch, back-edges, exit | `88 × 8` (`if`/`else if`) `+ 88` (loop back-edge `br`) `+ 47` (swap `skip-else` `br`) `+ 1` (`return`) | `840` |
| **Exact Worst-Case Total** | **All phases summed (zero omitted moves/branches)** | **`7,966`** |

**`7,966 ≤ W = 8,100`** (`+134` steps cushion, well within `[1, 2⁴⁸]`).

---

## 6. Worst-Case Working-Space Bound: `S = 2,368` Bits (`37` Unpacked Signed 64-Bit Words)

Beyond the read-only input `(B_in, k)`, all working state consists of plain, unpacked,
register-resident signed 64-bit words (`64` bits each):

| Category | Variables | Words | Bits |
| :--- | :--- | :---: | :---: |
| Working basis | `B[0..3][0..3]` | `16` | `1,024` |
| Exact Gram matrix | `G[0..9]` (`G00, G10, G11, G20, G21, G22, G30, G31, G32, G33`) | `10` | `640` |
| Persistent GS & state | `mu10, mu20, mu21` (`3`), `R1, R2` (`2`), `state` (`1`) | `6` | `384` |
| Scratch (peak in `state == 3`) | At `proj3`: `S1/proj3`, `mu30`, `mu31`, `t0`, `t1` (`S1` dies on `MulQ23(mu31, S1)`, so `proj3` overwrites `S1`); at SR3 `|S2|` test: `S1, S2, changed, t0, t1` (`t0` holds threshold, `t1` holds `|S2|`) | `5` | `320` |
| **Peak simultaneous working space** | **All registers unpacked, zero bit-packing** | **`37`** | **`2,368`** |

On every exit path the returned vector is an existing column `B[i]` (no extra output
buffer required). Peak working space is strictly **`37 × 64 = 2,368 ≤ S = 2,368` bits**,
well within `[1, 2³²]`.

## 7. Certificate Summary

- **Cutoff:** `n = 4` (implies cutoff `2`)
- **Work:** `W = 8,100` elementary word-sized steps (`7,966` exact worst-case)
- **Space:** `S = 2,368` bits (`37` unpacked signed 64-bit words)
- **Length multiplier:** `γ = 4,096 / 1` (`4,096`)
- **Success probability:** `1.0` (`100% ≥ 99%`, deterministic)
