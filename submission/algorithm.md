# Zero-Shift Single-Product Lazy-GS L² Reduction (`ZeroShiftL2_G65k`) — Certificate `(4, 3500, 2368, 65536/1)`

This submission certifies the tuple **`(n, W, S, γ) = (4, 3500, 2368, 65536/1)`** for the
deterministic, pure signed 64-bit integer algorithm **`ZeroShiftL2_G65k`**. It covers
every eligible integer basis through cutoff `n = 4` (every actual dimension `k` and
precision `p` with `1 ≤ k ≤ p ≤ 4`, `det(B) ≠ 0`, `|B[i, j]| < 2^{⌈p/4⌉+16} = 131,072`)
and therefore also covers cutoff `n = 2`.

## Architectural Overview

When targeting `γ = 65,536 = 2¹⁶`, early stopping whenever any working basis column
satisfies `‖bᵢ‖₂² ≤ 2³²` keeps every surviving prefix Gram–Schmidt squared norm large:
`r₀ ≥ 2³² + 1`, `r₁ ≥ 1.40 × 10⁹`, and `r₂ ≥ 1.63 × 10⁸`. `ZeroShiftL2_G65k` exploits
this floor with four clean simplifications in **pure signed 64-bit two's-complement
integer arithmetic** (`int64`, zero floating point, zero 128-bit buffers, zero bit-packing):

1. **Zero-shift (`Q_SH = 0`) raw integer Gram–Schmidt norms:** Because `r₀, r₁, r₂` all
   exceed `1.63 × 10⁸ > 2²⁷`, Gram–Schmidt squared norms `R₁, R₂` are maintained directly
   in raw integer units (and `R₀ = G[0][0]` requires no separate register at all).
2. **2-step `MulQ23` and 8-step single-regime `FracQ23`:** Using fixed scale `MU_SH = 23`
   (`2²³`), every intermediate product `|μ · S|` stays strictly `< 2⁶¹·² < 2⁶³` and every
   reduced numerator `|S << 23|` stays `< 2⁵⁸·¹ < 2⁶³`. Thus `MulQ23(mu, S) = (mu * S) >> 23`
   costs only `2` steps (no 30-bit split!) and `FracQ23(S, R) = CDivRound(S << 23, R)`
   costs only `8` steps (single scaling regime, one hardware division!).
3. **Zero Pass-2, zero big-`q` fallback, and 18-swap potential truncation:** Every shear
   quotient satisfies `|q| ≤ 99`, so a single size-reduction pass guarantees
   `|μ| ≤ 0.5020` (`η² = 0.252004 < 0.2521`), and every bilinear Gram update satisfies
   `|q² G[i][i]| < 2⁴⁹·³ ≪ 2⁶³` (no fallback branch!). With aggressive low-δ thresholds
   `δ = (12/32, 11/32, 9/32)` and proven determinant floors `f₁, f₂, f₃`, the entire
   reduction executes at most **`T₁ ≤ 3, T₂ ≤ 6, T₃ ≤ 9` (`18` swaps total!)**.
4. **Lazy GS + negative-state reuse + compact 37-word schedule (`S = 2,368` bits):**
   `μ_{j,j-1}` and `Rⱼ` are computed only on advance `j → j + 1`, negative states
   `state ∈ {-1, -2}` reuse reduced columns and `μ, R` with zero redundant size-reduction,
   and direct unrolled swaps eliminate any permutation table (`37` unpacked `int64` words).

---

## 1. Fixed-Point Primitives and Unrolled Helpers (`int64`)

Every variable is a signed 64-bit two's-complement integer (`[-2⁶³, 2⁶³ - 1]`). Shifts
`<<`, `>>` are mathematical two's-complement shifts; `/` is integer division toward zero.
Constants: `THRESH_SQ = 2³² = 4,294,967,296`, `MU_SH = 23`.

```
Primitive CDivRound(num, den):            # den > 0; |num| + den/2 < 2^63; <= 7 steps
    if num >= 0: return (num + (den >> 1)) / den
    else:        return -((-num + (den >> 1)) / den)

Primitive MulQ23(mu, S):                  # |mu| <= 2^23, |S| < 2^39.2; 2 steps!
    return (mu * S) >> 23                 # |mu * S| < 2^61.2 < 2^63

Primitive FracQ23(S, R):                  # |S| <= 0.503*R, R < 2^36; 8 steps (single scaling regime)
    return CDivRound(S << 23, R)          # |S << 23| < 2^58.1 < 2^63 (only sign branch inside CDivRound)
```

All inner loops over `0..k-1` are statically unrolled for the active dimension `k ≤ 4`:

```
Helper ShearCol(j, i, q):                 # Unrolled pure bilinear update (|q| <= 99); 19 steps (k=4)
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

## 2. Complete Algorithm `ZeroShiftL2_G65k(B_in, k)`

**Input (read-only):** Dimension `k ∈ {1, 2, 3, 4}` and eligible full-rank integer basis
`B_in ∈ ℤ^{k×k}` with `|B_in[c][r]| ≤ 131,071`.
**Output:** Nonzero lattice vector `v ∈ L = B_in · ℤ^k` with `‖v‖₂ ≤ 65,536 · |det B_in|^{1/k}`.

```
Algorithm ZeroShiftL2_G65k(B_in, k):
    if k == 1:
        return [B_in[0][0]]               # ||v||_2 = d <= 65536 * d

    # --- Initialization (unrolled for active k in {2, 3, 4}) ---
    Copy B_in into B[0..k-1][0..k-1]
    Compute exact symmetric Gram matrix G[i][j] = <B[i], B[j]> for 0 <= j <= i < k
    for i = 0 .. k-1 (unrolled):
        if G[i][i] <= 4294967296:         # Early stop: ||B[i]||_2 <= 65536 <= 65536 * d^(1/k)
            return B[i]

    state <- 1

    # --- Main Zero-Shift Lazy-GS L^2 Loop (delta = (12/32, 11/32, 9/32)) ---
    while true:
        if state == 1:
            if |G[1][0]| > (G[0][0] >> 1):
                q <- CDivRound(G[1][0], G[0][0])        # Guaranteed |q| >= 1
                ShearCol(1, 0, q)
                if G[1][1] <= 4294967296: return B[1]
            if (G[1][1] << 5) < 12 * G[0][0]:           # Exact delta_1 = 12/32 Lovasz test
                SwapCols(0, 1)
                state <- 1
            else:
                if k == 2: return B[0]
                mu10 <- FracQ23(G[1][0], G[0][0])
                R1 <- G[1][1] - MulQ23(mu10, G[1][0])
                state <- 2

        else if state == -1:                            # From j=2 swap: b_1 reduced, mu10 & R1 live
            if (G[1][1] << 5) < 12 * G[0][0]:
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
            if changed and G[2][2] <= 4294967296: return B[2]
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
            if changed and G[3][3] <= 4294967296: return B[3]
            S1 <- G[3][1] - MulQ23(mu10, G[3][0])       # Fresh from post-reduction exact G[3][0], G[3][1]!
            mu30 <- FracQ23(G[3][0], G[0][0])
            mu31 <- FracQ23(S1, R1)
            proj3 <- G[3][3] - MulQ23(mu30, G[3][0]) - MulQ23(mu31, S1)
            if (proj3 << 5) < 9 * R2:                   # delta_3 = 9/32 Lovasz test
                SwapCols(2, 3)
                mu20 <- mu30; mu21 <- mu31; R2 <- proj3
                state <- -2
            else:
                return B[0]                             # Normal exit: ||B[0]||_2 <= 6.22 d^(1/4) << 65536 d^(1/4)
```

---

## 3. Correctness, Overflow Safety, Precision, and `γ = 65,536` Guarantee

Fix any eligible basis `B_in ∈ ℤ^{k×k}` with `1 ≤ k ≤ p ≤ 4`, `det(B_in) ≠ 0`, and
`|B_in[c][r]| ≤ M = 131,071`. The algorithm is purely deterministic (success probability
`1 ≥ 99/100`) and covers cutoff `2` by inclusion.

### 3.1 Lattice Membership and Nonzeroness
Every `ShearCol(j, i, q)` (`j ≠ i`, `q ∈ ℤ`) and `SwapCols(a, b)` is a unimodular column
operation (`det = ±1`), so `B` remains a full-rank integer basis of `L = B_in · ℤ^k`
with `|det B| = d = |det B_in| ≥ 1`. Every exit returns a column `B[i]` of `B`, which is
therefore a nonzero vector in `L`.

### 3.2 Precision (`η = 0.5020`, `η² = 0.252004 < 0.2521`), Single-Pass Sufficiency, and Zero 64-Bit Overflow
Let `D₁ = 4 M² = 68,718,428,164 < 2³⁶` and `G₂⁺ = 2³² + 1 = 4,294,967,297`.
1. **Gram–Schmidt norm invariance (`rᵢ ≤ D₁`):** Initially `rᵢ ≤ ‖bᵢ‖₂² ≤ D₁`. Every
   Lovász swap keeps `r_{j-1}^{\text{new}} = \text{proj}_j < r_{j-1}^{\text{old}}` and
   `r_j^{\text{new}} = r_{j-1}^{\text{old}} r_j^{\text{old}} / \text{proj}_j ≤ r_{j-1}^{\text{old}}`,
   so `max_i r_i ≤ D₁ < 2³⁶` throughout.
2. **Large positive floors (`r₀, r₁, r₂`):** While no early stop has occurred, every column
   satisfies `G[i][i] ≥ G₂⁺ = 4,294,967,297`. With `η = 0.5020` (`η² = 0.252004 < 0.2521`)
   and Lovász rounding margin `2⁻¹²`:
   - `c₁ = 12/32 - 0.2521 = 0.1229`,
   - `c₂ = 11/32 - 0.2521 - 2⁻¹² = 0.091405859375`,
   - `c₃ = 9/32 - 0.2521 - 2⁻¹² = 0.028905859375`.
   Because `G[1][1] = r₁ + μ₁₀² r₀ ≥ G₂⁺` and `r₁ ≥ c₁ r₀`, minimizing `max(c₁ r₀, G₂⁺ - η² r₀)`
   over `r₀ ≥ G₂⁺` yields
   - `r₀ ≥ G₂⁺ = 4,294,967,297` (`> 2³²`),
   - `r₁ ≥ (c₁ / (c₁ + η²)) · G₂⁺ = 1,407,603,948` (`> 2³⁰·³⁹`),
   and similarly `G[2][2] = r₂ + μ₂₀² r₀ + μ₂₁² r₁ ≥ G₂⁺` with `r₁ ≥ c₁ r₀` and `r₂ ≥ c₂ r₁`
   gives `min max(c₂ r₁, G₂⁺ - η²(r₀ + r₁))` at `r₀ = r₁ / c₁ = 3.3977 G₂⁺ ≥ G₂⁺`:
   - `r₂ ≥ (c₂ / (c₂ + η² + η² / c₁)) · G₂⁺ = 163,934,599` (`> 2²⁷·²⁹`).
3. **Single-pass size reduction (`|μ| ≤ 0.5020`) & bounded `|q| ≤ 99`:**
   - Every reduced column satisfies `‖bⱼ‖₂ ≤ B_max = √(1 + 3 · 0.2521) · 2 M = 347,405`,
     `‖b₁‖₂ / √r₁ ≤ √(1 + 0.2521 / c₁) = 1.7468`, and
     `‖b₂‖₂ / √r₂ ≤ √(1 + 0.2521(1/c₂ + 1/(c₁ c₂))) = 5.1185`.
   - In `state == 3`, before reduction `|q₂| ≤ ⌊B_max / √r₂_min + 0.502⌋ = 27`. After
     `ShearCol(3, 2, q₂)`, `‖b₃'‖₂ ≤ (1.502 + 5.1185) · B_max = 2.300 × 10⁶`, giving
     `|q₁| ≤ ⌊2.300 × 10⁶ / √r₁_min + 0.502⌋ = 61`. After `ShearCol(3, 1, q₁)`,
     `‖b₃''‖₂ ≤ (1 + 1.7468) · 2.300 × 10⁶ + 0.502 · B_max = 6.492 × 10⁶`, giving
     `|q₀| ≤ ⌊6.492 × 10⁶ / √r₀_min + 0.502⌋ = 99`. Thus **`|q| ≤ 99` everywhere**.
   - Because `S1 <- G[3][1] - MulQ23(mu10, G[3][0])` is recomputed **fresh** from exact
     post-reduction `G[3][0], G[3][1]` (where `|G[3][0]| ≤ η r₀`), `mu30`, `mu31`, and
     `proj3` depend *only* on exact `G[3][*]`, `G[0][0]`, `R1`, and `mu10` — never on prior
     `R2, mu20, mu21`. Thus fixed-point errors never accumulate across `state == -2` /
     `j = 3` swaps. Directly from `|mu10/2²³ - μ₁₀| ≤ 0.5 · 2⁻²³` and the floors `r₁_min, r₂_min`:
     - `|R1 - r₁| / r₁ ≤ (0.5 · 2⁻²³ · η) / c₁ + 1 / r₁_min ≤ 2.45 × 10⁻⁷`,
     - `|mu21/2²³ - μ₂₁| ≤ 0.5 · 2⁻²³ + ((0.5 · 2⁻²³ · η) / c₁ + 1 / r₁_min + η · 2.45 × 10⁻⁷) / (1 - 2.45 × 10⁻⁷) ≤ 4.27 × 10⁻⁷`,
     - `|R2 - r₂| / r₂ ≤ ((0.5 · 2⁻²³ · η)(1 + η + 4.3 × 10⁻⁷)) / (c₁ c₂) + (4.27 × 10⁻⁷ · η) / c₂ + (2.51) / r₂_min ≤ 6.36 × 10⁻⁶`.
   - Including the denominator-error term `(|s₂|/r₂) · |R2 - r₂| / R2` (with `|s₂|/r₂ ≤ B_max / √r₂_min = 27.13`),
     the single-pass error in `S₂/R₂` is at most `6.12 × 10⁻⁵ + 1.73 × 10⁻⁴ = 2.34 × 10⁻⁴`,
     keeping post-reduction `|μ₃₂| ≤ 0.5 + 2⁻¹⁰ + 2.34 × 10⁻⁴ = 0.50122 < 0.5020`.
     Similarly, for `q₁` on `b₃'` (`|s₁'|/r₁ ≤ 2.300 × 10⁶ / √r₁_min = 61.30`), `|S₁'/R₁ - μ₃₁| ≤ 2.54 × 10⁻⁵`
     (`|μ₃₁| ≤ 0.50101 < 0.5020`), and `q₀` uses exact integers (`|μ₃₀| ≤ 0.50098 < 0.5020`).
     Hence **zero Pass-2 iterations are ever needed**.
4. **Zero 64-bit signed overflow everywhere:**
   - Mid-pass `MulQ23(mu10, G[3][0]')`: `|G[3][0]'| ≤ 2.300 × 10⁶ · 262,142 = 6.029 × 10¹¹ < 2³⁹·¹⁴`,
     so `|mu10 · G[3][0]'| ≤ ⌈0.5020 · 2²³⌉ · 6.029 × 10¹¹ < 2⁶¹·¹⁴ < 2⁶³` (`1.86` bits headroom).
   - Reduced `FracQ23(S, R)`: `|S << 23| ≤ 0.503 · D₁ · 2²³ < 2⁵⁸·⁰² ≪ 2⁶³`.
   - Bilinear `ShearCol`: `|q² G[i][i]| ≤ 99² · D₁ < 2⁴⁹·²⁶ ≪ 2⁶³`, `|2 q G[j][i]| < 2⁴⁸·²⁶ ≪ 2⁶³`,
     `G[3][3]'' ≤ (6.492 × 10⁶)² < 2⁴⁵·²⁶ ≪ 2⁶³`.
   - Lovász shifts: `|proj << 5| ≤ 32 · 1.7563 · D₁ < 2⁴¹·⁸² ≪ 2⁶³`.
5. **Lovász accuracy:**
   - `j = 1` test `(G₁₁ << 5) < 12 · G₀₀` is **exact integer** (`δ₁ = 12/32`).
   - `j = 2` boundary error: `|proj2/R1 - proj2_exact/r₁| ≤ 3.31 × 10⁻⁷ ≪ 2⁻¹² = 2.44 × 10⁻⁴`,
     giving `δ₂^{\text{eff}} = 1409/4096`.
   - `j = 3` boundary error (with fresh `S1` from post-reduction `G[3][0], G[3][1]`):
     `|proj3 - proj3_exact| / r₂` obeys the same `6.36 × 10⁻⁶` bound as `|R2 - r₂| / r₂`,
     so `|proj3/R2 - proj3_exact/r₂| ≤ 8.21 × 10⁻⁶ ≪ 2⁻¹² = 2.44 × 10⁻⁴`,
     giving `δ₃^{\text{eff}} = 1153/4096`.

### 3.3 Proof of `‖v‖₂ ≤ 65,536 · d^{1/k}` on Every Exit Path
- **`k = 1`:** `‖v‖₂ = |B_in[0][0]| = d ≤ 65,536 · d`.
- **Early stop (`G[i][i] ≤ 2³²`):** `‖B[i]‖₂ ≤ 65,536 ≤ 65,536 · d^{1/k}` since integer `d ≥ 1`.
- **Normal exit (`k ∈ {2, 3, 4}`):** The reduced basis satisfies `r₁ ≥ c₁ r₀`, `r₂ ≥ c₂ r₁`,
  `r₃ ≥ c₃ r₂`, so:
  - `k = 2`: `d² = r₀ r₁ ≥ c₁ r₀² ⇒ ‖b₀‖₂ / d^{1/2} ≤ c₁^{-1/4} = 1.69 < 65,536`,
  - `k = 3`: `d² = r₀ r₁ r₂ ≥ c₁² c₂ r₀³ ⇒ ‖b₀‖₂ / d^{1/3} ≤ (c₁² c₂)^{-1/6} = 3.00 < 65,536`,
  - `k = 4`: `d² = r₀ r₁ r₂ r₃ ≥ c₁³ c₂² c₃ r₀⁴ ⇒ ‖b₀‖₂ / d^{1/4} ≤ (c₁³ c₂² c₃)^{-1/8} = 6.22 ≪ 65,536`.

---

## 4. Worst-Case Swap Bounds (`T₁ ≤ 3, T₂ ≤ 6, T₃ ≤ 9`)

Let `D₁ = 4 M² = 68,718,428,164`, `D₂ = D₁²`, `D₃ = D₁³`, and `G₂⁺ = 2³² + 1`. Whenever
no early stop has occurred, `G[i][i] ≥ G₂⁺` for all `i`:

1. **`f₁ = G₂⁺ = 4,294,967,297`:** `d₁ = G[0][0] ≥ G₂⁺`.
   Exact `j = 1` contraction `12/32`: `D₁ · (12/32)³ = 3.624 × 10⁹ < 4.295 × 10⁹ = f₁ ⇒` **`T₁ ≤ 3`**.
2. **`f₂ = ⌈0.7479 · (G₂⁺)²⌉ = 13,796,319,899,151,785,984`:**
   Before any `j = 2` swap, `r₀ ≥ G₂⁺` and `r₁ ≥ max(c₁ r₀, G₂⁺ - 0.2521 r₀)`. On
   `[G₂⁺, (32/12) G₂⁺]`, the concave quadratic `r₀(G₂⁺ - 0.2521 r₀)` attains its minimum at
   `r₀ = G₂⁺`, giving `0.7479 (G₂⁺)²` (vs. `0.8739 (G₂⁺)²` at `r₀ = (8/3) G₂⁺`); for
   `r₀ ≥ (8/3) G₂⁺`, `d₂ ≥ c₁ r₀² ≥ 0.8739 (G₂⁺)²`. Thus `d₂ ≥ f₂`.
   Contraction `1409/4096`: `D₂ · (1409/4096)⁶ = 7.824 × 10¹⁸ < 1.380 × 10¹⁹ = f₂ ⇒` **`T₂ ≤ 6`**.
3. **`f₃ = ⌈0.04939 · (G₂⁺)³⌉ = 3.91308 × 10²⁷`:**
   Set `uᵢ = rᵢ / G₂⁺`. Before any `j = 3` swap, `u₀ ≥ 1`, `u₀ u₁ ≥ 0.7479`, `u₁ ≥ c₁ u₀`,
   and `u₂ ≥ max(c₂ u₁, 1 - 0.2521(u₀ + u₁))`. Split at `u₀ + u₁ = 3.70`:
   - If `u₀ + u₁ ≤ 3.70`: `u₂ ≥ 1 - 0.2521 · 3.70 = 0.06723 ⇒ u₀ u₁ u₂ ≥ 0.7479 · 0.06723 = 0.05028`.
   - If `u₀ + u₁ > 3.70`: with `u₀^* = 3.70 / (1 + c₁) = 3.29504`, for `u₀ ≥ u₀^*`,
     `u₀ u₁ u₂ ≥ c₂ c₁² (u₀^*)³ = 0.04939`; for `1 ≤ u₀ < u₀^*`, `c₂ u₀ (3.70 - u₀)²`
     is minimized on `[1, 3.29504]` at `u₀ = 3.29504` (`0.04939`, vs. `0.666` at `u₀ = 1`).
   Thus `d₃ ≥ 0.04939 (G₂⁺)³`.
   Contraction `1153/4096`: `D₃ · (1153/4096)⁹ = 3.601 × 10²⁷ < 3.913 × 10²⁷ = f₃ ⇒` **`T₃ ≤ 9`**.

**Exact state visit counts (`k = 4` worst case):**
- `state == +1`: `1 + T₁ ≤ 4`; `state == -1`: `T₂ ≤ 6`;
- `state == +2`: `1 + T₂ ≤ 7`; `state == -2`: `T₃ ≤ 9`;
- `state == +3`: `1 + T₃ ≤ 10`.
Total outer-loop iterations: `V_tot ≤ 4 + 6 + 7 + 9 + 10 = 36`.

---

## 5. Worst-Case Work Bound: `W = 3,500` Steps

All `37` working words are register-resident (only the initial `16` reads of `B_in` incur
memory loads), and **every** elementary word-sized operation (`add, sub, mul, div, shl,
shr, abs, cmp, br, mov`) — including separate `cmp` and `br` steps — is counted explicitly:
- **Primitives:** `CDivRound = 7`, `MulQ23 = 2`, `FracQ23 = 8`, `ShearCol = 19` (unrolled
  pure bilinear, zero `|q|` branch), `SwapCols = 21` (unrolled direct swap).

| Component | Exact Separate-`cmp`/`br` Worst-Case Formula (`k = 4`) | Steps |
| :--- | :--- | ---: |
| Initialization | `16` loads + `10 × 7` dots + `8` early checks + `state` + `k`-disp | `101` |
| `j = 1` (`+1, -1`, swaps, adv) | `4 × 36` (`+1`: SR1+Lov) `+ 6 × 5` (`-1`: Lov + `state<-2`) `+ 3 × 22` (swaps) `+ 4 × 14` (adv GS + `k==2`) | `296` |
| `j = 2` (`+2, -2`, swaps, adv) | `7 × 89` (`+2`: SR2+Lov) `+ 9 × 8` (`-2`: proj2+Lov + `state<-3`) `+ 6 × 24` (swaps) `+ 7 × 17` (adv GS + `k==3`) | `958` |
| `j = 3` (`+3`, swaps) | `10 × 145` (`+3`: SR3 + fresh `S1` + proj3 + Lov) `+ 9 × 25` (swaps) | `1,675` |
| Loop dispatch, back-edges, exit | `36 × 8` (`if`/`else if`) `+ 36` (loop back-edge `br`) `+ 18` (swap `skip-else` `br`) `+ 1` (`return`) | `343` |
| **Exact Worst-Case Total** | **All phases summed (zero omitted moves/branches)** | **`3,373`** |

**`3,373 ≤ W = 3,500`** (`+127` steps cushion, well within `[1, 2⁴⁸]`).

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

- **Cutoff:** `n = 4` (covers `1 ≤ k ≤ p ≤ 4`, including cutoff `2`)
- **Work:** `W = 3,500` elementary signed 64-bit steps
- **Space:** `S = 2,368` bits (`37` unpacked signed 64-bit words)
- **Length multiplier:** `γ = 65,536 / 1`
- **Success probability:** `1` (deterministic, `≥ 99/100`)
