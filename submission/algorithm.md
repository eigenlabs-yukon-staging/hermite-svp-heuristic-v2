# 3-Band Zero-Split Zero-Clamp Block-2 Gauss-L² with 3-Cycle Breakout (`Block2Gauss_G256`), Cutoff 4

This submission certifies the Hermite-SVP tuple **`(n, W, S, γ) = (4, 9300, 1056, 256/1)`** through cutoff **`n = 4`** (covering every actual dimension `k` and precision `p` with `1 ≤ k ≤ p ≤ 4` and every full-rank integer basis `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[i, j]| < 2^{⌈p/4⌉+16} = 131,072`, and therefore also covering cutoff **`2`**), with **100% deterministic correctness (`Pr_ω = 1 ≥ 99/100`)**.

---

## 1. Cost Model, Register Architecture (`S = 1,056` Bits), and Arithmetic Semantics

- **Read-only input:** Full-rank integer matrix `B_in ∈ ℤ^{k×k}` (`|B_in[i, j]| ≤ M = 131,071 = 2¹⁷ − 1` for all `1 ≤ k ≤ p ≤ 4`) and dimension `k ∈ {1, 2, 3, 4}`.
- **Working memory (`S = 1,056` bits total, zero hidden temporaries):**
  - `B[0..3][0..3]`: `16` unpacked signed `int32` registers (`512` bits), including the returned `k`-coordinate output vector `v = B[c][0..k-1]`.
  - `R0, R1, R2`: `3` signed `int64` registers (`192` bits) holding exact `‖B[0]‖₂²` and scaled `r₁, r₂` (reused in `State 1` for exact `n₁, g₁₀`).
  - `mu10, mu20, mu21`: `3` signed `int32` registers (`96` bits) holding scaled Gram–Schmidt coefficients `μ₁₀, μ₂₀, μ₂₁`.
  - `t0, t1, t2, t3`: `4` signed `int64` scratch registers (`256` bits).
  - **Total allocated and peak live working memory:** `512 + 192 + 96 + 256 = 1,056` bits (`≤ S = 1,056`).
- **Elementary step accounting (`rules.md` §2):** Every single word-sized integer operation (`add`, `sub`, `mul`, `tdiv` truncating division toward zero, `<<` signed left shift, `>>` arithmetic right shift `sar`, `mov`, `load`, `cmp`, `br_*`, `jmp`, `return`) counts as **`1` step**; each conditional branch (`cmp` + `br_*`) costs **`2` steps**. Dispatch over `k ∈ {1..4}` and the 3 bands `B0..B2` is statically specialized, and all row loops (`r = 0..k-1`) are unrolled (zero loop counters, zero call/ret stack).
- **Primitives:**
  - `DotInto(reg, a, b, k, tmp)` (`2k − 1` steps: `7` for `k = 4`, `5` for `k = 3`, `3` for `k = 2`), `SwapCols(a, b, tmp, k)` (`3k` steps: `12/9/6`), `Cycle3Cols123(tmp)` (`16` steps: unrolled `(B[1], B[2], B[3]) <- (B[3], B[1], B[2])`, `4` `mov`s/row via dead `tmp`), `RoundDiv64(dst, num, den, tmp)` (`≤ 6` steps, `dst` may alias `num`, `den > 0`: `tmp <- den >> 1; cmp num >= 0; br_lt neg; dst <- num + tmp; jmp do_div; neg: dst <- num - tmp; do_div: dst <- tdiv(dst, den)`), `Shear1` (`2k`), `Shear2` (`4k`), `Shear3` (`24`).

---

## 2. Algorithm (`Block2Gauss_G256`)

With early-exit threshold **`T = 256² = 65,536`**, every active column entering `L_BAND` has `R0 ≥ 65,537` and exact 2D Gauss gives `r₁ ≥ 0.75 · 65,537 = 49,152.75 > 2^{15.58}`. Consequently, **only 3 bands (`B0..B2`) exist** and **zero Band-`B3` clamps (`s_clamp = 0`) are ever needed**. Lovász thresholds **`δ₂ = 9/32`** and **`δ₃ = 17/64`** plus `16`-step 3-cycle `ST3_BREAK` terminate directly at `h₄ = 5.01 ≪ 256`.

### 2.1 Initialization, `k ∈ {1, 2}`, `State 1` Exact 2D Gauss, and 3-Band Dispatch

```
Algorithm Block2Gauss_G256(B_in, k):
    # Binary-tree dispatch on k in {1..4} (5) + load k^2 entries into B:
    if k == 1: return B[0][0..0]                           # Total k = 1: 7 steps
    DotInto(R0, 0, 0, k, t3); cmp R0 <= 65536; br_le RET_B0
    DotInto(R1, 1, 1, k, t3); cmp R1 <= 65536; br_le RET_B1
    DotInto(R2, 1, 0, k, t3)                               # INIT: k=2: 22; k=3: 33; k=4: 46
    if k == 2:
        L_k2:
            RoundDiv64(t0, R2, R0, t3); Shear1(1, 0, t0, t3, 2)               # (10)
            t1 <- R2 - t0 * R0; t2 <- t0 * (R2 + t1); R1 <- R1 - t2; R2 <- t1 # (6)
            cmp R1 <= 65536; br_le RET_B1; cmp R1 < R0; br_ge RET_B0          # (4)
            SwapCols(0, 1, t0, 2); t0 <- R0; R0 <- R1; R1 <- t0; jmp L_k2     # (10) [K2_SWAP=30, K2_RET=21]

L_ST1:
    RoundDiv64(t0, R2, R0, t3); Shear1(1, 0, t0, t3, k)                       # (6 + 2k)
    t1 <- t0 * R0; t1 <- R2 - t1; t2 <- R2 + t1; t2 <- t0 * t2                # (4)
    R1 <- R1 - t2; R2 <- t1                                                   # (2) exact n1, g10
    cmp R1 <= 65536; br_le RET_B1                                             # (2) ST1_EARLY (k=4: 23)
    cmp R1 < R0; br_ge L_BAND                                                 # (2) ST1_DONE  (k=4: 24)
    SwapCols(0, 1, t0, k); t0 <- R0; R0 <- R1; R1 <- t0; jmp L_ST1            # (3k+4) ST1_SWAP (k=4: 40)

L_BAND:                                     # r1 >= 49,152.75 > 2^15.58 => ONLY 3 bands (B0..B2), zero clamp!
    t0 <- R2 << 26; mu10 <- tdiv(t0, R0); t0 <- (mu10 * R2) >> 26; t0 <- R1 - t0 # (5) r1_0
    cmp t0 > 33554432; br_le L_BAND_12                                        # (2) 2^25
    # B0 (r1_0 > 2^25): (s=0, p0=26, p1=26, rsh=0) -> R1 <- t0 [BAND_0 = 8; fallthrough to L_ST2_B0]
L_BAND_12:
    cmp t0 > 524288; br_le L_BAND_2                                           # (2) 2^19
    # B1 (2^19 < r1_0 <= 2^25): (s=8, p0=28, p1=28, rsh=6) [BAND_1 = 15; fallthrough to L_ST2_B1]
    mu10 <- tdiv(R2 << 28, R0); t0 <- (mu10 * R2) >> 20; R1 <- (R1 << 8) - t0
L_BAND_2:                                   # B2 (r1_0 <= 2^19): (s=15, p0=30, p1=29, rsh=10) [BAND_2 = 15; fallthrough to L_ST2_B2]
    mu10 <- tdiv(R2 << 30, R0); t0 <- (mu10 * R2) >> 15; R1 <- (R1 << 15) - t0
```

### 2.2 Band-Specialized `State 2` and `State 3` (`B_m`, Worst-Case Band `B2` Counts Shown)

```
L_ST2_Bm:
    DotInto(t0, 2, 0, k, t3); DotInto(t1, 2, 1, k, t3)                         # (14) g20, g21
    t2 <- (mu10 * t0) >> (p0 - s); t1 <- t1 << s; t2 <- t1 - t2               # (4) S1_2 [omits <<s in B0]
    RoundDiv64(t1, t2, R1, t3)                                                # (6) q1
    t2 <- tdiv(t0 << p0, R0); t3 <- t1 * mu10; t2 <- t2 - t3                  # (4)
    t0 <- (t2 + (1 << (p0 - 1))) >> p0; Shear2(2, t1, t0, t3, k)              # (2 + 4k = 18)
    DotInto(t0, 2, 0, k, t3); DotInto(t1, 2, 1, k, t3); DotInto(t2, 2, 2, k, t3) # (21)
    cmp t2 <= 65536; br_le RET_B2                                             # (2) ST2_EARLY = 70
    mu20 <- tdiv(t0 << p0, R0); t3 <- (mu20 * t0) >> (p0 - s)                 # (4)
    R2 <- (t2 << s) - t3; t3 <- (R1 * 9) >> 5                                 # (4) proj1_2, (9/32)*R1
    cmp R2 < t3; br_ge L_ST2_PASS_Bm                                          # (2) Lovasz-2 test
    SwapCols(1, 2, t3, k); R1 <- t2; R2 <- t0; jmp L_ST1                      # (15) ST2_SWAP = 94 (k=3: 77)

L_ST2_PASS_Bm:
    if k == 3: return B[0][0..2]                                              # k=3 ends here (h3 = 2.03 << 256)
    t3 <- (mu10 * t0) >> (p0 - s); t1 <- (t1 << s) - t3                       # (4) S1_2_post
    mu21 <- tdiv(t1 << p1, R1); t3 <- (mu21 * t1) >> p1; R2 <- R2 - t3        # (5) ST2_ADV = 88

L_ST3_Bm:                                   # Zero Band-B3 clamp!
    DotInto(t0, 3, 0, 4, t3); DotInto(t1, 3, 1, 4, t3)                        # (14) g30, g31
    t3 <- (mu10 * t0) >> (p0 - s); t1 <- (t1 << s) - t3                       # (4) S1_3
    DotInto(t2, 3, 2, 4, t3); t2 <- t2 << s                                   # (8)
    t3 <- (mu20 * t0) >> (p0 - s); t2 <- t2 - t3                              # (3)
    t3 <- t1 >> rsh; t3 <- (mu21 * t3) >> (p1 - rsh); t2 <- t2 - t3           # (4) S2_3
    RoundDiv64(t2, t2, R2, t3)                                                # (6) q2
    t3 <- (mu21 * R1) >> p1; t3 <- t2 * t3; t1 <- t1 - t3; RoundDiv64(t1, t1, R1, t3) # (10) q1
    t0 <- tdiv(t0 << p0, R0); t0 <- t0 - t2 * mu20; t0 <- t0 - t1 * mu10      # (6)
    t0 <- (t0 + (1 << (p0 - 1))) >> p0; Shear3(t2, t1, t0, t3)                # (26) [Pre-shear = 81]
    DotInto(t0, 3, 0, 4, t3); DotInto(t1, 3, 1, 4, t3); DotInto(t2, 3, 3, 4, t3) # (21)
    cmp t2 <= 65536; br_le RET_B3                                             # (2) ST3_EARLY = 105
    t3 <- (mu10 * t0) >> (p0 - s); t1 <- (t1 << s) - t3                       # (4) S1_3_new
    mu21 <- tdiv(t1 << p1, R1); t1 <- (mu21 * t1) >> p1                       # (4) sub31
    mu20 <- tdiv(t0 << p0, R0); t3 <- (mu20 * t0) >> (p0 - s)                 # (4) sub30
    t2 <- t2 << s; t3 <- t2 - t3; t1 <- t3 - t1                               # (3) proj1_3 in t3, proj2_3 in t1
    R2 <- (R2 * 17) >> 6; cmp t1 < R2; br_ge RET_B0                           # (4) (17/64)*R2; ST3_RET = 124
    R2 <- (R1 * 9) >> 5; cmp t3 < R2; br_lt L_ST3_BREAK_Bm                    # (4) test Lovasz-2 BEFORE swap
    SwapCols(2, 3, R2, 4); R2 <- t1; jmp L_ST3_Bm                             # (14) ST3_STAY = 141

L_ST3_BREAK_Bm:
    Cycle3Cols123(R2); R1 <- t2 >> s; R2 <- t0; jmp L_ST1                     # (19) ST3_BREAK = 146
```

---

## 3. Correctness, 3-Band Overflow & Coupled Error Closure, and Length Bound (`γ = 256`)

Fix any eligible basis `B_in ∈ ℤ^{k×k}` (`1 ≤ k ≤ p ≤ 4`, `det(B_in) ≠ 0`, `|B_in[i, j]| ≤ M = 131,071`).

### 3.1 Lattice Membership, Nonzeroness, and Length Guarantee
Every operation is an exact unimodular integer shear, swap, or 3-cycle preserving `L = B_in · ℤ^k` and `|det(B)| = d ≥ 1`, so any returned column `B[c]` lies in `L \ {0}`. With `η = 0.506` and `ε_lov = 2⁻¹³ = 1.221 × 10⁻⁴`:
- `c₁ = 0.75`, `c₂ = 9/32 − η² − ε_lov = 0.025092`, `c₃ = 17/64 − η² − ε_lov = 0.009467`.
- **Early exits (`‖B[c]‖₂² ≤ 65,536`):** `‖B[c]‖₂ ≤ 256 ≤ 256 d^{1/k}` since `d ≥ 1`.
- **Normal exits:** `k = 1: 1 < 256`; `k = 2: c₁^{-1/4} = 1.0746 < 256`; `k = 3: (c₁² c₂)^{-1/6} = 2.0342 < 256`; `k = 4: (c₁³ c₂² c₃)^{-1/8} = 5.0112 ≪ 256`.

### 3.2 3-Band Overflow Freedom & Coupled Error Closure (`η = 0.506`, `ε_lov = 2⁻¹³`)
By monotonicity of `R_max ≤ 4 M²`, every size-reduced column satisfies `‖B[c]‖₂ ≤ √(1 + 3 η²) · 2M = 348,571 < 2¹⁹ ≪ 2³¹` (`int32`-safe). Active floors (`R0 ≥ 65,537`): `r₁ ≥ 49,152.75 > 2^{15.58}`, `r₂ ≥ c₂ r₁ ≥ 1,233.3`, `r₃ ≥ c₃ r₂ ≥ 11.67`.
- `B0` (`r₁ > 2²⁵ − 2`, `(0, 26, 26, 0)`): peak `int64` width `62.41` (`g30 << 26`), `State 2` `|μ₂₁'|−0.5 ≤ 0.00001`, coupled `State 3` `|μ₃₂'|−0.5 ≤ 0.00251 < 0.006`, `err_lov2 ≤ 1.39 × 10⁻⁷`, `err_lov3 ≤ 8.53 × 10⁻⁶ ≪ 2⁻¹³`.
- `B1` (`2¹⁹ − 2 < r₁ ≤ 2²⁵ + 2`, `(8, 28, 28, 6)`): peak width `60.02`, `State 2 ≤ 0.00001`, coupled `State 3 ≤ 0.00502 < 0.006`, `err_lov2 ≤ 3.48 × 10⁻⁸`, `err_lov3 ≤ 2.13 × 10⁻⁶ ≪ 2⁻¹³`.
- `B2` (`49,152.75 ≤ r₁ ≤ 2¹⁹ + 2`, `(15, 30, 29, 10)`): peak width `62.02` (`mu21 · R1`), `State 2 ≤ 0.00001`, coupled `State 3 ≤ 0.00250 < 0.006`, `err_lov2 ≤ 3.74 × 10⁻⁹`, `err_lov3 ≤ 2.74 × 10⁻⁷ ≪ 2⁻¹³`.
- **Lovász multiplications:** `R1 < 2³⁶ ⇒ R1 · 9 < 2^{39.2} ≪ 2⁶³` and `R2 < 4 M² · 2¹⁵ < 2⁵¹ ⇒ R2 · 17 < 2^{55.1} ≪ 2⁶³` across all 3 bands (zero overflow, truncation `≤ 2⁻ˢ / r₂ ≤ 8.1 × 10⁻⁴ / 2¹⁵` in `B2` and `≤ 1.2 × 10⁻⁶` in `B0`). Negative/tiny `proj2_3` forces `proj1_3 < (9/32) r₁` and immediate `ST3_BREAK`, so `R2` is never stored below `c₂ r₁ ≥ 1,233`.

---

## 4. Exact Worst-Case Work (`W = 9,300`) and Space (`S = 1,056`) Bounds

### 4.1 Tight `D₂_min` / `D₃_min` and Swap Caps (`T = 65,536`, `r₀ ≥ r₀_min = 65,537`)
1. **`State 1` (`3×` non-final drop):** `s₁_A ≤ ⌊log₃(4 M² / 65,537)⌋ = ⌊12.6186⌋ = 12`, `s₁_B ≤ 1 + s₂`.
2. **`Swap(1, 2)` (`δ₂_eff = 9/32 + 2⁻¹³`):** `D₂_min = 0.75 · 65,537² = 3.2213 × 10⁹ ⇒ s₂ ≤ ⌊log_{1/δ₂_eff}(16 M⁴ / D₂_min)⌋ = ⌊22.0913⌋ = 22` (`23` on `ST1_EARLY`).
3. **`Swap(2, 3)` (`δ₃_eff = 17/64 + 2⁻¹³`):** Every active `B[2]` satisfies `‖B[2]‖₂² = r₂ + μ₂₁² r₁ + μ₂₀² r₀ ≥ r₀_min`, `r₀ ≥ r₀_min`, `r₁ ≥ c₁ r₀`, and `r₂ ≥ c₂ r₁`. Setting `x = r₀ / r₀_min ≥ 1`, `y = r₁ / r₀_min ≥ c₁ x`, we minimize `D₃ / r₀_min³ = x y · max(c₂ y, 1 − η²(x + y))`:
   - For fixed `x`, `y(1 − η² x − η² y)` is concave in `y` on `[c₁ x, y*(x)]` (`y*(x) = (1 − η² x)/(c₂ + η²)`) and `c₂ y²` is increasing for `y ≥ y*(x)`, so the minimum over `y` lies at `y = c₁ x` or `y = y*(x)`.
   - Along `y = c₁ x`, `c₁ x²(1 − η²(1 + c₁) x)` is unimodal on `[1, x_A]` (`x_A = 1 / (c₁ c₂ + η²(1 + c₁)) = 2.14187`), minimized at endpoints `x = 1` (`0.41395`) or `x = x_A` (`c₁² c₂ x_A³ = 0.138687`).
   - Along `y = y*(x)` on `[1, x_A]`, `c₂ x ((1 − η² x)/(c₂ + η²))²` is unimodal, minimized at `x = 1` (`0.17572`) or `x = x_A` (`0.138687`).
   Hence `D₃_min = 0.138687 · 65,537³ = 3.90387 × 10¹³`, proving **`s₃ ≤ ⌊log_{1/δ₃_eff}(64 M⁶ / D₃_min)⌋ = ⌊32.8735⌋ = 32`** (`33` on `ST1_EARLY, ST2_EARLY`).

### 4.2 Exact 4-Sink Kirchhoff Ledger (`k = 4`, Honest Unpacked `SwapCols = 12`)
State maxima: `INIT = 46`, `ST1_SWAP = 40`, `ST1_DONE = 24`, `ST1_EARLY = 23`, `BAND = 15`, `ST2_ADV = 88`, `ST2_SWAP = 94`, `ST2_EARLY = 70`, `ST3_STAY = 141`, `ST3_BREAK = 146`, `ST3_RET = 124`, `ST3_EARLY = 105`. Because `Δ = (ST2_ADV − ST2_SWAP) + (ST3_BREAK − ST3_STAY) = −6 + 5 = −1 < 0`, every sink is upper-bounded by relaxing `s₂_3 ≥ 0` to `s₂_3 = 0`:
1. **`ST1_EARLY` (dominant):** `≤ 46 + 40(12+24) + 23 + 39(23) + 94(23) + 141(33) = 9,221`.
2. **`ST3_RET`:** `46 + 40(12+23) + 39(23) + 88(1) + 94(22) + 141(32) + 124 = 9,135`.
3. **`ST2_EARLY`:** `≤ 46 + 40(12+23) + 39(23) + 94(22) + 70 + 141(33) = 9,134`.
4. **`ST3_EARLY`:** `9,135 − 124 + 105 = 9,116`.

**Lower dimensions (honest unpacked `SwapCols = 3k`):** `k = 1: 7`; `k = 2: 22 + 30(12) + 21 = 403`; `k = 3: s₁_A ≤ 12, s₂ ≤ 21 (22 on ST1_EARLY) ⇒ ST2_RET ≤ 3,720, ST1_EARLY ≤ 3,787`.

Global worst-case step count through cutoff `4`: **`9,221 ≤ W = 9,300`** (`+79` headroom, zero clamps, zero retries, zero random draws).

### 4.3 Exact Worst-Case Working Space Bound (`S = 1,056` Bits)
Peak live working memory beyond `(B_in, k)` is strictly `{B[0..3][0..3] (512b), R0..R2 (192b), mu10/mu20/mu21 (96b), t0..t3 (256b)}` = **`1,056` bits `≤ S = 1,056`**.
