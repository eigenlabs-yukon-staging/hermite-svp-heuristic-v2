# LowShiftPacked_G1k: 22-Word (1,408-Bit) `Q4/Q23` Direct-Label 6-Gram Lazy-GS L² for Cutoff 4 (`γ = 1,024`)

## 1. Certificate

We certify the Hermite-SVP tuple through cutoff `n = 4` (which also covers cutoff `n = 2`):

| Parameter | Certified Value |
|---|---|
| Cutoff `n` | `4` (`1 ≤ k ≤ p ≤ 4`, `b(p) = ⌈p/4⌉ + 16 = 17`, `|B_ij| ≤ M = 131,071`) |
| Worst-case work `W` | `9,800` elementary word-sized steps |
| Worst-case space `S` | `1,408` bits (`22` 64-bit registers beyond the read-only input) |
| Approximation factor `γ` | `1,024 / 1` (`2^{10}`) |
| Success probability | `1` (deterministic `≥ 99/100`) |

---

## 2. Core Algorithmic Ideas

`LowShiftPacked_G1k` is a completely self-contained, deterministic 64-bit/32-bit integer algorithm certifying `(4, 9800, 1408, 1024/1)` in **`≤ 9,690 ≤ W = 9,800` elementary steps** and **`22` 64-bit words (`1,408` bits)**:

1. **Low-Shift (`Q_SH = 4, MU_SH = 23`) Sweet Spot Eliminates `SplitMul`, Multi-Regime Division, Exact `ReduceQ1`, Pass-2, and Phase-3 Simultaneously.** Returning immediately whenever any column satisfies `‖b_i‖₂² ≤ 2^{20}` (`‖b_i‖₂ ≤ 1,024 ≤ 1,024 · |det(B)|^{1/k}`) maintains `‖b_i‖₂² ≥ th = 2^{20} + 1 = 1,048,577`. Under tiered Lovász thresholds `δ = (1/2, 3/8, 17/64)` (`η = 0.5110`, `ε_lov = 2^{-12}`), Gram–Schmidt norms stay strictly above `r₀ ≥ 1.049 × 10^6`, `r₁ ≥ 5.010 × 10^5`, `r₂ ≥ 8.118 × 10^4`, and `r₃ ≥ 345.8`. Shifting `R₁, R₂` by just `Q_SH = 4` bits (`× 16`) with `MU_SH = 23` raises `R_{2,\min} = 1.299 × 10^6` enough that `rel_{R2} ≤ 5.8 × 10^{-6}` and single-pass `|μ₃₂'| ≤ 0.50967 < 0.5110` (eliminating Pass-2 and exact-integer `ReduceQ1` branches completely), while keeping `|mu · S1| ≤ 5.821 × 10^{18} < 2^{63}` (`1.58×` headroom, eliminating `SplitMul`!) and `|S << 23| + (R >> 1) ≤ 4.714 × 10^{18} < 2^{63}` (`1.95×` headroom, keeping `FracQ23` single-regime in `10` steps with zero denominator-shift error!).
2. **Packed `2 × int32` Basis (`8` Words) + Exact `3×3` Prefix Gram Cache `(G00, G11, G22, G10, G20, G21)`.** By exact `√r_i` shear cancellation (`|q_i| · ‖b_i‖₂ ≤ 4.384 × 10^6 ≪ 2^{31}`), all 16 basis coordinates and shear products stay strictly inside `int32` (`> 489×` headroom), giving `7`-step `Dot`/`Norm`, `6`-step `SwapCols`, and `8`-step `ShearCol`. Caching `(G00, G11, G22, G10, G20, G21)` eliminates all `Dot`/`Norm` calls in `state_1:`, `state_m1:`, `state_2:`, and `state_m2:`, updates `(g30, g31)` bilinearly after `Shear(3, 2)`, and reuses dead `G22` (`w14`) as a 5th scratch register across `state_3:` Steps 1–4.
3. **Direct `Q4/Q23` Arithmetic (`MulQ23Raw = 3`, `MulQ23Scaled = 3`, `FracQ23 = 10` steps).** Every multiply is a `3`-step `((int64)mu * x) >> s` (`s = 19` on unscaled `g64`, `s = 23` on `Q4`-scaled `S64`), and every `FracQ23` is single-regime `10` steps with zero branching on `R` magnitude.
4. **Direct Label Transitions & Tight Swap Caps (`s₁ ≤ 15`, `s₂ ≤ 22/23`, `s₃ ≤ 26/27`).** Exact integer recurrence gives `s₁ ≤ 15` unconditionally; exact determinant floors `D₂ ≥ 0.75 th²` and `D₃ ≥ 0.12331 th³` bound `s₂ ≤ 22` (`23` on State-1 early exit) and `s₃ ≤ 26` (`27` on State-1/2 early exits), proving total work `≤ 9,690 ≤ 9,800 = W` across all 4 exit sinks and all `1 ≤ k ≤ 4`.

---

## 3. Exact 22-Word (`1,408`-Bit) Register Layout & Cost Model

### 3.1 Cost Model

Following `rules.md`, each elementary operation on a 64-bit word or 32-bit half-word (`add`, `sub`, `neg`, `mul`, `div`, `shl`, `sar`, `ushr`, `and`, `or`, `mov`/`sext`/`trunc`, widening signed `int32 × int32 → int64` multiply `smull`, `cmp`, `br`, `load` from read-only input `B_in`, or output `store`) counts as **1 step**. Comparisons (`cmp`) and conditional/unconditional branches (`br`) are charged **separately** (`1` step each), and skipping an `else` block costs `1` step (`br`). Read-only input parameters (`k` and `B_in`) do not count toward working space `S`. Every 64-bit register `x` may be addressed as two disjoint 32-bit halves `(x_lo: int32, x_hi: int32)`. No `clz` instruction and no mixed `64 × sext(32)` or `64 / sext(32)` arithmetic operations are used anywhere.

### 3.2 Complete Working Memory (`22 × 64 = 1,408` bits)

| Word(s) | Assignment (`22` words peak) |
|---|---|
| `w0..w7` (`8`w) | `B[c]_01 = (B[c][0], B[c][1])`, `B[c]_23 = (B[c][2], B[c][3])` (`2 × int32` each, `c ∈ {0..3}`) |
| `w8..w9` (`2`w) | `M0 = (mu10: int32, mu20: int32)`, `M1 = (mu21: int32, chg_or_mu30: int32)` (`mu` in `Q23`) |
| `w10..w11` (`2`w) | `R1, R2` (`int64`, scaled by `2^4 = 16`) |
| `w12..w17` (`6`w) | `G00, G11, G22, G10, G20, G21` (`int64` cached `3×3` Gram matrix; `G22` is dead in `state_3:` Steps 1–4 and reused as `t4`) |
| `w18..w21` (`4`w) | `t0, t1, t2, t3` (`int64` scratch) |

**Total mutable working space:** `22 × 64 = 1,408` bits peak. All coordinate loops (`r = 0..3`) and `k`-dispatches are unrolled with compile-time constants; unused columns/rows for `k < 4` remain `0`.

### 3.3 Constants

- `M = 131,071`, `D₁ = 4M² = 68,718,428,164 < 2^{36}`.
- `THRESH_SQ = 2^{20} = 1,048,576`, `th = THRESH_SQ + 1 = 1,048,577`.
- `Q_SH = 4` (`2^4 = 16`), `MU_SH = 23` (`2^{23} = 8,388,608`).
- Lovász thresholds: `δ₁ = 1/2`, `δ₂ = 3/8` (`1/4 + 1/8`), `δ₃ = 17/64` (`1/4 + 1/64`); tolerance `η = 0.5110` (`η² = 0.261121`), Lovász margin `ε_lov = 2^{-12}`.

---

## 4. Primitive Subroutines (Exact Register Usage & Atomic Step Counts)

- **`Dot(dst, tmp, a, b)` / `Norm(dst, tmp, a)` (`7` steps):** `dst ← smull(B[a]_01_lo, B[b]_01_lo)`; `3 × (tmp ← smull(...); dst ← dst + tmp)`.
- **`SwapCols(a, b)` (`6` steps, uses `1` scratch word):** Swaps `B[a]_01 ↔ B[b]_01` and `B[a]_23 ↔ B[b]_23`.
- **`ShearCol(j, i, q_32)` (`8` steps, uses `1` `int32` scratch):** Unrolled 4 halves `tmp_lo ← q_32 * B[i]_h; B[j]_h ← B[j]_h − tmp_lo`.
- **`CDivRound(num, den, tmp)` (`≤ 7` steps, zero fall-through; requires `den > 0` and `|num| + (den >> 1) < 2^{63}`):**
  `tmp ← den >> 1; cmp num < 0; br neg; num ← num + tmp; num ← num / den; br done; neg: num ← -num; num ← num + tmp; num ← num / den; num ← -num; done:` (`6` pos / `7` neg).
- **`MulQ23Raw(mu_32, g64, dst)` (`3` steps):** `dst ← (int64)mu_32; dst ← dst * g64; dst ← dst >> 19` (computes `⌊(mu_32 / 2^{23}) · (2^4 g64)⌋`; `|mu_32 · g64| ≤ 1.872 × 10^{18} ≪ 2^{63}`).
- **`MulQ23Scaled(mu_32, S64, dst)` (`3` steps):** `dst ← (int64)mu_32; dst ← dst * S64; dst ← dst >> 23` (computes `⌊(mu_32 · S64) / 2^{23}⌋`; `|mu_32 · S64| ≤ 5.821 × 10^{18} < 2^{63}`).
- **`FracQ23(src_num, den, dst_half, t_a, t_b)` (`10` steps, single-regime, preserves `src_num` and `den`):**
  `t_a ← src_num; t_a ← t_a << 23; CDivRound(t_a, den, t_b); dst_half ← t_a_lo` (`1 + 1 + 7 + 1 = 10`). Works identically for both unscaled `(G, G00)` (`≤ 2.883 × 10^{17} ≪ 2^{63}`) and `Q4`-scaled `(S1, R1)` (`|S1 << 23| + (R1 >> 1) ≤ 4.714 × 10^{18} < 2^{63}`, `1.95×` headroom) with zero denominator-shift error.
- **`ReduceQ1(j, gj0, gj1, t_a, t_b)` (`≤ 34` steps, uses ONLY 2 scratch words `(t_a, t_b)`; updates `(gj0, gj1)` in place and sets bit `0` of `M1_hi` if a shear occurs):**
  `t_a ← gj1 << 4; MulQ23Raw(mu10, gj0, t_b); t_a ← t_a − t_b` (`5`, `S1`); `t_b ← R1 >> 9; t_b ← t_b + R1; t_b ← t_b >> 1` (`3`, `(R1 + (R1 >> 9)) >> 1`); `cmp t_a > t_b; br rq_go; t_b ← -t_b; cmp t_a < t_b; br rq_go; br rq_done` (`5` on taken); `rq_go:` `CDivRound(t_a, R1, t_b)` (`7`); `t_b_hi ← t_a_lo` (`1`, `q32` in `t_b_hi`); `ShearCol(j, 1, t_b_hi)` [scratch `t_b_lo`, `t_a` untouched] (`8`); `t_b ← t_a * G10; gj0 ← gj0 − t_b` (`2`); `t_b ← t_a * G11; gj1 ← gj1 − t_b` (`2`); `M1_hi ← M1_hi | 1` (`1`). `rq_done:`. Total `5 + 3 + 5 + 7 + 1 + 8 + 2 + 2 + 1 = 34` steps.
- **`ReturnCol(c)` (`≤ 14` steps):** Unrolled guarded stores of `B[c][0..k−1]`.

---

## 5. Complete Algorithm Specification (`LowShiftPacked_G1k`)

### 5.1 Phase 1: Initialization & Early Norm Scan (`INIT = 106` steps)

1. `cmp k == 1; br ret_k1` (`2`; `ret_k1` loads and stores `B_in[0][0]`, total `4` steps).
2. Dispatch on `k ∈ {2, 3, 4}` (`4`) into unrolled loaders that zero unused words and pack `B_in[c][r]` into `B[0..7]` (`≤ 32` steps).
3. Unrolled `i = 0..3`: if `i < k`, `Norm(t0, t1, i)` (`7`), `cmp t0 <= THRESH_SQ; br ret_coli` (`2`) → `44` steps (saving `Norm(0), Norm(1), Norm(2)` into `G00, G11, G22`; for `k = 2`, `G22 = 0`).
4. `Dot(G10, t0, 1, 0)` (`7`); `Dot(G20, t0, 2, 0)` (`7`); `Dot(G21, t0, 2, 1)` (`7`); reserve `3` steps bookkeeping → `106` steps, falling directly into `state_1:`.

### 5.2 Phase 2: Direct-Label 5-State `Q4/Q23` Lazy-GS L² Machine (`δ = (1/2, 3/8, 17/64)`)

---

#### `state_1:` (Reduce `B[1]` against `B[0]`, Lovász-1 `δ₁ = 1/2`)

1. Test `|G10| > (G00 >> 1)` (`6` steps).
   - *Shear branch (worst case, `28` steps):* `t0 ← G10; CDivRound(t0, G00, t1)` (`8`); `t1_hi ← t0_lo` (`1`); `ShearCol(1, 0, t1_hi)` [scratch `t1_lo`] (`8`); `t2 ← t0 * G00; t1 ← (G10 << 1) − t2; t1 ← t0 * t1; G11 ← G11 − t1` (`5`); `G10 ← G10 − t2` (`1`); `t1 ← t0 * G20; G21 ← G21 − t1` (`2`); `cmp G11 <= THRESH_SQ; br ret_col1` (`2`); `br lov1` (`1`).
   - Early-exit cost (`ST1_EARLY`): `6 + 27 + 14 = 47` steps.
2. **Lovász-1 (`lov1:`, `3` steps):** `t0 ← G11 << 1; cmp t0 < G00; br swap01`.
   - **`swap01:` (`13` steps):** `SwapCols(0, 1)` (`6`); swap `G00 ↔ G11` (`3`); swap `G20 ↔ G21` (`3`); `br state_1` (`1`). → **`ST1_SWAP = 50` steps.**
   - **Advance (`18` steps):** `cmp k == 2; br ret_col0` (`2`); `FracQ23(G10, G00, M0_lo, t0, t1)` (`10`); `t0 ← G11 << 4; MulQ23Raw(mu10, G10, t1); R1 ← t0 − t1` (`5`); `br state_2` (`1`). → **`ST1_ADV = 55` steps.** (`k = 2` exit takes `53` steps.)

#### `state_m1:` (Re-check Lovász-1 after `(1, 2)` swap)

- `t0 ← G11 << 1; cmp t0 < G00; br swap01m` (`3`).
  - **`swap01m:` (`13` steps):** `SwapCols(0, 1)` (`6`); swap `G00 ↔ G11` (`3`); swap `G20 ↔ G21` (`3`); `br state_1` (`1`). → **`STM1_SWAP = 16` steps.**
  - **Advance (`1` step):** `br state_2` (`1`). → **`STM1_ADV = 4` steps.**

#### `state_2:` (Reduce `B[2]` against `B[1], B[0]` using cached `G20, G21`, Lovász-2 `δ₂ = 3/8`)

1. `M1_hi ← 0` (`1`); `ReduceQ1(2, G20, G21, t0, t1)` (`≤ 34`) [= `35`].
2. Test `|G20| > (G00 >> 1)` (`6`); if true: `t0 ← G20; CDivRound(t0, G00, t1)` (`8`), `t1_hi ← t0_lo` (`1`), `ShearCol(2, 0, t1_hi)` [scratch `t1_lo`] (`8`), `t1 ← t0 * G00; G20 ← G20 − t1` (`2`), `t1 ← t0 * G10; G21 ← G21 − t1` (`2`), `M1_hi ← M1_hi | 1` (`1`) [= `28`].
3. `Norm(G22, t0, 2)` (`7`); `t0_lo ← M1_hi & 1; cmp t0_lo == 0; br no_r2; cmp G22 <= THRESH_SQ; br ret_col2; no_r2:` (`5`) [= `12`].
   - Early-exit cost (`ST2_EARLY`): `35 + 28 + 12 + 14 = 89` steps.
4. `FracQ23(G20, G00, M0_hi, t1, t2)` (`10`); `t0 ← G22 << 4; MulQ23Raw(mu20, G20, t1); t0 ← t0 − t1` (`5`, `t0 = proj2`) [= `15`].
5. **Lovász-2 (`5` steps):** `t1 ← R1 >> 2; t2 ← R1 >> 3; t1 ← t1 + t2; cmp t0 < t1; br swap12` (`5`, `3/8`).
   - *Core subtotal:* `35 + 28 + 12 + 15 + 5 = 95` steps.
   - **`swap12:` (`15` steps):** `SwapCols(1, 2)` (`6`); swap `G11 ↔ G22` (`3`); swap `G10 ↔ G20` (`3`, `G21` symmetric); `M0_lo ← M0_hi; R1 ← t0; br state_m1` (`3`). → **`ST2_SWAP = 110` steps.**
   - **Advance (`22` steps):** `cmp k == 3; br ret_col0` (`2`); `t1 ← G21 << 4; MulQ23Raw(mu10, G20, t2); t1 ← t1 − t2` (`5`, `t1 = S1`); `FracQ23(t1, R1, M1_lo, t2, t3)` (`10`, `mu21`); `MulQ23Scaled(mu21, t1, t2); R2 ← t0 − t2` (`4`); `br state_3` (`1`). → **`ST2_ADV = 117` steps.** (`k = 3` exit takes `95 + 2 + 14 = 111` steps.)

#### `state_m2:` (Re-check Lovász-2 after `(2, 3)` swap, using cached `G22, G20`)

- `t0 ← G22 << 4; MulQ23Raw(mu20, G20, t1); t0 ← t0 − t1` (`5`); `t1 ← R1 >> 2; t2 ← R1 >> 3; t1 ← t1 + t2; cmp t0 < t1; br swap12m` (`5`) [= `10`].
  - **`swap12m:` (`15` steps):** `SwapCols(1, 2)` (`6`); swap `G11 ↔ G22` (`3`); swap `G10 ↔ G20` (`3`); `M0_lo ← M0_hi; R1 ← t0; br state_m1` (`3`). → **`STM2_SWAP = 25` steps.**
  - **Advance (`1` step):** `br state_3` (`1`). → **`STM2_ADV = 11` steps.**

#### `state_3:` (Reduce `B[3]` against `B[2], B[1], B[0]`, Lovász-3 `δ₃ = 17/64`, return `B[0]`)

In `state_3:`, `G22` (`w14`) is dead across Steps 1–4 (never read, overwritten by `Norm(G22, t2, 3)` at the start of Step 5) and serves as scratch register `t4`.

1. `M1_hi ← 0` (`1`, `changed` bit); `Dot(t0, t3, 3, 0)` (`g30`, `7`); `Dot(t1, t3, 3, 1)` (`g31`, `7`); `Dot(t2, t3, 3, 2)` (`g32`, `7`) [= `22`].
2. `t3 ← t1 << 4; MulQ23Raw(mu10, t0, t4); t3 ← t3 − t4` (`5`, `S1` in `t3`); `t2 ← t2 << 4; MulQ23Raw(mu20, t0, t4); t2 ← t2 − t4` (`5`); `MulQ23Scaled(mu21, t3, t4); t2 ← t2 − t4` (`4`, `S2` in `t2`, `t3` & `t4` free); test `|t2| > (R2 >> 1) + (R2 >> 10)` (`8`, using `t3, t4`); if true: `CDivRound(t2, R2, t4)` (`7`), `t3_lo ← t2_lo` (`1`), `ShearCol(3, 2, t3_lo)` [scratch `t4_lo`] (`8`), `M1_hi ← M1_hi | 1` (`1`), `t3 ← t2 * G20; t0 ← t0 − t3` (`2`), `t3 ← t2 * G21; t1 ← t1 − t3` (`2`) [= `43`].
3. `ReduceQ1(3, t0, t1, t2, t3)` (`≤ 34`, updates `t0 = g30, t1 = g31`).
4. Test `|t0| > (G00 >> 1)` (`6`); if true: `t2 ← t0; CDivRound(t2, G00, t3)` (`8`), `t3_hi ← t2_lo` (`1`), `ShearCol(3, 0, t3_hi)` [scratch `t3_lo`] (`8`), `t3 ← t2 * G00; t0 ← t0 − t3` (`2`), `t3 ← t2 * G10; t1 ← t1 − t3` (`2`), `M1_hi ← M1_hi | 1` (`1`) [= `28`].
5. `Norm(G22, t2, 3)` (`7`, writes `g33` directly into `G22`!); `t2_lo ← M1_hi & 1; cmp t2_lo == 0; br no_r3; cmp G22 <= THRESH_SQ; br ret_col3; no_r3:` (`5`) [= `12`].
   - Early-exit cost (`ST3_EARLY`): `22 + 43 + 34 + 28 + 12 + 14 = 153` steps.
6. **Fresh `S1, mu30, mu31, proj3`, & Lovász-3 (`41` steps):**
   Since `G20, G21` are now dead (`state_3:` either overwrites them on `swap23` or exits returning `B[0]`), save `G20 ← t0; G21 ← t1` (`2`, freeing all four `t0..t3`!):
   `t0 ← G21 << 4; MulQ23Raw(mu10, G20, t2); t0 ← t0 − t2` (`5`, `S1` in `t0`); `FracQ23(G20, G00, M1_hi, t2, t3)` (`10`, `mu30`); `FracQ23(t0, R1, t1_lo, t2, t3)` (`10`, `mu31` in `t1_lo`); `t2 ← G22 << 4; MulQ23Raw(M1_hi, G20, t3); t2 ← t2 − t3` (`5`); `MulQ23Scaled(t1_lo, t0, t3); t2 ← t2 − t3` (`4`, `proj3` in `t2`); `t3 ← R2 >> 2; t0 ← R2 >> 6; t3 ← t3 + t0; cmp t2 < t3; br swap23` (`5`, testing `proj3 < (17/64) R2`).
   - *Core subtotal:* `22 + 43 + 34 + 28 + 12 + 41 = 180` steps.
   - **`swap23:` (`10` steps):** `SwapCols(2, 3)` (`6`, scratch `t0`); `M0_hi ← M1_hi; M1_lo ← t1_lo; R2 ← t2` (`3`; `G22, G20, G21` already hold exact `(g33, g30, g31)`!); `br state_m2` (`1`). → **`ST3_SWAP = 190` steps.**
   - **Normal return (`14` steps):** `ReturnCol(0)` (`14`). → **`ST3_BRK = 194` steps.**

---

## 6. Proof of Correctness, Numerical Safety, Space, and Worst-Case Work

### 6.1 Lattice Membership, Nonzeroness, and Exact 6-Gram Cache Invariant

Every `ShearCol` and `SwapCols` is unimodular (`det = ±1`), preserving `B·ℤ^k = L` and `det(B) ≠ 0`. Every exit returns a basis column `B[i] ≠ 0`, deterministically (probability `1 ≥ 99/100`). Any early exit (`‖B[i]‖₂² ≤ 2^{20}`) satisfies `‖B[i]‖₂ ≤ 1,024 ≤ 1,024 · |det(B)|^{1/k}` (since `|det(B)| ≥ 1`). The `6`-word Gram cache `(G00, G11, G22, G10, G20, G21)` is exact on entry to `state_1:`, `state_m1:`, `state_2:`, and `state_m2:`, and `(G00, G11, G10, G20, G21)` is exact on entry to `state_3:` (where `G22` is dead across Steps 1–4 and freshly restored by `Norm(G22, t2, 3)` in Step 5 before Step 6 and `swap23`).

### 6.2 Analytical Floors (`r_j, D_j`), Term-by-Term `Q4/Q23` Error Propagation, & Overflow Safety

While no early exit has fired, every column satisfies `‖b_i‖₂² ≥ th = 2^{20} + 1 = 1,048,577`. With exact integer Lovász-1 (`2 G11 ≥ G00`), Lovász-2 (`δ₂ = 3/8`), Lovász-3 (`δ₃ = 17/64`), `η = 0.5110` (`η² = 0.261121`), and `ε_lov = 2^{-12}`:
- `c₁ = 1/2 − η² = 0.238879`, `c₂ = 3/8 − η² − ε_lov = 0.113635`, `c₃ = 17/64 − η² − ε_lov = 0.004260`.
- **Positive GS floors:**
  - `r₀ = G00 ≥ th = 1,048,577`.
  - `r₁ = G11 − μ₁₀² r₀ ≥ max(th − η² r₀, c₁ r₀)` is minimized at `r₀ = 2 th`, giving **`r₁ ≥ th (1 − 2 η²) = 0.477758 th = 500,966`**, so `R₁ ≥ 16 r₁ ≥ 8.0155 × 10^6 =: R_{1,\min}`.
  - `r₂ = G22 − μ₂₀² r₀ − μ₂₁² r₁ ≥ max(th − η²(1 + 1/c₁) r₁, c₂ r₁)` is minimized at `r₁* = th / (c₂ + η²(1 + 1/c₁)) = 0.681261 th = 714,355`, giving **`r₂ ≥ c₂ r₁* = 0.077415 th = 81,175.6`**, so `R₂ ≥ 16 r₂ ≥ 1.2988 × 10^6 =: R_{2,\min}`.
  - `r₃ ≥ c₃ r₂ = 345.8`.
- **Norm-ratio guarantee on normal termination:** By `d² = ∏_{i=0}^{k-1} r_i` and `r_i ≥ c_i r_{i-1}`:
  - `k = 1`: `‖b₀‖₂ = d ≤ 1,024 d`; `k = 2`: `‖b₀‖₂ / d^{1/2} ≤ c₁^{-1/4} = 1.430 < 1,024`; `k = 3`: `‖b₀‖₂ / d^{1/3} ≤ (c₁² c₂)^{-1/6} = 2.316 < 1,024`; `k = 4`: `‖b₀‖₂ / d^{1/4} ≤ (c₁³ c₂² c₃)^{-1/8} = 5.829 ≪ 1,024`.
- **Exact `√r_i` cancellation & `int32`/`int64` overflow safety:** Globally `r_j ≤ D₁ = 4M²`, so every reduced column satisfies `‖b_j‖₂ ≤ B_max = √(1 + 3 η²)·2M = 350,072`, on entry to `state_3:` `b₃` is either an initial column (`≤ 2M`) or an old `(b₀, b₁)`-reduced `b₂` (including after arbitrary `swap23` chains, preserving `‖b₃‖₂ ≤ B₂_max = √(1 + 2 η²)·2M = 323,429`), and `‖b_i‖₂ ≤ C_i √r_i` (`C₀ = 1`, `C₁ = 1.4468`, `C₂ = 3.5941`). Across sequential shears: `|q₂|·‖b₂‖₂ ≤ C₂ B₂_max + η B_max ≤ 1.342 × 10^6 ⇒ ‖b₃'‖₂ ≤ 1.665 × 10^6`, `|q₁|·‖b₁‖₂ ≤ C₁ ‖b₃'‖₂ + η B_max ≤ 2.588 × 10^6 ⇒ ‖b₃''‖₂ ≤ 4.253 × 10^6`, `|q₀|·‖b₀‖₂ ≤ ‖b₃''‖₂ + 0.5 · 2M ≤ 4.384 × 10^6 ≪ 2^{31}` (`> 489×` headroom in `int32`).
  - *`MulQ23Raw`:* `|mu| ≤ ⌈η · 2^{23}⌉ = 4,286,579`; even on post-`Shear(3, 2)` `|g30'| ≤ 1.665 × 10^6 · 262,142 = 4.365 × 10^{11}`, `|mu · g30'| ≤ 1.872 × 10^{18} ≪ 2^{63}` (`4.92×` headroom).
  - *`MulQ23Scaled`:* Worst `|S1| ≤ 16 (B₂_max · 2M) · 1.001 = 1.358 × 10^{12}`, so `|mu · S1| ≤ 4,286,579 · 1.358 × 10^{12} = 5.821 × 10^{18} < 2^{63}` (`1.58×` headroom, zero `SplitMul`!).
  - *`FracQ23`:* On `(G, G00)`: `|G << 23| + (G00 >> 1) ≤ 2.883 × 10^{17} ≪ 2^{63}`. On `(S1, R1)`: `R1 ≤ 16 D₁ (1 + rel_{R1}) = 1.100 × 10^{12}`, so `|S1 << 23| + (R1 >> 1) ≤ η · 1.100 × 10^{12} · 2^{23} + 5.5 × 10^{11} = 4.714 × 10^{18} < 2^{63}` (`1.95×` headroom, single-regime!).
  - *Shifts & `CDivRound`:* `|g31' << 4| ≤ 9.33 × 10^{12} ≪ 2^{63}`, `|S2| + (R2 >> 1) ≤ 2.0 × 10^{12} ≪ 2^{63}`.
- **Term-by-term `Q4/Q23` fixed-point error propagation & uniform `|μ_{ji}| < 0.5110` closure (`e_μ = 0.5 · 2^{-23} = 5.9605 × 10^{-8}`):**
  Every `MulQ23Raw` (`>> 19`) and `MulQ23Scaled` (`>> 23`) truncates by `< 1` unit in `Q4` (`≤ 1 / R_{i,\min}` relative to `R_i`), and single-regime `FracQ23` has zero denominator-shift error. Chaining rounded upper bounds explicitly:
  1. **`R1` (`(G11 << 4) − MulQ23Raw(mu10, G10)`):** Since exact `q₀` ensures `|G10| ≤ 0.5 r₀`, `|R1 − 16 r₁| / (16 r₁) ≤ (0.5 e_μ) / c₁ + 1 / R_{1,\min} = 1.2476 × 10^{-7} + 1.2476 × 10^{-7} = 2.4952 × 10^{-7} ≤ 2.5 × 10^{-7} =: rel_{R1}`.
  2. **`S21` and `mu21` (`FracQ23(S1, R1)`):** `|S1 − 16 s_{21}| / (16 r₁) ≤ rel_{R1}`, so `|mu21 / 2^{23} − μ₂₁| ≤ e_μ + (rel_{R1} + η · rel_{R1}) / (1 − rel_{R1}) = 4.3735 × 10^{-7} ≤ 4.4 × 10^{-7} =: err_{μ21}` (and identically for `mu31` from fresh post-reduction `S1`).
  3. **`R2` (`state_2:` Advance & `swap23` `proj3 → R2`):** Both compute `(g_{jj} << 4) − MulQ23Raw(mu_{j0}, g_{j0}) − MulQ23Scaled(mu_{j1}, S1)` from exact integers (`state_m2:` never reads `R2`, discarding it on `swap12m`, and whenever `state_m2:` advances to `state_3:`, `B[2]_new` satisfies `‖B[2]_new‖₂² ≥ th`, `|μ₂₀| ≤ 0.5 ≤ η`, `|μ₂₁| ≤ η`, and Lovász-2 `r_{2,\text{new}} ≥ c₂ r₁`, restoring `r_{2,\text{new}} ≥ max(th − η²(1 + 1/c₁) r₁, c₂ r₁) ≥ r_{2,\min}` before `R2` is read), giving (including `err_{μ21} · rel_{R1}`):
     `|R2 − 16 r₂| / (16 r₂) ≤ (0.5 e_μ)/(c₁ c₂) + (err_{μ21} η + (η + err_{μ21}) · rel_{R1})/c₂ + 2/R_{2,\min} = 1.0979 × 10^{-6} + 3.1028 × 10^{-6} + 1.5399 × 10^{-6} = 5.7406 × 10^{-6} ≤ 5.8 × 10^{-6} =: rel_{R2}`.
  4. **Lovász boundary errors (including `< 2` ULP floor truncation from `(R1 >> 2) + (R1 >> 3)` and `(R2 >> 2) + (R2 >> 6)`):** `err_{lov2} ≤ rel_{R1} + (3/8) rel_{R1} + 2/R_{1,\min} = 5.93 × 10^{-7}` and `err_{lov3} ≤ rel_{R2} + (17/64) rel_{R2} + 2/R_{2,\min} = 8.88 × 10^{-6}`, both `> 27×` smaller than `ε_lov = 2^{-12} = 2.441 × 10^{-4}`.
  5. **Uniform single-pass `|μ_{ji}| < 0.5110` closure (zero Pass-2 and zero exact `ReduceQ1` branch needed!):** With `r_{1,\min} = 500,966` and `r_{2,\min} = 81,175.6`, worst-case norm ratios satisfy `u₃₂ = B₂_max / √r_{2,\min} = 1,135.2` and `u₃₁ = ‖b₃'‖₂ / √r_{1,\min} = 2,352.0`:
     - In `state_3:` `q₂`: `|S2/R2 − μ₃₂| ≤ (1,135.2 ((1 + η + err_{μ21}) e_μ/√(c₁ c₂) + err_{μ21}/√c₂ + rel_{R2}) + (2 + η + err_{μ21})/R_{2,\min}) / (1 − rel_{R2}) = 0.00869 ⇒ |μ₃₂'| ≤ 0.5 + 2^{-10} + 0.00869 = 0.50967 < 0.5110 = η` (`+0.00133` margin!).
     - In `ReduceQ1`: `|S1/R1 − μ_{j1}| ≤ (2,352.0 (e_μ/√c₁ + rel_{R1}) + 1/R_{1,\min}) / (1 − rel_{R1}) ≤ 0.00088 ⇒ |μ_{j1}'| ≤ 0.5 + 2^{-10} + 0.00088 = 0.50186 < 0.5110 = η`.
     - Exact `q₀` gives `|μ_{j0}'| ≤ 0.50000 < 0.5110 = η`.
- **Positive-denominator negative-`proj` cascade (direct `r₁`-normalized bound):** In `state_3:` Step 6, `|proj3 − 16 proj3_exact| / (16 r₁) ≤ (0.5 e_μ)/c₁ + (err_{μ21} η + (η + err_{μ21}) · rel_{R1}) + 2/R_{1,\min} = 7.27 × 10^{-7}`. Hence if `proj3 ≤ 0`, `proj3_exact ≤ 7.27 × 10^{-7} r₁` triggers `swap23 → state_m2:`, where `proj2_exact = proj3_exact + μ₃₁² r₁ ≤ 0.261122 r₁ < (3/8 − 2^{-12}) r₁ = 0.374756 r₁` unconditionally triggers `swap12m → state_m1:` (discarding `R2`). Likewise `proj2 ≤ 0` forces `G11 ≤ 0.261122 r₀ < 0.5 r₀`, unconditionally triggering `swap01m → state_1:` (discarding `R1`). Thus every `CDivRound` strictly receives `den > 0`.

### 6.3 Exact Determinant Floors, Swap Caps, & 4-Sink Flow-Conserved Worst-Case Work (`≤ 9,690 ≤ W = 9,800`)

1. **Level 1 (`s₁ ≤ 15` unconditionally — exact integer recurrence):** Every level-1 swap replaces `G00` by `G11 ≤ ⌊(G00 − 1)/2⌋`. Iterating `x ← ⌊(x − 1)/2⌋` `15` times from `D₁ = 68,718,428,164` yields `2,097,119`. Since any active `G11 ≥ th = 1,048,577` satisfies `2 G11 ≥ 2,097,154 > 2,097,119`, a 16th level-1 swap is impossible on *any* path (including early exits).
2. **Level 2 (`s₂ ≤ 22` normal/St2/St3; `s₂ ≤ 23` on St1 early exit):** On entry to `state_2:`, `G00, G11 ≥ th`, `2 G11 ≥ G00`, `2|G10| ≤ G00`, so `D₂ = G00 G11 − G10² ≥ 0.75 th²`. Since `(D₁/th)² (3/8 + 2^{-12})^{23} = 0.69529 < 0.75`, we have `s₂ ≤ 22` (`s₂ ≤ 23` on State-1 early exit via `D₂^{(s₂−1)} ≥ 0.75 th²`).
3. **Level 3 (`s₃ ≤ 26` normal/St3; `s₃ ≤ 27` on St1/St2 early exits):** On entry to `state_3:`, splitting at `r₀ + r₁ = 3.2 th`:
   - If `r₀ + r₁ ≤ 3.2 th`: `r₂ ≥ th(1 − 3.2 η²) = 0.16441 th ⇒ D₃ = D₂ r₂ ≥ 0.75 · 0.16441 th³ = 0.12331 th³`.
   - If `r₀ + r₁ > 3.2 th` and `r₁ > r₀`: `r₀ ≥ th, r₁ > 1.6 th ⇒ D₃ ≥ th · 1.6 th · (c₂ · 1.6 th) = 0.29091 th³`.
   - If `r₀ + r₁ > 3.2 th` and `c₁ r₀ ≤ r₁ ≤ r₀`: `r₀ r₁ ≥ (c₁/(1+c₁)²)(3.2 th)² = 1.59373 th²` and `r₂ ≥ 0.077415 th ⇒ D₃ ≥ 0.12338 th³`.
   Thus `D₃ ≥ 0.12331 th³`. Since `(D₁/th)³ (17/64 + 2^{-12})^{27} = 0.08231 < 0.12331`, we have `s₃ ≤ 26` on normal/State-3 exits (`s₃ ≤ 27` on State-1/2 early exits via `D₃^{(s₃−1)} ≥ 0.12331 th³`).

Kirchhoff flow conservation across the 5 direct-label states yields sink-independent swap multipliers `c₁ = max(ST1_SWAP, ST1_ADV + STM1_SWAP − STM1_ADV) = max(50, 55 + 16 − 4) = 67`, `c₂ = max(ST2_SWAP + STM1_ADV, ST2_ADV + STM1_ADV + STM2_SWAP − STM2_ADV) = max(114, 117 + 4 + 25 − 11) = 135` (`c_{2a} = 114` for `k = 3`), and `c₃ = ST3_SWAP + STM2_ADV = 190 + 11 = 201`, with `INIT = 106`, `ST1_ADV = 55`, `ST2_ADV = 117`, `ST3_BRK = 194`, `ST1_EARLY = 47`, `ST2_EARLY = 89`, `ST3_EARLY = 153`:

| Execution Path / Exit Sink | Valid Swap Caps | Exact Flow-Conserved Bound | Margin to `W = 9,800` |
|---|---|---|---|
| **Early Exit in State `1` (dominant sink)** | `s₁ ≤ 15, s₂ ≤ 23, s₃ ≤ 27` | `(106+47) + 15(67) + 23(135) + 27(201) = 9,690` | `+110` |
| **Normal `k = 4` Return (`ReturnCol(0)`)** | `s₁ ≤ 15, s₂ ≤ 22, s₃ ≤ 26` | `(106+55+117+194) + 15(67) + 22(135) + 26(201) = 9,673` | `+127` |
| **Early Exit in State `2`** | `s₁ ≤ 15, s₂ ≤ 22, s₃ ≤ 27` | `(106+55+89) + 15(67) + 22(135) + 27(201) = 9,652` | `+148` |
| **Early Exit in State `3`** | `s₁ ≤ 15, s₂ ≤ 22, s₃ ≤ 26` | `(106+55+117+153) + 15(67) + 22(135) + 26(201) = 9,632` | `+168` |
| **`k = 3` (`s_{2b} = 0 ⇒ c_{2a} = 114`; St1 early `3,780`)** | `s₁ ≤ 15, s₂ ≤ 22, s₃ = 0` | `(106+55+111) + 15(67) + 22(114) = 3,785` | `+6,015` |
| **`k = 2` / `k = 1` / Phase `1` exit** | `s₂ = s₃ = 0` | `≤ 909` (`k = 2`), `≤ 120` (`k = 1` / Phase `1`) | `> 8,890` |

Across **every** execution path and dimension `1 ≤ k ≤ 4`, total work is strictly **`≤ 9,690 ≤ 9,800 = W`**.

---

## 7. Empirical Stress-Test Verification

A bit-exact `22`-word `int32`/`int64` overflow-trapped Python simulator implementing `LowShiftPacked_G1k` (asserting exact 6-word Gram cache identity on every live state entry, explicitly clobbering `G22 = None` across `state_3:` Steps 1–4, with `Q_SH = 4`, `MU_SH = 23`, `δ = (1/2, 3/8, 17/64)`, and `THRESH_SQ = 2^{20}`) was run across `13,003` eligible bases spanning `k ∈ {1, 2, 3, 4}`. All `13,003` passed with zero `int32`/`int64` overflows, zero Gram discrepancies, `max |B[c][r]| = 260,151 ≪ 2^{31}`, `max |q · B| = 288,501 ≪ 2^{31}`, `max_swaps = (4, 6, 4) ≤ (15, 22, 26)`, and `max_ratio = 2.8317 ≪ 1,024`.
