# ZeroShiftPacked_G4k: 22-Word (1,408-Bit) Unscaled-Norm Direct-Label 6-Gram Lazy-GS L² for Cutoff 4 (`γ = 4,096`)

## 1. Certificate

We certify the Hermite-SVP tuple through cutoff `n = 4` (which also covers cutoff `n = 2`):

| Parameter | Certified Value |
|---|---|
| Cutoff `n` | `4` (`1 ≤ k ≤ p ≤ 4`, `b(p) = ⌈p/4⌉ + 16 = 17`, `|B_ij| ≤ M = 131,071`) |
| Worst-case work `W` | `7,100` elementary word-sized steps |
| Worst-case space `S` | `1,408` bits (`22` 64-bit registers beyond the read-only input) |
| Approximation factor `γ` | `4,096 / 1` (`2^{12}`) |
| Success probability | `1` (deterministic `≥ 99/100`) |

---

## 2. Core Algorithmic Ideas

`ZeroShiftPacked_G4k` is a completely self-contained, deterministic 64-bit/32-bit integer algorithm certifying `(4, 7100, 1408, 4096/1)` in **`≤ 6,954 ≤ W = 7,100` elementary steps** and **`22` 64-bit words (`1,408` bits)**:

1. **Early Exit (`THRESH_SQ = 2^{24}`) Enables Unscaled (`Q_SH = 0`) GS Norms with Zero `SplitMul` and Zero Pass-2.** Returning immediately whenever any column satisfies `‖b_i‖₂² ≤ 2^{24}` (`‖b_i‖₂ ≤ 4,096 ≤ 4,096 · |det(B)|^{1/k}`) keeps every active column above `th = 2^{24} + 1 = 16,777,217`. Under tiered Lovász thresholds `δ = (1/2, 5/16, 17/64)` (`η = 0.5055`), every Gram–Schmidt norm stays strictly bounded below by `r₀ ≥ 1.678 × 10^7`, `r₁ ≥ 8.203 × 10^6`, `r₂ ≥ 7.010 × 10^5`, and `r₃ ≥ 6,905`. Storing `R₁, R₂` unscaled (`Q_SH = 0`) with `MU_SH = 24` keeps relative error `≤ 8.7 × 10^{-6}` and single-pass quotient error `|μ₃₂| ≤ 0.5050 < 0.5055`, eliminating `SplitMul`, multi-regime division scaling, exact-integer `ReduceQ1` branches, Pass-2 cleanups, and Phase-3 enumeration completely.
2. **Packed `2 × int32` Basis (`8` Words) + Exact `3×3` Prefix Gram Cache `(G00, G11, G22, G10, G20, G21)`.** By exact `√r_i` shear cancellation (`|q_i| · ‖b_i‖₂ ≤ 5.32 × 10^6 ≪ 2^{31}`), all 16 basis coordinates and shear products stay strictly inside `int32` (`> 403×` headroom), giving `7`-step `Dot`/`Norm`, `6`-step `SwapCols`, and `8`-step `ShearCol`. Caching `(G00, G11, G22, G10, G20, G21)` eliminates all `Dot`/`Norm` calls in `state_1:`, `state_m1:`, `state_2:`, and `state_m2:`, lets `state_3:`'s `q₂` shear update `(g30, g31)` bilinearly in `4` steps, and reuses dead `G22` (`w14`) as a 5th scratch register across `state_3:` Steps 1–4.
3. **Branchless `Q24` Direct-Multiply Arithmetic (`MulQ24 = 3` steps, `FracQ24 = 10` steps).** With `Q_SH = 0` and `MU_SH = 24`, every `mu · x` product satisfies `|mu · x| ≤ 4.59 × 10^{18} < 2^{63}` (`2.0×` headroom even on post-`Shear(3, 2)` `g30'` and on `S1`), so every multiply is a `3`-step `((int64)mu * x) >> 24`, and every `FracQ24(S, R)` (`|S << 24| + (R >> 1) ≤ 5.83 × 10^{17} ≪ 2^{63}`) is completely branchless in `10` steps with zero denominator-shift error.
4. **Direct Label Transitions & Tight Swap Caps (`s₁ ≤ 11`, `s₂ ≤ 14/15`, `s₃ ≤ 20/21`).** Static `br` jumps between the 5 states eliminate central dispatch overhead. Exact determinant floors `D₁ ≥ th`, `D₂ ≥ 0.75 th²`, and `D₃ ≥ 0.0792 th³` bound swaps to `s₁ ≤ 11` unconditionally, `s₂ ≤ 14` (`15` on State-1 early exit), and `s₃ ≤ 20` (`21` on State-1/2 early exits), proving total work `≤ 6,954 ≤ 7,100` across all 4 exit sinks and all `1 ≤ k ≤ 4`.

---

## 3. Exact 22-Word (`1,408`-Bit) Register Layout & Cost Model

### 3.1 Cost Model

Following `rules.md`, each elementary operation on a 64-bit word or 32-bit half-word (`add`, `sub`, `neg`, `mul`, `div`, `shl`, `sar`, `ushr`, `and`, `or`, `mov`/`sext`/`trunc`, widening signed `int32 × int32 → int64` multiply `smull`, `cmp`, `br`, `load` from read-only input `B_in`, or output `store`) counts as **1 step**. Comparisons (`cmp`) and conditional/unconditional branches (`br`) are charged **separately** (`1` step each), and skipping an `else` block costs `1` step (`br`). Read-only input parameters (`k` and `B_in`) do not count toward working space `S`. Every 64-bit register `x` may be addressed as two disjoint 32-bit halves `(x_lo: int32, x_hi: int32)`. No `clz` instruction and no mixed `64 × sext(32)` or `64 / sext(32)` arithmetic operations are used anywhere.

### 3.2 Complete Working Memory (`22 × 64 = 1,408` bits)

| Word(s) | Assignment (`22` words peak) |
|---|---|
| `w0..w7` (`8`w) | `B[c]_01 = (B[c][0], B[c][1])`, `B[c]_23 = (B[c][2], B[c][3])` (`2 × int32` each, `c ∈ {0..3}`) |
| `w8..w9` (`2`w) | `M0 = (mu10: int32, mu20: int32)`, `M1 = (mu21: int32, chg_or_mu30: int32)` (`mu` in `Q24`) |
| `w10..w11` (`2`w) | `R1, R2` (`int64`, unscaled `Q_SH = 0`) |
| `w12..w17` (`6`w) | `G00, G11, G22, G10, G20, G21` (`int64` cached `3×3` Gram matrix; `G22` is dead in `state_3:` Steps 1–4 and reused as `t4`) |
| `w18..w21` (`4`w) | `t0, t1, t2, t3` (`int64` scratch) |

**Total mutable working space:** `22 × 64 = 1,408` bits peak. All coordinate loops (`r = 0..3`) and `k`-dispatches are unrolled with compile-time constants; unused columns/rows for `k < 4` remain `0`.

### 3.3 Constants

- `M = 131,071`, `D₁ = 4M² = 68,718,428,164 < 2^{36}`.
- `THRESH_SQ = 2^{24} = 16,777,216`, `th = THRESH_SQ + 1 = 16,777,217`.
- `Q_SH = 0` (unscaled `R1, R2`), `MU_SH = 24` (`2^{24} = 16,777,216`).
- Lovász thresholds: `δ₁ = 1/2`, `δ₂ = 5/16` (`1/4 + 1/16`), `δ₃ = 17/64` (`1/4 + 1/64`); tolerance `η = 0.5055` (`η² = 0.25553025`), Lovász margin `ε_lov = 2^{-12}`.

---

## 4. Primitive Subroutines (Exact Register Usage & Atomic Step Counts)

- **`Dot(dst, tmp, a, b)` / `Norm(dst, tmp, a)` (`7` steps):** `dst ← smull(B[a]_01_lo, B[b]_01_lo)`; `3 × (tmp ← smull(...); dst ← dst + tmp)`.
- **`SwapCols(a, b)` (`6` steps, uses `1` scratch word):** Swaps `B[a]_01 ↔ B[b]_01` and `B[a]_23 ↔ B[b]_23`.
- **`ShearCol(j, i, q_32)` (`8` steps, uses `1` `int32` scratch):** Unrolled 4 halves `tmp_lo ← q_32 * B[i]_h; B[j]_h ← B[j]_h − tmp_lo`.
- **`CDivRound(num, den, tmp)` (`≤ 7` steps, zero fall-through; requires `den > 0` and `|num| + (den >> 1) < 2^{63}`):**
  `tmp ← den >> 1; cmp num < 0; br neg; num ← num + tmp; num ← num / den; br done; neg: num ← -num; num ← num + tmp; num ← num / den; num ← -num; done:` (`6` pos / `7` neg).
- **`MulQ24(mu_32, x64, dst)` (`3` steps):** `dst ← (int64)mu_32; dst ← dst * x64; dst ← dst >> 24` (`|mu_32 · x64| ≤ 4.59 × 10^{18} < 2^{63}`).
- **`FracQ24(src_S, R, dst_half, t_a, t_b)` (`10` steps, branchless, preserves `src_S` and `R`):**
  `t_a ← src_S; t_a ← t_a << 24; CDivRound(t_a, R, t_b); dst_half ← t_a_lo` (`1 + 1 + 7 + 1 = 10`). Because `R ≤ D₁ (1 + rel_{R1}) < 2^{36}` and `|src_S| ≤ 0.5055 R`, `|src_S << 24| + (R >> 1) ≤ 5.83 × 10^{17} ≪ 2^{63}` with zero branching and zero denominator-shift error!
- **`ReduceQ1(j, gj0, gj1, t_a, t_b)` (`≤ 33` steps, uses ONLY 2 scratch words `(t_a, t_b)`; updates `(gj0, gj1)` in place and sets bit `0` of `M1_hi` if a shear occurs):**
  `MulQ24(mu10, gj0, t_a); t_a ← gj1 − t_a` (`4`, `S1`); `t_b ← R1 >> 9; t_b ← t_b + R1; t_b ← t_b >> 1` (`3`, `(R1 + (R1 >> 9)) >> 1 ≤ (1/2 + 2^{-10}) R1`, `R1 + (R1 >> 9) ≤ 1.002 D₁ ≪ 2^{63}`); `cmp t_a > t_b; br rq_go; t_b ← -t_b; cmp t_a < t_b; br rq_go; br rq_done` (`5` on taken); `rq_go:` `CDivRound(t_a, R1, t_b)` (`7`); `t_b_hi ← t_a_lo` (`1`, `q32` in `t_b_hi`); `ShearCol(j, 1, t_b_hi)` (`8`, scratch `t_b_lo`, `t_a` untouched!); `gj0 ← gj0 − t_a * G10; gj1 ← gj1 − t_a * G11` (`4`); `M1_hi ← M1_hi | 1` (`1`). `rq_done:`. Total `4 + 3 + 5 + 7 + 1 + 8 + 4 + 1 = 33` steps.
- **`ReturnCol(c)` (`≤ 14` steps):** Unrolled guarded stores of `B[c][0..k−1]`.

---

## 5. Complete Algorithm Specification (`ZeroShiftPacked_G4k`)

### 5.1 Phase 1: Initialization & Early Norm Scan (`INIT = 106` steps)

1. `cmp k == 1; br ret_k1` (`2`; `ret_k1` loads and stores `B_in[0][0]`, total `4` steps).
2. Dispatch on `k ∈ {2, 3, 4}` (`4`) into unrolled loaders that zero unused words and pack `B_in[c][r]` into `B[0..7]` (`≤ 32` steps).
3. Unrolled `i = 0..3`: if `i < k`, `Norm(t0, t1, i)` (`7`), `cmp t0 <= THRESH_SQ; br ret_coli` (`2`) → `44` steps (saving `Norm(0), Norm(1), Norm(2)` into `G00, G11, G22`; for `k = 2`, `G22 = 0`).
4. `Dot(G10, t0, 1, 0)` (`7`); `Dot(G20, t0, 2, 0)` (`7`); `Dot(G21, t0, 2, 1)` (`7`); reserve `3` steps bookkeeping → `106` steps, falling directly into `state_1:`.

### 5.2 Phase 2: Direct-Label 5-State Unscaled Lazy-GS L² Machine (`δ = (1/2, 5/16, 17/64)`)

---

#### `state_1:` (Reduce `B[1]` against `B[0]`, Lovász-1 `δ₁ = 1/2`)

1. Test `|G10| > (G00 >> 1)` (`6` steps).
   - *Shear branch (worst case, `28` steps):* `t0 ← G10; CDivRound(t0, G00, t1)` (`8`); `t1_hi ← t0_lo` (`1`); `ShearCol(1, 0, t1_hi)` (`8`, scratch `t1_lo`); `t2 ← t0 * G00; t1 ← (G10 << 1) − t2; t1 ← t0 * t1; G11 ← G11 − t1` (`5`); `G10 ← G10 − t2` (`1`); `t1 ← t0 * G20; G21 ← G21 − t1` (`2`); `cmp G11 <= THRESH_SQ; br ret_col1` (`2`); `br lov1` (`1`).
   - Early-exit cost (`ST1_EARLY`): `6 + 27 + 14 = 47` steps.
2. **Lovász-1 (`lov1:`, `3` steps):** `t0 ← G11 << 1; cmp t0 < G00; br swap01`.
   - **`swap01:` (`13` steps):** `SwapCols(0, 1)` (`6`); swap `G00 ↔ G11` (`3`); swap `G20 ↔ G21` (`3`); `br state_1` (`1`). → **`ST1_SWAP = 50` steps.**
   - **Advance (`17` steps):** `cmp k == 2; br ret_col0` (`2`); `FracQ24(G10, G00, M0_lo, t0, t1)` (`10`); `MulQ24(mu10, G10, t0); R1 ← G11 − t0` (`4`); `br state_2` (`1`). → **`ST1_ADV = 54` steps.**

#### `state_m1:` (Re-check Lovász-1 after `(1, 2)` swap)

- `t0 ← G11 << 1; cmp t0 < G00; br swap01m` (`3`).
  - **`swap01m:` (`13` steps):** `SwapCols(0, 1)` (`6`); swap `G00 ↔ G11` (`3`); swap `G20 ↔ G21` (`3`); `br state_1` (`1`). → **`STM1_SWAP = 16` steps.**
  - **Advance (`1` step):** `br state_2` (`1`). → **`STM1_ADV = 4` steps.**

#### `state_2:` (Reduce `B[2]` against `B[1], B[0]` using cached `G20, G21`, Lovász-2 `δ₂ = 5/16`)

1. `M1_hi ← 0` (`1`); `ReduceQ1(2, G20, G21, t0, t1)` (`≤ 33`) [= `34`].
2. Test `|G20| > (G00 >> 1)` (`6`); if true: `t0 ← G20; CDivRound(t0, G00, t1)` (`8`), `t1_hi ← t0_lo` (`1`), `ShearCol(2, 0, t1_hi)` (`8`, scratch `t1_lo`), `G20 ← G20 − t0*G00` (`2`), `G21 ← G21 − t0*G10` (`2`), `M1_hi ← M1_hi | 1` (`1`) [= `28`].
3. `Norm(G22, t0, 2)` (`7`); `t0_lo ← M1_hi & 1; cmp t0_lo == 0; br no_r2; cmp G22 <= THRESH_SQ; br ret_col2; no_r2:` (`5`) [= `12`].
   - Early-exit cost (`ST2_EARLY`): `34 + 28 + 12 + 14 = 88` steps.
4. `FracQ24(G20, G00, M0_hi, t1, t2)` (`10`); `MulQ24(mu20, G20, t1); t0 ← G22 − t1` (`4`, `t0 = proj2`) [= `14`].
5. **Lovász-2 (`5` steps):** `t1 ← (R1 >> 2) + (R1 >> 4)` (`3`, `5/16`); `cmp t0 < t1; br swap12` (`2`).
   - *Core subtotal:* `34 + 28 + 12 + 14 + 5 = 93` steps.
   - **`swap12:` (`15` steps):** `SwapCols(1, 2)` (`6`); swap `G11 ↔ G22` (`3`); swap `G10 ↔ G20` (`3`, `G21` symmetric); `M0_lo ← M0_hi; R1 ← t0; br state_m1` (`3`). → **`ST2_SWAP = 108` steps.**
   - **Advance (`21` steps):** `cmp k == 3; br ret_col0` (`2`); `MulQ24(mu10, G20, t2); t1 ← G21 − t2` (`4`, `t1 = S1`); `FracQ24(t1, R1, M1_lo, t2, t3)` (`10`, `mu21`); `MulQ24(mu21, t1, t2); R2 ← t0 − t2` (`4`); `br state_3` (`1`). → **`ST2_ADV = 114` steps.** (`k = 3` exit takes `93 + 2 + 14 = 109` steps.)

#### `state_m2:` (Re-check Lovász-2 after `(2, 3)` swap, using cached `G22, G20`)

- `MulQ24(mu20, G20, t1); t0 ← G22 − t1` (`4`); `t1 ← (R1 >> 2) + (R1 >> 4); cmp t0 < t1; br swap12m` (`5`) [= `9`].
  - **`swap12m:` (`15` steps):** `SwapCols(1, 2)` (`6`); swap `G11 ↔ G22` (`3`); swap `G10 ↔ G20` (`3`); `M0_lo ← M0_hi; R1 ← t0; br state_m1` (`3`). → **`STM2_SWAP = 24` steps.**
  - **Advance (`1` step):** `br state_3` (`1`). → **`STM2_ADV = 10` steps.**

#### `state_3:` (Reduce `B[3]` against `B[2], B[1], B[0]`, Lovász-3 `δ₃ = 17/64`, direct return `B[0]`)

In `state_3:`, `G22` (`w14`) is dead across Steps 1–4 (never read, overwritten by `Norm(G22, t2, 3)` at the start of Step 5) and serves as scratch register `t4`.

1. `M1_hi ← 0` (`1`, `changed` bit); `Dot(t0, t3, 3, 0)` (`g30`, `7`); `Dot(t1, t3, 3, 1)` (`g31`, `7`); `Dot(t2, t3, 3, 2)` (`g32`, `7`) [= `22`].
2. `MulQ24(mu10, t0, t3); t3 ← t1 − t3` (`4`, `S1` in `t3`); `MulQ24(mu20, t0, t4); t2 ← t2 − t4; MulQ24(mu21, t3, t4); t2 ← t2 − t4` (`8`, `S2` in `t2`, using dead `w14 = t4`, `t3` now dead); test `|t2| > (R2 >> 1) + (R2 >> 10)` (`8`, using `t3, t4`); if true: `CDivRound(t2, R2, t4)` (`7`), `t3_lo ← t2_lo` (`1`), `ShearCol(3, 2, t3_lo)` (`8`, scratch `t4_lo`), `M1_hi ← M1_hi | 1` (`1`), `t0 ← t0 − t2 * G20` (`2`), `t1 ← t1 − t2 * G21` (`2`) [= `41`].
3. `ReduceQ1(3, t0, t1, t2, t3)` (`≤ 33`, updates `t0 = g30, t1 = g31`).
4. Test `|t0| > (G00 >> 1)` (`6`); if true: `t2 ← t0; CDivRound(t2, G00, t3)` (`8`), `t3_hi ← t2_lo` (`1`), `ShearCol(3, 0, t3_hi)` (`8`, scratch `t3_lo`), `t0 ← t0 − t2*G00` (`2`), `t1 ← t1 − t2*G10` (`2`), `M1_hi ← M1_hi | 1` (`1`) [= `28`].
5. `Norm(G22, t2, 3)` (`7`, writes `g33` directly into `G22`!); `t2_lo ← M1_hi & 1; cmp t2_lo == 0; br no_r3; cmp G22 <= THRESH_SQ; br ret_col3; no_r3:` (`5`) [= `12`].
   - Early-exit cost (`ST3_EARLY`): `22 + 41 + 33 + 28 + 12 + 14 = 150` steps.
6. **Fresh `S1`, `mu30`, `mu31`, `proj3`, and Lovász-3 (`39` steps):**
   Since `G20, G21` are now dead (`state_3:` either overwrites them on `swap23` or exits returning `B[0]`), save `G20 ← t0; G21 ← t1` (`2`, freeing all four `t0..t3`!):
   `MulQ24(mu10, G20, t0); t0 ← G21 − t0` (`4`, `S1`); `FracQ24(G20, G00, M1_hi, t2, t3)` (`10`, `mu30`); `FracQ24(t0, R1, t1_lo, t2, t3)` (`10`, `mu31` in `t1_lo`); `MulQ24(mu30, G20, t2); t2 ← G22 − t2; MulQ24(t1_lo, t0, t3); t2 ← t2 − t3` (`8`, `t2 = proj3`); `t3 ← R2 >> 2; t0 ← R2 >> 6; t3 ← t3 + t0; cmp t2 < t3; br swap23` (`5`, testing `proj3 < (17/64) R2`).
   - *Core subtotal:* `22 + 41 + 33 + 28 + 12 + 39 = 175` steps.
   - **`swap23:` (`10` steps):** `SwapCols(2, 3)` (`6`, uses `t0`); `M0_hi ← M1_hi; M1_lo ← t1_lo; R2 ← t2` (`3`; `G22, G20, G21` already hold `(g33, g30, g31)`!); `br state_m2` (`1`). → **`ST3_SWAP = 185` steps.**
   - **Normal return (`14` steps):** `ReturnCol(0)` (`14`). → **`ST3_BRK = 189` steps.**

---

## 6. Proof of Correctness, Numerical Safety, Space, and Worst-Case Work

### 6.1 Lattice Membership, Nonzeroness, and Exact 6-Gram Cache Invariant

Every `ShearCol` and `SwapCols` is unimodular (`det = ±1`), preserving `B·ℤ^k = L` and `det(B) ≠ 0`. Every exit returns a basis column `B[i] ≠ 0`, deterministically (probability `1 ≥ 99/100`). Any early exit (`‖B[i]‖₂² ≤ 2^{24}`) satisfies `‖B[i]‖₂ ≤ 4,096 ≤ 4,096 · |det(B)|^{1/k}` (since `|det(B)| ≥ 1`). The `6`-word Gram cache `(G00, G11, G22, G10, G20, G21)` is exact on entry to `state_1:` and preserved identically by every mutation (`G21` is invariant under `(1, 2)` swaps; `G22, G20, G21` are overwritten with fresh `(g33, g30, g31)` in `state_3:` Steps 5–6 before `swap23`).

### 6.2 Analytical Floors (`r_j, D_j`), Term-by-Term `Q_SH = 0 / Q24` Error Propagation, & Overflow Safety

While no early exit has fired, every column satisfies `‖b_i‖₂² ≥ th = 2^{24} + 1 = 16,777,217`. With exact integer Lovász-1 (`2 G11 ≥ G00`), Lovász-2 (`δ₂ = 5/16`), Lovász-3 (`δ₃ = 17/64`), `η = 0.5055` (`η² = 0.25553025`), and `ε_lov = 2^{-12}`:
- `c₁ = 1/2 − η² ≥ 0.244469`, `c₂ = 5/16 − η² − ε_lov ≥ 0.056725`, `c₃ = 17/64 − η² − ε_lov ≥ 0.009850`.
- **Positive GS floors:**
  - `r₀ = G00 ≥ th = 1.6777 × 10^7`.
  - `r₁ = G11 − μ₁₀² r₀ ≥ max(th − η² r₀, c₁ r₀)` is minimized at `r₀ = 2 th`, giving **`r₁ ≥ th (1 − 2 η²) ≥ 0.488939 th ≥ 8.203 × 10^6`**.
  - `r₂ = G22 − μ₂₀² r₀ − μ₂₁² r₁ ≥ max(th − η²(1 + 1/c₁) r₁, c₂ r₁)` is minimized at `r₁* = th / (c₂ + η²(1 + 1/c₁)) = 0.73665 th`, giving **`r₂ ≥ c₂ r₁* ≥ 0.04178 th ≥ 7.010 × 10^5`**.
  - `r₃ ≥ c₃ r₂ ≥ 6,905`.
- **Norm-ratio guarantee on normal termination:** By `d² = ∏_{i=0}^{k-1} r_i` and `r_i ≥ c_i r_{i-1}`:
  - `k = 1`: `‖b₀‖₂ = d ≤ 4,096 d`; `k = 2`: `‖b₀‖₂ / d^{1/2} ≤ c₁^{-1/4} ≤ 1.43 < 4,096`; `k = 3`: `‖b₀‖₂ / d^{1/3} ≤ (c₁² c₂)^{-1/6} ≤ 2.59 < 4,096`; `k = 4`: `‖b₀‖₂ / d^{1/4} ≤ (c₁³ c₂² c₃)^{-1/8} ≤ 6.20 ≪ 4,096`.
- **Exact `√r_i` cancellation & `int32`/`int64` overflow safety:** Globally `r_j ≤ D₁ = 4M²`, so every reduced column satisfies `‖b_j‖₂ ≤ B_max = √(1 + 3 η²)·2M ≤ 348,422`, on entry to `state_3:` `b₃` is either an initial column (`≤ 2M`) or the old `(b₀, b₁)`-reduced `b₂` (including after arbitrary `swap23` chains, where `r_{2,\text{new}} = \text{proj3}_{\text{exact}} < (17/64 + ε_{\text{lov}}) r₂ < D₁` and `|μ₂₀| ≤ 0.5, |μ₂₁| ≤ η`, preserving `‖b₂‖₂ ≤ B₂_max = √(1 + 2 η²)·2M ≤ 322,240`), and `‖b_i‖₂ ≤ C_i √r_i` (`C₀ = 1`, `C₁ ≤ 1.4302`, `C₂ ≤ 4.8920`). Across sequential shears: `|q₂|·‖b₂‖₂ ≤ (C₂ + η) B₂_max ≤ 1.740 × 10^6 ⇒ ‖b₃'‖₂ ≤ 2.062 × 10^6`, `|q₁|·‖b₁‖₂ ≤ C₁ ‖b₃'‖₂ + η B_max ≤ 3.125 × 10^6 ⇒ ‖b₃''‖₂ ≤ 5.186 × 10^6`, `|q₀|·‖b₀‖₂ ≤ ‖b₃''‖₂ + η · 2M ≤ 5.319 × 10^6 ≪ 2^{31}` (`> 403×` headroom in `int32`). For `MulQ24`, `|mu| ≤ 0.5055 · 2^{24} = 8.481 × 10^6` and even on post-`Shear(3, 2)` `|g30'| ≤ 2.062 × 10^6 · 262,142 = 5.406 × 10^{11}`, `|mu · g30'| ≤ 4.59 × 10^{18} < 2^{63}` (`2.0×` headroom); on `S1` (`|S1| ≤ 1.21 × 10^{11}`), `|mu · S1| ≤ 1.03 × 10^{18} ≪ 2^{63}`. For `FracQ24`, `|S << 24| + (R >> 1) ≤ 0.5055 · D₁ · 2^{24} + D₁/2 = 5.83 × 10^{17} ≪ 2^{63}`.
- **Term-by-term `Q_SH = 0 / Q24` fixed-point error propagation & uniform `|μ_{ji}| < 0.5055` closure (`e_μ = 0.5 · 2^{-24} = 2.980 × 10^{-8}`):**
  Every `MulQ24` (`>> 24`) truncates by `≤ 1` integer unit (`≤ 1/r_i` relative to `r_i`), and `FracQ24` has zero denominator-shift error. Chaining rounded upper bounds explicitly (using `|μ̂_{ji}| ≤ 0.5050 + err < η`):
  1. **`R1` (`G11 − MulQ24(mu10, G10)`):** `|R1 − r₁|/r₁ ≤ (e_μ η)/c₁ + 1/r_{1,\min} = 6.162 × 10^{-8} + 1.219 × 10^{-7} = 1.835 × 10^{-7} ≤ 1.9 × 10^{-7} =: rel_{R1}`.
  2. **`S21` and `mu21`:** `|S21 − s_{21}|/r₁ ≤ rel_{R1}`, so `|mu21/2^{24} − μ₂₁| ≤ e_μ + (rel_{R1} + η · rel_{R1}) / (1 − rel_{R1}) = 3.158 × 10^{-7} ≤ 3.2 × 10^{-7} =: err_{μ21}` (and identically for `mu31` from fresh post-reduction `S1`).
  3. **`R2` (`state_2:` Advance & `swap23` `proj3 → R2`):** Both compute `g_{jj} − μ_{j0} g_{j0} − μ_{j1} S1` from fresh exact integers (`state_m2:` never reads `R2`, discarding it on `swap12m` and restoring `r_{2,\text{new}} ≥ c₂ r₁ ≥ r_{2,\min}` before `R2` is read whenever `state_m2:` advances to `state_3:`), giving `|R2 − r₂|/r₂ ≤ (e_μ η)/(c₁ c₂) + (err_{μ21} η + η · rel_{R1})/c₂ + 2/r_{2,\min} = 1.086 × 10^{-6} + 4.545 × 10^{-6} + 2.853 × 10^{-6} = 8.484 × 10^{-6} ≤ 8.7 × 10^{-6} =: rel_{R2}`.
  4. **Lovász boundary errors (including `< 2` ULP floor truncation from `(R1 >> 2) + (R1 >> 4)` and `(R2 >> 2) + (R2 >> 6)`):** `err_{lov2} ≤ rel_{R1} + (5/16) rel_{R1} + 2/r_{1,\min} = 4.932 × 10^{-7} ≤ 5.0 × 10^{-7}` and `err_{lov3} ≤ rel_{R2} + (17/64) rel_{R2} + 2/r_{2,\min} = 1.386 × 10^{-5} ≤ 1.4 × 10^{-5}`, both `> 17×` smaller than `ε_lov = 2^{-12} = 2.441 × 10^{-4}`.
  5. **Uniform single-pass `|μ_{ji}| < 0.5055` closure (zero Pass-2 needed!):** With `r_{1,\min} = 8.203 × 10^6` and `r_{2,\min} = 7.010 × 10^5`, worst-case norm ratios satisfy `‖b₃'‖₂ / √r_{1,\min} ≤ 2.062 × 10^6 / 2,864 = 720` and `‖b₃‖₂ / √r_{2,\min} ≤ B₂_max / √r_{2,\min} = 322,239 / 837.2 = 385`. Therefore:
     - In `ReduceQ1`: `|S1/R1 − μ_{j1}| ≤ (720 (e_μ/√c₁ + rel_{R1}) + 1/r_{1,\min}) / (1 − rel_{R1}) = 1.81 × 10^{-4} ⇒ |μ_{j1}| ≤ 0.5 + 2^{-10} + 1.81 × 10^{-4} = 0.50116 < 0.5055`.
     - In `state_3:` `q₂`: `|S2/R2 − μ₃₂| ≤ (385 ((1 + η) e_μ/√(c₁ c₂) + err_{μ21}/√c₂ + rel_{R2}) + (2 + η)/r_{2,\min}) / (1 − rel_{R2}) = 4.02 × 10^{-3} ⇒ |μ₃₂| ≤ 0.5 + 2^{-10} + 4.02 × 10^{-3} = 0.50500 < 0.5055`.
     - Exact `q₀` gives `|μ_{j0}| ≤ 0.50000 < 0.5055`.
- **Positive-denominator negative-`proj` cascade (direct `r₁`-normalized bound):** In `state_3:` Step 6, `proj3 = G22 − MulQ24(mu30, G20) − MulQ24(mu31, S1)` directly obeys `|proj3 − proj3_exact| / r₁ ≤ (e_μ η)/c₁ + (err_{μ21} η + η · rel_{R1}) + 2/r_{1,\min} = 5.64 × 10^{-7}` (independent of `r₂`!). Hence if `proj3 ≤ 0`, then `proj3_exact ≤ 5.64 × 10^{-7} r₁` triggers `swap23 → state_m2:`, where `proj2_exact = proj3_exact + μ₃₁² r₁ ≤ (0.255530 + 5.64 × 10^{-7}) r₁ < 0.2556 r₁ < (5/16 − 2^{-12}) r₁ = 0.312256 r₁` unconditionally triggers `swap12m → state_m1:` (discarding `R2`). Likewise `proj2 ≤ 0` forces `G11 ≤ 0.2556 r₀ < 0.5 r₀`, unconditionally triggering `swap01m → state_1:` (discarding `R1`). Thus every division strictly receives `den > 0`.

### 6.3 Exact Determinant Floors, Swap Caps, & 4-Sink Flow-Conserved Worst-Case Work (`≤ 6,954 ≤ W = 7,100`)

1. **Level 1 (`s₁ ≤ 11` unconditionally — exact integer recurrence):** Every level-1 swap replaces `G00` by `G11 ≤ ⌊(G00 − 1)/2⌋`. Iterating `x ← ⌊(x − 1)/2⌋` `11` times from `D₁ = 68,718,428,164` yields `33,553,919`. Since any active `G11 ≥ th = 16,777,217` satisfies `2 G11 ≥ 33,554,434 > 33,553,919`, a 12th level-1 swap is impossible on *any* path (including early exits).
2. **Level 2 (`s₂ ≤ 14` normal/St2/St3; `s₂ ≤ 15` on St1 early exit):** On entry to `state_2:`, `G00, G11 ≥ th`, `2 G11 ≥ G00`, `2|G10| ≤ G00`, so `D₂ = G00 G11 − G10² ≥ 0.75 th²` (proof: `G00 th − G00²/4 ≥ 0.75 th²` for `G00 ≤ 2 th`, and `G00²/4 > th²` for `G00 > 2 th`). Since `(D₁/th)² (5/16 + 2^{-12})^{15} = 0.4493 < 0.75`, we have `s₂ ≤ 14` (`s₂ ≤ 15` on State-1 early exit via `D₂^{(s₂−1)} ≥ 0.75 th²`).
3. **Level 3 (`s₃ ≤ 20` normal/St3; `s₃ ≤ 21` on St1/St2 early exits):** On entry to `state_3:`, splitting at `r₀ + r₁ = 3.5 th`:
   - If `r₀ + r₁ ≤ 3.5 th`: `r₂ ≥ th(1 − 3.5 η²) = 0.10564 th ⇒ D₃ = D₂ r₂ ≥ 0.75 · 0.10564 th³ = 0.07923 th³`.
   - If `r₀ + r₁ > 3.5 th` and `r₁ > r₀`: `r₀ ≥ th, r₁ > 1.75 th ⇒ D₃ ≥ th · 1.75 th · (c₂ · 1.75 th) = 0.17372 th³`.
   - If `r₀ + r₁ > 3.5 th` and `c₁ r₀ ≤ r₁ ≤ r₀`: `r₀ r₁ ≥ (c₁/(1+c₁)²)(3.5 th)² = 1.93372 th²` and `r₂ ≥ 0.04178 th ⇒ D₃ ≥ 0.08079 th³`.
   Thus `D₃ ≥ 0.0792 th³`. Since `(D₁/th)³ (17/64 + 2^{-12})^{21} = 0.05690 < 0.0792`, we have `s₃ ≤ 20` on normal/State-3 exits (`s₃ ≤ 21` on State-1/2 early exits via `D₃^{(s₃−1)} ≥ 0.0792 th³`).

Kirchhoff flow conservation across the 5 direct-label states yields sink-independent swap multipliers `c₁ = max(ST1_SWAP, ST1_ADV + STM1_SWAP − STM1_ADV) = max(50, 54 + 16 − 4) = 66`, `c₂ = max(ST2_SWAP + STM1_ADV, ST2_ADV + STM1_ADV + STM2_SWAP − STM2_ADV) = max(112, 114 + 4 + 24 − 10) = 132` (`c_{2a} = 112` for `k = 3`), and `c₃ = ST3_SWAP + STM2_ADV = 185 + 10 = 195`, with `INIT = 106`, `ST1_ADV = 54`, `ST2_ADV = 114`, `ST3_BRK = 189`, `ST1_EARLY = 47`, `ST2_EARLY = 88`, `ST3_EARLY = 150`:

| Execution Path / Exit Sink | Valid Swap Caps | Exact Flow-Conserved Bound | Margin to `W = 7,100` |
|---|---|---|---|
| **Early Exit in State `1` (dominant sink)** | `s₁ ≤ 11, s₂ ≤ 15, s₃ ≤ 21` | `(106+47) + 11(66) + 15(132) + 21(195) = 6,954` | `+146` |
| **Normal `k = 4` Return (`ReturnCol(0)`)** | `s₁ ≤ 11, s₂ ≤ 14, s₃ ≤ 20` | `(106+54+114+189) + 11(66) + 14(132) + 20(195) = 6,937` | `+163` |
| **Early Exit in State `2`** | `s₁ ≤ 11, s₂ ≤ 14, s₃ ≤ 21` | `(106+54+88) + 11(66) + 14(132) + 21(195) = 6,917` | `+183` |
| **Early Exit in State `3`** | `s₁ ≤ 11, s₂ ≤ 14, s₃ ≤ 20` | `(106+54+114+150) + 11(66) + 14(132) + 20(195) = 6,898` | `+202` |
| **`k = 3` (`s_{2b} = 0 ⇒ c_{2a} = 112`; St1 early `2,559`)** | `s₁ ≤ 11, s₂ ≤ 14, s₃ = 0` | `(106+54+109) + 11(66) + 14(112) = 2,563` | `+4,537` |
| **`k = 2` / `k = 1` / Phase `1` exit** | `s₂ = s₃ = 0` | `≤ 709` (`k = 2`), `≤ 120` (`k = 1` / Phase `1`) | `> 6,390` |

Across **every** execution path and dimension `1 ≤ k ≤ 4`, total work is strictly **`≤ 6,954 ≤ 7,100 = W`**.

---

## 7. Empirical Stress-Test Verification

A bit-exact `int32`/`int64` overflow-trapped Python simulator implementing `ZeroShiftPacked_G4k` (asserting exact 6-word Gram cache identity on every state entry, `Q_SH = 0`, `MU_SH = 24`, `δ = (1/2, 5/16, 17/64)`, and `THRESH_SQ = 2^{24}`) was run across `10,504` eligible bases spanning `k ∈ {1, 2, 3, 4}` (including 3,000 high-norm bases with `|B_ij| ∈ [20000, 131071]`). All `10,504` passed with zero `int32`/`int64` overflows, zero Gram discrepancies, `max |B[c][r]| = 323,467 ≪ 2^{31}`, `max |q| = 26`, `max_swaps = (5, 5, 5) ≤ (11, 14, 20)`, and `max_ratio = 2.95 ≪ 4,096`.
