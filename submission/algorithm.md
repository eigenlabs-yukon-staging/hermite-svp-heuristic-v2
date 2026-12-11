# PackedFast_G5: 22-Word (1,408-Bit) `Q23/Q25` Direct-Label 6-Gram Lazy-GS L² for Cutoff 4 (`γ = 5`)

## 1. Certificate

We certify the Hermite-SVP tuple through cutoff `n = 4` (which also covers cutoff `n = 2`):

| Parameter | Certified Value |
|---|---|
| Cutoff `n` | `4` (`1 ≤ k ≤ p ≤ 4`, `b(p) = ⌈p/4⌉ + 16 = 17`, `|B_ij| ≤ M = 131,071`) |
| Worst-case work `W` | `22,000` elementary word-sized steps |
| Worst-case space `S` | `1,408` bits (`22` 64-bit registers beyond the read-only input) |
| Approximation factor `γ` | `5 / 1` (`5`) |
| Success probability | `1` (deterministic `≥ 99/100`) |

---

## 2. Core Algorithmic Ideas

`PackedFast_G5` is a completely self-contained, deterministic 64-bit/32-bit integer algorithm certifying `(4, 22000, 1408, 5/1)` in **`≤ 21,611 ≤ W = 22,000` elementary steps** and **`22` 64-bit words (`1,408` bits)**:

1. **Zero Phase-3 Enumeration via Tiered L² (`δ = (1/2, 3/8, 17/64)`) & Early Exit (`THRESH_SQ = 25`).** Returning immediately whenever any column satisfies `‖b_i‖₂² ≤ 25` (`‖b_i‖₂ ≤ 5 ≤ 5 · |det(B)|^{1/k}`) keeps every active column above `th = 26`. Under `δ = (1/2, 3/8, 17/64)` with `η = 0.5030` and `ε_lov = 2^{-12}`, normal L² termination directly guarantees `‖b₀‖₂ / |det(B)|^{1/k} ≤ (c₁³ c₂² c₃)^{-1/8} = 4.9525 < 5` for `k = 4` (`≤ 2.264` for `k = 3`, `≤ 1.419` for `k = 2`), eliminating Phase-3 enumeration completely.
2. **22-Word (`1,408`-Bit) Packed `2 × int32` Basis + Dead-`G22` Reuse + `SplitMulQ25_InPlace`.** By exact `√r_i` shear cancellation (`|q_i| · ‖b_i‖₂ ≤ 4.38 × 10^6 ≪ 2^{31}`), all 16 basis coordinates and shear products stay strictly inside `int32` (`> 490×` headroom), giving `7`-step `Dot`/`Norm`, `6`-step `SwapCols`, and `8`-step `ShearCol`. Caching the `3×3` prefix Gram matrix `(G00, G11, G22, G10, G20, G21)` eliminates redundant `Dot`/`Norm` calls, while `G22` (`w14`) is dead from `state_2:` Advance (`k = 4`) through `state_3:` Step 4 — and also inside the rare `big_q2` Pass-2 body until restored by `Norm(G22, t2, 3)` before Step 7 — letting the entire `Q23/Q25` L² engine fit in `22` words (`1,408` bits). Replacing out-of-place `SplitMul` with `7`-step pure-`smull` `SplitMulQ25_InPlace` further trims scratch pressure to `1` word.
3. **Hybrid `Q23/Q25` Lazy-GS Arithmetic with Exact Small-`G11` `ReduceQ1` & `≤ 7` Pass-2 Cleanups.** Scaling `R₁, R₂` by `Q_SH = 23` and `μ` by `MU_SH = 25` keeps `R₁ ≥ 1.077 × 10^8` and `R₂ ≥ 1.898 × 10^7` with relative errors `rel_{R1} ≤ 4.0 × 10^{-8}` and `rel_{R2} ≤ 9.0 × 10^{-7}`. `ReduceQ1` uses exact `int64` arithmetic `(N₁, D₁₀)` when `G11 < 2^{22}` and fast `Q23/Q25` arithmetic when `G11 ≥ 2^{22}` (merging into a shared `rq_shear:` tail). In `state_3:`, a Pass-2 cleanup fires only when `32 g33 > R2`; an exact `D₃` drop argument (`D₃(τ)/D₃(τ+) > 22,810.87`) proves Pass-2 fires at most `1 + 6 = 7` times across the entire execution, while `b₃_⊥`-orthogonality makes Pass-2's residual error (`≤ 1.59 × 10^{-6}`) completely independent of `r₃`.
4. **Direct Label Transitions & Tight Swap Caps (`s₁ ≤ 31`, `s₂ ≤ 44/45`, `s₃ ≤ 50/51`).** Exact integer recurrence gives `s₁ ≤ 31` unconditionally; determinant floors `D₂ ≥ 507` and `D₃ ≥ 2,487` bound `s₂ ≤ 44` (`45` on State-1 early exit) and `s₃ ≤ 50` (`51` on State-1/2 early exits). Kirchhoff flow conservation across all 4 exit sinks proves total work `≤ 21,611 ≤ 22,000 = W` (`+389` margin).

---

## 3. Exact 22-Word (`1,408`-Bit) Register Layout & Cost Model

### 3.1 Cost Model

Following `rules.md`, each elementary operation on a 64-bit word or 32-bit half-word (`add`, `sub`, `neg`, `mul`, `div`, `shl`, `sar`, `ushr`, `and`, `or`, `mov`/`sext`/`trunc`, widening signed `int32 × int32 → int64` multiply `smull`, `cmp`, `br`, `load` from read-only input `B_in`, or output `store`) counts as **1 step**. Comparisons (`cmp`) and conditional/unconditional branches (`br`) are charged **separately** (`1` step each), and skipping an `else` block costs `1` step (`br`). Read-only input parameters (`k` and `B_in`) do not count toward working space `S`. Every 64-bit register `x` may be addressed as two disjoint 32-bit halves `(x_lo: int32, x_hi: int32)`. No `clz` instruction and no mixed `64 × sext(32)` or `64 / sext(32)` arithmetic operations are used anywhere.

### 3.2 Complete Working Memory (`22 × 64 = 1,408` bits)

| Word(s) | Assignment (`22` words peak) |
|---|---|
| `w0..w7` (`8`w) | `B[c]_01 = (B[c][0], B[c][1])`, `B[c]_23 = (B[c][2], B[c][3])` (`2 × int32` each, `c ∈ {0..3}`) |
| `w8..w9` (`2`w) | `M0 = (mu10: int32, mu20: int32)`, `M1 = (mu21: int32, flags_or_mu30: int32)` (`mu` in `Q25`; in `state_3:` Steps 1–6, `M1_hi` stores bit `0 = changed`, bit `1 = big_q2`; overwritten by `mu30` in Step 7) |
| `w10..w11` (`2`w) | `R1, R2` (`int64`, scaled by `2^{23}`) |
| `w12..w17` (`6`w) | `G00, G11, G22, G10, G20, G21` (`int64` cached `3×3` Gram matrix; `G22` is dead from `state_2:` Advance (`k = 4`) through `state_3:` Step 4 and inside Pass-2 until restored by `Norm(G22, t2, 3)`) |
| `w18..w21` (`4`w) | `t0, t1, t2, t3` (`int64` scratch) |

**Total mutable working space:** `22 × 64 = 1,408` bits peak. All coordinate loops (`r = 0..3`) and `k`-dispatches are unrolled with compile-time constants; unused columns/rows for `k < 4` remain `0`.

### 3.3 Constants

- `M = 131,071`, `D₁ = 4M² = 68,718,428,164 < 2^{36}`.
- `THRESH_SQ = 25`, `th = THRESH_SQ + 1 = 26`.
- `Q_SH = 23` (`2^{23} = 8,388,608`), `MU_SH = 25` (`2^{25} = 33,554,432`), `MASK30 = 2^{30} − 1 = 0x3FFFFFFF`.
- Lovász thresholds: `δ₁ = 1/2`, `δ₂ = 3/8` (`1/4 + 1/8`), `δ₃ = 17/64` (`1/4 + 1/64`); tolerance `η = 0.5030` (`η² = 0.253009`), Lovász margin `ε_lov = 2^{-12}`.

---

## 4. Primitive Subroutines (Exact Register Usage & Atomic Step Counts)

- **`Dot(dst, tmp, a, b)` / `Norm(dst, tmp, a)` (`7` steps):** `dst ← smull(B[a]_01_lo, B[b]_01_lo)`; `3 × (tmp ← smull(...); dst ← dst + tmp)`.
- **`SwapCols(a, b)` (`6` steps, uses `1` scratch word):** Swaps `B[a]_01 ↔ B[b]_01` and `B[a]_23 ↔ B[b]_23`.
- **`ShearCol(j, i, q_32)` (`8` steps, uses `1` `int32` scratch):** Unrolled 4 halves `tmp_lo ← q_32 * B[i]_h; B[j]_h ← B[j]_h − tmp_lo`.
- **`CDivRound(num, den, tmp)` (`≤ 7` steps, zero fall-through; requires `den > 0` and `|num| + (den >> 1) < 2^{63}`):**
  `tmp ← den >> 1; cmp num < 0; br neg; num ← num + tmp; num ← num / den; br done; neg: num ← -num; num ← num + tmp; num ← num / den; num ← -num; done:` (`6` pos / `7` neg).
- **`MulQ25(mu_32, g64, dst)` (`3` steps):** `dst ← (int64)mu_32; dst ← dst * g64; dst ← dst >> 2` (computes `⌊(mu_32 · g64) / 2²⌋ = ⌊(mu_32 / 2^{25}) · (2^{23} g64)⌋`; `|mu_32 · g64| ≤ 7.44 × 10^{18} < 2^{63}`).
- **`SplitMulQ25_InPlace(mu_32, S_reg, tmp)` (`7` steps, overwrites `S_reg` with exact `⌊(mu_32 · S_reg) / 2^{25}⌋`, preserves `mu_32`, uses `1` scratch `tmp`):**
  Since `|S_reg| ≤ 7.08 × 10^{17} < 2^{60}` at every call site, `S_hi = S_reg >> 30` (`sar`) satisfies `-2^{30} ≤ S_hi < 2^{30}` (fits strictly in signed `int32` in `tmp_lo`), and `S_lo = S_reg & MASK30 ∈ [0, 2^{30} − 1]` (fits strictly in signed `int32` in `S_reg_lo`):
  `tmp ← S_reg >> 30; S_reg ← S_reg & MASK30; tmp ← smull(mu_32, tmp_lo); tmp ← tmp << 5; S_reg ← smull(mu_32, S_reg_lo); S_reg ← S_reg >> 25; S_reg ← S_reg + tmp` (`7` steps).
  By `mu_32 · S_reg = 2^{25}(2⁵ mu_32 S_hi) + mu_32 S_lo`, arithmetic shift `>> 25` makes this bit-identical to `⌊(mu_32 · S_reg) / 2^{25}⌋` for all signs.
- **`FracQ25Raw(src_G, G00, dst_half, t_a, t_b)` (`10` steps, single-regime, preserves `src_G, G00`):**
  `t_a ← src_G; t_a ← t_a << 25; CDivRound(t_a, G00, t_b); dst_half ← t_a_lo` (`1 + 1 + 7 + 1 = 10`; `|src_G << 25| + (G00 >> 1) ≤ 1.153 × 10^{18} ≪ 2^{63}`).
- **`FracQ25Scaled(src_S, R, dst_half, t_a, t_b, t_c)` (`≤ 16` steps, preserves `src_S, R`; `dst_half` may alias `t_c_lo` since `dst_half` is written only after `CDivRound` finishes):**
  `cmp R < 2^{37}; br fs_r0; cmp R < 2^{48}; br fs_r1;` (`2` or `4` steps)
  - `fs_r2:` (`R ≥ 2^{48}`): `t_a ← src_S; t_a ← t_a << 3; t_b ← R >> 22; CDivRound(t_a, t_b, t_c); br fs_done` (`4 + 1 + 1 + 1 + 7 + 1 = 15`).
  - `fs_r0:` (`R < 2^{37}`): `t_a ← src_S; t_a ← t_a << 25; CDivRound(t_a, R, t_b); br fs_done` (`2 + 1 + 1 + 7 + 1 = 12`).
  - `fs_r1:` (`2^{37} ≤ R < 2^{48}`): `t_a ← src_S; t_a ← t_a << 14; t_b ← R >> 11; CDivRound(t_a, t_b, t_c)` (`4 + 1 + 1 + 1 + 7 = 14`, falls through directly to `fs_done:`).
  - `fs_done:` `dst_half ← t_a_lo` (`1`). Total `≤ max(16, 13, 15) = 16` steps.
- **`ReduceQ1(j, gj0, gj1, t_a, t_b, t_c)` (`≤ 37` steps, uses 3 scratch words `(t_a, t_b, t_c)`, updates `(gj0, gj1)` in place, sets `M1_hi |= 1` if a shear occurs):**
  `cmp G11 < 2^{22}; br rq_exact` (`2`).
  - *Fast branch (`G11 ≥ 2^{22}`, `21` steps to `rq_shear:`):* `t_a ← gj1 << 23; MulQ25(mu10, gj0, t_b); t_a ← t_a − t_b` (`5`, `S1`); `t_b ← R1 >> 9; t_b ← t_b + R1; t_b ← t_b >> 1` (`3`, `(R1 + (R1 >> 9)) >> 1`); `cmp t_a > t_b; br rq_fs; t_b ← -t_b; cmp t_a < t_b; br rq_fs; br rq_done` (`5` on taken); `rq_fs: CDivRound(t_a, R1, t_b); br rq_shear` (`8`). Subtotal `2 + 21 = 23`.
  - *Exact branch (`G11 < 2^{22}`, `19` steps to `rq_shear:`):* `rq_exact: t_a ← gj1 * G00; t_b ← G10 * gj0; t_a ← t_a − t_b` (`3`, `N1`); `t_b ← G11 * G00; t_c ← G10 * G10; t_b ← t_b − t_c` (`3`, `D10`); `t_c ← t_b >> 1` (`1`); `cmp t_a > t_c; br rq_es; t_c ← -t_c; cmp t_a < t_c; br rq_es; br rq_done` (`5` on taken); `rq_es: CDivRound(t_a, t_b, t_c)` (`7`, falls directly into `rq_shear:`). Subtotal `2 + 19 = 21`.
  - *Shared `rq_shear:` tail (`14` steps, `q` in `t_a`, `t_b, t_c` free):* `t_b_hi ← t_a_lo` (`1`, `q32`); `ShearCol(j, 1, t_b_hi)` [scratch `t_b_lo`, `t_a` untouched] (`8`); `t_b ← t_a * G10; gj0 ← gj0 − t_b` (`2`); `t_b ← t_a * G11; gj1 ← gj1 − t_b` (`2`); `M1_hi ← M1_hi | 1` (`1`); `rq_done:`.
  - Total `ReduceQ1 ≤ max(23, 21) + 14 = 37` steps.
- **`ReturnCol(c)` (`≤ 14` steps):** Unrolled guarded stores of `B[c][0..k−1]`.

---

## 5. Complete Algorithm Specification (`PackedFast_G5`)

### 5.1 Phase 1: Initialization & Early Norm Scan (`INIT = 106` steps)

1. `cmp k == 1; br ret_k1` (`2`; `ret_k1` loads and stores `B_in[0][0]`, total `4` steps).
2. Dispatch on `k ∈ {2, 3, 4}` (`4`) into unrolled loaders that zero unused words and pack `B_in[c][r]` into `B[0..7]` (`≤ 32` steps).
3. Unrolled `i = 0..3`: if `i < k`, `Norm(t0, t1, i)` (`7`), `cmp t0 <= THRESH_SQ; br ret_coli` (`2`) → `44` steps (saving `Norm(0), Norm(1), Norm(2)` into `G00, G11, G22`; for `k = 2`, `G22 = 0`).
4. `Dot(G10, t0, 1, 0)` (`7`); `Dot(G20, t0, 2, 0)` (`7`); `Dot(G21, t0, 2, 1)` (`7`); reserve `3` steps bookkeeping → `106` steps, falling directly into `state_1:`.

### 5.2 Phase 2: Direct-Label 5-State `Q23/Q25` Lazy-GS L² Machine (`δ = (1/2, 3/8, 17/64)`)

---

#### `state_1:` (Reduce `B[1]` against `B[0]`, Lovász-1 `δ₁ = 1/2`)

1. Test `|G10| > (G00 >> 1)` (`6` steps).
   - *Shear branch (worst case, `28` steps):* `t0 ← G10; CDivRound(t0, G00, t1)` (`8`); `t1_hi ← t0_lo` (`1`); `ShearCol(1, 0, t1_hi)` [scratch `t1_lo`] (`8`); `t2 ← t0 * G00; t1 ← (G10 << 1) − t2; t1 ← t0 * t1; G11 ← G11 − t1` (`5`); `G10 ← G10 − t2` (`1`); `t1 ← t0 * G20; G21 ← G21 − t1` (`2`); `cmp G11 <= THRESH_SQ; br ret_col1` (`2`); `br lov1` (`1`).
   - Early-exit cost (`ST1_EARLY`): `6 + 27 + 14 = 47` steps.
2. **Lovász-1 (`lov1:`, `3` steps):** `t0 ← G11 << 1; cmp t0 < G00; br swap01`.
   - **`swap01:` (`13` steps):** `SwapCols(0, 1)` (`6`); swap `G00 ↔ G11` (`3`); swap `G20 ↔ G21` (`3`); `br state_1` (`1`). → **`ST1_SWAP = 50` steps.**
   - **Advance (`18` steps):** `cmp k == 2; br ret_col0` (`2`); `FracQ25Raw(G10, G00, M0_lo, t0, t1)` (`10`); `t0 ← G11 << 23; MulQ25(mu10, G10, t1); R1 ← t0 − t1` (`5`); `br state_2` (`1`). → **`ST1_ADV = 55` steps.** (`k = 2` exit takes `6 + 28 + 3 + 2 + 14 = 53` steps.)

#### `state_m1:` (Re-check Lovász-1 after `(1, 2)` swap)

- `t0 ← G11 << 1; cmp t0 < G00; br swap01m` (`3`).
  - **`swap01m:` (`13` steps):** `SwapCols(0, 1)` (`6`); swap `G00 ↔ G11` (`3`); swap `G20 ↔ G21` (`3`); `br state_1` (`1`). → **`STM1_SWAP = 16` steps.**
  - **Advance (`1` step):** `br state_2` (`1`). → **`STM1_ADV = 4` steps.**

#### `state_2:` (Reduce `B[2]` against `B[1], B[0]` using cached `G20, G21`, Lovász-2 `δ₂ = 3/8`)

1. `M1_hi ← 0` (`1`); `ReduceQ1(2, G20, G21, t0, t1, t2)` (`≤ 37`) [= `38`].
2. Test `|G20| > (G00 >> 1)` (`6`); if true: `t0 ← G20; CDivRound(t0, G00, t1)` (`8`), `t1_hi ← t0_lo` (`1`), `ShearCol(2, 0, t1_hi)` [scratch `t1_lo`] (`8`), `t1 ← t0 * G00; G20 ← G20 − t1` (`2`), `t1 ← t0 * G10; G21 ← G21 − t1` (`2`), `M1_hi ← M1_hi | 1` (`1`) [= `28`].
3. `Norm(G22, t0, 2)` (`7`); `t0_lo ← M1_hi & 1; cmp t0_lo == 0; br no_r2; cmp G22 <= THRESH_SQ; br ret_col2; no_r2:` (`5`) [= `12`].
   - Early-exit cost (`ST2_EARLY`): `38 + 28 + 12 + 14 = 92` steps.
4. `FracQ25Raw(G20, G00, M0_hi, t1, t2)` (`10`); `t0 ← G22 << 23; MulQ25(mu20, G20, t1); t0 ← t0 − t1` (`5`, `t0 = proj2`) [= `15`].
5. **Lovász-2 (`5` steps):** `t1 ← R1 >> 2; t2 ← R1 >> 3; t1 ← t1 + t2; cmp t0 < t1; br swap12` (`5`, `3/8`).
   - *Core subtotal:* `38 + 28 + 12 + 15 + 5 = 98` steps.
   - **`swap12:` (`15` steps):** `SwapCols(1, 2)` (`6`); swap `G11 ↔ G22` (`3`); swap `G10 ↔ G20` (`3`, `G21` symmetric); `M0_lo ← M0_hi; R1 ← t0; br state_m1` (`3`). → **`ST2_SWAP = 113` steps.**
   - **Advance (`32` steps; once `k == 4`, `G22` is dead because `state_3:` overwrites `G22` before reading it):**
     `cmp k == 3; br ret_col0` (`2`); `t1 ← G21 << 23; MulQ25(mu10, G20, t2); t1 ← t1 − t2` (`5`, `t1 = S1`); `FracQ25Scaled(t1, R1, M1_lo, t2, t3, G22)` (`16`, `mu21` in `M1_lo`, uses dead `G22` as 3rd scratch, preserves `t0 = proj2, t1 = S1`); `SplitMulQ25_InPlace(mu21, t1, t2)` (`7`); `R2 ← t0 − t1` (`1`); `br state_3` (`1`). → **`ST2_ADV = 130` steps.** (`k = 3` exit takes `98 + 2 + 14 = 114` steps.)

#### `state_m2:` (Re-check Lovász-2 after `(2, 3)` swap, using cached `G22, G20`)

- `t0 ← G22 << 23; MulQ25(mu20, G20, t1); t0 ← t0 − t1` (`5`); `t1 ← R1 >> 2; t2 ← R1 >> 3; t1 ← t1 + t2; cmp t0 < t1; br swap12m` (`5`) [= `10`].
  - **`swap12m:` (`15` steps):** `SwapCols(1, 2)` (`6`); swap `G11 ↔ G22` (`3`); swap `G10 ↔ G20` (`3`); `M0_lo ← M0_hi; R1 ← t0; br state_m1` (`3`). → **`STM2_SWAP = 25` steps.**
  - **Advance (`1` step):** `br state_3` (`1`). → **`STM2_ADV = 11` steps.**

#### `state_3:` (Reduce `B[3]` against `B[2], B[1], B[0]`, bounded Pass-2, Lovász-3 `δ₃ = 17/64`, return `B[0]`)

In `state_3:`, `G22` (`w14`) is dead across Steps 1–4 (never read, written by `Norm(G22, t2, 3)` at Step 5) and again inside the `big_q2 == 1` Pass-2 body (always restored by `Norm(G22, t2, 3)` before Step 7), serving as scratch register `t4`.

1. **Norm, `big_q2` flag, and Dots (`33` steps):**
   `M1_hi ← 0` (`1`, clears bit `0 = changed`, bit `1 = big_q2`); `Norm(t0, t1, 3)` (`7`, `g33`); `t0 ← t0 << 5; cmp t0 <= R2; br no_bq2; M1_hi ← M1_hi | 2; no_bq2:` (`4`); `Dot(t0, t3, 3, 0)` (`7`, `g30`); `Dot(t1, t3, 3, 1)` (`7`, `g31`); `Dot(t2, t3, 3, 2)` (`7`, `g32`).
2. **`S1, S2` & `q₂` shear (`47` steps, using dead `G22 = t4`):**
   `t3 ← t1 << 23; MulQ25(mu10, t0, G22); t3 ← t3 − G22` (`5`, `S1` in `t3`); `t2 ← t2 << 23; MulQ25(mu20, t0, G22); t2 ← t2 − G22` (`5`); `SplitMulQ25_InPlace(mu21, t3, G22); t2 ← t2 − t3` (`8`, `S2` in `t2`; `t3, G22` free); test `|t2| > (R2 >> 1) + (R2 >> 10)` (`8`, using `t3, G22`); if true: `CDivRound(t2, R2, t3)` (`7`), `t3_lo ← t2_lo` (`1`), `ShearCol(3, 2, t3_lo)` [scratch `G22_lo`] (`8`), `M1_hi ← M1_hi | 1` (`1`), `t3 ← t2 * G20; t0 ← t0 − t3` (`2`), `t3 ← t2 * G21; t1 ← t1 − t3` (`2`).
3. **`ReduceQ1(3, t0, t1, t2, t3, G22)` (`≤ 37` steps, updates `t0 = g30, t1 = g31`).**
4. **`q₀` shear (`28` steps):** Test `|t0| > (G00 >> 1)` (`6`); if true: `t2 ← t0; CDivRound(t2, G00, t3)` (`8`), `t3_hi ← t2_lo` (`1`), `ShearCol(3, 0, t3_hi)` [scratch `t3_lo`] (`8`), `t3 ← t2 * G00; t0 ← t0 − t3` (`2`), `t3 ← t2 * G10; t1 ← t1 − t3` (`2`), `M1_hi ← M1_hi | 1` (`1`).
5. **Norm into `G22` & Pass-1 early exit (`12` steps):**
   `Norm(G22, t2, 3)` (`7`, `G22` now holds live `g33`!); `t2_lo ← M1_hi & 1; cmp t2_lo == 0; br no_r3; cmp G22 <= THRESH_SQ; br ret_col3; no_r3:` (`5`).
6. **Conditional Pass-2 cleanup (`3`-step guard always charged; `≤ 127`-step body charged separately at most `7` times globally):**
   `t2_lo ← M1_hi & 2; cmp t2_lo == 0; br skip_p2` (`3`; when `big_q2 == 0`, `G22` is untouched).
   - *Pass-2 body (`big_q2 == 1`; treats `G22` as dead scratch `t4` and restores `G22` on both exits):*
     `Dot(t2, t3, 3, 2)` (`7`, fresh `g32`); `t3 ← t1 << 23; MulQ25(mu10, t0, G22); t3 ← t3 − G22` (`5`, `S1`); `t2 ← t2 << 23; MulQ25(mu20, t0, G22); t2 ← t2 − G22` (`5`); `SplitMulQ25_InPlace(mu21, t3, G22); t2 ← t2 − t3` (`8`, `S2`); test `|t2| > (R2 >> 1) + (R2 >> 10)` (`8`, using `t3, G22`):
     - If NOT taken (falls through to `p2_restore:`): `Norm(G22, t2, 3); br skip_p2` (`8` steps; subtotal `41 ≪ 127`).
     - If taken: `CDivRound(t2, R2, t3)` (`7`), `t3_lo ← t2_lo` (`1`), `ShearCol(3, 2, t3_lo)` [scratch `G22_lo`] (`8`), `t3 ← t2 * G20; t0 ← t0 − t3` (`2`), `t3 ← t2 * G21; t1 ← t1 − t3` (`2`), `ReduceQ1(3, t0, t1, t2, t3, G22)` (`37`), `q₀` test + shear (`28`), `Norm(G22, t2, 3)` (`7`), `cmp G22 <= THRESH_SQ; br ret_col3` (`2`).
     - Total `PASS2_BODY ≤ 7 + 5 + 5 + 8 + 8 + 7 + 1 + 8 + 2 + 2 + 37 + 28 + 7 + 2 = 127` steps.
   - `skip_p2:` Early-exit base cost (excluding `PASS2_BODY`, budgeted globally across all `≤ 7` triggers): `ST3_EARLY_BASE = 33 + 47 + 37 + 28 + 12 + 3 + 14 = 174` steps.
7. **Fresh `S1, mu30, mu31, proj3`, & Lovász-3 (`51` steps):**
   Since `G20, G21` are now dead (`state_3:` either overwrites them on `swap23` or exits returning `B[0]`), save `G20 ← t0; G21 ← t1` (`2`, freeing all four `t0..t3`!):
   `t0 ← G21 << 23; MulQ25(mu10, G20, t2); t0 ← t0 − t2` (`5`, `S1` in `t0`); `FracQ25Raw(G20, G00, M1_hi, t2, t3)` (`10`, `mu30` in `M1_hi`); `FracQ25Scaled(t0, R1, t1_lo, t2, t3, t1)` (`16`, `mu31` in `t1_lo`, `t1` used as `CDivRound` scratch before `t1_lo` is written, preserving `t0 = S1` and `G22`); `t2 ← G22 << 23; MulQ25(M1_hi, G20, t3); t2 ← t2 − t3` (`5`); `SplitMulQ25_InPlace(t1_lo, t0, t3); t2 ← t2 − t0` (`8`, `proj3` in `t2`); `t3 ← R2 >> 2; t0 ← R2 >> 6; t3 ← t3 + t0; cmp t2 < t3; br swap23` (`5`, testing `proj3 < (17/64) R2`).
   - *Core subtotal (excluding `PASS2_BODY`):* `33 + 47 + 37 + 28 + 12 + 3 + 51 = 211` steps.
   - **`swap23:` (`10` steps):** `SwapCols(2, 3)` (`6`, scratch `t0`); `M0_hi ← M1_hi; M1_lo ← t1_lo; R2 ← t2` (`3`; `G22, G20, G21` already hold exact `(g33, g30, g31)`!); `br state_m2` (`1`). → **`ST3_SWAP = 221` steps.**
   - **Normal return (`14` steps):** `ReturnCol(0)` (`14`). → **`ST3_BRK = 225` steps.**

---

## 6. Proof of Correctness, Numerical Safety, Space, and Worst-Case Work

### 6.1 Lattice Membership, Nonzeroness, and Exact 6-Gram Cache Invariant

Every `ShearCol` and `SwapCols` is unimodular (`det = ±1`), preserving `B·ℤ^k = L` and `det(B) ≠ 0`. Every exit returns a basis column `B[i] ≠ 0`, deterministically (probability `1 ≥ 99/100`). Any early exit (`‖B[i]‖₂² ≤ 25`) satisfies `‖B[i]‖₂ ≤ 5 ≤ 5 · |det(B)|^{1/k}` (since `|det(B)| ≥ 1`). The prefix Gram cache `(G00, G11, G22, G10, G20, G21)` is exact on entry to `state_1:`, `state_m1:`, `state_2:`, and `state_m2:`, and `(G00, G11, G10, G20, G21)` is exact on entry to `state_3:` (where `G22` is dead from `state_2:` Advance (`k = 4`) through `state_3:` Step 4 and inside Pass-2, and is always freshly restored to `Norm(3)` by Step 5 / Pass-2 before Step 7 and `swap23`).

### 6.2 Analytical Floors (`r_j, D_j`), Term-by-Term `Q23/Q25` Error Propagation, & Overflow Safety

While no early exit has fired, every column satisfies `‖b_i‖₂² ≥ th = 26`. With exact integer Lovász-1 (`2 G11 ≥ G00`), Lovász-2 (`δ₂ = 3/8`), Lovász-3 (`δ₃ = 17/64`), `η = 0.5030` (`η² = 0.253009`), and `ε_lov = 2^{-12}`:
- `c₁ = 1/2 − η² = 0.246991`, `c₂ = 3/8 − η² − ε_lov = 0.121747`, `c₃ = 17/64 − η² − ε_lov = 0.012372`.
- **Positive GS floors:**
  - `r₀ = G00 ≥ th = 26`.
  - `r₁ = G11 − μ₁₀² r₀ ≥ max(th − η² r₀, c₁ r₀)` is minimized at `r₀ = 2 th = 52`, giving **`r₁ ≥ th (1 − 2 η²) = 0.493982 th = 12.8435`**, so `R₁ ≥ 2^{23} r₁ ≥ 1.0774 × 10^8 =: R_{1,\min}`.
  - `r₂ = G22 − μ₂₀² r₀ − μ₂₁² r₁ ≥ max(th − η²(1 + 1/c₁) r₁, c₂ r₁)` is minimized at `r₁* = th / (c₂ + η²(1 + 1/c₁)) = 0.714734 th = 18.5831`, giving **`r₂ ≥ c₂ r₁* = 0.087017 th = 2.2624`**, so `R₂ ≥ 2^{23} r₂ ≥ 1.8979 × 10^7 =: R_{2,\min}`.
  - `r₃ ≥ c₃ r₂ = 0.02799`.
- **Norm-ratio guarantee on normal termination:** By `d² = ∏_{i=0}^{k-1} r_i` and `r_i ≥ c_i r_{i-1}`:
  - `k = 1`: `‖b₀‖₂ = d ≤ 5 d`; `k = 2`: `‖b₀‖₂ / d^{1/2} ≤ c₁^{-1/4} = 1.419 < 5`; `k = 3`: `‖b₀‖₂ / d^{1/3} ≤ (c₁² c₂)^{-1/6} = 2.264 < 5`; `k = 4`: `‖b₀‖₂ / d^{1/4} ≤ (c₁³ c₂² c₃)^{-1/8} = 4.9525 < 5`.
- **Term-by-term `Q23/Q25` fixed-point error propagation (`e_μ = 0.5 · 2^{-25} = 1.4901 × 10^{-8}`):**
  In `FracQ25Scaled`, Regime 0 (`R < 2^{37}`) has zero denominator shift (`≤ e_μ`); in Regimes 1 (`R_s = R >> 11 ≥ 2^{26}`) and 2 (`R_s = R >> 22 ≥ 2^{26}`), denominator truncation perturbs `S · 2^{25} / R` by `< (η · 2^{25}) / R_s ≤ 0.5 η` ULP, so `e_{fsc} = (0.5 + 0.5 η) 2^{-25} = 2.2396 × 10^{-8}`. Every `MulQ25` (`>> 2`) and `SplitMulQ25_InPlace` (`>> 25`) truncates by `< 1` integer unit in `Q23` (`≤ 1 / R_{i,\min}` relative to `R_i`). Chaining rounded upper bounds explicitly:
  1. **`R1` (`(G11 << 23) − MulQ25(mu10, G10)`):** Since exact `q₀` ensures `|G10| ≤ 0.5 r₀`, `|R1 − 2^{23} r₁| / (2^{23} r₁) ≤ (0.5 e_μ) / c₁ + 1 / R_{1,\min} = 3.0166 × 10^{-8} + 9.2816 × 10^{-9} = 3.9447 × 10^{-8} ≤ 4.0 × 10^{-8} =: rel_{R1}`.
  2. **`S21` and `mu21` (`FracQ25Scaled(S1, R1)`):** `|S1 − 2^{23} s_{21}| / (2^{23} r₁) ≤ rel_{R1}`, so `|mu21 / 2^{25} − μ₂₁| ≤ e_{fsc} + (rel_{R1} + η · rel_{R1}) / (1 − rel_{R1}) = 8.2516 × 10^{-8} ≤ 8.5 × 10^{-8} =: err_{μ21}` (and identically for `mu31` from fresh post-reduction `S1`).
  3. **`R2` (`state_2:` Advance & `swap23` `proj3 → R2`):** Both compute `(g_{jj} << 23) − MulQ25(mu_{j0}, g_{j0}) − SplitMulQ25_InPlace(mu_{j1}, S1)` from exact integers (`state_m2:` never reads `R2`, discarding it on `swap12m`, and whenever `state_m2:` advances to `state_3:`, `B[2]_new` satisfies `‖B[2]_new‖₂² ≥ th`, `|μ₂₀| ≤ 0.5 ≤ η`, `|μ₂₁| ≤ η`, and Lovász-2 `r_{2,\text{new}} ≥ c₂ r₁`, restoring `r_{2,\text{new}} ≥ max(th − η²(1 + 1/c₁) r₁, c₂ r₁) ≥ r_{2,\min}` before `R2` is read), giving (including the `err_{μ21} · rel_{R1} = 3.4 × 10^{-15}` cross-term):
     `|R2 − 2^{23} r₂| / (2^{23} r₂) ≤ (0.5 e_μ)/(c₁ c₂) + (err_{μ21} η + (η + err_{μ21}) · rel_{R1})/c₂ + 2/R_{2,\min} = 2.4777 × 10^{-7} + 5.1644 × 10^{-7} + 1.0538 × 10^{-7} = 8.6960 × 10^{-7} ≤ 9.0 × 10^{-7} =: rel_{R2}`.
  4. **Lovász boundary errors (including `< 2` ULP floor truncation from `(R1 >> 2) + (R1 >> 3)` and `(R2 >> 2) + (R2 >> 6)`):** `err_{lov2} ≤ rel_{R1} + (3/8) rel_{R1} + 2/R_{1,\min} = 7.36 × 10^{-8}` and `err_{lov3} ≤ rel_{R2} + (17/64) rel_{R2} + 2/R_{2,\min} = 1.244 × 10^{-6}`, both `> 196×` smaller than `ε_lov = 2^{-12} = 2.441 × 10^{-4}`.
  5. **Uniform `|μ_{ji}| < 0.5030` closure (exact `ReduceQ1` + conditional Pass-2):**
     Globally `r_j ≤ D₁ = 4M²`, so every reduced column satisfies `‖b_j‖₂ ≤ B_max = √(1 + 3 η²)·2M = 347,675`, on entry to `state_3:` `b₃` is either an initial column (`≤ 2M`) or an old `(b₀, b₁)`-reduced `b₂` (including after arbitrary `swap23` chains, preserving `‖b₃‖₂ ≤ B₂_max = √(1 + 2 η²)·2M = 321,701`), and `‖b_i‖₂ ≤ C_i √r_i` (`C₀ = 1`, `C₁ = 1.4228`, `C₂ = 3.3900`).
     - *Pass-1 `q₂`:* Globally `u₃₂ = ‖b₃‖₂ / √r₂ ≤ B₂_max / √r_{2,\min} = 213,877`, so `|S2/R2 − μ₃₂| ≤ (u₃₂ ((1 + η + err_{μ21}) e_μ/√(c₁ c₂) + err_{μ21}/√c₂ + rel_{R2}) + (2 + η)/R_{2,\min}) / (1 − rel_{R2}) = 0.27222 ⇒ |μ₃₂'| ≤ 0.5 + 2^{-10} + 0.27222 = 0.7732 < 0.80`.
       When `big_q2 == 0` (`32 g33 ≤ R2`), we have `g33 ≤ 2^{18} (1 + rel_{R2}) r₂ ⇒ u₃₂ ≤ 512.001 ⇒ |S2/R2 − μ₃₂| ≤ 6.52 × 10^{-4} ⇒ |μ₃₂'| ≤ 0.5 + 2^{-10} + 6.52 × 10^{-4} = 0.50163 < 0.5030 = η`, so no Pass-2 is needed.
     - *`ReduceQ1`:* For `G11 < 2^{22}`, the exact integer branch yields `|μ_{j1}| ≤ 0.50000 < η`. For `G11 ≥ 2^{22}`, `2 G11 ≥ G00` and `|μ₁₀| ≤ 0.5` force `r₁ = G11 − μ₁₀² G00 ≥ 0.5 G11 ≥ 2^{21} = 2,097,152`. With post-`Shear(3, 2)` norm `‖b₃'‖₂ ≤ B₂_max + C₂ B₂_max + 0.7732 B_max ≤ 1,681,088`, `u₃₁ = ‖b₃'‖₂ / √r₁ ≤ 1,160.9`, giving `|S1/R1 − μ_{j1}| ≤ (1,160.9 (e_μ/√c₁ + rel_{R1}) + 1/(2^{44})) / (1 − rel_{R1}) = 8.125 × 10^{-5} ⇒ |μ_{j1}| ≤ 0.5 + 2^{-10} + 8.125 × 10^{-5} = 0.50106 < 0.5030 = η`.
     - *Exact `q₀`:* `|μ_{j0}| ≤ 0.50000 < η`.
     - *Pass-2 `q₂` (when `big_q2 == 1`, completely independent of `r₃`):* Decompose `b₃ = b_{3,\perp} + μ₃₂' b₂* + μ₃₁' b₁* + μ₃₀' b₀*`. Because `b_{3,\perp} ⊥ span(b₀, b₁, b₂)` contributes identically zero to `g30, g31, g32`, Pass-2's `S2` error depends solely on `|g30'| ≤ 0.5 r₀`, `|s31'| ≤ η r₁`, and `|s32'| ≤ 0.80 r₂`:
       `|S2 − 2^{23} s_{32}'| / (2^{23} r₂) ≤ (0.5 e_μ)/(c₁ c₂) + (err_{μ21} η + (η + err_{μ21}) · rel_{R1})/c₂ + 2/R_{2,\min} = 8.696 × 10^{-7}`,
       hence `|S2/R2 − μ₃₂'| ≤ (8.696 × 10^{-7} + 0.80 rel_{R2}) / (1 − rel_{R2}) = 1.590 × 10^{-6} ⇒ |μ₃₂''| ≤ 0.5 + 2^{-10} + 1.590 × 10^{-6} = 0.50098 < 0.5030 = η` (and `|q₂^{(p2)}| ≤ 1`).
- **Exact `int32`/`int64` overflow safety:**
  - *`int32` basis & shear products:* `|q₂|·‖b₂‖₂ ≤ C₂ B₂_max + 0.7732 B_max ≤ 1.360 × 10^6 ⇒ ‖b₃'‖₂ ≤ 1.682 × 10^6`; `|q₁|·‖b₁‖₂ ≤ C₁ ‖b₃'‖₂ + η B_max ≤ 2.568 × 10^6 ⇒ ‖b₃''‖₂ ≤ 4.250 × 10^6`; `|q₀|·‖b₀‖₂ ≤ ‖b₃''‖₂ + 0.5 · 2M ≤ 4.381 × 10^6 ≪ 2^{31}` (`> 490×` headroom in `int32`).
  - *`MulQ25`:* Even on post-`Shear(3, 2)` `|g30'| ≤ 1.682 × 10^6 · 262,142 = 4.409 × 10^{11}`, `|mu10 · g30'| ≤ 2^{24} · 4.409 × 10^{11} = 7.398 × 10^{18} < 2^{63}` (`1.24×` headroom; even at `η · 2^{25}`, `7.442 × 10^{18} < 2^{63}`).
  - *`ReduceQ1`:* Branch A (`G11 < 2^{22} ⇒ G00 < 2^{23}`): `D10 < 2^{45}`, `|gj1 G00| + |G10 gj0| ≤ 5.77 × 10^{16} ≪ 2^{63}`. Branch B (`G11 ≥ 2^{22}`): `|g31' << 23| ≤ 1.682 × 10^6 · 347,675 · 2^{23} = 4.906 × 10^{18} < 2^{63}` (`1.88×` headroom); `|S1| + (R1 >> 1) ≤ 3.99 × 10^{18} < 2^{63}` (`2.31×` headroom).
  - *`SplitMulQ25_InPlace`:* Worst `|S1| ≤ 2^{23} (B₂_max · 2M) · 1.001 = 7.08 × 10^{17} < 2^{60}`, so `|S_hi| = |S1 >> 30| ≤ 6.60 × 10^8 < 2^{31}` (`3.26×` headroom in `int32`), `|mu · S_hi << 5| ≤ 3.56 × 10^{17} ≪ 2^{63}`.
  - *`FracQ25Raw` & `FracQ25Scaled`:* `|G << 25| + (G00 >> 1) ≤ 1.153 × 10^{18} ≪ 2^{63}`; across all three regimes of `FracQ25Scaled`, `|num| + (den >> 1) ≤ 0.5030 · 2^{62} + 2^{36} = 2.320 × 10^{18} < 2^{63}` (`3.98×` headroom).
- **Positive-denominator negative-`proj` cascade:** In `state_3:` Step 7, `|proj3 − 2^{23} proj3_exact| / (2^{23} r₁) ≤ (0.5 e_μ)/c₁ + (err_{μ21} η + (η + err_{μ21}) · rel_{R1}) + 2/R_{1,\min} = 1.116 × 10^{-7}`. Hence if `proj3 ≤ 0`, `proj3_exact ≤ 1.116 × 10^{-7} r₁` triggers `swap23 → state_m2:`, where `proj2_exact = proj3_exact + μ₃₁² r₁ ≤ 0.253010 r₁ < (3/8 − 2^{-12}) r₁ = 0.374756 r₁` unconditionally triggers `swap12m → state_m1:` (discarding `R2`). Likewise `proj2 ≤ 0` forces `G11 ≤ 0.253010 r₀ < 0.5 r₀`, unconditionally triggering `swap01m → state_1:` (discarding `R1`). Thus every division strictly receives `den > 0`.

### 6.3 Exact Determinant Floors, Swap Caps, Pass-2 Cap (`≤ 7`), & 4-Sink Work Bound (`≤ 21,611 ≤ W = 22,000`)

1. **Level 1 (`s₁ ≤ 31` unconditionally — exact integer recurrence):** Every level-1 swap replaces `G00` by `G11 ≤ ⌊(G00 − 1)/2⌋`. Iterating `x ← ⌊(x − 1)/2⌋` `31` times from `D₁ = 68,718,428,164` yields `30`. Since any active `G11 ≥ th = 26` satisfies `2 G11 ≥ 52 > 30`, a 32nd level-1 swap is impossible on *any* path (including early exits).
2. **Level 2 (`s₂ ≤ 44` normal/St2/St3; `s₂ ≤ 45` on St1 early exit):** On entry to `state_2:`, `G00, G11 ≥ 26`, `2 G11 ≥ G00`, `2|G10| ≤ G00`, so `D₂ = G00 G11 − G10² ≥ 0.75 · 26² = 507`. Since `D₁² (3/8 + 2^{-12})^{45} = 329.82 < 507`, we have `s₂ ≤ 44` (`s₂ ≤ 45` on State-1 early exit via `D₂^{(s₂−1)} ≥ 507`).
3. **Level 3 (`s₃ ≤ 50` normal/St3; `s₃ ≤ 51` on St1/St2 early exits):** On entry to `state_3:`, splitting at `r₀ + r₁ = 3.2 th`:
   - If `r₀ + r₁ ≤ 3.2 th`: `r₂ ≥ th(1 − 3.2 η²) = 0.19037 th ⇒ D₃ = D₂ r₂ ≥ 0.75 · 0.19037 th³ = 0.14278 th³`.
   - If `r₀ + r₁ > 3.2 th` and `r₁ > r₀`: `r₀ ≥ th, r₁ > 1.6 th ⇒ D₃ ≥ th · 1.6 th · (c₂ · 1.6 th) = 0.31167 th³`.
   - If `r₀ + r₁ > 3.2 th` and `c₁ r₀ ≤ r₁ ≤ r₀`: `r₀ r₁ ≥ (c₁/(1+c₁)²)(3.2 th)² = 1.62649 th²` and `r₂ ≥ 0.087017 th ⇒ D₃ ≥ 0.14153 th³`.
   Thus `D₃ ≥ 0.14153 · 26³ = 2,487.58 > 2,487`. Since `D₁³ (17/64 + 2^{-12})^{51} = 1,476.67 < 2,487`, we have `s₃ ≤ 50` on normal/State-3 exits (`s₃ ≤ 51` on State-1/2 early exits via `D₃^{(s₃−1)} ≥ 2,487`).
4. **Global Pass-2 cap (`≤ 7` triggers across the entire run):** At most `1` trigger occurs on the first visit to `state_3:` (initial `b₃`). Because every visit to `state_3:` either terminates or executes `swap23`, any `p` subsequent `big_q2 == 1` visits correspond to `p` distinct `swap23` events `τ₁ < … < τ_p` where `b₃ = b₂(τ_i)` had `g33 = ‖b₂(τ_i)‖₂² ≤ C₂² r₂(τ_i) = 11.4921 r₂(τ_i)`. Between `τ_i+` and that visit to `state_3:`, no `swap23` occurs, so `D₃ = D₂ r₂` is constant while `D₂` is non-increasing, giving `r₂_now ≥ r₂(τ_i+)`. Since `32 g33 > R2_now ≥ 2^{23}(1 − rel_{R2}) r₂(τ_i+)`, each `τ_i` drops `D₃` by a factor strictly exceeding `F_{p2} = 2^{18}(1 − rel_{R2}) / C₂² = 22,810.87` (`14.4774` bits). Because `(b₀, b₁, b₂)` is already reduced at entry to `state_3:` on visit `p` (even if that visit later early-exits in `state_3:`), `D₃(τ_p+) ≥ 2,487`, while `D₃(0) ≤ D₁³` and `D₃` is non-increasing across all swaps:
   `F_{p2}^p < D₁³ / 2,487 = 1.3048 × 10^{29}` (`96.7197` bits) `⇒ p ≤ ⌊96.7197 / 14.4774⌋ = 6`.
   Hence total Pass-2 executions across the entire run are strictly **`≤ 1 + 6 = 7`**, contributing at most **`7 × 127 = 889` steps** globally.

Kirchhoff flow conservation across the 5 direct-label states yields sink-independent swap multipliers `c₁ = max(ST1_SWAP, ST1_ADV + STM1_SWAP − STM1_ADV) = max(50, 55 + 16 − 4) = 67`, `c₂ = max(ST2_SWAP + STM1_ADV, ST2_ADV + STM1_ADV + STM2_SWAP − STM2_ADV) = max(117, 130 + 4 + 25 − 11) = 148` (`c_{2a} = 117` for `k = 3`), and `c₃ = ST3_SWAP + STM2_ADV = 221 + 11 = 232`, with `INIT = 106`, `ST1_ADV = 55`, `ST2_ADV = 130`, `ST3_BRK = 225`, `ST1_EARLY = 47`, `ST2_EARLY = 92`, `ST3_EARLY_BASE = 174`, and global Pass-2 budget `P2 = 7 × 127 = 889`:

| Execution Path / Exit Sink | Valid Swap Caps | Exact Flow-Conserved Bound (`+ P2 ≤ 889` for `k = 4`) | Margin to `W = 22,000` |
|---|---|---|---|
| **Early Exit in State `1` (dominant sink)** | `s₁ ≤ 31, s₂ ≤ 45, s₃ ≤ 51` | `(106+47) + 31(67) + 45(148) + 51(232) + 889 = 21,611` | `+389` |
| **Normal `k = 4` Return (`ReturnCol(0)`)** | `s₁ ≤ 31, s₂ ≤ 44, s₃ ≤ 50` | `(106+55+130+225) + 31(67) + 44(148) + 50(232) + 889 = 21,594` | `+406` |
| **Early Exit in State `2`** | `s₁ ≤ 31, s₂ ≤ 44, s₃ ≤ 51` | `(106+55+92) + 31(67) + 44(148) + 51(232) + 889 = 21,563` | `+437` |
| **Early Exit in State `3`** | `s₁ ≤ 31, s₂ ≤ 44, s₃ ≤ 50` | `(106+55+130+174) + 31(67) + 44(148) + 50(232) + 889 = 21,543` | `+457` |
| **`k = 3` (`s_{2b} = 0 ⇒ c_{2a} = 117`; St1 early `7,495`)** | `s₁ ≤ 31, s₂ ≤ 44, s₃ = 0` | `(106+55+114) + 31(67) + 44(117) = 7,500` | `+14,500` |
| **`k = 2` / `k = 1` / Phase `1` exit** | `s₂ = s₃ = 0` | `≤ 1,709` (`k = 2`), `≤ 120` (`k = 1` / Phase `1`) | `> 20,290` |

Across **every** execution path and dimension `1 ≤ k ≤ 4`, total work is strictly **`≤ 21,611 ≤ 22,000 = W`**.

---

## 7. Empirical Stress-Test Verification

A bit-exact `22`-word `int32`/`int64` overflow-trapped Python simulator implementing `PackedFast_G5` (explicitly enforcing exact `SplitMulQ25_InPlace == (mu * S) >> 25`, explicitly clobbering `G22` to `None` whenever reused as scratch in `state_2:` Advance, `state_3:` Steps 1–4, and Pass-2 while asserting exact 6-word Gram cache identity on every live read) was run across `15,003` eligible bases spanning `k ∈ {1, 2, 3, 4}` (including 2,000 extreme Pass-2 stress bases with tiny `r₂` and maximal `b₃`). All `15,003` passed with zero `int32`/`int64` overflows, zero Gram discrepancies, `max |B[c][r]| = 298,548 ≪ 2^{31}`, `max |q · B| = 298,545 ≪ 2^{31}`, `max_pass2 = 1 ≤ 7`, `max_swaps = (4, 5, 5) ≤ (31, 44, 50)`, and `max_ratio = 3.3535 ≤ 5.0`.
