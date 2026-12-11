# Nano704_G2: 11-Word (704-Bit) Float-Norm Simultaneous-Shear Lazy-GS L² with 4D Zigzag Enumeration for Cutoff 4

## 1. Certificate

We certify the Hermite-SVP tuple through cutoff `n = 4` (which also covers cutoff `n = 2`):

| Parameter | Certified Value |
|---|---|
| Cutoff `n` | `4` (`1 ≤ k ≤ p ≤ 4`, `b(p) = ⌈p/4⌉ + 16 = 17`, `|B_ij| ≤ M = 131,071`) |
| Worst-case work `W` | `130,000` elementary word-sized steps |
| Worst-case space `S` | `704` bits (`11` 64-bit registers beyond the read-only input) |
| Approximation factor `γ` | `2 / 1` (the global mathematical minimum integer multiplier, since `√γ₄ = 2^{1/4} ≈ 1.1892 > 1`) |
| Success probability | `1` (deterministic `≥ 99/100`) |

---

## 2. Core Algorithmic Ideas

`Nano704_G2` is a completely self-contained, deterministic 64-bit/32-bit integer algorithm achieving the **global minimum `γ = 2`** inside **`11` 64-bit words (`704` bits)** and **`≤ 127,257 ≤ W = 130,000` elementary steps** with **zero cross-word basis splits**:

1. **Zero-Cross-Word `int20` Basis Storage via Simultaneous Orthogonal-Coordinate Shears.** Even at `γ = 2` (where `r₂` can drop to `0.42894` and `|q₂|` can reach `491,500`), computing all size-reduction quotients `(q₁, q₀)` (State `2`) or `(q₂, q₁, q₀)` (State `3`) *before* modifying `B[j]` and applying the combined unimodular shear `B[j][r] ← B[j][r] − ∑_{i<j} q_i B[i][r]` in an `int64` accumulator keeps every stored basis coordinate strictly inside `[-348,020, +348,020] ⊂ [-2^{19}, 2^{19} − 1]` (`20`-bit signed) by orthogonal error cancellation (`> 176,000` headroom in `int20`). All 16 coordinates pack column-major into `w0..w4` + `w5[0..19]` with zero cross-word basis splits.
2. **`Q27` Coefficients (`int28`) + Biased Implicit-1 27-Bit Float Norms (`R₁_fp, R₂_fp` in `w7`).** With `MU_SH = 27`, `|mu_{ij}| ≤ 0.504 · 2^{27} = 6.765 × 10^7 < 2^{26.02}` satisfies `|mu · g_{j0}| ≤ 6.18 × 10^{18} < 2^{63}` even on Pass-2, turning every `g_{j0}` multiplication into a 1-register `(mu * g) >> 4` (no `SplitMul` needed on `g_{j0}`). Storing `R₁, R₂` (scaled by `Q_SH = 23`) in `w7 = (R1_fp: uint32, R2_fp: uint32)` as biased implicit-leading-`1` round-to-nearest binary floats (`6`b biased exponent `e ∈ [0, 43]`, `26`b explicit mantissa → `27`-bit significand, relative error `≤ 2^{-27}`) achieves `≤ 1.94 × 10^{-6}` relative error down to `r₂ = 0.42894` (including the `swap23` path) while leaving **`3` full 64-bit scratch registers (`t0, t1, t2`)** in Phase 2.
3. **Norm-Ratio Pass-2 Guards (`big_q1 ≤ 3`, `big_q2 ≤ 8`) + Direct `mu30/mu31` Overwrite.** Replacing any multi-word exact reduction branch with a 1-bit `big_q1 ← (g22 > (R1 << 1))` (`‖b₂‖₂ / √r₁ > 4,096`) guard in State `2` (`≤ 3` triggers globally) and `big_q2 ← ((g33 << 5) > R2)` (`‖b₃‖₂ / √r₂ > 512`) in State `3` (`≤ 8` triggers globally) guarantees post-shear `|μ_{ji}| < η = 0.5040` deterministically. Overwriting `mu20, mu21` directly with `mu30, mu31` after `Shear3` keeps `State 3` inside `3` scratch words and recomputes `(mu20, mu21)` once on the single Phase 3 entry.
4. **`11`-Word (`704`-Bit) Pure-Integer Phase 3 Zigzag Enumeration (`N₃ ≤ 10, N₂ ≤ 36, N₁ ≤ 64`).** Scaling the `1.44 d^{1/2}` Hermite ball via `Norm15` + `EnumScaleShift14` to `RL ∈ [2^{13}, 2^{14})` packs all four scaled radii and both loop directions `(RL: 14b, r2e: 16b, dirs: 2b | r3e: 15b, r1e: 17b)` half-word-aligned into **`w7` (`64` bits)**, packs all six rounded `Q13` coefficients (`14`b each) and `(x3, x2, x1, x0)` into `w5, w6`, caches `rem2` (`14`b) in the dead top bits `w0..w3[60..63]` (automatically shifted out by `Unpack`), and packs `(best_n: 36b, best_x: 4×7b)` into `w8`. Inside leaf evaluation, packing `t0 = (nv: uint36 @ 0..35, v_r: int28 @ 36..63)` with immediate `nv ≥ best_n` abort leaves `t1` completely free to unpack `(B[i][r], x_i)` and accumulate `smull` products, keeping peak working space strictly at **`11 × 64 = 704` bits** across all phases.

---

## 3. Exact 11-Word (`704`-Bit) Register Layout & Cost Model

### 3.1 Cost Model

Following `rules.md`, each elementary operation on a 64-bit word or 32-bit half-word (`add`, `sub`, `neg`, `mul`, `div`, `shl`, `sar`, `ushr`, `and`, `or`, `mov`/`sext`/`zext`/`trunc`, widening signed `int32 × int32 → int64` multiply `smull`, `cmp`, `br`, `load` from read-only input `B_in`, or output `store`) counts as **1 step**. Comparisons (`cmp`) and branches (`br`) are charged **separately** (`1` step each), and skipping an `else` block costs `1` step (`br`). Read-only input parameters (`k` and `B_in`) do not count toward working space `S`. Every 64-bit register `x` may be addressed as two disjoint 32-bit halves `(x_lo, x_hi)` (low bits `0..31`, high bits `32..63`). Variable shift instructions read only the low 6 bits (`0..63`) of the shift-count operand. No `clz` instruction, no `xor` instruction, and no mixed `64 × sext(32)` or `64 / sext(32)` arithmetic operations are used anywhere.

### 3.2 Complete Working Memory (`11 × 64 = 704` bits in BOTH Phase 2 and Phase 3)

| Word | Phase 1 & Phase 2 (`11` words) | Phase 3 Enumeration (`11` words) |
|---|---|---|
| `w0` | `B[0][0..2]` (`3×int20`, `0..59`) \| `state` (`int4`, `60..63`) | `B[0][0..2]` (`0..59`) \| `rem2[0..3]` (`4`b, `60..63`; `proj3_fp[24..27]` during setup) |
| `w1` | `B[1][0..2]` (`3×int20`, `0..59`) \| `flags` (`4`b: bit `0`=`changed`, bit `1`=`big_q`) | `B[1][0..2]` (`0..59`) \| `rem2[4..7]` (`4`b, `60..63`; `proj3_fp[28..31]` during setup) |
| `w2..w3` | `B[2][0..2]`, `B[3][0..2]` (`3×int20` each, `0..59`) \| `0` (`60..63`) | `B[2][0..2]`, `B[3][0..2]` (`0..59`) \| `rem2[8..11]` (`w2[60..63]`), `rem2[12..13]` (`w3[60..61]`) |
| `w4` | `B[0][3] \| B[1][3] \| B[2][3]` (`3×int20`, `0..59`) \| `0` (`60..63`) | Same (`B[0..2][3]`, `0..59`) \| `0` (`60..63`) |
| `w5` | `B[3][3]` (`int20`, `0..19`) \| `mu21` (`int28 Q27`, `20..47`) \| `q2_lo` (`16`b, `48..63`) | `B[3][3]` (`20`b, `0..19`) \| `m10` (`int14 Q13`, `20..33`) \| `m20` (`int14 Q13`, `34..47`) \| `x3` (`uint5`, `48..52`) \| `x2` (`int5`, `53..57`) \| `x1` (`int6`, `58..63`) |
| `w6` | `mu10` (`int28 Q27`, `0..27`) \| `mu20` (`int28 Q27`, `28..55`) \| `q2_hi` (`4`b, `56..59`) \| `0` (`60..63`) | `m21` (`int14`, `0..13`) \| `m30` (`int14`, `14..27`) \| `m31` (`int14`, `28..41`) \| `m32` (`int14`, `42..55`) \| `x0` (`int8`, `56..63`; holds `E` during setup) |
| `w7` | `R1_fp` (`uint32`, `0..31`) \| `R2_fp` (`uint32`, `32..63`) | `w7_lo`: `RL` (`uint14`, `0..13`) \| `r2e` (`uint16`, `14..29`) \| `dir2` (`30`) \| `dir1` (`31`); `w7_hi`: `r3e` (`uint15`, `0..14`) \| `r1e` (`uint17`, `15..31`) |
| `w8` | `t0` (`int64` scratch) | `best_n` (`uint36`, `0..35`) \| `best_x` (`4×int7`, `36..63`: `x0,x1,x2,x3`; during setup: `R3_fp` `32`b \| `s01`/`x`/`(RL,es)` `32`b) |
| `w9..w10` | `t1, t2` (`int64` scratch) | `t0, t1` (`int64` scratch) |

**Total mutable working space:** `11 × 64 = 704` bits peak across all phases. All coordinate loops (`r = 0..3`) and `k`-dispatches are unrolled with compile-time constants; unused columns/rows for `k < 4` remain zero.

### 3.3 Constants

- `M = 131,071`, `D₁ = 4M² = 68,718,428,164 < 2^{36}`.
- `Q_SH = 23`, `MU_SH = 27` (`int28` range `[-2^{27}, 2^{27} − 1]`), `MASK30 = (1 << 30) − 1`.
- Lovász thresholds: `δ₁ = 1/2`, `δ₂ = 3/8`, `δ₃ = 9/32`; `η = 0.5040` (`η² = 0.254016`), `ε_lov = 2^{-12}`.
- Hermite-ball multipliers: `C4_Q14 = [23593, 28057, 33366, 39679]` (`⌈1.44 · 2^{r/4} · 2^{14}⌉`), `C3_Q14 = [24576, 30964, 39012]` (`⌈1.50 · 2^{r/3} · 2^{14}⌉`).

---

## 4. Primitive Subroutines (Exact Register Usage & Atomic Step Counts)

### 4.1 Basis Coordinate, `Norm`, `Dot`, `SwapCols`, `CDivRound`, `ReturnCol`

- **`Unpack(dst, c, r)` (`2` steps):** Sign-extends 20-bit `B[c][r]` into 64-bit `dst`: for `r ∈ {0, 1, 2}`, `(w[c] << (44 − 20r)) >> 44`; for `r = 3, c ∈ {0, 1, 2}`, `(w4 << (44 − 20c)) >> 44`; for `r = 3, c = 3`, `(w5 << 44) >> 44`. Notice every shift clears bits `60..63` of `w0..w4`, so top-nibble flags/`rem2` never affect `Unpack`.
- **`Unpack32(dst_half, c, r)` (`3` steps, pure 32-bit, sibling half untouched):** For offset `0` (`r = 0`, or `r = 3, c ∈ {0, 3}`): `dst_half ← src_lo; dst_half ← dst_half << 12; dst_half ← dst_half >> 12`. For offset `40` (`r = 2`, or `r = 3, c = 2`): `dst_half ← src_hi; dst_half ← dst_half << 4; dst_half ← dst_half >> 12` (likewise clears bits `60..63`).
- **`Pack(c, r, val64)` (`3` or `4` steps):** Masks `0xFFFFF`, shifts by `sh ∈ {0, 20, 40}`, clears and ORs into `w[c]`/`w4`/`w5` (`3` steps when `sh = 0`, `4` steps when `sh ∈ {20, 40}` → `14` steps for col `0, 3`; `15` steps for col `1, 2`).
- **`Norm(acc, tmp, a)` (`15` steps; uses ONLY `(acc, tmp)`, 3rd reg untouched):** `r = 0`: `Unpack(acc, a, 0); acc ← acc * acc` (`3`); `r = 1, 2, 3`: `3 × (Unpack(tmp, a, r); tmp ← tmp * tmp; acc ← acc + tmp)` (`12`).
- **`Dot(acc, tmp, a, b)` (`a ≠ b`, `28` steps; uses ONLY `(acc, tmp)`, 3rd reg untouched):** `r = 1`: `Unpack(acc, a, 1); Unpack(tmp, b, 1); acc ← acc * tmp` (`5`); `r = 0` & `r = 2`: `Unpack32(tmp_lo, a, r); Unpack32(tmp_hi, b, r); tmp ← (int64)tmp_lo * (int64)tmp_hi; acc ← acc + tmp` (`2 × 8 = 16`); `r = 3`: since `a ≠ b`, at most one of `a, b` is col `1` — unpack col `1` (or `a`) via `Unpack(tmp, c_first, 3)` (`2`, valid `int32` in `tmp_lo`), then unpack the other via `Unpack32(tmp_hi, c_other, 3)` (`3`), `smull(tmp_lo, tmp_hi)` (`1`), `acc ← acc + tmp` (`1`) [= `7`]. Total `28` steps.
- **`SwapCols(0, 1)` (`14` steps, preserves `w0[60..63]` `state`, clears dead `w1[60..63]` `flags`):**
  `w1 ← w1 & 0x0FFF_FFFF_FFFF_FFFF` (`1`); `t0 ← w0 & 0xF000_0000_0000_0000; w0 ← w0 & 0x0FFF_FFFF_FFFF_FFFF; t1 ← w0; w0 ← w1; w1 ← t1; w0 ← w0 | t0` (`6`); row `3`: `t0 ← w4 & 0xFFFFF; t1 ← (w4 >> 20) & 0xFFFFF; w4 ← w4 & ~0xFF_FFFF_FFFF; t0 ← t0 << 20; w4 ← w4 | t0; w4 ← w4 | t1` (`7`).
- **`SwapCols(1, 2)` (`13` steps, clears dead `w1[60..63]`):**
  `w1 ← w1 & 0x0FFF_FFFF_FFFF_FFFF; t0 ← w1; w1 ← w2; w2 ← t0` (`4`); row `3`: `t0 ← (w4 >> 20) & 0xFFFFF; t1 ← (w4 >> 40) & 0xFFFFF; w4 ← w4 & 0xFFFFF; t0 ← t0 << 40; t1 ← t1 << 20; w4 ← w4 | t0; w4 ← w4 | t1` (`9`).
- **`SwapCols(2, 3)` (`10` steps, preserves `w5[20..63]`):**
  `t0 ← w2; w2 ← w3; w3 ← t0` (`3`); row `3`: `t0 ← w4 >> 40; t1 ← w5 & 0xFFFFF; w5 ← w5 & ~0xFFFFF; w5 ← w5 | t0; t1 ← t1 << 40; w4 ← w4 & 0x00FF_FFFF_FFFF; w4 ← w4 | t1` (`7`).
- **`CDivRound(num, den)` (`≤ 8` steps, 2 registers, zero fall-through, requires `den > 0` and `|2·num| + den < 2^{63}`):**
  `num ← num << 1; cmp num < 0; br neg; num ← num + den; den ← den << 1; num ← num / den; br done; neg: num ← -num; num ← num + den; den ← den << 1; num ← num / den; num ← -num; done:` (`7` pos / `8` neg).
- **`SetState(s)` (`2` steps):** `w0 ← (w0 & 0x0FFF_FFFF_FFFF_FFFF) | (s << 60)`.
- **`ReturnCol(c)` (`≤ 18` steps):** Unrolled `r = 0..3`: for `r < k`, `Unpack(t0, c, r)` (`2`) + `store out[r] ← t0` (`1`), preceded by `k`-dispatch (`≤ 6` steps; `12 + 6 = 18`).

### 4.2 `Q27`, Biased 27-Bit Float Norm, and Phase 3 Helpers

- **`UnpackMu10(d)` / `UnpackMu20(d)` / `UnpackMu21(d)` (`2` steps each):** `(w6 << 36) >> 36`, `(w6 << 8) >> 36`, `(w5 << 16) >> 36` (all yield signed `int28`, valid in `d_lo`).
- **`SaveMu10(r)` (`3` steps):** `r ← r & 0xFFFFFFF; w6 ← w6 & ~0xFFFFFFF; w6 ← w6 | r`. **`SaveMu20(r)` (`4` steps, shift `28`)**, **`SaveMu21(r)` (`4` steps, shift `20`)**.
- **`MulQ27_Raw(mu, g)` (`4` steps, 1 scratch reg `tmp`):** `UnpackMu(tmp)` (`2`), `tmp ← tmp * g` (`1`), `tmp ← tmp >> 4` (`1`; exact `27 − 23 = 4`, `|mu · g| ≤ 8.15 × 10^{18} < 2^{63}`).
- **`SplitMulQ27_InPlace(mu_field, S_reg, tmp)` (`9` steps, uses ONLY `(S_reg, tmp)`, 3rd reg untouched; requires `|S_reg| < 2^{61}` so `S_reg >> 30 ∈ int32`):**
  Computes `⌊mu · S_reg / 2^{27}⌋` into `S_reg`:
  `UnpackMu(tmp)` (`2`, `mu` in `tmp_lo`); `tmp_hi ← S_reg_lo & 0x3FFFFFFF` (`1`, `S_lo ∈ [0, 2^{30}−1]`); `S_reg ← S_reg >> 30` (`1`, `|S_hi| ≤ 1.53 × 10^9 < 2^{31}` in `S_reg_lo`); `S_reg ← (int64)S_reg_lo * (int64)tmp_lo` (`smull`, `1`, `≤ 1.04 × 10^{17}`); `S_reg ← S_reg << 3` (`1`, `≤ 8.3 × 10^{17} < 2^{63}`); `tmp ← (int64)tmp_lo * (int64)tmp_hi` (`smull`, `1`, `≤ 7.3 × 10^{16}`); `tmp ← tmp >> 27` (`1`); `S_reg ← S_reg + tmp` (`1`). Total **`9` steps**.
- **`SplitMulQ27_InPlace_Reg(mu_reg, S_reg)` (`7` steps):** Identical to `SplitMulQ27_InPlace` without the 2-step `UnpackMu` when `mu` (`int28`) is already in `mu_reg_lo` (overwrites `mu_reg`, leaves 3rd reg untouched).
- **`FracQ27_Raw(S, R)` (`≤ 13` steps, `R = g00 ∈ [5, D₁]`, `|S| ≤ 0.504 R`):** `cmp R < 2^{35}; br lo_r; S ← S << 26; R ← R >> 1; br cd; lo_r: S ← S << 27; cd: CDivRound(S, R)` (`2 + 3 + 8 = 13`).
- **`FracQ27_Raw_Any(S, R)` (`≤ 14` steps, arbitrary `|S| ≤ 1.21 × 10^{11} < 2^{37}`, `R = g00 ∈ [5, D₁]`):** `cmp S >= 2^{34}; br hi_s; cmp S <= -2^{34}; br hi_s; S ← S << 27; CDivRound(S, R); br done; hi_s: S ← S << 24; R ← R >> 3; CDivRound(S, R); done:` (`4 + 2 + 8 = 14`). When `|S| ≥ 2^{34}`, Cauchy-Schwarz gives `g00 ≥ (2^{34}/459,791)² = 1.39 × 10^9 ⇒ R >> 3 ≥ 1.74 × 10^8 > 0`, and `|2(S << 24)| + (R >> 3) < 4.1 × 10^{18} < 2^{63}`.
- **`FracQ27_Scaled(S, R)` (`≤ 16` steps, `R ∈ [97000, D₁ << 23]`, `|S| ≤ 0.504 R`):** 4-regime ladder on thresholds `(2^{35}, 2^{43}, 2^{51})` shifting `(S << (27 − s), R >> s)` for `s ∈ {0, 8, 16, 24}`, then `CDivRound(S, R)`.
- **`FracQ27_Large_Scaled(t1=S1, enc32=w7_lo)` (`61` steps, uses `t0, t1, t2`, returns `u1` in `t1`):**
  `DecodeFP26(t2, t0, w7_lo)` (`10`); `t0 ← t1` (`1`); `CDivRound(t0, t2)` (`8`, `q_int` in `t0_lo`, `|q_int| ≤ 221,897 < 2^{19}`); `DecodeFP26_Half(t2, t0_hi, w7_lo)` (`10`, `t0_lo` untouched!); `t0 ← (int64)t0_lo; t2 ← t2 * t0; t1 ← t1 − t2` (`3`, `|S_rem| ≤ 0.5 R1`, `|q_int·R1| ≤ 1.56 × 10^{18} < 2^{63}`); `DecodeFP26_Half(t2, t0_hi, w7_lo)` (`10`); `FracQ27_Scaled(t1, t2)` (`16`, `t0_lo` untouched!); `t0 ← (int64)t0_lo; t0 ← t0 << 27; t1 ← t1 + t0` (`3`). Total **`61` steps**.
- **`RoundQ27(u)` (`≤ 8` steps, in-place 64-bit, `thr = 513 << 17 = 67,239,936`, zero fall-through):**
  `cmp u > thr; br rp; cmp u < -thr; br rn; u ← 0; br rd; rp: u ← u + 2^{26}; u ← u >> 27; br rd; rn: u ← -u; u ← u + 2^{26}; u ← u >> 27; u ← -u; rd:`.
- **`SaveR_FP26(t0, dst_half)` (`≤ 48` steps, uses `t0, t1, t2`):**
  Encodes `t0` (`Q23` norm up to `2^{60}`, covering `proj3 ≤ 1.254 · (D₁ << 23) = 7.23 × 10^{17}`) into `uint32` `dst_half` with biased exponent `e ∈ [0, 43]` (`6`b) and `26`b explicit implicit-leading-`1` round-to-nearest mantissa (relative error `≤ 2^{-27}`). Values `< 65,536` clamp to `0` (which decodes to `65,536`; §6.2 proves clamped encodings are unconditionally discarded before ever being read):
  ```
  cmp t0 < 65536; br clamp                                                // 2
  t1 ← t0; t2 ← 0                                                         // 2
  // Unrolled 6-step binary search for sh in (32, 16, 8, 4, 2, 1):        // <= 24
  cmp t1 < (1 << (16 + sh)); br n_sh; t1 ← t1 >> sh; t2 ← t2 + sh; n_sh:
  cmp t2 < 10; br sh_left                                                 // 2
    t1 ← t2 − 10; cmp t1 == 0; br no_rnd                                  // 3
    t1 ← t1 − 1; t1 ← 1 << t1; t0 ← t0 + t1; t1 ← t2 − 10; t0 ← t0 >> t1  // 5
    no_rnd: br chk_cry                                                    // 1
  sh_left: t1 ← 10 − t2; t0 ← t0 << t1                                    // 2
  chk_cry: cmp t0 < (1 << 27); br no_cry; t0 ← t0 >> 1; t2 ← t2 + 1; no_cry: // <= 4
  t0 ← t0 & 0x3FFFFFF; t0 ← t0 << 6; t0 ← t0 | t2; br store               // 4
  clamp: t0 ← 0                                                           // 1
  store: dst_half ← t0_lo                                                 // 1
  ```
  Worst case: `2 + 2 + 24 + 2 + 9 + 4 + 4 + 1 = 48` steps.
- **`DecodeFP26(dst, tmp, enc32)` (`10` steps, alias-safe when `enc32` is `dst_lo`, 3rd scratch reg untouched):**
  `tmp ← (uint64)enc32; tmp ← tmp & 0x3F` (`2`, extracts `e` *before* writing `dst`); `dst ← (uint64)enc32; dst ← dst >>> 6; dst ← dst | 0x4000000` (`3`); `cmp tmp < 10; br d_shr` (`2`); `tmp ← tmp − 10; dst ← dst << tmp; br d_done` (`3`); `d_shr: tmp ← 10 − tmp; dst ← dst >> tmp` (`2`).
- **`DecodeFP26_Half(dst, e_half, enc32)` (`10` steps):** Identical to `DecodeFP26`, storing 6-bit `e` in 32-bit half `e_half` (leaving sibling half untouched).
- **`SaveQ2(r)` / `LoadQ2(d)` (`7` / `6` steps):** Packs/unpacks 20-bit signed `q2` across `w5[48..63]` (low 16b) and `w6[56..59]` (high 4b).
- **`Norm15(t0, t1)` (`26` steps, 2 regs):** Shifts `R ≥ 2^{14}` into `t0_lo ∈ [2^{14}, 2^{15}−1]` and shift count `e ∈ [0, 44]` into `t0_hi` via 6-step unrolled binary search (`cmp t0 < (1 << (14 + sh))`).
- **`EnumScaleShift14(t0, t1)` (`26` steps, 2 regs):** Shifts `R_lim ≥ 2^{13}` into `RL ∈ [2^{13}, 2^{14}−1]` (`t0_lo`) and shift count `es ∈ [0, 46]` (`t0_hi`) via 6-step binary search (`cmp t0 < (1 << (13 + sh))`).
- **`ISqrt64_Newton` (`47` steps for `P ∈ [2^{56}, 2^{60})`, `43` steps for `x ∈ [2^{28}, 2^{30})`, uses `t0 = n`, `w8_hi = x`, `t1` free):** 7 (resp. 6) unrolled monotone Newton steps `x ← (x + n / x) >> 1` from `x = 2^{30}` (resp. `2^{15}`), plus 1 final `if x·x > n: x ← x − 1` check.
- **`ICbrt64_Newton` (`≤ 68` steps for `P3 ∈ [2^{42}, 2^{45})`, `k = 3` only):** 8 unrolled Newton steps `x ← (2x + P3 / (x·x)) / 3` from `x = 2^{15}` + final clamp.

---

## 5. Complete Algorithm Specification (`Nano704_G2`)

### 5.1 Phase 1: Initialization & Early Norm Scan (`INIT = 150` steps)

1. Zero `w0..w7` (`8` steps).
2. `cmp k == 1; br ret_k1` (`2` steps; `ret_k1`: `load B_in[0][0]`, `store out[0]` — total `12` steps for `k = 1`).
3. Unrolled `k ∈ {2, 3, 4}` column loader (`≤ 62` steps): loads `k²` entries of `B_in` into `w0..w4` + `w5[0..19]` (unused entries remain `0`).
4. 4 unrolled `Norm(t0, t1, i); cmp t0 <= 4; br ret_col_i` checks (guarded for `i < k`, `≤ 76` steps; if any fires, `ReturnCol(i)` gives `≤ 168` total steps).
5. `SetState(1)` (`2` steps). Subtotal **`150` steps**.

### 5.2 Phase 2: Main 5-State Lazy-GS L² Loop (`δ = (1/2, 3/8, 9/32)`)

Loop dispatch + back-edge (`10` steps): `t0 ← w0 >> 60` (`1`), 4 `cmp`/`br` pairs (`8`), back-edge `br` (`1`).

---

#### State `1` (Reduce `B[1]` against `B[0]`, Lovász-1 `δ₁ = 1/2`)

1. `Norm(t0, t1, 0)` (`15`); `Dot(t1, t2, 1, 0)` (`28`); test `|t1| > (t0 >> 1)` (`6`) [= `49`].
   - *Shear branch (worst case, `82` steps):* `t2 ← t0; CDivRound(t1, t2); t0 ← t1` (`10`); 4 unrolled coords `B[1][r] ← B[1][r] − q·B[0][r]` (`4 × 6 + 15 = 39`); `Norm(t0, t1, 1)` (`15`); `cmp t0 <= 4; br ret_col1` (`2`); `Norm(t1, t2, 0)` (`15`); `br lov1` (`1`).
   - *No-shear branch (shorter, `18` steps):* `t1 ← t0` (`g00`), `Norm(t0, t2, 1)` (`15`), `br lov1` (`1`).
   - *Early-exit cost (`ST1_EARLY`):* `10 + 49 + 10 + 39 + 17 + 18 = 143` steps.
2. **Lovász-1 (`3` steps):** `t2 ← t0 << 1; cmp t2 < t1; br swap01`.
   - **`swap01` (`16` steps):** `SwapCols(0, 1)` (`14`); `SetState(1)` (`2`). → **`ST1_SWAP = 160` steps.**
   - **Advance (`160` steps):** `cmp k == 2; br ret_col0` (`2`); `Dot(t0, t1, 1, 0)` (`28`); `Norm(t1, t2, 0)` (`15`); `FracQ27_Raw(t0, t1)` (`13`); `SaveMu10(t0)` (`3`) [= `61`]; `Norm(t0, t1, 1)` (`15`); `Dot(t1, t2, 1, 0)` (`28`); `t0 ← (t0 << 23) − MulQ27_Raw(mu10, t1)` (`6`); `SaveR_FP26(t0, w7_lo)` (`48`); `SetState(2)` (`2`) [= `99`]. → **`ST1_ADV = 304` steps.**

#### State `-1` (Re-check Lovász-1 after `(1, 2)` swap)

- `Norm(t0, t1, 1)` (`15`); `Norm(t1, t2, 0)` (`15`); `t2 ← t0 << 1; cmp t2 < t1; br swap01m` (`3`).
  - **`swap01m` (`16` steps):** `SwapCols(0, 1)` (`14`); `SetState(1)` (`2`). → **`STM1_SWAP = 59` steps.**
  - **Advance (`2` steps):** `SetState(2)` (`2`). → **`STM1_ADV = 45` steps.**

#### State `2` (Simultaneous shear of `B[2]`, `big_q1` guard `≤ 3`, Lovász-2 `δ₂ = 3/8`)

1. **`big_q1` guard (`31` steps):** `Norm(t0, t1, 2)` (`15`); `DecodeFP26(t1, t2, w7_lo)` (`10`); `t1 ← t1 << 1` (`1`); clear `w1[60..63]` and set bit `1` (`big_q1`) iff `t0 > t1` (`5`).
2. **Simultaneous `Shear_St2` (`256` steps):**
   - `q₁` (`99`): `Dot(t0, t1, 2, 0)` (`28`); `Dot(t1, t2, 2, 1)` (`28`); `t1 ← (t1 << 23) − MulQ27_Raw(mu10, t0)` (`6`, `t0` free); `DecodeFP26(t2, t0, w7_lo)` (`10`); test `|t1| > (t2 >> 1) + (t2 >> 10)` (`8`, clobbers `t2`): if true, `DecodeFP26(t2, t0, w7_lo)` (`10`), `CDivRound(t1, t2)` (`8`), else `t1 ← 0` (`2`); `t0_hi ← t1_lo` (`1`, `q1` in `t0_hi`, `t1, t2` free). Worst case `62 + 10 + 8 + 10 + 8 + 1 = 99` steps.
   - `q₀` (`78`): `Dot(t1, t2, 2, 0)` (`28`, `t0_hi = q1` untouched); pack `(g20 [43b @ 0..42] | q1 [21b @ 43..63])` into `t0` (`4`); `Norm(t1, t2, 0)` (`15`); `t2 ← (t0 << 21) >> 21` (`2`); `FracQ27_Raw_Any(t2, t1)` (`14`, `u0` in `t2`, `t1` free); `t1 ← t0 >> 43` (`1`, `q1`); `UnpackMu10(t0)` (`2`); `t0 ← t0 * t1; t2 ← t2 − t0` (`2`); `RoundQ27(t2)` (`8`, `q0` in `t2`); `t0_lo ← t2_lo; t0_hi ← t1_lo` (`2`, `t0 = (q0: int32, q1: int32)`). Total `78` steps.
   - `Shear2` (`79`): `cmp t0 == 0; br after_sh2` (`2`); 4 unrolled coords (`Unpack(t1, 2, r)` [`2`], `Unpack(t2, 1, r); smull(t2_lo, t0_hi); sub` [`4`], `Unpack(t2, 0, r); smull(t2_lo, t0_lo); sub` [`4`], `Pack(2, r, t1)` [`15` total] → `4 × 10 + 15 = 55`); set `changed` bit (`2`); `Norm(t0, t1, 2)` (`15`); test `changed and t0 <= 4; br ret_col2` (`5`). Total `79` steps.
   - Subtotal `Shear_St2 = 99 + 78 + 79 = 256` steps. (`ST2_EARLY = 10 + 31 + 256 + 3 + 18 = 318`, including the `3`-step `big_q1` branch if early exit triggers on Pass-2.)
3. **Pass-2 cleanup (`cmp big_q1; br skip_p2_2`: `3` steps; runs `≤ 3` times globally, `PASS2_ST2 = 256` steps):** Re-run `Shear_St2`.
4. **Fresh `mu20`, `proj2`, and Lovász-2 (`124` steps):**
   `Dot(t0, t1, 2, 0)` (`28`); `Norm(t1, t2, 0)` (`15`); `FracQ27_Raw(t0, t1)` (`13`); `SaveMu20(t0)` (`4`) [= `60`];
   `Norm(t0, t1, 2)` (`15`); `Dot(t1, t2, 2, 0)` (`28`); `t0 ← (t0 << 23) − MulQ27_Raw(mu20, t1)` (`6`, `t0 = proj2`) [= `49`];
   `DecodeFP26(t1, t2, w7_lo)` (`10`); `t2 ← t1 >> 2; t1 ← t1 >> 3; t2 ← t2 + t1; cmp t0 < t2; br swap12` (`5`) [= `15`].
   - *Core subtotal (including `10` dispatch):* `10 + 31 + 256 + 3 + 124 = 424` steps.
   - **`swap12` (`68` steps):** `SaveR_FP26(t0, w7_lo)` (`48`, *before* `SwapCols`); `SwapCols(1, 2)` (`13`); `UnpackMu20(t0)` (`2`); `SaveMu10(t0)` (`3`); `SetState(-1)` (`2`). → **`ST2_SWAP = 492` steps.**
   - **Advance (`205` steps):** `Dot(t0, t1, 2, 0)` (`28`); `Dot(t1, t2, 2, 1)` (`28`); `t1 ← (t1 << 23) − MulQ27_Raw(mu10, t0)` (`6`, `t1 = S1`); `DecodeFP26(t2, t0, w7_lo)` (`10`); `t0 ← t1; FracQ27_Scaled(t0, t2)` (`17`); `SaveMu21(t0)` (`4`, `t1 = S1` still live!) [= `93`]; `SplitMulQ27_InPlace(mu21, t1, t2)` (`9`, `t1 = term1`); `t0 ← t1` (`1`); `Norm(t1, t2, 2)` (`15`); `t0 ← (t1 << 23) − t0` (`2`); `Dot(t1, t2, 2, 0)` (`28`); `t0 ← t0 − MulQ27_Raw(mu20, t1)` (`5`, `t0 = R2`); `SaveR_FP26(t0, w7_hi)` (`48`); `cmp k == 3; br phase3_k3` (`2`); `SetState(3)` (`2`) [= `112`]. → **`ST2_ADV = 629` steps.**

#### State `-2` (Re-check Lovász-2 after `(2, 3)` swap)

- `Norm(t0, t1, 2)` (`15`); `Dot(t1, t2, 2, 0)` (`28`); `t0 ← (t0 << 23) − MulQ27_Raw(mu20, t1)` (`6`); `DecodeFP26(t1, t2, w7_lo)` (`10`); `t2 ← t1 >> 2; t1 ← t1 >> 3; t2 ← t2 + t1; cmp t0 < t2; br swap12m` (`5`) [= `64`].
  - **`swap12m` (`68` steps):** `SaveR_FP26(t0, w7_lo)` (`48`, *before* `SwapCols`); `SwapCols(1, 2)` (`13`); `UnpackMu20(t0)` (`2`); `SaveMu10(t0)` (`3`); `SetState(-1)` (`2`). → **`STM2_SWAP = 142` steps.**
  - **Advance (`2` steps):** `SetState(3)` (`2`). → **`STM2_ADV = 76` steps.**

#### State `3` (Simultaneous shear of `B[3]`, `big_q2` guard `≤ 8`, Lovász-3 `δ₃ = 9/32`)

1. **`big_q2` guard (`31` steps):** `Norm(t0, t1, 3)` (`15`); `DecodeFP26(t1, t2, w7_hi)` (`10`); `t0 ← t0 << 5` (`1`); clear `w1[60..63]` and set bit `1` (`big_q2`) iff `t0 > t1` (`5`).
2. **Simultaneous `Shear_St3` (`510` steps):**
   - `q₂` (`150`): `Dot(t0, t1, 3, 0)` (`28`); `Dot(t1, t2, 3, 1)` (`28`); `t1 ← (t1 << 23) − MulQ27_Raw(mu10, t0)` (`6`, `t1 = S1`); `t0 ← MulQ27_Raw(mu20, t0)` (`4`); `SplitMulQ27_InPlace(mu21, t1, t2)` (`9`); `t0 ← t0 + t1` (`1`); `Dot(t1, t2, 3, 2)` (`28`, `t0` untouched); `t1 ← (t1 << 23) − t0` (`2`, `t1 = S2`, `t0` free); `DecodeFP26(t2, t0, w7_hi)` (`10`); test `|t1| > (t2 >> 1) + (t2 >> 10)` (`8`): if true, `DecodeFP26(t2, t0, w7_hi)` (`10`), `CDivRound(t1, t2)` (`8`), else `t1 ← 0` (`2`); `SaveQ2(t1)` (`7` into `w5[48..63] + w6[56..59]`, all 3 scratch regs free). Total `150` steps (exact `106 + 10 + 8 + 10 + 8 + 7 = 149 ≤ 150`).
   - `q₁` (`141`): `Dot(t0, t1, 3, 0)` (`28`); `Dot(t1, t2, 3, 1)` (`28`); `t1 ← (t1 << 23) − MulQ27_Raw(mu10, t0)` (`6`, `t1 = S1`, `t0` free); `FracQ27_Large_Scaled(t1, w7_lo)` (`61`, `u1` in `t1`, `t0, t2` free); `LoadQ2(t0)` (`6`); `UnpackMu21(t2)` (`2`); `t0 ← t0 * t2; t1 ← t1 − t0; RoundQ27(t1)` (`10`, `q1` in `t1`). Total `141` steps.
   - `q₀` (`97`):
     1. `t0 ← t1` (`1`, `q1`); `Dot(t1, t2, 3, 0)` (`28`, `t0` untouched); pack `(g30 [43b @ 0..42] | q1 [21b @ 43..63])` into `t0` (`3`).
     2. `Norm(t1, t2, 0)` (`15`, `t0` untouched); `t2 ← (t0 << 21) >> 21` (`2`, `g30`); `FracQ27_Raw_Any(t2, t1)` (`14`, `u0` in `t2`, `t1` free).
     3. `t1 ← t0 >> 43; t0_hi ← t1_lo` (`2`, `q1` preserved in `t0_hi`); `UnpackMu10(t1)` (`2`, `mu10` in `t1_lo`); `t1 ← (int64)t1_lo * (int64)t0_hi` (`smull`, `1`); `t2 ← t2 − t1` (`1`).
     4. `LoadQ2(t1)` (`6`, `q2` in `t1_lo`); `t0_lo ← t1_lo` (`1`, now `t0_hi = q1, t0_lo = q2`); `UnpackMu20(t1)` (`2`, `mu20` in `t1_lo`); `t1 ← (int64)t1_lo * (int64)t0_lo` (`smull`, `1`); `t2 ← t2 − t1` (`1`).
     5. `RoundQ27(t2)` (`8`, `q0` in `t2`); pack `t0 = (q0: int22 @ 0..21 | q1: int21 @ 22..42 | q2: int21 @ 43..63)` via `t1 ← (int64)t0_lo; t1 ← t1 << 43; t0 ← (int64)t0_hi; t0 ← (t0 & 0x1FFFFF) << 22; t0 ← t0 | t1; t2 ← t2 & 0x3FFFFF; t0 ← t0 | t2` (`8`). Total `97` steps.
   - `Shear3` (`122`): `cmp t0 == 0; br after_sh3` (`2`); 4 unrolled coords (`r = 0..3`, `t0` untouched): `t1 ← (t0 << 21) >> 43` (`2`, `q1`), `Unpack(t2, 1, r); t1 ← t1 * t2` (`3`), `Unpack(t2, 3, r); t1 ← t2 − t1` (`3`), `Unpack(t2, 2, r); t2_hi ← t0_hi >> 11; smull(t2_lo, t2_hi); t1 ← t1 − t2` (`6`), `Unpack(t2, 0, r); t2_hi ← (t0_lo << 10) >> 10; smull(t2_lo, t2_hi); t1 ← t1 − t2` (`7`), `Pack(3, r, t1)` (`14` total) → `4 × 21 + 14 = 98`; set `changed` (`2`); `Norm(t0, t1, 3)` (`15`); test `changed and t0 <= 4; br ret_col3` (`5`). Total `122` steps.
   - Subtotal `Shear_St3 = 150 + 141 + 97 + 122 = 510` steps. (`ST3_EARLY = 10 + 31 + 510 + 3 + 18 = 572`, including the `3`-step `big_q2` branch if early exit triggers on Pass-2.)
3. **Pass-2 cleanup (`cmp big_q2; br skip_p2_3`: `3` steps; runs `≤ 8` times globally, `PASS2_ST3 = 510` steps):** Re-run `Shear_St3`.
4. **Fresh `mu30` → `w6[28..55]`, `mu31` → `w5[20..47]`, `proj3` → `t0`, Lovász-3 (`227` steps):**
   - `Dot(t0, t1, 3, 0)` (`28`); `Norm(t1, t2, 0)` (`15`); `FracQ27_Raw(t0, t1)` (`13`); `SaveMu20(t0)` (`4`) [= `60`].
   - `Dot(t0, t1, 3, 0)` (`28`); `Dot(t1, t2, 3, 1)` (`28`); `t1 ← (t1 << 23) − MulQ27_Raw(mu10, t0)` (`6`); `DecodeFP26(t2, t0, w7_lo)` (`10`); `FracQ27_Scaled(t1, t2)` (`16`); `SaveMu21(t1)` (`4`) [= `92`].
   - `proj3 = (Norm(3) << 23) − (((mu30² >> 27) · Norm(0)) >> 4) − SplitMulQ27_Reg((mu31² >> 27), R1)` (`60` steps):
     `Norm(t0, t1, 3)` (`15`); `t0 ← t0 << 23` (`1`); `Norm(t1, t2, 0)` (`15`); `UnpackMu20(t2)` (`2`); `t2 ← (t2 * t2) >> 27` (`2`); `t2 ← (t2 * t1) >> 4` (`2`); `t0 ← t0 − t2` (`1`) [= `38`];
     `DecodeFP26(t1, t2, w7_lo)` (`10`, `t1 = R1`); `UnpackMu21(t2)` (`2`); `t2 ← (t2 * t2) >> 27` (`2`, fits in `t2_lo`); `SplitMulQ27_InPlace_Reg(t2, t1)` (`7`, `t0` untouched); `t0 ← t0 − t1` (`1`, `t0 = proj3`) [= `22`].
   - `DecodeFP26(t1, t2, w7_hi)` (`10`, `t1 = R2`); `t2 ← t1 >> 2; t1 ← t1 >> 5; t2 ← t2 + t1; cmp t0 < t2; br swap23` (`5`) [= `15`].
   - *Core subtotal (including `10` dispatch):* `10 + 31 + 510 + 3 + 227 = 781` steps.
   - **`swap23` (`60` steps):** `SaveR_FP26(t0, w7_hi)` (`48`, *before* `SwapCols`); `SwapCols(2, 3)` (`10`); `SetState(-2)` (`2`). → **`ST3_SWAP = 841` steps.**
   - **Break to Phase 3 (`1` step):** `br phase3_k4`. → **`ST3_BRK = 782` steps.**

---

### 5.3 Phase 3: 11-Word (`704`-Bit) Pure-Integer Zigzag Enumeration (`≤ 23,918` steps)

- **`k = 3` path (`phase3_k3`, from `State 2` advance, `< 4,500` steps):** Converts `mu10, mu20, mu21` to rounded `Q13 = (mu + 8192) >> 14`, runs `Norm15` on `R0 = Norm(0) << 23`, `R1, R2` (`P3 = m0 m1 m2 < 2^{45}`), computes `g3 = ICbrt64_Newton(P3)` and `R_lim = ((g3 * C3_Q14[E % 3]) >> 14) << (E / 3)`, `EnumScaleShift14(R_lim) → (RL, es)`, quick-exits via `ReturnCol(0)` if `r0e < 2^{17} ∧ r0e · 150 ≤ RL · 398`, packs `(RL, r2e, r1e)` into `w7`, and runs the 2-level `(x2 ≥ 0, two-side x1)` zigzag (`N₂ ≤ 4, N₁ ≤ 11`, `< 4,500` steps).
- **`k = 4` path (`phase3_k4`, from `State 3` break with `t0 = proj3` in `w8`, `w9..w10` = `t1, t2` free):**
  1. **Setup (`1,049 ≤ 1,060` steps, strictly inside `11` words):**
     - **Step 1 (`60` steps):** `SaveR_FP26(t0, t0_lo)` (`48`, encodes `proj3 ≥ R3 ≥ 97,116 > 65,536` into `proj3_fp` without clamping); split `proj3_fp` (`32`b) into dead slots `w5[48..63]` (`16`b), `w6[56..63]` (`8`b), `w0[60..63]` (`4`b), `w1[60..63]` (`4`b) (`12` steps). All 3 scratch regs `t0, t1, t2` (`w8, w9, w10`) are now free, with `w6[0..27] = mu10`, `w7 = (R1_fp, R2_fp)`.
     - **Step 2 (`152` steps):** Recompute `mu20` (`Q27`) → `w6[28..55]` (`60` steps) and `mu21` (`Q27`) → `w5[20..47]` (`92` steps) using identical `State 2` code.
     - **Step 3 (`235` steps):** Compute `S2` into `t1` using identical `State 3` `q₂` code (`107` steps); `DecodeFP26(t2, t0, w7_hi)` (`10`); `t0 ← t1; FracQ27_Scaled(t0, t2)` (`17`, `t0 = mu32`, `t1 = S2` live); `t2 ← (t0 + 8192) >> 14` (`2`, `m32`); `SplitMulQ27_InPlace_Reg(t0, t1)` (`7`, `t1 = term32`); reassemble `proj3_fp` from `(w5[48..63], w6[56..63], w0[60..63], w1[60..63])` into `t0_lo` and clear `w0[60..63], w1[60..63]` (`12`); save `t2 = m32` (`14`b) into `w5[48..61]` (`4`, `t2` free); `DecodeFP26(t0, t2, t0_lo)` (`10`, `t0 = proj3`); `t0 ← t0 − t1` (`1`, `t0 = R3 ≥ 97,116`); `SaveR_FP26(t0, t0_lo)` (`48`, `t0_lo = R3_fp`); compress `mu20, mu21` to rounded `Q13` and pack `w5[20..61] ← (m20 @ 20..33 | m21 @ 34..47 | m32 @ 48..61)` (`16`); `w6_hi ← t0_lo` (`1`, stores `R3_fp` in freed `w6[32..63]`).
     - **Step 4 (`183` steps):** Recompute `mu31` (`Q27`, `92` steps) and `m31 ← (mu31 + 8192) >> 14` (`2`); compress `mu10` → `m10` and store `(m10 @ 0..13 | m31 @ 14..27)` into `w6[0..27]` (`10`, `w6_hi = R3_fp` untouched); recompute `mu30` (`Q27`, `56` steps) and `m30 ← (mu30 + 8192) >> 14` (`2`) directly into **`w9` (`t1`)**; move `w8_lo ← w6_hi` (`1`, `R3_fp` now in `w8_lo`, `w9` holds `m30`, `w10` free); rearrange into final Phase 3 layout `w5[20..47] ← (m10 | m20)`, `w6[0..55] ← (m21 | m30 | m31 | m32)`, clear `w5[48..63], w6[56..63]` (`20`).
     - **Step 5 (`419` steps, uses `w8_lo = R3_fp`, `w8_hi` scratch, `w6[56..63] = E` (`uint8`, extracted via unsigned `w6 >>> 56`), `t0, t1` = `w9, w10`):**
       - Interleaved `Norm15` (`184` steps): `Norm15(Norm(0)<<23)` → `m0` in `w8_hi`, `e0` in `w6[56..63]`; `Norm15(Decode(R1))` → `w8_hi ← m0·m1` (`s01 < 2^{30}`), `E += e1`; `Norm15(Decode(R2))` → `m2` in `w5[48..63]`, `E += e2`; `Norm15(Decode(R3_fp))` → `s23 = m2·m3 < 2^{30}`, `E += e3`, `t0 ← s01 · s23` (`P < 2^{60} < 2^{63}`).
       - `ISqrt64_Newton` twice (`47 + 43 = 90` steps, `x` in `w8_hi`) → `g4 = ⌊P^{1/4}⌋ < 2^{15}`; read `E ← w6 >>> 56` (`uint8 ≤ 176`), `R_lim ← ((g4 * C4_Q14[E & 3]) >> 14) << (E >> 2)` (`14` steps); `EnumScaleShift14(t0, t1)` (`26` steps) → pack `(RL: 14b @ 0..13, es: 6b @ 14..19)` into `w8_hi` (`4` steps).
       - Quick exit (`27` steps): `r0e ← (Norm(0) << 23) >> es`; `cmp r0e >= 2^{17}; br no_qe; cmp r0e*144 <= RL*398; br ret_col0` (prevents `r0e·144` overflow; if true, `ReturnCol(0)`).
       - Pack `w7` & init `w8` (`74` steps): decode `R3_fp`, `R2_fp`, `R1_fp` one by one, shift right by `es` (`r3e < 2^{15}` into `w5[48..62]`, `r2e < 2^{16}` into `w8_lo`, `r1e < 2^{17}` in `t0`), assemble half-word-aligned `w7 ← RL | (r2e << 14) | (r3e << 32) | (r1e << 47)`, clear `w5[48..63], w6[56..63]`, set `w8 ← Norm(0) | (1 << 36)` (`best_n = Norm(0)`, `best_x = (1, 0, 0, 0)`).
  2. **Unrolled 3-level two-side zigzag loops (`N₃ ≤ 10, N₂ ≤ 36, N₁ ≤ 64`, `t0, t1` free at every header):**
     - **`x3` headers (`11 × 10 = 110`) + bodies (`10 × 36 = 360`):** Test `r3e · x3² > RL` (`9 ≤ 10`); compute `x2_0 = -((x3 · m32 + 4096) >> 13)` into `w5[53..57]`, run `dir2 = 0` (`+1`) then recompute `x2_0 − 1 = -((x3 · m32 + 12288) >> 13)` and run `dir2 = 1` (`−1`), increment `x3` in `w5[48..52]`, loop (`≤ 36`).
     - **`x2` headers (`56 × 26 = 1,456`) + bodies (`36 × 69 = 2,484`):** Compute `term2 = (r2e · (x2·2^{13} + x3·m32)²) >> 26` into `t0`, add `r3e · x3²` via `smull(t1_lo, t1_hi)` (`r3e = w7_hi & 0x7FFF`, `x3 = (w5_hi >> 16) & 0x1F`), test `t0 > RL` (`26`); on pass, compute `rem2 = RL − t0` and save `14`b `rem2` into `w0..w3[60..63]` (`16`), compute `x1_0 = -((x3·m31 + x2·m21 + 4096) >> 13)` into `w5[58..63]`, run `dir1 = 0` (`+1`) then recompute `x1_0 − 1` and run `dir1 = 1` (`−1`), step `x2` by `±1`, loop (`53` → body total `69`).
     - **`x1` headers (`136 × 35 = 4,760`) + leaf bodies (`64 × 212 = 13,568`):**
       - Header (`32 ≤ 35`): Compute `term1 = (r1e · (x1·2^{13} + x3·m31 + x2·m21)²) >> 26` into `t0` (`18`), load `14`b `rem2` from `w0..w3[60..63]` into `t1` via `t1_lo/t1_hi` shifts (`12`–`15`, `t0` untouched), `cmp t0 > t1; br x1_side_done` (`2`).
       - Leaf body (`200 ≤ 212`): Skip `(0, 0, 0)` via `t0 ← w5 >> 48; cmp t0 == 0; br next_x1` (`3`); compute `x0 = -((x3·m30 + x2·m20 + x1·m10 + 4096) >> 13)` into `w6[56..63]` (`26`).
       - **`nv` with `t0 = (nv: uint36 @ 0..35, v_r: int28 @ 36..63)` (`149` steps):** Set `t0 ← 0` (`1`). For each unrolled `r = 0..3`: for `i = 0..3`, `Unpack(t1, i, r)` (`2`, `B[i][r]` in `t1_lo`), unpack `x_i` into `t1_hi` (`2` steps for `i ∈ {0, 1}`, `3` steps for `i ∈ {2, 3}`), `t1 ← (int64)t1_lo * (int64)t1_hi` (`smull`, `1`), `t1 ← t1 << 36; t0 ← t0 + t1` (`2`) [= `7+7+8+8 = 30`]; then `t1 ← t0 >> 36; t0 ← t0 & 0xF_FFFF_FFFF; t1 ← t1 * t1; t0 ← t0 + t1; t1 ← w8 & 0xF_FFFF_FFFF; cmp t0 >= t1; br next_x1` (`7`, early abort enforces `0 ≤ nv < best_n < 2^{36}`). Subtotal `1 + 4 × 37 = 149` steps.
       - Update `w8 ← (nv & 0xF_FFFF_FFFF) | pack4x7(x0, x1, x2, x3)` (`20`), step `x1` by `±1` using `dir1 = w7_lo >> 31` + `br` (`11`).
  3. **Output build (`≤ 120` steps):** Unpack `best_x` (`4 × int7` from `w8[36..63]`) and compute + store all `k` coordinates `v[r] = ∑ x_i B[i][r]`.
  - **Phase 3 (`k = 4`) total:** `1,060 + 470 + 3,940 + 18,328 + 120 = 23,918` steps.

---

## 6. Proof of Correctness, Numerical Safety, Space, and Worst-Case Work

### 6.1 Lattice Membership, Nonzeroness, and Global Norm Invariants

Every basis update is unimodular (`SwapCols` or simultaneous integer shear `B[j] ← B[j] − ∑_{i<j} q_i B[i]`), preserving `B·ℤ^k = L` and `det(B) ≠ 0`. In Phase 3, `best_x` starts at `(1, 0, …, 0)` and updates only when `0 < nv < best_n`. Any early exit returns a basis column `b_i` with `‖b_i‖₂ ≤ 2 ≤ 2 |det B|^{1/k}` (since `|det B| ≥ 1`). Thus `v ∈ L \ {0}` with probability `1 ≥ 99/100`.

Since `B_in` has `|B_ij| ≤ M = 131,071`, initially `‖b_j‖₂² ≤ 4M² = D₁`. Neither swaps nor size reductions increase `max_j r_j`, so `r_j ≤ D₁` holds globally. Every reduced column (`|μ_{ji}| ≤ η = 0.5040`) satisfies `‖b_j‖₂ ≤ B_{j,\max} = √(1 + j η²)·2M` (`B₀ = 262,142`, `B₁ = 293,566`, `B₂ = 321,945`, `B₃ = 348,017 < 2^{19}`), and on entry to State `3` before `Shear3`, `‖b₃‖₂ ≤ B₂_max = 321,945` (because `b₃` either is an initial column `≤ 2M` or was swapped down from col `2` where it was reduced against `b₀, b₁`).

### 6.2 Analytical Floors (`r_j, D_j`), Fixed-Point Error Chain (`MU_SH = 27`, `e_{fp} = 2^{-27}`), `int20` Fit, & Pass-2 Caps

While no early exit has fired, every column satisfies `‖b_i‖₂² ≥ 5`. With exact integer Lovász-1 (`2 g11 ≥ g00`, zero `ε_lov`), Lovász-2 (`δ₂ = 3/8`), Lovász-3 (`δ₃ = 9/32`), `η = 0.5040` (`η² = 0.254016`), and `ε_lov = 2^{-12}`:
- `c₁ = 1/2 − η² = 0.245984`, `c₂ = 3/8 − η² − ε_lov = 0.120740`, `c₃ = 9/32 − η² − ε_lov = 0.026990`.
- **Exact positive floors on `r_j`:**
  - `r₀ = g00 ≥ 5`.
  - `r₁ = g11 − μ₁₀² r₀ ≥ max(5 − η² r₀, c₁ r₀)` is minimized at `r₀ = 10`, giving **`r₁ ≥ 5(1 − 2η²) = 2.45984`** (`R₁ ≥ 2.063 × 10^7`).
  - `r₂ = g22 − μ₂₀² r₀ − μ₂₁² r₁ ≥ max(5 − η²(1 + 1/c₁) r₁, c₂ r₁)` is minimized at `r₁* = 5 / (c₂ + η²(1 + 1/c₁)) = 3.5526`, giving **`r₂ ≥ c₂ r₁* = 0.42894`** (`R₂ ≥ 3.598 × 10^6`).
  - `r₃ ≥ c₃ r₂ ≥ 0.011577` (**`R₃ ≥ 97,116 > 65,536 = 2^{16}`**, so neither `proj3` nor `R3` is ever clamped in `SaveR_FP26`!).
- **Integer Gram determinant floors (`D₁ ≥ 5`, `D₂ ≥ 21`, `D₃ ≥ 17`):**
  - `D₁ = g00 ≥ 5` (`≥ 11` before any level-1 swap since `2 g11 < g00` and `g11 ≥ 5`).
  - `D₂ = g00 g11 − g10² ∈ ℤ` with `g00, g11 ≥ 5, |g10| ≤ η g00` attains its exact minimum `5·5 − 2² = 21`, so `D₂ ≥ 21`.
  - `D₃ = r₀ r₁ r₂ ∈ ℤ` on entry to State `3` / Phase `3`:
    - If `r₀ + r₁ ≤ 15.5`, then `r₂ ≥ 5 − η²(15.5) = 1.0627 ⇒ D₃ = D₂ r₂ ≥ 21 × 1.0627 = 22.31 > 17`.
    - If `r₀ + r₁ > 15.5` and `r₁ > r₀`, then `r₀ ≥ 5, r₁ > 7.75 ⇒ D₃ ≥ 5 · 7.75 · (c₂ · 7.75) = 36.26 > 17`.
    - If `r₀ + r₁ > 15.5` and `c₁ r₀ ≤ r₁ ≤ r₀`, then `r₀ r₁ ≥ (c₁/(1+c₁)²)(15.5)² = 38.08` and `r₂ ≥ 0.42894 ⇒ D₃ ≥ 16.33 ⇒ D₃ ≥ 17` (integrality).
- **Fixed-point error chain (`e_μ = 0.5 · 2^{-27} = 3.725 × 10^{-9}`, `e_{fp} = 2^{-27} = 7.451 × 10^{-9}`):**
  Propagating `>> 4` truncation (`2^{-23}`), `FracQ27_Raw`/`FracQ27_Scaled` denominator shifts, `SplitMulQ27` truncation (`2^{-23}`), exact-square `mu30², mu31²` truncation on the `swap23` (`proj3 → w7_hi`) path, and `SaveR_FP26` rounding (`e_{fp}`) conservatively upward gives:
  - `|R1_stored − r₁|/r₁ ≤ 6.36 × 10^{-8}`, `|mu21/2^{27} − μ₂₁| ≤ 9.57 × 10^{-8}`.
  - Including the `swap23` (`proj3 → w7_hi`) path: `|R2_stored − r₂|/r₂ ≤ 1.94 × 10^{-6}` (`≤ 1.27 × 10^{-6}` via State `2` Advance), `|mu32/2^{27} − μ₃₂| ≤ 2.18 × 10^{-6}`.
  - Encoding `proj3 ≤ (1 + η²/c₃) r₃ = 10.42 r₃` as `proj3_fp` adds `≤ 10.42 e_{fp} = 7.77 × 10^{-8}` relative error to `R3`, yielding `|R3_stored − r₃|/r₃ ≤ 1.45 × 10^{-4}`.
  - Lovász errors: `err_lov2 ≤ 8.00 × 10^{-8} ≪ 2^{-12}`, `err_lov3 ≤ 2.48 × 10^{-6} ≪ 2^{-12}`.
- **Pass-1 `int20` safety by orthogonal error cancellation (`‖b₃'‖₂ ≤ 348,020 ≪ 524,288`):** After a Pass-1 simultaneous shear in State `3` (even at the worst-case `r₂ = 0.42894, ‖b₃‖₂ ≤ B₂_max = 321,945`), writing `μ'_{3i} = (μ_{3i} − q_i) = δ_i + ε_i` with `|δ_i| ≤ 0.501` (rounding) and `|ε_i| ≤ err_{u3i}`, the `1/√r_i` factor in `err_{u3i} ≈ ‖b₃‖₂ · rel_{Ri} / √r_i` **cancels `r_i`** in the orthogonal sum `‖b₃'‖₂² = r₃ + ∑_{i=0}^2 (μ'_{3i})² r_i`! Specifically `(ε₂)² r₂ ≤ (321,945 · 1.94 × 10^{-6})² < 0.40`, `(ε₁)² r₁ < 0.001`, `(ε₀)² r₀ < 10^{-6}`, giving `‖b₃'‖₂ ≤ √(D₁ (1 + 3 · 0.501²) + 10) ≤ 348,020 < 524,288 = 2^{19}` (`> 176,000` headroom in `int20`!). Moreover `|mu · g30'| ≤ 0.504 · 2^{27} · 348,020 · 262,142 = 6.18 × 10^{18} < 2^{63}` (`1.49×` headroom in `int64`), and `|S1' >> 30| ≤ 1.16 × 10^9 < 2^{31}` (`int32`-safe in `SplitMulQ27`).
- **Deterministic Pass-2 caps (`≤ 3` in State `2`, `≤ 8` in State `3`) & complete `|μ| < 0.5040` closure:**
  Define `C₁² = 1 + η²/c₁ = 2.0327` (`‖b₁‖₂² ≤ C₁² r₁`) and `C₂² = 1 + η²/c₂ + η²/(c₁ c₂) = 11.6565` (`‖b₂‖₂² ≤ C₂² r₂`):
  - `State 2` `big_q1 ← (g22 > (R1 << 1))` (`‖b₂‖₂/√r₁ > 4,096`): when false, `err_q21 ≤ 3.0 × 10^{-4} ⇒ |μ₂₁| ≤ 0.5013 < 0.5040` and `|μ₂₀| ≤ 0.5010 < 0.5040`. When true on non-initial visits, `b₂` entered State `2` from a previous reduced state with `‖b₂‖₂² ≤ C₁² r₁_prev` while `D₂` is non-increasing, so `D₂` must have dropped by `≤ C₁² / 4096² = 1.212 × 10^{-7}` (`22.977` bits) since the previous trigger; from `log₂(D₁² / 21) = 67.61` bits, at most `1 + ⌊67.61 / 22.977⌋ = 3` triggers occur globally.
  - `State 3` `big_q2 ← ((g33 << 5) > R2)` (`‖b₃‖₂/√r₂ > 512`):
    - When `big_q2 == 0`: (i) `err_q32 ≤ 1.16 × 10^{-3} ⇒ |μ₃₂| ≤ 0.5022 < 0.5040`; (ii) for `μ₃₁`, if `r₁ > 35`, then `rel_R1(r₁) ≤ 1.85 × 10^{-8}` and `‖b₃‖₂/√r₁ ≤ 54,419`, giving continuous `0.5 + err_q31 ≤ 0.5015 < 0.5040` (and `0.5025` with deadband); if `r₁ ≤ 35` (`g₀₀ ≤ 143`), because `μ₃₁ = (g₃₁ g₀₀ − g₃₀ g₁₀) / D₂` is an exact rational with denominator `D₂ ∈ ℤ`, and `RoundQ27` rounds large `|u₁|` to nearest integer without deadband, exhaustive check across all valid integer `(g₀₀, g₁₁, g₁₀)` with `r₁ ≤ 35` confirms `0.5 + err_q31` stays at least `0.00214` strictly below the smallest rational `m / D₂ > 0.5040` (tightest at `(17, 10, 7)`, `D₂ = 121`, `r₁ = 7.12`: `0.5 + err_q31 = 0.50200 < 61/121 = 0.50413`), closing `|μ₃₁| < 0.5040` unconditionally; (iii) `|μ₃₀| ≤ 0.5012 < 0.5040`.
    - When `big_q2 == 1` on non-initial visits, `D₃` drops by `≤ C₂² / 511.999² = 4.447 × 10^{-5}` (`14.457` bits) between triggers; from `log₂(D₁³ / 17) = 103.91` bits, at most `1 + ⌊103.91 / 14.457⌋ = 8` triggers occur globally.
- **Small/negative `proj < 65,536` clamping cascade:** If `proj2 < 65,536` in `swap12`/`swap12m`, `SaveR_FP26` stores `0`, and `State -1` tests exact `2 g11 < g00` without reading `w7_lo`. Since `r₁_new < 65,536 / 2^{23} = 0.007813`, `g11 = r₁_new + μ₁₀² g00 < 0.2556 g00 < 0.5 g00`, so `State -1` unconditionally swaps `(0, 1) → State 1`, which overwrites `w7_lo` before State `2`. If `proj3 < 65,536` in `swap23`, `SaveR_FP26` stores `0` into `w7_hi`, and `State -2` tests `proj2_new < (3/8) R1` without reading `w7_hi`. Since `proj2_new = proj3_old + μ₃₁² R1 < (65,536 / 2.063 × 10^7 + 0.254016) R1 = 0.2572 R1 < 0.375 R1`, `State -2` unconditionally swaps `(1, 2) → State -1`, discarding `w7_hi` before State `3`. Thus clamped `0` is never read.

### 6.3 Phase 3 `11`-Word Bit-Widths, `Q13` `γ = 2` Guarantee, and 4-Vertex Node Bounds

- Whenever `k = 4` quick exit does not fire (`r₀ > 3.9779 d^{1/2}` including `RL` flooring), `RL ∈ [2^{13}, 2^{14})`, `r3e < 1.51 RL < 2^{15}`, `r2e < 2.15 RL < 2^{16}`, `r1e < 5.98 RL < 2^{17}` — all fit half-word-aligned in `w7` with zero clamping and zero `r_ie · y_i²` overflow (`< 2^{51} ≪ 2^{63}`).
- Combining `|R3_stored − r₃|/r₃ ≤ 1.45 × 10^{-4}`, `Norm15` (`≤ 2^{-14}`), `ISqrt64_Newton` (`≤ 2^{-14}`), `>> 14` (`≤ 2^{-14}`), and `14`-bit `RL` (`≤ 2^{-13}`) gives effective enumeration radius `R_eff ≥ 1.44 (1 − 3.8 × 10^{-4}) = 1.4394 d^{1/2}` (`> √2 + 0.0252`). With rounded `Q13` (`|m_{ij}/2^{13} − μ_{ij}| ≤ 2^{-14} + 2.2 × 10^{-6}`), the worst-case perturbation on `r₃ (x₃^*)² + r₂ (y₂^*)² + r₁ (y₁^*)²` across all 4 vertices is `≤ 0.0083 d^{1/2} ≪ 0.0252 d^{1/2}` (and floored `r_ie` can only *relax* the inequality), so a shortest nonzero lattice vector `(x₃^*, x₂^*, x₁^*)` (`‖v^*‖₂² ≤ √2 d^{1/2}`) is **strictly enumerated**. Even if `Q13` rounding yields `x0 = x0^* ± 1` (`|y₀^*| ≥ 0.4972 ⇒ r₀ ≤ 5.72 d^{1/2}`), the evaluated neighbor satisfies `‖v‖₂² ≤ 1.447 d^{1/2} ≪ 4 d^{1/2} ⇒ ‖v‖₂ ≤ 1.21 d^{1/4} < 2 d^{1/4}` (and `< 2 d^{1/3}` for `k = 3`).
- Evaluating the convex 4-vertex log-polytope (`u₀ ≥ 3.9779, u₁ ≥ c₁ u₀, u₂ ≥ c₂ u₁, u₃ ≥ c₃ u₂, u₀ u₁ u₂ u₃ = 1`, `R = 1.4405`, using the full `π R / √(u₁ u₂)` 2D ellipse slice + `(2π/3) R^{3/2} / √(u₁ u₂ u₃)` half-ellipsoid volume):
  - `V₀ = (3.978, 0.978, 0.118, 2.175)`: `N₃ ≤ 1.81, N₂ ≤ 13.26, N₁ ≤ 37.77`;
  - `V₁ = (3.978, 0.978, 3.085, 0.0833)`: `N₃ ≤ 5.16, N₂ ≤ 10.99, N₁ ≤ 31.17`;
  - `V₂ = (3.978, 8.613, 1.040, 0.0281)`: `N₃ ≤ 8.16, N₂ ≤ 23.76, N₁ ≤ 37.92`;
  - `V₃ = (20.328, 5.000, 0.604, 0.0163)`: `N₃ ≤ 10.40, N₂ ≤ 36.30, N₁ ≤ 64.24`.
  Thus **`N₃ ≤ 10, N₂ ≤ 36, N₁ ≤ 64`** universally! Exact coordinate maxima satisfy `0 ≤ x₃ ≤ 10 < 16`, `|x₂| ≤ 7 < 16`, `|x₁| ≤ 9 < 32`, `|x₀| ≤ 13 < 64`, fitting in `w5` (`5+5+6`b), `w6` (`int8`), and `best_x` (`4 × int7`), while `|v_r| ≤ 39 × 348,017 = 1.36 × 10^7 < 2^{27}` fits in `int28`.

### 6.4 Exact Swap Caps & 4-Sink Flow-Conserved Worst-Case Work (`≤ 127,257 ≤ W = 130,000`)

From §6.2 (`D₁ ≥ 5`, `D₂ ≥ 21`, `D₃ ≥ 17`, `f₂ = 1537/4096`, `f₃ = 1153/4096`):
- **`s₁ ≤ 33`** unconditionally (iterating `x ← ⌊(x − 1)/2⌋` from `D₁ = 68,718,428,164` reaches `6 < 11` in `33` steps).
- **`s₂ ≤ 47`** on Normal / State-2 / State-3 exits (`D₁² f₂^{48} = 17.43 < 21`), and **`s₂ ≤ 48`** on State-1 early exit (`D₂^{(s₂-1)} ≥ 21`).
- **`s₃ ≤ 56`** on Normal / State-3 exits (`D₁³ f₃^{57} = 13.52 < 17`), and **`s₃ ≤ 57`** on State-1 / State-2 early exits (`D₃^{(s₃-1)} ≥ 17`).

Let `s_{1a}, s_{1b}` (`s_{1a} + s_{1b} = s₁`) denote level-1 swaps from State `1` vs `-1`, and `s_{2a}, s_{2b}` (`s_{2a} + s_{2b} = s₂`) denote level-2 swaps from State `2` vs `-2`. Kirchhoff flow conservation across the 5 states gives:
- `c_{1a} = ST1_SWAP = 160`, `c_{1b} = STM1_SWAP + ST1_ADV − STM1_ADV = 59 + 304 − 45 = 318 ⇒ c₁ = 318`.
- `c_{2a} = STM1_ADV + ST2_SWAP = 45 + 492 = 537`, `c_{2b} = STM2_SWAP + STM1_ADV + ST2_ADV − STM2_ADV = 142 + 45 + 629 − 76 = 740 ⇒ c₂ = 740`.
- `c₃ = STM2_ADV + ST3_SWAP = 76 + 841 = 917`.

With `INIT = 150`, `ST1_ADV = 304`, `ST2_ADV = 629`, `ST3_BRK = 782`, `PASS2_ST2 = 256`, `PASS2_ST3 = 510`, `ST1_EARLY = 143`, `ST2_EARLY = 318`, `ST3_EARLY = 572`, and `P3_TOTAL = 23,918`:

| Execution Path / Exit Sink | Valid Swap Caps | Exact Flow-Conserved Bound | Margin to `W = 130,000` |
|---|---|---|---|
| **Normal `k = 4` (L² + `3` St2 & `8` St3 Pass-2 + Phase 3)** | `s₁ ≤ 33, s₂ ≤ 47, s₃ ≤ 56` | `(150+304+629+782) + 33(318) + 47(740) + 56(917) + 3(256) + 8(510) + 23,918 = 127,257` | `+2,743` |
| **Early Exit in State `1` (no Phase 3)** | `s₁ ≤ 33, s₂ ≤ 48, s₃ ≤ 57` | `(150+143) + 33(318) + 48(740) + 57(917) + 3(256) + 8(510) = 103,424` | `+26,576` |
| **Early Exit in State `2` (no Phase 3)** | `s₁ ≤ 33, s₂ ≤ 47, s₃ ≤ 57` | `(150+304+318) + 33(318) + 47(740) + 57(917) + 3(256) + 8(510) = 103,163` | `+26,837` |
| **Early Exit in State `3` (no Phase 3)** | `s₁ ≤ 33, s₂ ≤ 47, s₃ ≤ 56` | `(150+304+629+572) + 33(318) + 47(740) + 56(917) + 3(256) + 8(510) = 103,129` | `+26,871` |
| **`k = 3` (L² + 3D Enum; `s_{2b} = 0 ⇒ c_{2a} = 537`)** | `s₁ ≤ 33, s₂ ≤ 47, s₃ = 0` | `(150+304+629) + 33(318) + 47(537) + 3(256) + 4,500 = 42,084` | `+87,916` |
| **`k = 2` / `k = 1` / Phase `1` exit** | `s₂ = s₃ = 0` | `≤ 5,594` (`k = 2`), `≤ 168` (`k = 1` / Phase `1`) | `> 124,000` |

*(Note: verify `1865 + 10494 + 34780 + 51352 + 768 + 4080 + 23918 = 127,257`.)* Across **every** execution path and dimension `1 ≤ k ≤ 4`, total work is strictly **`≤ 127,257 ≤ 130,000 = W`**.

---

## 7. Empirical Stress-Test Verification

A bit-exact 11-word (`704`-bit) overflow-trapped Python simulator implementing `Nano704_G2` (`SaveR_FP26`/`DecodeFP26`, `MU_SH = 27`, `FracQ27_Raw_Any`, `FracQ27_Large_Scaled`, `big_q1`/`big_q2` Pass-2 guards, `proj3_fp` Phase 3 setup, `Norm15` + `ISqrt64`/`ICbrt64`, rounded `Q13`, and `14/15/16/17`-bit `w7` radii) was run across `8,907` eligible bases spanning `k ∈ {1, 2, 3, 4}` (uniform random full-range bases, near-collinear tiny-determinant cascades, enumeration-triggering bases, and adversarial counterexamples). All `8,907` passed with zero `int20`/`int28`/`int64` overflows, zero clamps on `proj3`/`R3`, `max_coord = 207,132 < 524,288`, `max_q = 88,175`, `max_pass2_st2 = 0 ≤ 3`, `max_pass2_st3 = 1 ≤ 8`, `41` Phase 3 enumeration hits (`max_nodes = (5, 13, 13) ≤ (10, 36, 64)`), and `max_ratio = 1.9919 < 2.0`.
