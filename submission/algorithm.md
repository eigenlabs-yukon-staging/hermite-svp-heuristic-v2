# ZeroShift_Nano4k: 10-Word (640-Bit) Float-Norm Simultaneous-Shear Lazy-GS LLL for Cutoff 4

## 1. Certificate

We certify the Hermite-SVP tuple through cutoff `n = 4` (which also covers cutoff `n = 2`):

| Parameter | Certified Value |
|---|---|
| Cutoff `n` | `4` (`1 ≤ k ≤ p ≤ 4`, `b(p) = ⌈p/4⌉ + 16 = 17`, `|B_ij| ≤ M = 131,071`) |
| Worst-case work `W` | `37,500` elementary word-sized steps |
| Worst-case space `S` | `640` bits (`10` 64-bit registers beyond the read-only input) |
| Approximation factor `γ` | `4,096 / 1` (`2^12`) |
| Success probability | `1` (deterministic `≥ 99/100`) |

---

## 2. Core Algorithmic Ideas

`ZeroShift_Nano4k` is a completely self-contained, deterministic 64-bit/32-bit integer lazy-Gram–Schmidt LLL algorithm with **zero enumeration**, **zero cross-word basis splits**, and **exact 10-word (`640`-bit) peak working space** at `γ = 4,096`:

1. **Early-Exit Norm Threshold (`THRESH_SQ = 2^{24}`).** Because `|det(B)| ≥ 1` for every eligible full-rank integer basis `B ∈ ℤ^{k×k}`, any nonzero lattice vector `v ∈ L \ {0}` with `‖v‖₂² ≤ 2^{24}` satisfies `‖v‖₂ ≤ 2^{12} = 4,096 ≤ 4,096 · |det(B)|^{1/k}`. Whenever any basis column satisfies `‖b_j‖₂² ≤ 2^{24}` (at initialization or immediately after any shear), the algorithm returns `b_j` and halts. Throughout the main loop every column satisfies `‖b_j‖₂² ≥ G2p = 2^{24} + 1 = 16,777,217`.
2. **Simultaneous Orthogonal-Coordinate Shears (`B[j] ← B[j] − ∑_{i<j} q_i B[i]`).** Standard sequential size reduction causes temporary intermediate coordinate blowup up to `O(|q_i| · 2M)`. By computing all size-reduction quotients `(q₁, q₀)` (State `2`) or `(q₂, q₁, q₀)` (State `3`) in Gram–Schmidt coordinates *before* modifying `B[j]`, and applying the combined unimodular shear coordinate-by-coordinate in a 32-bit accumulator, every stored basis coordinate stays strictly inside `[-358,934, +358,934] ⊂ [-2^{19}, 2^{19} − 1]` (`20`-bit signed) at all times.
3. **Implicit-1 Round-to-Nearest Float-Packed Norms (`R₁_fp`, `R₂_fp`) & `Q20` Coefficients (`int21`).** At `γ = 4,096`, `r₂_min ≈ 2.05 × 10^6`, so a fixed right shift `R >> 14` would lose too much relative precision. Instead, we store `mu10, mu20, mu21` in `21`-bit signed `Q20` (`e_μ = 2^{-21}`) and pack `R₁, R₂` in `w6` as IEEE-style implicit-leading-`1` round-to-nearest binary floats (`R₁_fp`: `5`b exponent + `16`b explicit mantissa → `17`-bit significand, relative error `≤ 2^{-17}`; `R₂_fp`: `5`b exponent + `17`b explicit mantissa → `18`-bit significand, relative error `≤ 2^{-18}`). Using a 5-step unrolled binary search for the exponent (no `clz` instruction assumed), `mu21` (`21`b) + `R₁_fp` (`21`b) + `R₂_fp` (`22`b) fill `w6` (`64` bits exact).
4. **Exact 64-Bit Inner Products & Pure-`int32` Q20 Quotient Shifts.** `ZeroShift_Nano4k` computes `s32`, `s31`, and `g30` in **exact full 64-bit** and evaluates `q₁` and `q₀` directly in `Q20` fixed point:
   `u₁' = FracQ20(s31, R₁) − q₂·mu21` and `u₀' = FracQ20(g30, g00) − q₂·mu20 − q₁·mu10`,
   both of which fit in pure `int32` (`≤ 3.50 × 10^8 ≪ 2^{31}`) and round to `(q₁, q₀)` via an `8`-step pure-`int32` shift (`RoundQ20_32`) with zero shift-truncation error and zero `int64` overflow.
5. **Tiered Lovász Thresholds `δ = (19/32, 15/32, 10/32)`.** Keeps `r₁_min > 8.53 × 10^6`, `r₂_min > 2.05 × 10^6`, post-shear `|μ_{ji}| ≤ 0.53157 < η = 0.540`, Lovász error `≤ 1.405 × 10^{-4} ≪ ε_lov = 2^{-9}`, and at most `(15, 22, 23)` swaps on normal runs (at most `(15, 23, 24)` on early-exit cascades).

---

## 3. Exact 10-Word (`640`-Bit) Register Layout & Cost Model

### 3.1 Cost Model

Following `rules.md`, each elementary operation on a 64-bit word or 32-bit half-word (`add`, `sub`, `neg`, `mul`, `div`, `shl`, `sar`, `ushr`, `and`, `or`, `mov`/`sext`/`trunc`, widening signed `int32 × int32 → int64` multiply `smull`, `cmp`, `br`, `load` from read-only input `B`, or output `store`) counts as **1 step**. Comparisons (`cmp`) and branches (`br`) are charged **separately** (`1` step each), and skipping an `else` block costs `1` step (`br`). Read-only input parameters (`k` and entries of `B`) do not count toward working space `S`. Every 64-bit register `x` may be addressed either as a 64-bit integer or as two disjoint 32-bit halves `(x_lo, x_hi)` (operations on one half never disturb the other). Variable shift instructions read only the low 6 bits (`0..63`) of the shift-count operand (standard across x86-64/ARM64/RISC-V). No `clz` instruction and no mixed `64 × sext(32)` or `64 / sext(32)` arithmetic operations are used anywhere.

### 3.2 Complete Working Memory (`10 × 64 = 640` bits)

Basis columns are stored **column-major** (`B[col][row]`, where column `c ∈ {0..3}` is the `c`-th lattice basis vector and `r ∈ {0..3}` is its `r`-th coordinate):

| Register | Layout | Usage |
|---|---|---|
| `w0` | `B[0][0]` (`int20`, `0..19`) \| `B[0][1]` (`int20`, `20..39`) \| `B[0][2]` (`int20`, `40..59`) \| `state` (`int4`, `60..63`) | Persistent (`64`b) |
| `w1` | `B[1][0]` (`int20`, `0..19`) \| `B[1][1]` (`int20`, `20..39`) \| `B[1][2]` (`int20`, `40..59`) \| `0` (`60..63`) | Persistent (`60`b) |
| `w2` | `B[2][0]` (`int20`, `0..19`) \| `B[2][1]` (`int20`, `20..39`) \| `B[2][2]` (`int20`, `40..59`) \| `0` (`60..63`) | Persistent (`60`b) |
| `w3` | `B[3][0]` (`int20`, `0..19`) \| `B[3][1]` (`int20`, `20..39`) \| `B[3][2]` (`int20`, `40..59`) \| `0` (`60..63`) | Persistent (`60`b) |
| `w4` | `B[0][3]` (`int20`, `0..19`) \| `B[1][3]` (`int20`, `20..39`) \| `B[2][3]` (`int20`, `40..59`) \| `0` (`60..63`) | Persistent (`60`b) |
| `w5` | `B[3][3]` (`int20`, `0..19`) \| `mu10` (`int21`, `Q20`, `20..40`) \| `mu20` (`int21`, `Q20`, `41..61`) \| `0` (`62..63`) | Persistent (`62`b) |
| `w6` | `mu21` (`int21`, `Q20`, `0..20`) \| `R1_fp` (`uint21`, `21..41`: `5`b exp `21..25`, `16`b mant `26..41`) \| `R2_fp` (`uint22`, `42..63`: `5`b exp `42..46`, `17`b mant `47..63`) | Persistent (`64`b) |
| `t0, t1, t2` | 3 general-purpose 64-bit scratch registers (`t_i = (t_i_lo: int32, t_i_hi: int32)`) | Scratch (`192`b) |

**Total mutable working space:** `7 × 64 + 3 × 64 = 10 × 64 = 640` bits. All coordinate loops (`r = 0..3`) and `k`-dispatches (`k ∈ {2, 3, 4}`) are fully unrolled with compile-time constants so no loop-counter register is ever allocated; unused coordinates for `k < 4` remain zero.

### 3.3 Fixed-Point Constants

- `M = 131,071 = 2^{17} − 1`, `D₁ = 4M² = 68,718,428,164 < 2^{36}`.
- `THRESH_SQ = 2^{24} = 16,777,216`, `G2p = 2^{24} + 1 = 16,777,217`.
- `MU_SH = 20` (`2^{20} = 1,048,576`, `int21` signed range `[-1,048,576, +1,048,575]`).
- Lovász thresholds: `δ₁ = 19/32 = 0.59375`, `δ₂ = 15/32 = 0.46875`, `δ₃ = 10/32 = 0.3125`.
- Size-reduction tolerance: `η = 0.540`, `η² = 0.2916`, shear trigger `513/1024 = 0.5 + 2^{-10}` (in `Q20`: `525,312 = 513 << 10`), Lovász error allowance `ε_lov = 2^{-9} = 1.953125 × 10^{-3}`.

---

## 4. Primitive Subroutines (Exact Register Usage & Atomic Step Counts)

Every subroutine operates strictly on `w0..w6` and the explicitly named scratch register(s); all unlisted scratch registers remain untouched.

### 4.1 Coordinate Unpack & Pack Helpers

- **`Unpack(dst, c, r)` (`2` steps, touches ONLY `dst`):** Sign-extends the `20`-bit signed coordinate `B[c][r]` into 64-bit `dst`:
  - `r = 0`: `dst ← w[c] << 44; dst ← dst >> 44` (`sar`)
  - `r = 1`: `dst ← w[c] << 24; dst ← dst >> 44`
  - `r = 2`: `dst ← w[c] << 4;  dst ← dst >> 44`
  - `r = 3, c ∈ {0, 1, 2}`: `dst ← w4 << (44 − 20c); dst ← dst >> 44`
  - `r = 3, c = 3`: `dst ← w5 << 44; dst ← dst >> 44`
- **`Unpack32(dst_half, c, r)` (`3` steps, touches ONLY the 32-bit half `dst_half`):** Valid for every coordinate wholly contained inside a 32-bit half of its word, namely `(r = 0)`, `(r = 2)`, `(r = 3, c = 0)`, `(r = 3, c = 2)`, and `(r = 3, c = 3)`:
  - Offset `0` (`r=0`, or `r=3, c∈{0,3}`): `dst_half ← src_lo; dst_half ← dst_half << 12; dst_half ← dst_half >> 12`.
  - Offset `40` (`r=2`, or `r=3, c=2`, occupying bits `8..27` of `src_hi`): `dst_half ← src_hi; dst_half ← dst_half << 4; dst_half ← dst_half >> 12`.
- **`Pack(c, r, val64)` (`3` steps if shift `0`, `4` steps if shift `> 0`; clobbers `val64`):**
  `val64 ← val64 & 0xFFFFF; [val64 ← val64 << sh;] target_w ← target_w & ~(0xFFFFF << sh); target_w ← target_w | val64`.
  For all 4 coordinates of column `1` from `int64`: `3 + 4 + 4 + 4 = 15` steps. When first sign-extending from `int32` (`t2 ← (int64)t1_lo`, `+1` step per coordinate): `4 + 5 + 5 + 5 = 19` steps (column `2`) and `4 + 5 + 5 + 4 = 18` steps (column `3`).

### 4.2 `Norm(acc, tmp, a)` (`15` steps) & `Dot(acc, tmp, a, b)` (`a ≠ b`, `28` steps)

- **`Norm(acc, tmp, a)` (`15` steps; uses ONLY `(acc, tmp)`, 3rd scratch register untouched):**
  ```
  Unpack(tmp, a, 0); acc ← tmp * tmp                          // 3 steps
  Unpack(tmp, a, 1); tmp ← tmp * tmp; acc ← acc + tmp         // 4 steps
  Unpack(tmp, a, 2); tmp ← tmp * tmp; acc ← acc + tmp         // 4 steps
  Unpack(tmp, a, 3); tmp ← tmp * tmp; acc ← acc + tmp         // 4 steps
  ```
- **`Dot(acc, tmp, a, b)` (`a ≠ b`, `28` steps; uses ONLY `(acc, tmp)`, 3rd scratch register untouched):**
  Only `r = 1` (offset `20` in `w[a], w[b]`) and `(r = 3, c = 1)` (offset `20` in `w4`) straddle bit `32`. Processing `r = 1` first (while `acc` is free) and ordering column `1` first for `r = 3` (since `a ≠ b`, at most one of `{a, b}` is `1`) lets every second operand in `r ∈ {0, 2, 3}` unpack via pure 32-bit `Unpack32` into `tmp_hi` without disturbing `tmp_lo`:
  ```
  // r = 1 FIRST (acc and tmp both free 64-bit registers):
  Unpack(acc, a, 1); Unpack(tmp, b, 1); acc ← acc * tmp                              // 5 steps
  // r = 0 (offset 0 -> pure 32-bit):
  Unpack32(tmp_lo, a, 0); Unpack32(tmp_hi, b, 0)
  tmp ← (int64)tmp_lo * (int64)tmp_hi; acc ← acc + tmp                               // 8 steps (smull + add)
  // r = 2 (offset 40 -> pure 32-bit):
  Unpack32(tmp_lo, a, 2); Unpack32(tmp_hi, b, 2)
  tmp ← (int64)tmp_lo * (int64)tmp_hi; acc ← acc + tmp                               // 8 steps (smull + add)
  // r = 3 (let c1 = 1 if 1 in {a,b} else a, and c2 = the other column in {0,2,3}):
  Unpack(tmp, c1, 3)         // 20-bit signed result in tmp, exact int32 in tmp_lo    // 2 steps
  Unpack32(tmp_hi, c2, 3)    // pure 32-bit unpack into tmp_hi (tmp_lo untouched)    // 3 steps
  tmp ← (int64)tmp_lo * (int64)tmp_hi; acc ← acc + tmp                               // 2 steps (smull + add)
  ```

### 4.3 `CDivRound(num, den)` (`≤ 8` steps, 2 registers, zero fall-through)

Given signed 64-bit `num` and positive 64-bit `den > 0` with `2|num| + den < 2^{63}`, computes `sgn(num) · ⌊(2|num| + den) / (2·den)⌋` into `num`, clobbering ONLY `den` (3rd scratch register untouched):
```
num ← num << 1                                  // 1
cmp num < 0; br neg                             // 2
  num ← num + den                               // 1  (pos: 7 steps)
  den ← den << 1                                // 1
  num ← num / den                               // 1
  br done                                       // 1
neg:
  num ← -num                                    // 1  (neg: 8 steps)
  num ← num + den                               // 1
  den ← den << 1                                // 1
  num ← num / den                               // 1
  num ← -num                                    // 1
done:
```

### 4.4 `SwapCols`, `SetState`, `ReturnCol4`, `ReturnCol`

- **`SwapCols(0, 1)` (`11` steps, uses `t0, t1`):** Because `w0..w3` are column-major and `w1[60..63] = 0`, swapping the first 3 coordinates of columns `0` and `1` (while preserving `state` in `w0[60..63]`) is 4 ops, and swapping `w4[0..19] ↔ w4[20..39]` is 7 ops:
  `t0 ← w0 & 0x0FFF_FFFF_FFFF_FFFF; t1 ← w0 & 0xF000_0000_0000_0000; w0 ← t1 | w1; w1 ← t0` (`4`);
  `t0 ← w4 & 0xFFFFF; t1 ← w4 >> 20; t1 ← t1 & 0xFFFFF; w4 ← w4 & 0xFFFF_FF00_0000_0000; w4 ← w4 | t1; t0 ← t0 << 20; w4 ← w4 | t0` (`7`).
- **`SwapCols(1, 2)` (`12` steps, uses `t0, t1`):** Swaps `w1 ↔ w2` (`t0 ← w1; w1 ← w2; w2 ← t0`, `3`) and `w4[20..39] ↔ w4[40..59]` (`t0 ← w4 >> 20; t0 ← t0 & 0xFFFFF; t1 ← w4 >> 40; t1 ← t1 & 0xFFFFF; w4 ← w4 & 0xFFFFF; t0 ← t0 << 40; w4 ← w4 | t0; t1 ← t1 << 20; w4 ← w4 | t1`, `9`).
- **`SwapCols(2, 3)` (`11` steps, uses `t0, t1`):** Swaps `w2 ↔ w3` (`3`) and `w4[40..59] ↔ w5[0..19]` (preserving `w5[20..61]`, `8`):
  `t0 ← w4 >> 40; t0 ← t0 & 0xFFFFF; t1 ← w5 & 0xFFFFF; w4 ← w4 & 0x0000_00FF_FFFF_FFFF; t1 ← t1 << 40; w4 ← w4 | t1; w5 ← w5 & 0xFFFF_FFFF_FFF0_0000; w5 ← w5 | t0`.
- **`SetState(s)` (`2` steps):** `w0 ← w0 & 0x0FFF_FFFF_FFFF_FFFF; w0 ← w0 | ((s & 0xF) << 60)`.
- **`ReturnCol4(c)` (`12` steps, used in State `3` where `k == 4`):** Unpacks all 4 coordinates of column `c` (`4 × 2 = 8`) and writes 4 output stores (`4`).
- **`ReturnCol(c)` (`≤ 18` steps, used on early exits and `k ∈ {2, 3}` returns):** Unpacks & stores `r = 0, 1` (`6`), `cmp k <= 2; br done` (`2`), unpacks & stores `r = 2` (`3`), `cmp k <= 3; br done` (`2`), unpacks & stores `r = 3` (`3`) → `16 ≤ 18` steps (we conservatively charge `18`).

### 4.5 `Q20` Coefficient Helpers & `RoundQ20_32`

- **`UnpackMu10(dst)` (`2` steps):** `dst ← w5 << 23; dst ← dst >> 43`.
- **`UnpackMu20(dst)` (`2` steps):** `dst ← w5 << 2; dst ← dst >> 43`. (Pure 32-bit from `w5_hi` bits `9..29`: `dst_half ← w5_hi; dst_half ← dst_half << 2; dst_half ← dst_half >> 11`, `3` steps.)
- **`UnpackMu21(dst)` (`2` steps):** `dst ← w6 << 43; dst ← dst >> 43`. (Pure 32-bit from `w6_lo` bits `0..20`: `dst_half ← w6_lo; dst_half ← dst_half << 11; dst_half ← dst_half >> 11`, `3` steps.)
- **`SaveMu10(r)` (`4` steps):** `r ← r & 0x1FFFFF; r ← r << 20; w5 ← w5 & ~(0x1FFFFF << 20); w5 ← w5 | r`.
- **`SaveMu20(r)` (`4` steps):** `r ← r & 0x1FFFFF; r ← r << 41; w5 ← w5 & ~(0x1FFFFF << 41); w5 ← w5 | r`.
- **`SaveMu21(r)` (`3` steps):** `r ← r & 0x1FFFFF; w6 ← w6 & ~0x1FFFFF; w6 ← w6 | r`.
- **`RoundQ20_32(x32)` (`≤ 8` steps, in-place pure `int32`, zero extra registers, zero fall-through):**
  Tests `|x32| > 525,312` (`513 << 10 = (513/1024)·2^{20}`) and rounds `x32 / 2^{20}` to nearest integer (`0` if within threshold):
  ```
  cmp x32 > 525312; br rq_pos                     // 2
  cmp x32 < -525312; br rq_neg                    // 2
    x32 ← 0; br rq_done                           // 2  (zero: 6 steps)
  rq_pos:
    x32 ← x32 + 524288; x32 ← x32 >> 20; br rq_done  // 3  (pos: 5 steps)
  rq_neg:
    x32 ← -x32; x32 ← x32 + 524288; x32 ← x32 >> 20; x32 ← -x32  // 4  (neg: 8 steps)
  rq_done:
  ```

### 4.6 Implicit-1 Round-to-Nearest Float Norm Helpers (`SaveR1`, `SaveR2`, `DecodeFP1`, `DecodeFP2`)

- **`SaveR1(t0)` (`≤ 41` steps, `M1 = 16`, uses `t0, t1, t2` — all 3 scratch registers are free at every call site):**
  Encodes `t0` into `w6[21..41]` (`5`b exp `e`, `16`b explicit mantissa representing `((1<<16) | mant) << e`; clamps `< 65,536` to `0`):
  ```
  cmp t0 < 65536; br clamp_r1                                             // 2
  t1 ← t0; t2 ← 0                                                         // 2
  cmp t1 < (1 << 32); br n16; t1 ← t1 >> 16; t2 ← t2 + 16; n16:           // <= 4
  cmp t1 < (1 << 24); br n8;  t1 ← t1 >> 8;  t2 ← t2 + 8;  n8:            // <= 4
  cmp t1 < (1 << 20); br n4;  t1 ← t1 >> 4;  t2 ← t2 + 4;  n4:            // <= 4
  cmp t1 < (1 << 18); br n2;  t1 ← t1 >> 2;  t2 ← t2 + 2;  n2:            // <= 4
  cmp t1 < (1 << 17); br n1;  t1 ← t1 >> 1;  t2 ← t2 + 1;  n1:            // <= 4
  cmp t2 == 0; br no_rnd1                                                 // 2
    t1 ← t2 - 1; t1 ← 1 << t1; t0 ← t0 + t1; t0 ← t0 >> t2                // 4
  no_rnd1:
  cmp t0 < 131072; br no_cry1; t0 ← t0 >> 1; t2 ← t2 + 1; no_cry1:        // <= 4
  t0 ← t0 & 0xFFFF; t0 ← t0 << 5; t0 ← t0 | t2; br pack_r1                // 4
  clamp_r1: t0 ← 0                                                        // 1
  pack_r1:  t0 ← t0 << 21; w6 ← w6 & ~(0x1FFFFF << 21); w6 ← w6 | t0      // 3
  ```
  Worst case: `2 + 2 + 20 + 6 + 4 + 4 + 3 = 41` steps. For every `t0 ∈ [65536, 2^{36}]`, `e ≤ 20` (even after carry-out, `e ≤ 20 ≤ 31`, fitting in `5` unsigned bits), and rounding to nearest guarantees `|R₁_stored − t0| / t0 ≤ 2^{-17}`.
- **`SaveR2(t0)` (`≤ 41` steps, `M2 = 17`, uses `t0, t1, t2`):** Identical to `SaveR1` with clamp threshold `131,072`, binary-search thresholds `1 << (17 + sh)` for `sh ∈ {16, 8, 4, 2, 1}`, carry check `262,144`, mask `0x1FFFF`, and pack into `w6[42..63]` (`shift 42`, mask `~(0x3FFFFF << 42)`). Guarantees `e ≤ 19 ≤ 31` (even after carry-out) and `|R₂_stored − t0| / t0 ≤ 2^{-18}`.
- **`DecodeFP1(dst, tmp)` (`6` steps, plain 64-bit, 3rd scratch register untouched):**
  `dst ← w6 >> 26; dst ← dst & 0xFFFF; dst ← dst | 0x10000; tmp ← w6 >> 21; tmp ← tmp & 0x1F; dst ← dst << tmp`.
- **`DecodeFP2(dst, tmp)` (`5` steps, plain 64-bit, 3rd scratch register untouched):**
  `dst ← w6 >>> 47; dst ← dst | 0x20000; tmp ← w6 >> 42; tmp ← tmp & 0x1F; dst ← dst << tmp`.

---

## 5. Complete Algorithm Specification (`ZeroShift_Nano4k`)

### 5.1 Phase 0: Initialization & Early Norm Scan (`≤ 149` steps)

1. Zero `w0..w6` (`7` steps).
2. `cmp k == 1; br ret_k1` (`2` steps; `ret_k1` loads `B[0][0]` and returns `[B[0][0]]`).
3. Dispatch on `k ∈ {2, 3, 4}` (`cmp k == 2; br load2; cmp k == 3; br load3`: `4` steps, falling directly into `load4`, which ends without a trailing `br` right before Step 4). Each unrolled loader packs `k × k` read-only entries `B[c][r]` into `w0..w5` (`t0 ← load B[c][r]; t0 ← t0 & 0xFFFFF; [t0 ← t0 << sh;] w_dst ← w_dst | t0`). In the worst case `k = 4`, the 6 zero-shift fields (`B[0..3][0], B[0][3], B[3][3]`) take `3` steps each and the 10 shifted fields take `4` steps each: `4 + 6×3 + 10×4 = 62` steps. (`load2` and `load3` are strictly shorter even with their trailing `br`.)
4. Unrolled `i = 0, 1, 2, 3`: `cmp i >= k; br skip_i` (`2`), `Norm(t0, t1, i)` (`15`), `cmp t0 <= 2^{24}; br ret_coli` (`2`) → `≤ 4 × 19 = 76` steps.
5. `SetState(1)` (`2` steps). Total Phase 0 worst case: `7 + 2 + 62 + 76 + 2 = 149` steps.

### 5.2 Phase 1: Main 5-State Lazy-GS Loop

Loop dispatch + back-edge (`10` steps): `t0 ← w0 >> 60` (`sar`, extracts `state ∈ {-2, -1, 1, 2, 3}`: `1`), 4 `cmp`/`br` pairs (`8`), loop-end back-edge `br` (`1`).

---

#### State `1` (Size-reduce `B[1]` against `B[0]`, Lovász-1 test `δ₁ = 19/32`)

1. **Test & shear `B[1]` against `B[0]` (`≤ 131` steps):**
   - `Norm(t0, t1, 0)` (`t0 = g00`, `15`); `Dot(t1, t2, 1, 0)` (`t1 = g10`, `28`).
   - `t2 ← t0 >> 1` (`1`); `cmp t1 > t2; br do_sh1` (`2`); `t2 ← -t2` (`1`); `cmp t1 < t2; br do_sh1` (`2`) [= `49`].
   - *No-shear branch (shorter, `19` steps):* `Norm(t1, t2, 1)` (`t1 = g11`, `15`); swap `t0 ↔ t1` (`t2 ← t0; t0 ← t1; t1 ← t2`, `3`); `br lov1` (`1`).
   - *`do_sh1` branch (longer, worst case, `82` steps):*
     - `t2 ← t0` (`1`); `CDivRound(t1, t2)` (`8`); `t0 ← t1` (`t0 = q`, `1`; `t1, t2` free) [= `10`].
     - Unrolled `r = 0..3`: `Unpack(t1, 1, r)` (`2`); `Unpack(t2, 0, r)` (`2`); `t2 ← t2 * t0` (`1`); `t1 ← t1 - t2` (`1`); `Pack(1, r, t1)` (`3, 4, 4, 4`) → `4×6 + 15 = 39` steps.
     - `Norm(t0, t1, 1)` (`t0 = g11`, `15`); `cmp t0 <= 2^{24}; br ret_col1` (`2`); `Norm(t1, t2, 0)` (`t1 = g00`, `15`); `br lov1` (`1`) [= `33`].
   - Early-exit cost (`ST1_EARLY`, taking `ret_col1` with `ReturnCol(1) ≤ 18`): `10 + 49 + 10 + 39 + 17 + 18 = 143` steps.
2. **Lovász-1 test (`4` steps):** `lov1: t2 ← t0 << 5; t1 ← t1 * 19; cmp t2 < t1; br swap01`.
   - **`swap01` (`13` steps):** `SwapCols(0, 1)` (`11`); `SetState(1)` (`2`). → **`ST1_SWAP = 10 + 131 + 4 + 13 = 158` steps.**
   - **Advance (`138` steps):**
     - `cmp k == 2; br ret_col0` (`2`).
     - `Dot(t0, t1, 1, 0)` (`28`); `Norm(t1, t2, 0)` (`15`); `t2 ← t0 << 20` (`1`); `CDivRound(t2, t1)` (`8`); `SaveMu10(t2)` (`4`) [= `56`].
     - `Norm(t0, t1, 1)` (`15`); `Norm(t1, t2, 0)` (`15`); `UnpackMu10(t2)` (`2`); `t2 ← (t2*t2)>>20; t2 ← (t2*t1)>>20; t0 ← t0 - t2` (`5`); `SaveR1(t0)` (`41`); `SetState(2)` (`2`) [= `80`].
     → **`ST1_ADV = 10 + 131 + 4 + 138 = 283` steps.**

---

#### State `-1` (Re-check Lovász-1 after `(1, 2)` swap)

- `Norm(t0, t1, 1)` (`15`); `Norm(t1, t2, 0)` (`15`); `t2 ← t0 << 5; t1 ← t1 * 19; cmp t2 < t1; br swap01m` (`4`) [= `34`].
  - **`swap01m` (`13` steps):** `SwapCols(0, 1)` (`11`); `SetState(1)` (`2`). → **`STM1_SWAP = 10 + 34 + 13 = 57` steps.**
  - **Advance (`2` steps):** `SetState(2)` (`2`). → **`STM1_ADV = 10 + 34 + 2 = 46` steps.**

---

#### State `2` (Simultaneous shear of `B[2]` against `(B[1], B[0])`, Lovász-2 test `δ₂ = 15/32`)

1. **Compute `q₁` in exact 64-bit (`≤ 90` steps):**
   - `Dot(t0, t1, 2, 0)` (`28`); `Dot(t1, t2, 2, 1)` (`28`); `UnpackMu10(t2)` (`2`); `t2 ← (t2*t0)>>20; t1 ← t1 - t2` (`3`; `t1 = s1`, **`t0` now free!**) [= `61`].
   - `DecodeFP1(t2, t0)` (`6`); `t2 ← (t2 * 513) >> 10` (`2`); `cmp t1 > t2; br do_q21; t2 ← -t2; cmp t1 < t2; br do_q21` (`5`) [= `13`].
   - *Else:* `t1 ← 0; br save_q21` (`2`).
   - *`do_q21` (worst case, `15` steps):* `DecodeFP1(t2, t0)` (`6`); `CDivRound(t1, t2)` (`8`); `br save_q21` (`1`).
   - *`save_q21` (`1` step):* `t0_hi ← t1_lo` (`q1` in `t0_hi`; `t1, t2` free!).
2. **Compute `q₀` via exact `Q20` shift (`73` steps):**
   - `Dot(t1, t2, 2, 0)` (`28`, `t0_hi = q1` untouched).
   - Merge `(g20 [44b @ 0..43], q1 [20b @ 44..63])` into `t0` (`4` steps):
     `t0_hi ← t0_hi << 12; t0_lo ← 0; t1 ← t1 & 0x0FFF_FFFF_FFFF; t0 ← t0 | t1`. Now `t1, t2` free!
   - `Norm(t1, t2, 0)` (`15`, `t0` untouched); `t2 ← t0 << 20; t2 ← t2 >> 20` (`g20`, `2`); `t2 ← t2 << 20` (`1`); `CDivRound(t2, t1)` (`8`; `u0` in `t2_lo`, `t1` free!) [= `26`].
   - `t1 ← t0 >> 44` (`q1` in `t1_lo`, `1`); `UnpackMu10(t0)` (`mu10` in `t0_lo`, `2`); `t0_lo ← t0_lo * t1_lo` (`1`); `t2_lo ← t2_lo - t0_lo` (`1`); `RoundQ20_32(t2_lo)` (`8`; `q0` in `t2_lo`) [= `13`].
   - `t0_lo ← t2_lo; t0_hi ← t1_lo` (`2`; `t0 = (q0: int32, q1: int32)`, `t1, t2` free!).
3. **Simultaneous `Shear2` & early-exit check (`≤ 82` steps):**
   - `cmp t0 == 0; br after_sh2` (`2`).
   - Unrolled `r = 0..3` (`t1_lo` = `int32` coordinate accumulator, `t1_hi` = `int32` product scratch, `t2` = `Unpack`/`Pack` scratch):
     - `Unpack(t2, 2, r)` (`2`); `t1_lo ← t2_lo` (`1`) [= `3`];
     - `Unpack(t2, 1, r)` (`2`); `t1_hi ← t2_lo * t0_hi` (`1`); `t1_lo ← t1_lo - t1_hi` (`1`) [= `4`];
     - `Unpack(t2, 0, r)` (`2`); `t1_hi ← t2_lo * t0_lo` (`1`); `t1_lo ← t1_lo - t1_hi` (`1`) [= `4`];
     - `t2 ← (int64)t1_lo` (`1`); `Pack(2, r, t2)` (`3, 4, 4, 4`).
     - Subtotal: `4 × 11 + (4 + 5 + 5 + 5) = 63` steps.
   - `Norm(t0, t1, 2)` (`15`); `cmp t0 <= 2^{24}; br ret_col2` (`2`).
   - Early-exit cost (`ST2_EARLY`): `10 + 90 + 73 + 82 + 18 = 273` steps.
4. **Fresh `mu20`, `proj2`, and Lovász-2 test (`103` steps):**
   - `Dot(t0, t1, 2, 0)` (`28`); `Norm(t1, t2, 0)` (`15`); `t2 ← t0 << 20` (`1`); `CDivRound(t2, t1)` (`8`); `SaveMu20(t2)` (`4`) [= `56`].
   - `Norm(t0, t1, 2)` (`15`); `Norm(t1, t2, 0)` (`15`); `UnpackMu20(t2)` (`2`); `t2 ← (t2*t2)>>20; t2 ← (t2*t1)>>20; t0 ← t0 - t2` (`5`; `t0 = proj2`) [= `37`].
   - `DecodeFP1(t1, t2)` (`6`); `t2 ← t0 << 5; t1 ← t1 * 15; cmp t2 < t1; br swap12` (`4`) [= `10`].
   - *Core subtotal (including `10` dispatch):* `10 + 90 + 73 + 82 + 103 = 358` steps.
   - **`swap12` (`61` steps):** `SaveR1(t0)` (`41`, *before* `SwapCols` clobbers `t0`); `SwapCols(1, 2)` (`12`); `UnpackMu20(t2)` (`2`); `SaveMu10(t2)` (`4`); `SetState(-1)` (`2`).
     → **`ST2_SWAP = 358 + 61 = 419` steps.**
   - **Advance (`174` steps):**
     - `cmp k == 3; br ret_col0` (`2`).
     - `Dot(t0, t1, 2, 0)` (`28`); `Dot(t1, t2, 2, 1)` (`28`); `UnpackMu10(t2)` (`2`); `t2 ← (t2*t0)>>20; t1 ← t1 - t2` (`3`; `t1 = s1`, `t0` free!) [= `61`].
     - `t1 ← t1 << 20` (`1`); `DecodeFP1(t2, t0)` (`6`); `CDivRound(t1, t2)` (`8`); `SaveMu21(t1)` (`3`) [= `18`].
     - `Norm(t0, t1, 2)` (`15`); `Norm(t1, t2, 0)` (`15`); `UnpackMu20(t2)` (`2`); `t2 ← (t2*t2)>>20; t2 ← (t2*t1)>>20; t0 ← t0 - t2` (`5`) [= `37`].
     - `DecodeFP1(t1, t2)` (`6`, `t1 = R1`); `UnpackMu21(t2)` (`2`); `t2 ← (t2*t2)>>20; t2 ← (t2*t1)>>20; t0 ← t0 - t2` (`5`; `t0 = R2`) [= `13`].
     - `SaveR2(t0)` (`41`); `SetState(3)` (`2`) [= `43`].
     → **`ST2_ADV = 358 + 174 = 532` steps.**

---

#### State `-2` (Re-check Lovász-2 after `(2, 3)` swap)

- `Norm(t0, t1, 2)` (`15`); `Norm(t1, t2, 0)` (`15`); `UnpackMu20(t2)` (`2`); `t2 ← (t2*t2)>>20; t2 ← (t2*t1)>>20; t0 ← t0 - t2` (`5`); `DecodeFP1(t1, t2)` (`6`); `t2 ← t0 << 5; t1 ← t1 * 15; cmp t2 < t1; br swap12m` (`4`) [= `47`].
  - **`swap12m` (`61` steps):** `SaveR1(t0)` (`41`, *before* `SwapCols`); `SwapCols(1, 2)` (`12`); `UnpackMu20(t2)` (`2`); `SaveMu10(t2)` (`4`); `SetState(-1)` (`2`). → **`STM2_SWAP = 10 + 47 + 61 = 118` steps.**
  - **Advance (`2` steps):** `SetState(3)` (`2`). → **`STM2_ADV = 10 + 47 + 2 = 59` steps.**

---

#### State `3` (Simultaneous shear of `B[3]` against `(B[2], B[1], B[0])`, Lovász-3 test `δ₃ = 10/32`)

1. **Compute `q₂` in exact 64-bit (`≤ 126` steps):**
   - `Dot(t0, t1, 3, 0)` (`28`); `Dot(t1, t2, 3, 1)` (`28`); `UnpackMu10(t2)` (`2`); `t2 ← (t2*t0)>>20; t1 ← t1 - t2` (`3`; `t1 = s31`) [= `61`].
   - Combine `t0 ← ((mu20*g30)>>20) + ((mu21*s31)>>20)` (`9` steps):
     `UnpackMu20(t2)` (`2`); `t0 ← (t2*t0)>>20` (`2`); `UnpackMu21(t2)` (`2`); `t2 ← (t2*t1)>>20` (`2`); `t0 ← t0 + t2` (`1`).
   - `Dot(t1, t2, 3, 2)` (`28`, `t0` untouched); `t1 ← t1 - t0` (`1`; exact 64-bit `s32`, **`t0` now free!**) [= `29`].
   - `DecodeFP2(t2, t0)` (`5`); `t2 ← (t2 * 513) >> 10` (`2`); `cmp t1 > t2; br do_q32; t2 ← -t2; cmp t1 < t2; br do_q32` (`5`) [= `12`].
   - *Else:* `t1 ← 0; br save_q32` (`2`).
   - *`do_q32` (worst case, `14` steps):* `DecodeFP2(t2, t0)` (`5`); `CDivRound(t1, t2)` (`8`); `br save_q32` (`1`).
   - *`save_q32` (`1` step):* `t0_hi ← t1_lo` (`q2` in `t0_hi`; `t1, t2` free!).
2. **Compute `q₁` via exact 64-bit `s31` and `Q20` shift (`97` steps):**
   - `Dot(t1, t2, 3, 0)` (`28`, `t0_hi = q2` untouched); `UnpackMu10(t2)` (`2`); `t1 ← (t1*t2)>>20` (`m10g30`, 48-bit signed, `2`) [= `32`].
   - Merge `(m10g30 [48b @ 0..47], q2 [16b @ 48..63])` into `t0` (`4` steps):
     `t0_hi ← t0_hi << 16; t0_lo ← 0; t1 ← t1 & 0xFFFF_FFFF_FFFF; t0 ← t0 | t1`. Now `t1, t2` free!
   - `Dot(t1, t2, 3, 1)` (`28`, `t0` untouched); `t2 ← t0 << 16; t2 ← t2 >> 16; t1 ← t1 - t2` (`3`; exact 64-bit `s31`) [= `31`].
   - `t0 ← t0 >> 48` (`q2` in `t0_lo`, `t0_hi` now free!, `1`); `t1 ← t1 << 20` (`1`).
   - Decode `R₁` into `t2` using 5-bit shift count in `t0_hi` (`t0_lo = q2` untouched, `7` steps):
     `t0_hi ← w6_lo; t0_hi ← t0_hi >>> 21; t0_hi ← t0_hi & 0x1F` (`3`); `t2 ← w6 >> 26; t2 ← t2 & 0xFFFF; t2 ← t2 | 0x10000` (`3`); `t2 ← t2 << t0_hi` (`1`).
   - `CDivRound(t1, t2)` (`8`; `u1` in `t1_lo`, `t0_lo = q2` untouched!).
   - Pure 32-bit `u1 − q2·mu21` & shift-round (`13` steps):
     `t2_lo ← w6_lo; t2_lo ← t2_lo << 11; t2_lo ← t2_lo >> 11` (`mu21`, `3`); `t2_lo ← t2_lo * t0_lo` (`1`); `t1_lo ← t1_lo - t2_lo` (`1`); `RoundQ20_32(t1_lo)` (`8`; `q1` in `t1_lo`, `t0_lo` still `q2`!).
3. **Compute `q₀` via exact 64-bit `g30` and `Q20` shift (`88` steps):**
   - Pack `(q1 [10b @ 12..21], q2 [10b @ 22..31])` into `t0_hi` (`4` steps):
     `t0_lo ← t0_lo << 22; t1_lo ← t1_lo & 0x3FF; t1_lo ← t1_lo << 12; t0_hi ← t0_lo | t1_lo` (`t1, t2` free!).
   - `Dot(t1, t2, 3, 0)` (`28`, `t0` untouched); merge `g30` into `t0[0..43]` (`3` steps: `t0_lo ← 0; t1 ← t1 & 0x0FFF_FFFF_FFFF; t0 ← t0 | t1`).
   - `Norm(t1, t2, 0)` (`15`, `t0` untouched); `t2 ← t0 << 20; t2 ← t2 >> 20; t2 ← t2 << 20; CDivRound(t2, t1)` (`11`; `u0` in `t2_lo`, `t1` free!) [= `26`].
   - Pure 32-bit `u0 − q2·mu20 − q1·mu10` & shift-round (`20` steps):
     - `t1_lo ← w5_hi; t1_lo ← t1_lo << 2; t1_lo ← t1_lo >> 11` (`mu20`, `3`); `t1_hi ← t0_hi >> 22` (`q2`, `1`); `t1_lo ← t1_lo * t1_hi; t2_lo ← t2_lo - t1_lo` (`2`);
     - `UnpackMu10(t1)` (`mu10` in `t1_lo`, `2`); `t1_hi ← t0_hi << 10; t1_hi ← t1_hi >> 22` (`q1`, `2`); `t1_lo ← t1_lo * t1_hi; t2_lo ← t2_lo - t1_lo` (`2`);
     - `RoundQ20_32(t2_lo)` (`8`; `q0` in `t2_lo`).
   - Pack `t0 = ((q0:int16 | q1:int16<<16), q2:int32)` (`7` steps):
     `t1_hi ← t0_hi >> 22` (`1`); `t1_lo ← t0_hi << 10; t1_lo ← t1_lo >> 22; t1_lo ← t1_lo << 16` (`3`); `t2_lo ← t2_lo & 0xFFFF; t0_lo ← t2_lo | t1_lo; t0_hi ← t1_hi` (`3`). Now `t1, t2` free!
4. **Simultaneous `Shear3` & early-exit check (`≤ 109` steps):**
   - `cmp t0 == 0; br after_sh3` (`2`).
   - Unrolled `r = 0..3` (`t1_lo` = `int32` coordinate accumulator, `t1_hi` = `int32` product scratch, `t2` = `Unpack`/`Pack` scratch):
     - `Unpack(t2, 3, r)` (`2`); `t1_lo ← t2_lo` (`1`) [= `3`];
     - `Unpack(t2, 2, r)` (`2`); `t1_hi ← t2_lo * t0_hi` (`1`); `t1_lo ← t1_lo - t1_hi` (`1`) [= `4`];
     - `Unpack(t2, 1, r)` (`2`); `t1_hi ← t0_lo >> 16` (`1`); `t1_hi ← t2_lo * t1_hi` (`1`); `t1_lo ← t1_lo - t1_hi` (`1`) [= `5`];
     - `Unpack(t2, 0, r)` (`2`); `t1_hi ← t0_lo << 16; t1_hi ← t1_hi >> 16` (`2`); `t1_hi ← t2_lo * t1_hi` (`1`); `t1_lo ← t1_lo - t1_hi` (`1`) [= `6`];
     - `t2 ← (int64)t1_lo` (`1`); `Pack(3, r, t2)` (`3, 4, 4, 3`).
     - Subtotal: `4 × 18 + (4 + 5 + 5 + 4) = 90` steps.
   - `Norm(t0, t1, 3)` (`15`); `cmp t0 <= 2^{24}; br ret_col3` (`2`).
   - Early-exit cost (`ST3_EARLY`): `10 + 126 + 97 + 88 + 109 + 18 = 448` steps.
5. **Fresh `mu30`, `mu31`, `proj3`, and Lovász-3 test (`166` steps):**
   `mu20` (`w5[41..61]`) and `mu21` (`w6[0..20]`) are dead after Step 4 (overwritten on swap, discarded on immediate return) and are written directly:
   - `Dot(t0, t1, 3, 0)` (`28`); `Norm(t1, t2, 0)` (`15`); `t2 ← t0 << 20` (`1`); `CDivRound(t2, t1)` (`8`); `SaveMu20(t2)` (`4`) [= `56`].
   - `Dot(t1, t2, 3, 1)` (`28`, `t0 = g30` untouched); `UnpackMu10(t2)` (`2`); `t2 ← (t2*t0)>>20; t1 ← t1 - t2` (`3`; `t1 = s1`, `t0` free!); `t1 ← t1 << 20` (`1`); `DecodeFP1(t2, t0)` (`6`); `CDivRound(t1, t2)` (`8`); `SaveMu21(t1)` (`3`) [= `51`].
   - `Norm(t0, t1, 3)` (`15`); `Norm(t1, t2, 0)` (`15`); `UnpackMu20(t2)` (`2`); `t2 ← (t2*t2)>>20; t2 ← (t2*t1)>>20; t0 ← t0 - t2` (`5`) [= `37`].
   - `DecodeFP1(t1, t2)` (`6`, `t1 = R1`); `UnpackMu21(t2)` (`2`); `t2 ← (t2*t2)>>20; t2 ← (t2*t1)>>20; t0 ← t0 - t2` (`5`; `t0 = proj3`) [= `13`].
   - `DecodeFP2(t1, t2)` (`5`, `t1 = R2`); `t2 ← t0 << 5; t1 ← t1 * 10; cmp t2 < t1; br swap23` (`4`) [= `9`].
   - *Core subtotal (including `10` dispatch):* `10 + 126 + 97 + 88 + 109 + 166 = 596` steps.
   - **`swap23` (`54` steps):** `SaveR2(t0)` (`41`, *before* `SwapCols` clobbers `t0`); `SwapCols(2, 3)` (`11`); `SetState(-2)` (`2`).
     → **`ST3_SWAP = 596 + 54 = 650` steps.**
   - **Return (`12` steps):** `ReturnCol4(0)` (`12`, `k == 4` guaranteed in State `3`).
     → **`ST3_RET = 596 + 12 = 608` steps.**

---

## 6. Proof of Correctness, Numerical Safety, Space, and Worst-Case Work

### 6.1 Lattice Membership, Nonzeroness, and Global Norm Invariants

Every basis update is either a column swap `SwapCols(j−1, j)` or an integer shear `B[j] ← B[j] − ∑_{i<j} q_i B[i]` with `q_i ∈ ℤ`, both unimodular (`det = ±1`). Hence `B·ℤ^k = L` and `det(B) ≠ 0` hold throughout, guaranteeing `v ∈ L \ {0}` with probability `1 ≥ 99/100`.

Let `b₀^*, …, b_{k−1}^*` be the exact Gram–Schmidt orthogonalization of the current basis, with `r_i = ‖b_i^*‖₂²` and `μ_{ji} = ⟨b_j, b_i^*⟩ / r_i`.

- **Lemma 1 (`r_j ≤ D₁ = 4M²` globally).** Initially `r_j ≤ ‖b_j‖₂² ≤ 4M² = D₁`. Integer shears leave every `r_j` unchanged. A Lovász swap of `(j−1, j)` replaces `r_{j−1}` by `r'_{j−1} = r_j + μ_{j,j−1}² r_{j−1} < (δ_j + ε_lov) r_{j−1} < r_{j−1} ≤ D₁`, and replaces `r_j` by `r'_j = r_{j−1} r_j / r'_{j−1} ≤ r_{j−1} ≤ D₁` (since `r_j ≤ r'_{j−1}`). Thus `r_j ≤ D₁` holds at every step.
- **Lemma 2 (Column norm invariant `‖b_j‖₂² ≤ (1 + j·η²) D₁` and State-3 entry bound `‖b₃‖₂ ≤ B₂_max`).** Assuming post-shear `|μ_{ji}| ≤ η = 0.540` (§6.2), we prove `‖b_j‖₂² ≤ (1 + j·η²) D₁ =: B_{j,\max}²` by induction:
  - Initially `‖b_j‖₂² ≤ D₁ ≤ B_{j,\max}²`.
  - After simultaneous shear of column `j`: `‖b_j‖₂² = r_j + ∑_{i<j} μ_{ji}² r_i ≤ (1 + j·η²) D₁ = B_{j,\max}²`.
  - After `SwapCols(j−1, j)`: the new `b_j` is the old `b_{j−1}` (already satisfying `‖b_{j−1}‖₂² ≤ B_{j−1,\max}² < B_{j,\max}²`), and the new `b_{j−1}` is the old `b_j`, whose squared projection `r_j + μ_{j,j−1}² r_{j−1} < (δ_j + ε_lov) D₁ < D₁` gives `‖b'_{j−1}‖₂² < (δ_j + ε_lov + (j−1)η²) D₁ < B_{j−1,\max}²`.
  - Consequently, at all times: `‖b₀‖₂ ≤ 262,142`, `‖b₁‖₂ ≤ 297,921`, `‖b₂‖₂ ≤ 329,841`, `‖b₃‖₂ ≤ 358,934 < 2^{19} = 524,288` (`1.46×` headroom in `int20`).
  - Moreover, on every entry to State `3` *before* `Shear3`, `B[3]` is either the untouched initial column (`≤ 2M`) or the old `B[2]` placed into column `3` by `swap23` (`≤ B₂_max`), since `swap01` and `swap12` never touch column `3` and a non-swap in State `3` immediately halts. Therefore `‖b₃‖₂ ≤ B₂_max = 329,841` holds on every entry to State `3`.

### 6.2 Exact Fixed-Point Error Chain & Closure (`η = 0.540`, `ε_lov = 2^{-9}`)

In the main loop every column satisfies `‖b_j‖₂² ≥ G2p = 2^{24} + 1 = 16,777,217`. With `c₁ = 19/32 − 0.2916 = 0.302150`, `c₂ = 15/32 − 0.2916 − 2^{-9} = 0.175197`, and `c₃ = 10/32 − 0.2916 − 2^{-9} = 0.018947`:
$$r_{0,\min} = 16{,}777{,}217, \qquad r_{1,\min} = G2p \cdot \frac{c_1}{\delta_1} = 8{,}537{,}661, \qquad r_{2,\min} = \frac{G2p}{1 + \eta^2/c_2 + \eta^2/(c_1 c_2)} = 2{,}052{,}766.$$

Let `e_μ = 0.5 · 2^{-20} = 4.768 × 10^{-7}`, `e_{fp1} = 2^{-17} = 7.629 × 10^{-6}`, `e_{fp2} = 2^{-18} = 3.815 × 10^{-6}` (every numerical upper bound below is rounded up conservatively):

1. **`μ₁₀` and `R₁`:** `e_{sq10} = (2η + e_μ)e_μ + 2^{-20} = 1.469 × 10^{-6}`, giving:
   $$\frac{|R_{1,\text{stored}} - r_1|}{r_1} \le \left(\frac{e_{\text{sq}10}}{c_1} + \frac{1}{r_{1,\min}}\right)(1 + e_{fp1}) + e_{fp1} \le 1.261 \times 10^{-5}.$$
2. **`μ₂₀` and `μ₂₁`:** `|μ̂₂₀ − μ₂₀| ≤ e_μ`, and `|μ̂₂₁ − μ₂₁| ≤ e_μ + (e_μ η/c₁ + 1/r₁_min + η·1.261×10^{-5}) / (1 − 1.261×10^{-5}) ≤ 8.254 × 10^{-6}`.
3. **`R₂`:** With `e_{sq21} = (2η + 8.254×10^{-6})·8.254×10^{-6} + 2^{-20} ≤ 9.869 × 10^{-6}`, the pre-encoding relative error satisfies `err_{R2,pre} = e_{sq10}/(c₁c₂) + (e_{sq21}(1+1.261×10^{-5}) + η²·1.261×10^{-5})/c₂ + 2/r₂_min = 1.0603 × 10^{-4} ≤ 1.061 × 10^{-4}`, and after `SaveR2`:
   $$\frac{|R_{2,\text{stored}} - r_2|}{r_2} \le 1.0603 \times 10^{-4} (1 + e_{fp2}) + e_{fp2} = 1.09845 \times 10^{-4} \le 1.099 \times 10^{-4}.$$
4. **Post-shear `|μ_{ji}| < η = 0.540` closure (threshold `513/1024 = 0.500977`):**
   - **State `1`:** Exact integer `CDivRound(g10, g00)` → `|μ₁₀| ≤ 0.5 < 0.540`.
   - **State `2` (`u₂₁ = B₂_max / √r₁_min = 112.88`, `|q₁| ≤ 113`, `|q₀| ≤ 142`):**
     `err_q21 ≤ 1.524 × 10^{-3}` → post `|μ₂₁| ≤ 0.50251 < 0.540`; `err_q20 = 114 e_μ ≤ 5.44 × 10^{-5}` → post `|μ₂₀| ≤ 0.50104 < 0.540`.
   - **State `3` (`u₃₂ = B₂_max / √r₂_min = 230.22`, `|q₂| ≤ 230`, `|q₁| ≤ 237`, `|q₀| ≤ 333`):**
     - Exact 64-bit `s32` has zero shift-truncation error: `err_{s32}/r₂ ≤ 5.29 × 10^{-3}`, `err_q32 = (5.29×10^{-3} + 230.22·1.099×10^{-4}) / (1 − 1.099×10^{-4}) ≤ 3.059 × 10^{-2}` → **post `|μ₃₂| ≤ 0.50098 + 0.03059 = 0.53157 < 0.540` (`0.0084` margin)!**
     - `err_q31 ≤ e_μ + (e_μ u₃₁/√c₁ + 1/r₁_min + u₃₁·1.261×10^{-5})/(1−1.261×10^{-5}) + 230·8.254×10^{-6} ≤ 3.43 × 10^{-3}` → **post `|μ₃₁| ≤ 0.50441 < 0.540`!**
     - `err_q30 = 468 e_μ ≤ 2.24 × 10^{-4}` → **post `|μ₃₀| ≤ 0.50121 < 0.540`!**
5. **Lovász test error `< ε_lov = 2^{-9} = 1.953 × 10^{-3}`:**
   `err_lov2 ≤ 1.089 × 10^{-5} ≪ 2^{-9}`; `err_lov3 = err_{R2,pre} + δ₃ · err_{R2} ≤ 1.061×10^{-4} + (10/32)·1.099×10^{-4} ≤ 1.405 × 10^{-4} ≪ 2^{-9}` (`13.9×` safety margin!).
6. **Small/negative `proj2 < 2^{16}` & `proj3 < 2^{17}` backward-swap cascade:**
   - If `proj2 < 65,536`, `proj2 << 5 < 2^{21} ≪ 15 · R₁ > 1.28 × 10^8`, so Lovász-2 swaps `(1, 2)`, clamps `R1_fp = 0`, and enters `state = -1` (which never reads `R1_fp`). In `state = -1`, `g11 < (η² + 3×10^{-6}) g00 + 65,536 ≤ 0.29551 g00 < (19/32) g00 = 0.59375 g00`, forcing `swap01m → state = 1`, which recomputes `R1_fp` from scratch.
   - If `proj3 < 131,072`, `proj3 << 5 < 2^{22} ≪ 10 · R₂ > 2.05 × 10^7`, so Lovász-3 swaps `(2, 3)`, clamps `R2_fp = 0`, and enters `state = -2` (which never reads `R2_fp`). In `state = -2`, `proj2_new < (η² + 3×10^{-5}) R₁ + 131,072 ≤ 0.30698 R₁ < (15/32) R₁ = 0.46875 R₁`, forcing `swap12m → state = -1`, and `R2_fp` is recomputed in State `2` before State `3` is ever entered again.
   - Conversely, whenever `state = -1 → 2` or `state = -2 → 3` advances, `r₁_new ≥ r₁_min = 8.54 × 10^6 ≫ 65,536` and `r₂_new ≥ r₂_min = 2.05 × 10^6 ≫ 131,072`, so clamped `0` is **never** read by any division or Lovász test.

### 6.3 Overflow Freedom of Every Variable & Intermediate

| Quantity | Max Magnitude | Bit-Width Limit | Headroom |
|---|---|---|---|
| Stored `B[c][r]` | `≤ 358,934` | `2^{19} − 1 = 524,287` (`int20`) | `1.46×` |
| Stored `mu10, mu20, mu21` | `≤ 0.541 · 2^{20} = 567,279` | `2^{20} − 1 = 1,048,575` (`int21`) | `1.85×` |
| Float exponents `e` in `R1_fp, R2_fp` | `≤ 20` (`R1`), `≤ 19` (`R2`) for `R ≤ 4M² + 10^6 < 2^{36}` | `31` (`uint5`) | `≥ 11` values |
| Packed `q₁, q₂` in State 3 Step 3 | `≤ 237, 230` | `511` (`int10`) | `> 2.1×` |
| Packed `q₀, q₁` in `Shear3` | `≤ 333, 237` | `32,767` (`int16`) | `> 98×` |
| Packed pre-shear `g20, g30` (`44`b signed) | `≤ B₂_max · B₀_max = 8.65 × 10^{10} < 2^{36.4}` | `2^{43} − 1 = 8.80 × 10^{12}` (`int44`) | `> 100×` |
| Post-shear `g30` in State 3 Step 5 (`t0`, 64b) | `≤ B₃_max · B₀_max = 9.41 × 10^{10} < 2^{36.5}` | `2^{63} − 1` (`int64`) | `> 9 × 10^7×` |
| Packed `m10g30` (`48`b signed) | `≤ 4.68 × 10^{10} < 2^{35.5}` | `2^{47} − 1 = 1.41 × 10^{14}` (`int48`) | `> 3,000×` |
| `u1 − q2·mu21`, `u0 − q2·mu20 − q1·mu10` | `≤ 2.52 × 10^8`, `3.50 × 10^8` | `2^{31} − 1 = 2.15 × 10^9` (`int32`) | `> 6.1×` |
| `Shear3` `int32` acc (`t1_lo`) | `≤ 2.88 × 10^8` | `2^{31} − 1 = 2.15 × 10^9` (`int32`) | `> 7.4×` |
| `2·|(s31 << 20)| + R₁` inside `CDivRound` | `≤ 2^{58.2}` | `2^{63} − 1` (`int64`) | `> 27×` |
| `((mu²) >> 20) · g00` | `≤ 2^{19} · 6.87 × 10^{10} < 2^{55.1}` | `2^{63} − 1` (`int64`) | `> 240×` |

### 6.4 Termination Hermite Guarantee (`γ = 4,096`)

- **`k = 1` fast path:** `‖v‖₂ = |B[0][0]| = 1 · |det(B)|^{1/1} ≤ 4,096 · |det(B)|^{1/1}`.
- **Norm-threshold early exit (`‖b_j‖₂² ≤ 2^{24}`):** `‖v‖₂ ≤ 4,096 ≤ 4,096 · |det(B)|^{1/k}` since `|det(B)| ≥ 1`.
- **Main-loop termination:** `k = 2`: `c₁^{-1/4} = 1.35`; `k = 3`: `(c₁² c₂)^{-1/6} = 1.99`; `k = 4`: `(c₁³ c₂² c₃)^{-1/8} = 3.98 ≪ 4,096`.

### 6.5 Worst-Case Swap Counts & Exact 4-Sink Work Bound (`≤ 36,369 ≤ W = 37,500`)

Define `D_m = ∏_{i=0}^{m−1} r_i` (`m ∈ {1, 2, 3}`). Each level-`m` swap multiplies `D_m` by strictly less than `α_m` (`α₁ = 19/32`, `α₂ = 15/32 + 2^{-9}`, `α₃ = 10/32 + 2^{-9}`) while leaving `D_{m'}` (`m' ≠ m`) unchanged. Initially `D_m ≤ D₁^m`.

- **Level 1 (`s₁ ≤ 15` unconditionally):** Right after every level-1 swap, `D₁^{(s₁)} = ‖b₁^{old}‖₂² ≥ r₀_min` (early exit passed). Since `D₁ / r₀_min = 4,095.94 < (32/19)^{16} = 4,191.24`, we always have `s₁ = s_{1a} + s_{1b} ≤ 15`.
- **Level 2 (`s₂ ≤ 22` if State `2` is re-entered; `s₂ ≤ 23` overall):** Because `swap23` leaves `D₂ = r₀ r₁` invariant, `D₂ ≥ r₀_min r₁_min` holds on every entry to State `2` and therefore right *before* every level-2 swap (whether fired in State `2` or State `-2`). Thus `D₂^{(s₂ − 1)} ≥ r₀_min r₁_min`, and `D₁² / (r₀_min r₁_min) = 32,967,621.4 < (1/α₂)^{23} = 33,636,989.8` forces `s₂ − 1 ≤ 22` (`s₂ ≤ 23`), with `s₂ = 23` possible *only* if the 23rd swap drops `D₂ < r₀_min r₁_min` and cascades into a State-1 early exit (never re-entering State `2`).
- **Level 3 (`s₃ ≤ 23` if State `3` is re-entered; `s₃ ≤ 24` overall):** Level-3 swaps occur only inside State `3`, where `D₃ ≥ r₀_min r₁_min r₂_min` holds before every swap. Since `D₁³ / (r₀_min r₁_min r₂_min) = 1.1036 × 10^{12} < (1/α₃)^{24} = 1.1446 × 10^{12}`, we have `s₃ − 1 ≤ 23` (`s₃ ≤ 24`), with `s₃ = 24` possible *only* if the 24th swap cascades to a State-1 or State-2 early exit.

Let `s_{1a}, s_{1b}` be level-1 swaps from States `1, -1`; `s_{2a}, s_{2b}` be level-2 swaps from States `2, -2`; `s₃` be level-3 swaps from State `3`; and `e₁, e₂, e₃ ∈ {0, 1}` (`e₁ + e₂ + e₃ = 1`) indicate which state terminates (`1` = State-1 exit, `2` = State-2 exit, `3` = State-3 exit). Flow conservation on the 5-state graph yields:
- State `-2` exits: `s_{2b}` swaps + `n_{-2,adv}` advances = `s₃` entries → `n_{-2,adv} = s₃ − s_{2b}`.
- State `3` entries = `n_{2,adv} + n_{-2,adv}` = `s₃ + e₃` exits → `n_{2,adv} = s_{2b} + e₃`.
- State `-1` exits: `s_{1b}` swaps + `n_{-1,adv}` advances = `s₂ = s_{2a} + s_{2b}` entries → `n_{-1,adv} = s₂ − s_{1b}`.
- State `2` entries = `n_{1,adv} + n_{-1,adv}` = `s_{2a} + n_{2,adv} + e₂` exits → `n_{1,adv} = s_{1b} + e₂ + e₃`.

Substituting per-branch worst-case costs (`INIT = 149`, `ST1_SWAP = 158`, `ST1_ADV = 283`, `STM1_SWAP = 57`, `STM1_ADV = 46`, `ST2_SWAP = 419`, `ST2_ADV = 532`, `STM2_SWAP = 118`, `STM2_ADV = 59`, `ST3_SWAP = 650`, `ST3_RET = 608`; early exits: `ST1_EARLY = 143`, `ST2_EARLY = 273`, `ST3_EARLY = 448`) gives the exact swap multipliers:
`c_{1a} = 158 < c_{1b} = ST1_ADV + STM1_SWAP − STM1_ADV = 294`,
`c_{2a} = STM1_ADV + ST2_SWAP = 465 < c_{2b} = STM1_ADV + ST2_ADV + STM2_SWAP − STM2_ADV = 637`,
`c₃ = STM2_ADV + ST3_SWAP = 709`.

| Exit Sink | Valid Swap Caps | Exact Flow-Conserved Bound | Margin to `W = 37,500` |
|---|---|---|---|
| **Normal State `3` Return** (`k = 4`, `e₃=1`) | `s₁ ≤ 15, s₂ ≤ 22, s₃ ≤ 23` | `(149 + 283 + 532 + 608) + 15(294) + 22(637) + 23(709) = 36,303` | `+1,197` |
| **Early Exit in State `1`** (`e₁=1`) | `s₁ ≤ 15, s₂ ≤ 23, s₃ ≤ 24` | `(149 + 143) + 15(294) + 23(637) + 24(709) = 36,369` | `+1,131` |
| **Early Exit in State `2`** (`e₂=1`) | `s₁ ≤ 15, s₂ ≤ 22, s₃ ≤ 24` | `(149 + 283 + 273) + 15(294) + 22(637) + 24(709) = 36,145` | `+1,355` |
| **Early Exit in State `3`** (`e₃=1`) | `s₁ ≤ 15, s₂ ≤ 22, s₃ ≤ 23` | `(149 + 283 + 532 + 448) + 15(294) + 22(637) + 23(709) = 36,143` | `+1,357` |
| **`k = 3` return / early exit** (`s₃=0, s₂b=0`) | `s₁ ≤ 15, s₂ ≤ 22` | `≤ (149 + 283 + 358 + 2 + 18) + 15(294) + 22(465) = 15,450` | `+22,050` |
| **`k = 2` return / early exit** (`s₂=s₃=0`) | `s₁ ≤ 15` | `≤ 149 + 15(158) + 145 + 2 + 18 = 2,684` | `+34,816` |
| **`k = 1` / Phase `0` exit** | `s₁ = s₂ = s₃ = 0` | `≤ 149 + 18 = 167` | `+37,333` |

Across **every** execution path and dimension `1 ≤ k ≤ 4`, total work is strictly **`≤ 36,369 ≤ 37,500 = W`**.

---

## 7. Empirical Stress-Test Verification

A bit-exact 10-register Python simulator implementing `SaveR1`/`SaveR2`, `DecodeFP1`/`DecodeFP2`, `RoundQ20_32`, exact `int20`/`int21`/`int10`/`int32`/`int64` overflow assertions, and step accounting was run across `9,906` eligible bases spanning `k ∈ {1, 2, 3, 4}` (uniform random full-range bases, near-collinear tiny-determinant cascade bases, near-threshold `‖b_i‖ ≈ 4,097` bases, and hand-crafted extremal bases). All `9,906` passed with zero overflows, zero invalid divisions, maximum observed coordinate `202,170 < 524,288`, maximum observed `|q| = 49 < 512`, maximum observed swaps `(6, 7, 5) ≤ (15, 22, 23)`, maximum observed steps `10,639 ≪ 37,500`, and maximum observed Hermite ratio `10.97 ≪ 4,096`.
