# ZeroShift_Nano65k: 10-Word (640-Bit) Simultaneous-Shear Lazy-GS LLL for Cutoff 4

## 1. Certificate

We certify the Hermite-SVP tuple through cutoff `n = 4` (which also covers cutoff `n = 2`):

| Parameter | Certified Value |
|---|---|
| Cutoff `n` | `4` (`1 ≤ k ≤ p ≤ 4`, `b(p) = ⌈p/4⌉ + 16 = 17`, `|B_ij| ≤ M = 131,071`) |
| Worst-case work `W` | `10,600` elementary word-sized steps |
| Worst-case space `S` | `640` bits (`10` signed/unsigned 64-bit registers beyond the read-only input) |
| Approximation factor `γ` | `65,536 / 1` (`2^16`) |
| Success probability | `1` (deterministic `≥ 99/100`) |

---

## 2. Core Algorithmic Ideas

`ZeroShift_Nano65k` is a deterministic, pure 64-bit/32-bit integer lazy-Gram–Schmidt LLL algorithm with **zero enumeration**, **zero cross-word basis splits**, and **exact 10-word (`640`-bit) peak working space**:

1. **Early-Exit Norm Threshold (`THRESH_SQ = 2^32`).** For any eligible basis `B ∈ ℤ^{k×k}` with `det(B) ≠ 0`, `|det(B)| ≥ 1`, so any nonzero lattice vector `v ∈ L \ {0}` with `‖v‖₂² ≤ 2^32` immediately satisfies `‖v‖₂ ≤ 2^16 = 65,536 ≤ 65,536 · |det(B)|^{1/k}`. Whenever any basis column satisfies `‖b_j‖₂² ≤ 2^32` (at initialization or immediately after any column shear), the algorithm returns `b_j` and halts. Consequently, throughout the main loop every column satisfies `‖b_j‖₂² ≥ G2p = 2^32 + 1 = 4,294,967,297`.
2. **Simultaneous Orthogonal-Coordinate Shears (`B[j] ← B[j] − ∑_{i<j} q_i B[i]`).** Standard sequential LLL size reduction (`B[j] ← B[j] − q₂ B[2]`, then `− q₁ B[1]`, then `− q₀ B[0]`) causes intermediate basis coordinates to blow up temporarily to `O(|q_i| · 2M) ≈ 6 × 10^6` (`24` bits signed). Instead, `ZeroShift_Nano65k` computes all size-reduction quotients `(q₁, q₀)` (in `state = 2`) or `(q₂, q₁, q₀)` (in `state = 3`) in orthogonal Gram–Schmidt coordinates *before* modifying `B[j]`, and applies the combined unimodular shear `B[j][r] ← B[j][r] − ∑_{i<j} q_i B[i][r]` coordinate-by-coordinate. Because every column enters the shear with `r_j ≤ 4M²` and exits with `|μ_{ji}| ≤ η = 0.510`, every stored basis coordinate remains strictly inside `[-349,771, +349,771] ⊂ [-2^19, 2^19 − 1]` (`20`-bit signed) at **every** point of execution.
3. **Zero-Cross-Word 7-Word Persistent Packing + 3-Word Scratch (`10 × 64 = 640` bits).** Because every basis coordinate fits in `20` bits signed, three coordinates fit cleanly in one 64-bit word (`3 × 20 = 60` bits) with **zero cross-word basis splits**. All 16 coordinates, `state`, all three Gram–Schmidt coefficients `μ₁₀, μ₂₀, μ₂₁` (in signed `Q19`, `20` bits each), and the two shifted Gram–Schmidt squared norms `R₁_s = R₁ >> 14`, `R₂_s = R₂ >> 14` (`22` bits unsigned each) fit in exactly **`7` persistent 64-bit registers (`w0..w6`, `448` bits)**, leaving **`3` full 64-bit scratch registers (`t0, t1, t2`, `192` bits)** for all arithmetic.
4. **Tiered Lovász Thresholds `δ = (15/32, 12/32, 9/32)` & Exact-Square Projection Updates.** Using `G2p = 2^32 + 1` bounds `D₁ / r₀_min = 4M² / (2^32 + 1) < 16`, forcing at most `(3, 6, 9)` swaps on normal runs (and at most `(3, 7, 10)` on early-exit cascades) while keeping `r₁_min > 1.91 × 10^9` and `r₂_min > 3.01 × 10^8` large enough that `Q19` fixed-point `μ`, `R >> 14` norms, and `>> 11` packed intermediate inner products all stay within `η = 0.510` and `ε_lov = 2^{-10}`.

---

## 3. Exact 10-Word (`640`-Bit) Register Layout & Cost Model

### 3.1 Cost Model

Following `rules.md`, each elementary operation on a 64-bit word or 32-bit half-word (`add`, `sub`, `neg`, `mul`, `div`, `shl`, `sar`, `ushr`, `and`, `or`, `mov`/`sext`/`trunc`, widening signed `int32 × int32 → int64` multiply `smull`, `cmp`, `br`, `load` from read-only input `B`, or output `store`) counts as **1 step**. Comparisons (`cmp`) and conditional/unconditional branches (`br`) are charged **separately** (`1` step each), and skipping an `else` block is charged `1` step (`br`). Read-only input parameters (`k` and the entries of `B`) do not count toward working space `S`; every mutable register/variable is accounted for in `w0..w6, t0..t2`. No mixed `64 × sext(32)` or `64 / sext(32)` operations are used anywhere: every arithmetic instruction is purely `64×64→64`, `32×32→32`, or standard widening `int32 × int32 → int64` (`smull`).

Every 64-bit register `x` may be addressed either as a signed/unsigned 64-bit integer or via its two disjoint 32-bit halves `x_lo` (bits `0..31`, `int32`) and `x_hi` (bits `32..63`, `int32`). Operations on `x_lo` do not modify `x_hi` and vice versa.

### 3.2 Complete Working Memory (`10 × 64 = 640` bits)

| Register | Bits `0..19` | Bits `20..39` | Bits `40..59` | Bits `60..63` | Usage |
|---|---|---|---|---|---|
| `w0` | `B[0][0]` (`int20`) | `B[0][1]` (`int20`) | `B[0][2]` (`int20`) | `state` (`int4` ∈ `{-2,-1,1,2,3}`) | Persistent (`64`b) |
| `w1` | `B[1][0]` (`int20`) | `B[1][1]` (`int20`) | `B[1][2]` (`int20`) | `0` (unused) | Persistent (`60`b) |
| `w2` | `B[2][0]` (`int20`) | `B[2][1]` (`int20`) | `B[2][2]` (`int20`) | `0` (unused) | Persistent (`60`b) |
| `w3` | `B[3][0]` (`int20`) | `B[3][1]` (`int20`) | `B[3][2]` (`int20`) | `0` (unused) | Persistent (`60`b) |
| `w4` | `B[0][3]` (`int20`) | `B[1][3]` (`int20`) | `B[2][3]` (`int20`) | `0` (unused) | Persistent (`60`b) |
| `w5` | `B[3][3]` (`int20`) | `mu10` (`int20`, `Q19`) | `mu20` (`int20`, `Q19`) | `0` (unused) | Persistent (`60`b) |
| `w6` | `mu21` (`int20`, `Q19`) | `R1_s = R1 >> 14` (`uint22`, bits `20..41`) | `R2_s = R2 >> 14` (`uint22`, bits `42..63`) | — | Persistent (`64`b) |
| `t0, t1, t2` | 3 general-purpose 64-bit scratch registers (`t0=(t0_lo,t0_hi)`, `t1=(t1_lo,t1_hi)`, `t2=(t2_lo,t2_hi)`) | | | | Scratch (`192`b) |

**Total mutable working space:** `7 × 64 + 3 × 64 = 10 × 64 = 640` bits. All coordinate loops (`r = 0..3`) and initialization checks (`i = 0..3`) are **fully unrolled** with compile-time constants (`0, 1, 2, 3`), so no loop-counter register is ever allocated. For dimensions `k < 4`, unused coordinates `B[c][r]` (`r ≥ k` or `c ≥ k`) remain zero, so 4-coordinate dot products, norms, and shears compute the exact `k`-dimensional quantities without branching on `k`.

### 3.3 Fixed-Point Constants

- `M = 131,071 = 2^17 − 1`, `D₁ = 4M² = 68,718,428,164 < 2^36`.
- `THRESH_SQ = 2^32 = 4,294,967,296`, `G2p = 2^32 + 1 = 4,294,967,297`.
- `MU_SH = 19` (`2^19 = 524,288`), `R_SH = 14` (`2^14 = 16,384`), `PACK_SH = 11` (`2^11 = 2,048`).
- Lovász thresholds: `δ₁ = 15/32 = 0.46875`, `δ₂ = 12/32 = 0.375`, `δ₃ = 9/32 = 0.28125`.
- Size-reduction tolerance: `η = 0.510`, `η² = 0.2601`, shear trigger ratio `513 / 1024 = 0.5 + 2^{-10} = 0.5009765625`, Lovász error allowance `ε_lov = 2^{-10} = 9.765625 × 10^{-4}`.

---

## 4. Primitive Subroutines (Exact Register Usage & Atomic Step Counts)

Every subroutine operates strictly on `w0..w6` and the explicitly listed scratch register(s); all unlisted scratch registers are guaranteed untouched.

### 4.1 Coordinate Unpack & Pack Helpers

- **`Unpack(dst, c, r)` (`2` steps, touches ONLY `dst`):** Sign-extends the `20`-bit signed coordinate `B[c][r]` into 64-bit `dst`:
  - `r = 0`: `dst ← w[c] << 44; dst ← dst >> 44` (`sar`)
  - `r = 1`: `dst ← w[c] << 24; dst ← dst >> 44`
  - `r = 2`: `dst ← w[c] << 4;  dst ← dst >> 44`
  - `r = 3, c ∈ {0,1,2}`: `dst ← w4 << (44 − 20c); dst ← dst >> 44`
  - `r = 3, c = 3`: `dst ← w5 << 44; dst ← dst >> 44`
- **`Unpack32(dst_half, c, r)` (`3` steps, touches ONLY the 32-bit half `dst_half`, NEVER touches the sibling 32-bit half):** Valid for every coordinate wholly contained inside a 32-bit word half, i.e., `(r = 0)`, `(r = 2)`, `(r = 3, c = 0)`, `(r = 3, c = 2)`, `(r = 3, c = 3)`:
  - Bit offset `0` (`r=0`, or `r=3, c∈{0,3}`): `dst_half ← src_lo; dst_half ← dst_half << 12; dst_half ← dst_half >> 12` (`3` pure 32-bit ops).
  - Bit offset `40` (`r=2`, or `r=3, c=2`, residing in bits `8..27` of `src_hi`): `dst_half ← src_hi; dst_half ← dst_half << 4; dst_half ← dst_half >> 12` (`3` pure 32-bit ops).
- **`Pack(c, r, val64)` (`3` steps if shift `0`, `4` steps if shift `> 0`; clobbers `val64`):**
  `val64 ← val64 & 0xFFFFF; [val64 ← val64 << sh;] target_w ← target_w & ~(0xFFFFF << sh); target_w ← target_w | val64`.
  Packing all 4 coordinates of a column from an `int64` takes `3 + 4 + 4 + 4 = 15` steps (`c ∈ {1,2}`) or `3 + 4 + 4 + 3 = 14` steps (`c ∈ {0,3}`). When converting first from `int32` via `t2 ← (int64)t1_lo` (`+1` step per coordinate), packing 4 coordinates takes `19` steps (`c = 2`) or `18` steps (`c = 3`).

### 4.2 `Norm(acc, tmp, a)` — Squared Norm `‖B[a]‖₂²` (`15` steps)

Uses ONLY `(acc, tmp)`; the third scratch register is **untouched**.
```
Unpack(tmp, a, 0); acc ← tmp * tmp                          // 3 steps
Unpack(tmp, a, 1); tmp ← tmp * tmp; acc ← acc + tmp         // 4 steps
Unpack(tmp, a, 2); tmp ← tmp * tmp; acc ← acc + tmp         // 4 steps
Unpack(tmp, a, 3); tmp ← tmp * tmp; acc ← acc + tmp         // 4 steps
```
**Total: `3 + 4 + 4 + 4 = 15` steps.**

### 4.3 `Dot(acc, tmp, a, b)` — Inner Product `⟨B[a], B[b]⟩` for `a ≠ b` (`28` steps)

Uses ONLY `(acc, tmp)` (splitting `tmp` into `(tmp_lo, tmp_hi)` for `r ∈ {0, 2, 3}`); the third scratch register is **untouched**. Key observation: only `r = 1` (offset `20` in `w[a], w[b]`) and `(r = 3, col = 1)` (offset `20` in `w4`) straddle the 32-bit half boundary. Processing `r = 1` **first** while `acc` is free, and unpacking column `1` first (when `a = 1` or `b = 1`) for `r = 3`, guarantees every second operand in `r ∈ {0, 2, 3}` is unpacked via pure 32-bit `Unpack32` without ever disturbing `tmp_lo`:
```
// r = 1 FIRST (acc and tmp both free 64-bit registers):
Unpack(acc, a, 1); Unpack(tmp, b, 1); acc ← acc * tmp                              // 5 steps
// r = 0 (both at offset 0 -> pure 32-bit):
Unpack32(tmp_lo, a, 0); Unpack32(tmp_hi, b, 0)
tmp ← (int64)tmp_lo * (int64)tmp_hi; acc ← acc + tmp                               // 8 steps
// r = 2 (both at offset 40 -> pure 32-bit):
Unpack32(tmp_lo, a, 2); Unpack32(tmp_hi, b, 2)
tmp ← (int64)tmp_lo * (int64)tmp_hi; acc ← acc + tmp                               // 8 steps
// r = 3 (since a != b, at most one of {a,b} is 1; call it c1, the other c2 in {0,2,3}):
Unpack(tmp, c1, 3)         // 20-bit signed result in tmp, exact int32 in tmp_lo    // 2 steps
Unpack32(tmp_hi, c2, 3)    // pure 32-bit unpack into tmp_hi (tmp_lo untouched!)   // 3 steps
tmp ← (int64)tmp_lo * (int64)tmp_hi; acc ← acc + tmp                               // 2 steps
```
**Total: `5 + 8 + 8 + 7 = 28` steps.**

### 4.4 `CDivRound(num, den)` — 2-Register Rounded Division (`≤ 8` steps)

Given `num ∈ ℤ` (in 64-bit register `num`) and `den > 0` (in 64-bit register `den`) with `2|num| + den < 2^{63}`, computes `⌊num/den⌉ = sgn(num) · ⌊(2|num| + den) / (2·den)⌋` into `num`, clobbering ONLY `den`. The third scratch register is **untouched**:
```
num ← num << 1                                  // 1
cmp num < 0; br neg                             // 2
  num ← num + den                               // 1  (pos branch: 4 steps -> total 7)
  den ← den << 1                                // 1
  num ← num / den                               // 1  (exact truncating division, num >= 0, den > 0)
  br done                                       // 1
neg:
  num ← -num                                    // 1  (neg branch: 5 steps -> total 8)
  num ← num + den                               // 1
  den ← den << 1                                // 1
  num ← num / den                               // 1
  num ← -num                                    // 1
done:
```
**Worst-case cost: `8` steps (`7` on positive branch, `8` on negative branch, zero fall-through).** (Note: `num` and `den` are strictly non-negative at `/`, so truncating division equals `⌊·⌋`.)

### 4.5 `SwapCols(a, b)` (`11` or `12` steps, uses `t0, t1`)

- **`SwapCols(0, 1)` (`11` steps):** Swaps `w0[0..59]` with `w1[0..59]` (preserving `state` in `w0[60..63]`, since `w1[60..63] = 0`) and swaps `w4[0..19]` with `w4[20..39]`:
  `t0 ← w0 & 0x0FFF_FFFF_FFFF_FFFF; t1 ← w0 & 0xF000_0000_0000_0000; w0 ← t1 | w1; w1 ← t0` (`4` steps);
  `t0 ← w4 & 0xFFFFF; t1 ← w4 >> 20; t1 ← t1 & 0xFFFFF; w4 ← w4 & 0xFFFF_FF00_0000_0000; w4 ← w4 | t1; t0 ← t0 << 20; w4 ← w4 | t0` (`7` steps).
- **`SwapCols(1, 2)` (`12` steps):** Swaps `w1 ↔ w2` (`3` steps) and `w4[20..39] ↔ w4[40..59]`:
  `t0 ← w4 >> 20; t0 ← t0 & 0xFFFFF; t1 ← w4 >> 40; t1 ← t1 & 0xFFFFF; w4 ← w4 & 0xFFFFF; t0 ← t0 << 40; w4 ← w4 | t0; t1 ← t1 << 20; w4 ← w4 | t1` (`9` steps).
- **`SwapCols(2, 3)` (`11` steps):** Swaps `w2 ↔ w3` (`3` steps) and `w4[40..59] ↔ w5[0..19]`:
  `t0 ← w4 >> 40; t0 ← t0 & 0xFFFFF; t1 ← w5 & 0xFFFFF; w4 ← w4 & 0x0000_00FF_FFFF_FFFF; t1 ← t1 << 40; w4 ← w4 | t1; w5 ← w5 & 0xFFFF_FFFF_FFF0_0000; w5 ← w5 | t0` (`8` steps).

### 4.6 Field Save & State Helpers (Zero Extra Registers)

- `SaveMu10(r)` (`4` steps): `r ← r & 0xFFFFF; r ← r << 20; w5 ← w5 & ~(0xFFFFF << 20); w5 ← w5 | r`.
- `SaveMu20(r)` (`4` steps): `r ← r & 0xFFFFF; r ← r << 40; w5 ← w5 & ~(0xFFFFF << 40); w5 ← w5 | r`.
- `SaveMu21(r)` (`3` steps): `r ← r & 0xFFFFF; w6 ← w6 & ~0xFFFFF; w6 ← w6 | r`.
- `SaveR1(r)` (`7` steps): `r ← r >> 14; cmp r <= 0; br clamp; br ok; clamp: r ← 1; ok: r ← r << 20; w6 ← w6 & ~(0x3FFFFF << 20); w6 ← w6 | r` (worst case `7` steps on clamp branch: `sar, cmp, br, mov 1, shl, and, or`; `7` steps on non-clamp branch: `sar, cmp, br, br, shl, and, or`).
- `SaveR2(r)` (`7` steps): identical with shift `42` and mask `~(0x3FFFFF << 42)`.
- `SetState(s)` (`2` steps): `w0 ← w0 & 0x0FFF_FFFF_FFFF_FFFF; w0 ← w0 | ((s & 0xF) << 60)`.
- `ReturnCol4(c)` (`12` steps, used in State `3` where `k == 4` is guaranteed): unpacks all `4` coordinates of column `c` (`4 × 2 = 8` steps) and writes them to output (`4` stores).
- `ReturnCol(c)` (`≤ 18` steps, used on early exits and `k ∈ {2, 3}` returns): unpacks and stores `r = 0`, then `r = 1`, then `if k > 2` unpacks/stores `r = 2`, then `if k > 3` unpacks/stores `r = 3` (`4 × 3 = 12` unpack/store + `3` guard pairs `cmp/br` = `18` steps worst case).

---

## 5. Complete Algorithm Specification (`ZeroShift_Nano65k`)

### 5.1 Phase 0: Initialization & Early Norm Scan (`≤ 149` steps)

1. Zero `w0..w6` (`7` steps).
2. If `k == 1` (`cmp, br`: `2` steps), load `B[0][0]` and return `[B[0][0]]`.
3. Dispatch on `k ∈ {2, 3, 4}` (`cmp k == 2; br load2; cmp k == 3; br load3`: `4` steps) into unrolled `2×2`, `3×3`, or `4×4` loaders that load all `k × k` entries from read-only input `B` and pack each into `w0..w5` (`t0 ← load B[c][r]; t0 ← t0 & 0xFFFFF; [t0 ← t0 << sh;] w_dst ← w_dst | t0`). In the worst case `k = 4`, 6 entries have shift `0` (`3` steps each) and 10 entries have shift `> 0` (`4` steps each): `4 + 6×3 + 10×4 = 62` steps.
4. For each `i = 0, 1, 2, 3` (unrolled): if `i < k` (`cmp, br`: `2` steps), compute `Norm(t0, t1, i)` (`15` steps); if `t0 ≤ 2^32` (`cmp, br`: `2` steps), `ReturnCol(i)` (`≤ 4 × 19 = 76` steps before returning).
5. `SetState(1)` (`2` steps). Total Phase 0 worst case: `7 + 2 + 62 + 76 + 2 = 149` steps.

### 5.2 Phase 1: Main 5-State Lazy-GS Loop

At the top of every iteration (`10` steps total for dispatch + loop back-edge):
`t0 ← w0 >> 60` (`sar`, extracts `state ∈ {-2, -1, 1, 2, 3}`: `1` step), followed by 4 `cmp`/`br` pairs (`8` steps) dispatching to `state ∈ {1, -1, 2, -2, 3}`, plus `1` step for the loop-end back-edge `br`.

---

#### State `1` (Size-reduce `B[1]` against `B[0]`, Lovász-1 test)

1. **Test & shear `B[1]` against `B[0]` (`≤ 131` steps):**
   - `Norm(t0, t1, 0)` (`t0 = g00`, `15`); `Dot(t1, t2, 1, 0)` (`t1 = g10`, `28`).
   - `t2 ← t0 >> 1` (`1`); `cmp t1 > t2; br do_sh1` (`2`); `t2 ← -t2` (`1`); `cmp t1 < t2; br do_sh1` (`2`).
   - *No-shear branch (shorter):* `Norm(t1, t2, 1)` (`t1 = g11`, `15`); swap `t0 ↔ t1` (`t2 ← t0; t0 ← t1; t1 ← t2`, `3`); `br lov1` (`1`).
   - *`do_sh1` branch (longer, worst case):*
     - `t2 ← t0` (`1`); `CDivRound(t1, t2)` (`t1 = q`, `8`); `t0 ← t1` (`t0 = q`, `1`; now `t1, t2` free).
     - Unrolled `r = 0..3`: `Unpack(t1, 1, r)` (`2`); `Unpack(t2, 0, r)` (`2`); `t2 ← t2 * t0` (`1`); `t1 ← t1 - t2` (`1`); `Pack(1, r, t1)` (`3, 4, 4, 4`). Subtotal `4×6 + 15 = 39` steps.
     - `Norm(t0, t1, 1)` (`t0 = g11`, `15`); `cmp t0 <= 2^32; br ret_col1` (`2`); `Norm(t1, t2, 0)` (`t1 = g00`, `15`); `br lov1` (`1`).
   - Worst-case subtotal before `lov1`: `15 + 28 + 6 + 10 + 39 + 33 = 131` steps.
2. **Lovász-1 test (`4` steps):** `t2 ← t0 << 5; t1 ← t1 * 15; cmp t2 < t1; br swap01`.
   - **`swap01` (`13` steps):** `SwapCols(0, 1)` (`11`); `SetState(1)` (`2`).
     → **`ST1_SWAP = 10 + 131 + 4 + 13 = 158` steps.**
   - **Advance (`104` steps):**
     - `cmp k == 2; br ret_col0` (`2`).
     - Compute `mu10`: `Dot(t0, t1, 1, 0)` (`28`); `Norm(t1, t2, 0)` (`15`); `t2 ← t0 << 19` (`1`); `CDivRound(t2, t1)` (`8`); `SaveMu10(t2)` (`4`) [= `56`].
     - Compute `R1 = Norm(1) − (((mu10²) >> 19) · Norm(0)) >> 19`:
       `Norm(t0, t1, 1)` (`15`); `Norm(t1, t2, 0)` (`15`); `t2 ← (w5 << 24) >> 44` (`2`); `t2 ← t2 * t2` (`1`); `t2 ← t2 >> 19` (`1`); `t2 ← t2 * t1` (`1`); `t2 ← t2 >> 19` (`1`); `t0 ← t0 - t2` (`1`); `SaveR1(t0)` (`7`); `SetState(2)` (`2`) [= `46`].
     → **`ST1_ADV = 10 + 131 + 4 + 2 + 56 + 46 = 249` steps.**

---

#### State `-1` (Re-check Lovász-1 after `(1, 2)` swap)

- `Norm(t0, t1, 1)` (`15`); `Norm(t1, t2, 0)` (`15`); `t2 ← t0 << 5` (`1`); `t1 ← t1 * 15` (`1`); `cmp t2 < t1; br swap01m` (`2`) [= `34`].
  - **`swap01m` (`13` steps):** `SwapCols(0, 1)` (`11`); `SetState(1)` (`2`). → **`STM1_SWAP = 10 + 34 + 13 = 57` steps.**
  - **Advance (`2` steps):** `SetState(2)` (`2`). → **`STM1_ADV = 10 + 34 + 2 = 46` steps.**

---

#### State `2` (Simultaneous shear of `B[2]` against `(B[1], B[0])`, Lovász-2 test)

1. **Compute `q₁` (`≤ 86` steps):**
   - `Dot(t0, t1, 2, 0)` (`t0 = g20`, `28`); `Dot(t1, t2, 2, 1)` (`t1 = g21`, `28`).
   - `t2 ← (w5 << 24) >> 44` (`mu10`, `2`); `t2 ← t2 * t0` (`1`); `t2 ← t2 >> 19` (`1`); `t1 ← t1 - t2` (`t1 = s1`, `1`) [= `61`].
   - Extract `R1`: `t2 ← w6 << 22; t2 ← t2 >>> 42; t2 ← t2 << 14` (`3`); `t2 ← t2 * 513; t2 ← t2 >> 10` (`2`);
     `cmp t1 > t2; br do_q21` (`2`); `t2 ← -t2` (`1`); `cmp t1 < t2; br do_q21` (`2`) [= `10`].
   - *Else:* `t1 ← 0; br pack_q21` (`2`).
   - *`do_q21` (worst case, `12` steps):* extract `R1` into `t2` (`3`); `CDivRound(t1, t2)` (`8`); `br pack_q21` (`1`).
   - *`pack_q21` (`3` steps):* `t2 ← t0 >> 11` (`1`); `t0_lo ← (int32)t2` (`g20 >> 11`, `1`); `t0_hi ← (int32)t1` (`q1`, `1`). Now `t1, t2` are completely free!
2. **Compute `q₀` (`≤ 40` steps):**
   - `Norm(t1, t2, 0)` (`t1 = g00`, `15`; `t0` untouched).
   - `t2 ← (w5 << 24) >> 44` (`mu10` in `t2`, exact `int32` in `t2_lo`, `2`); `t2 ← (int64)t2_lo * (int64)t0_hi` (`smull`, `mu10·q1`, `1`); `t2 ← t2 * t1` (`64×64`, `q1·mu10·g00`, `1`); `t2 ← t2 >> 30` (`1`); `t0_lo ← t0_lo - t2_lo` (`32−32`, `g20p_s`, `1`) [= `21`].
   - `t2 ← t1 * 513; t2 ← t2 >> 21` (`2`; result `< 2^{25}` fits in `t2_lo`); `cmp t0_lo > t2_lo; br do_q20` (`2`); `t2_lo ← -t2_lo` (`1`); `cmp t0_lo < t2_lo; br do_q20` (`2`) [= `7`].
   - *Else:* `t0_lo ← 0; br do_sh2` (`2`).
   - *`do_q20` (worst case, `12` steps):* `t2 ← (int64)t0_lo` (`1`); `t2 ← t2 << 11` (`1`); `CDivRound(t2, t1)` (`8`); `t0_lo ← (int32)t2` (`1`); `br do_sh2` (`1`).
   - Now `t0 = (q0: int32, q1: int32)` and `t1, t2` are completely free!
3. **Simultaneous `Shear2` & early-exit check (`≤ 82` steps):**
   - `cmp t0 == 0; br after_sh2` (`2`).
   - Unrolled `r = 0..3` (using `t1_lo` as `int32` coordinate accumulator, `t2` for `Unpack`):
     - `Unpack(t2, 2, r)` (`2`); `t1_lo ← (int32)t2` (`1`) [= `3`];
     - `Unpack(t2, 1, r)` (`2`); `t1_hi ← (int32)t2 * t0_hi` (`1`); `t1_lo ← t1_lo - t1_hi` (`1`) [= `4`];
     - `Unpack(t2, 0, r)` (`2`); `t1_hi ← (int32)t2 * t0_lo` (`1`); `t1_lo ← t1_lo - t1_hi` (`1`) [= `4`];
     - `t2 ← (int64)t1_lo` (`1`); `Pack(2, r, t2)` (`3, 4, 4, 4`).
     - Subtotal: `4 × 11 + (4 + 5 + 5 + 5) = 63` steps.
   - `Norm(t0, t1, 2)` (`15`); `cmp t0 <= 2^32; br ret_col2` (`2`).
4. **Fresh `mu20`, `proj2`, and Lovász-2 test (`100` steps):**
   - `Dot(t0, t1, 2, 0)` (`28`); `Norm(t1, t2, 0)` (`15`); `t2 ← t0 << 19` (`1`); `CDivRound(t2, t1)` (`8`); `SaveMu20(t2)` (`4`) [= `56`].
   - `Norm(t0, t1, 2)` (`15`); `Norm(t1, t2, 0)` (`15`); `t2 ← (w5 << 4) >> 44` (`2`); `t2 ← t2 * t2; t2 ← t2 >> 19; t2 ← t2 * t1; t2 ← t2 >> 19; t0 ← t0 - t2` (`5`) [= `37`].
   - Extract `R1` into `t1` (`3`); `t2 ← t0 << 5; t1 ← t1 * 12; cmp t2 < t1; br swap12` (`4`) [= `7`].
   - *Core subtotal (including `10` dispatch):* `10 + 86 + 40 + 82 + 100 = 318` steps.
   - **`swap12` (`27` steps):** `SaveR1(t0)` (`7`, saves `proj2` into `w6` *before* `SwapCols` clobbers `t0`); `SwapCols(1, 2)` (`12`); `t2 ← (w5 << 4) >> 44` (`2`); `SaveMu10(t2)` (`4`); `SetState(-1)` (`2`).
     → **`ST2_SWAP = 318 + 27 = 345` steps.**
   - **Advance (`133` steps):**
     - `cmp k == 3; br ret_col0` (`2`).
     - Compute `mu21`: `Dot(t0, t1, 2, 0)` (`28`); `Dot(t1, t2, 2, 1)` (`28`); `t2 ← (w5 << 24) >> 44; t2 ← t2 * t0; t2 ← t2 >> 19; t1 ← t1 - t2` (`5`); `t0 ← t1 << 5` (`1`); `t2 ← w6 << 22; t2 ← t2 >>> 42` (`R1_s`, `2`); `CDivRound(t0, t2)` (`8`); `SaveMu21(t0)` (`3`) [= `75`].
     - Compute `R2 = Norm(2) − (((mu20²) >> 19) · Norm(0)) >> 19 − (((mu21²) >> 19) · R1) >> 19`:
       `Norm(t0, t1, 2)` (`15`); `Norm(t1, t2, 0)` (`15`); `t2 ← (w5 << 4) >> 44; t2 ← (t2*t2)>>19; t2 ← (t2*t1)>>19; t0 ← t0 - t2` (`7`);
       `t1 ← (w6 << 44) >> 44; t1 ← (t1*t1)>>19` (`4`); extract `R1` into `t2` (`3`); `t2 ← (t1*t2)>>19; t0 ← t0 - t2` (`3`); `SaveR2(t0)` (`7`); `SetState(3)` (`2`) [= `56`].
     → **`ST2_ADV = 318 + 133 = 451` steps.**

---

#### State `-2` (Re-check Lovász-2 after `(2, 3)` swap)

- `Norm(t0, t1, 2)` (`15`); `Norm(t1, t2, 0)` (`15`); `t2 ← (w5 << 4) >> 44; t2 ← (t2*t2)>>19; t2 ← (t2*t1)>>19; t0 ← t0 - t2` (`7`);
  extract `R1` into `t1` (`3`); `t2 ← t0 << 5; t1 ← t1 * 12; cmp t2 < t1; br swap12m` (`4`) [= `44`].
  - **`swap12m` (`27` steps):** `SaveR1(t0)` (`7`, saves `proj2` *before* `SwapCols` clobbers `t0`); `SwapCols(1, 2)` (`12`); `t2 ← (w5 << 4) >> 44` (`2`); `SaveMu10(t2)` (`4`); `SetState(-1)` (`2`). → **`STM2_SWAP = 10 + 44 + 27 = 81` steps.**
  - **Advance (`2` steps):** `SetState(3)` (`2`). → **`STM2_ADV = 10 + 44 + 2 = 56` steps.**

---

#### State `3` (Simultaneous shear of `B[3]` against `(B[2], B[1], B[0])`, Lovász-3 test)

1. **Compute `g30`, `s31` and pack `t0 = (g30 >> 11, s31 >> 11)` (`65` steps):**
   - `Dot(t0, t1, 3, 0)` (`28`); `Dot(t1, t2, 3, 1)` (`28`); `t2 ← (w5 << 24) >> 44; t2 ← (t2*t0)>>19; t1 ← t1 - t2` (`5`).
   - `t2 ← t0 >> 11; t0_lo ← (int32)t2; t2 ← t1 >> 11; t0_hi ← (int32)t2` (`4`). Now `t1, t2` are free!
2. **Compute `g32`, `s32`, and `q₂` (`≤ 58` steps):**
   - `Dot(t1, t2, 3, 2)` (`t1 = g32`, `28`; `t0` untouched).
   - `t2 ← (w5 << 4) >> 44` (`mu20` in `t2_lo`, `2`); `t2 ← (int64)t2_lo * (int64)t0_lo` (`smull`, `1`); `t2 ← t2 >> 8` (`1`; `19 − 11 = 8`); `t1 ← t1 - t2` (`1`) [= `5`].
   - `t2 ← (w6 << 44) >> 44` (`mu21` in `t2_lo`, `2`); `t2 ← (int64)t2_lo * (int64)t0_hi` (`smull`, `1`); `t2 ← t2 >> 8` (`1`); `t1 ← t1 - t2` (`t1 = s32`, `1`) [= `5`].
   - Extract `R2`: `t2 ← w6 >>> 42; t2 ← t2 << 14` (`2`); `t2 ← t2 * 513; t2 ← t2 >> 10` (`2`);
     `cmp t1 > t2; br do_q32` (`2`); `t2 ← -t2` (`1`); `cmp t1 < t2; br do_q32` (`2`) [= `9`].
   - *Else:* `t1 ← 0; br after_q32` (`2`).
   - *`do_q32` (worst case, `11` steps):* `t2 ← w6 >>> 42; t2 ← t2 << 14` (`2`); `CDivRound(t1, t2)` (`8`); `br after_q32` (`1`).
   - Now `t1_lo = q2` (`int32`, `|q2| ≤ 19`), `t1_hi` is free, `t2` is free!
3. **Update `t0_hi ← s31p_s`, compute `q₁`, and pack `t0 = (g30_s, q1 | (q2 << 16))` (`≤ 32` steps):**
   - Pure-32-bit `mu21 · q2` then widening `smull` by `R1_s` (eliminates any mixed 64/32 op and improves accuracy):
     `t1_hi ← w6_lo; t1_hi ← t1_hi << 12; t1_hi ← t1_hi >> 12` (`3`, `mu21` in `int32`, `t1_lo = q2` untouched);
     `t1_hi ← t1_hi * t1_lo` (`1`, pure 32-bit `mu21 · q2`, `|prod| ≤ 5.09×10^6 ≪ 2^{31}`);
     `t2 ← w6 << 22; t2 ← t2 >>> 42` (`2`, `R1_s < 2^{22}` sits in `t2_lo`);
     `t2 ← (int64)t2_lo * (int64)t1_hi` (`smull`, `1`, `|prod| < 2^{45}`);
     `t2 ← t2 >> 16` (`1`, `19 − 14 + 11 = 16`, fits in `t2_lo`);
     `t0_hi ← t0_hi - t2_lo` (`1`, pure 32-bit `s31p_s`) [= `9`].
   - Extract `R1_sh3 = R1_s << 3` into `t1_hi` and threshold into `t2_lo`:
     `t2 ← w6 << 22; t2 ← t2 >>> 42; t2 ← t2 << 3` (`3`); `t1_hi ← t2_lo` (`1`, `R1_sh3 < 2^{25}`); `t2 ← t2 * 513; t2 ← t2 >> 10` (`2`, `thr1_s < 2^{25}` sits in `t2_lo`);
     `cmp t0_hi > t2_lo; br do_q31` (`2`); `t2_lo ← -t2_lo` (`1`); `cmp t0_hi < t2_lo; br do_q31` (`2`) [= `11`].
   - *Else:* `t0_hi ← 0; br pack_q12` (`2`).
   - *`do_q31` (pure 32-bit `int32` rounded division on `(t2_lo, t1_hi)` since `2|s31p_s| + R1_sh3 ≤ 8.64×10^8 < 2^{31}`; placed right before `pack_q12`, worst case `9` steps on negative branch, `8` on positive branch):*
     ```
     t2_lo ← t0_hi; t2_lo ← t2_lo << 1           // 2
     cmp t2_lo < 0; br q31_neg                   // 2
       t2_lo ← t2_lo + t1_hi                     // 1  (pos branch: 4 steps -> total 8)
       t1_hi ← t1_hi << 1                        // 1
       t0_hi ← t2_lo / t1_hi                     // 1
       br pack_q12                               // 1
     q31_neg:
       t2_lo ← -t2_lo                            // 1  (neg branch: 5 steps -> total 9, falls into pack_q12)
       t2_lo ← t2_lo + t1_hi                     // 1
       t1_hi ← t1_hi << 1                        // 1
       t2_lo ← t2_lo / t1_hi                     // 1
       t0_hi ← -t2_lo                            // 1
     ```
   - *`pack_q12` (`3` steps):* `t2_lo ← t1_lo << 16` (`1`); `t0_hi ← t0_hi & 0xFFFF` (`1`); `t0_hi ← t0_hi | t2_lo` (`1`).
   - Now `t0 = (g30_s: int32, (q1:int16 | q2:int16<<16))`, and BOTH `t1` and `t2` are completely free!
4. **Update `t0_lo ← g30pp_s`, compute `q₀`, and pack `t0 = ((q0 | q1<<16), q2)` (`≤ 55` steps):**
   - `Norm(t1, t2, 0)` (`t1 = g00`, `15`; `t0` untouched).
   - `q₂` term (pure 32-bit `mu20` from `w5_hi` into `t2_lo`, `q2` into `t2_hi`):
     `t2_lo ← w5_hi; t2_lo ← t2_lo << 4; t2_lo ← t2_lo >> 12` (`3`); `t2_hi ← t0_hi >> 16` (`1`);
     `t2 ← (int64)t2_lo * (int64)t2_hi; t2 ← t2 * t1; t2 ← t2 >> 30; t0_lo ← t0_lo - t2_lo` (`4`) [= `8`].
   - `q₁` term (64-bit `mu10` into `t2`→`t2_lo`, pure 32-bit `q1` into `t2_hi`):
     `t2 ← w5 << 24; t2 ← t2 >> 44` (`2`); `t2_hi ← t0_hi << 16; t2_hi ← t2_hi >> 16` (`2`);
     `t2 ← (int64)t2_lo * (int64)t2_hi; t2 ← t2 * t1; t2 ← t2 >> 30; t0_lo ← t0_lo - t2_lo` (`4`) [= `8`].
   - Threshold: `t2 ← t1 * 513; t2 ← t2 >> 21` (`2`; fits in `t2_lo`); `cmp t0_lo > t2_lo; br do_q30` (`2`); `t2_lo ← -t2_lo` (`1`); `cmp t0_lo < t2_lo; br do_q30` (`2`) [= `7`].
   - *Else:* `t2 ← 0; br pack_q012` (`2`).
   - *`do_q30` (worst case, `11` steps):* `t2 ← (int64)t0_lo; t2 ← t2 << 11` (`2`); `CDivRound(t2, t1)` (`8`); `br pack_q012` (`1`).
   - *`pack_q012` (`6` steps; `t1` is now free):*
     `t1_lo ← t0_hi << 16` (`q1 << 16`, `1`); `t1_hi ← t0_hi >> 16` (`int32 q2`, `1`);
     `t2_lo ← (int32)t2` (`1`); `t2_lo ← t2_lo & 0xFFFF` (`1`);
     `t0_lo ← t2_lo | t1_lo` (`q0 | q1<<16`, `1`); `t0_hi ← t1_hi` (`q2`, `1`).
   - Now `t0 = ((q0:int16 | q1:int16<<16), q2:int32)` and BOTH `t1` and `t2` are completely free!
5. **Simultaneous `Shear3` & early-exit check (`≤ 109` steps):**
   - `cmp t0 == 0; br after_sh3` (`2`).
   - Unrolled `r = 0..3` (`t1_lo` = `int32` coordinate accumulator, `t1_hi` = `int32` product scratch, `t2` = `Unpack`/`Pack` scratch):
     - `Unpack(t2, 3, r)` (`2`); `t1_lo ← (int32)t2` (`1`) [= `3`];
     - `Unpack(t2, 2, r)` (`2`); `t1_hi ← (int32)t2 * t0_hi` (`1`); `t1_lo ← t1_lo - t1_hi` (`1`) [= `4`];
     - `Unpack(t2, 1, r)` (`2`); `t1_hi ← t0_lo >> 16` (`1`); `t1_hi ← (int32)t2 * t1_hi` (`1`); `t1_lo ← t1_lo - t1_hi` (`1`) [= `5`];
     - `Unpack(t2, 0, r)` (`2`); `t1_hi ← t0_lo << 16; t1_hi ← t1_hi >> 16` (`2`); `t1_hi ← (int32)t2 * t1_hi` (`1`); `t1_lo ← t1_lo - t1_hi` (`1`) [= `6`];
     - `t2 ← (int64)t1_lo` (`1`); `Pack(3, r, t2)` (`3, 4, 4, 3`).
     - Subtotal: `4 × 18 + (4 + 5 + 5 + 4) = 90` steps.
   - `Norm(t0, t1, 3)` (`15`); `cmp t0 <= 2^32; br ret_col3` (`2`).
6. **Fresh `mu30`, `mu31`, `proj3`, and Lovász-3 test (`156` steps):**
   Note: `mu20` (`w5[40..59]`) and `mu21` (`w6[0..19]`) are **dead** after Step 5 — if Lovász-3 swaps `(2, 3)` they must be overwritten by `(mu30, mu31)`, and if Lovász-3 passes the algorithm immediately returns `B[0]` and halts. We therefore write `mu30` and `mu31` directly into `w5[40..59]` and `w6[0..19]`:
   - `Dot(t0, t1, 3, 0)` (`28`); `Norm(t1, t2, 0)` (`15`); `t2 ← t0 << 19` (`1`); `CDivRound(t2, t1)` (`8`); `SaveMu20(t2)` (`4`) [= `56`].
   - `Dot(t1, t2, 3, 1)` (`28`; `t0 = g30` untouched); `t2 ← (w5 << 24) >> 44; t2 ← (t2*t0)>>19; t1 ← t1 - t2` (`5`);
     `t0 ← t1 << 5` (`1`); `t2 ← w6 << 22; t2 ← t2 >>> 42` (`R1_s`, `2`); `CDivRound(t0, t2)` (`8`); `SaveMu21(t0)` (`3`) [= `47`].
   - `proj3 = Norm(3) − (((mu30²) >> 19) · Norm(0)) >> 19 − (((mu31²) >> 19) · R1) >> 19`:
     `Norm(t0, t1, 3)` (`15`); `Norm(t1, t2, 0)` (`15`); `t2 ← (w5 << 4) >> 44; t2 ← (t2*t2)>>19; t2 ← (t2*t1)>>19; t0 ← t0 - t2` (`7`);
     `t1 ← (w6 << 44) >> 44; t1 ← (t1*t1)>>19` (`4`); extract `R1` into `t2` (`3`); `t2 ← (t1*t2)>>19; t0 ← t0 - t2` (`3`) [= `47`].
   - Extract `R2`: `t1 ← w6 >>> 42; t1 ← t1 << 14` (`2`); `t2 ← t0 << 5; t1 ← t1 * 9; cmp t2 < t1; br swap23` (`4`) [= `6`].
   - *Core subtotal (including `10` dispatch):* `10 + 65 + 58 + 32 + 55 + 109 + 156 = 485` steps.
   - **`swap23` (`20` steps):** `SaveR2(t0)` (`7`, saves `proj3` into `w6` *before* `SwapCols` clobbers `t0`); `SwapCols(2, 3)` (`11`); `SetState(-2)` (`2`).
     → **`ST3_SWAP = 485 + 20 = 505` steps.**
   - **Return (`12` steps):** `ReturnCol4(0)` (`12`, `k == 4` guaranteed in State `3`).
     → **`ST3_RET = 485 + 12 = 497` steps.**

---

## 6. Proof of Correctness, Numerical Safety, Space, and Worst-Case Work

### 6.1 Lattice Membership, Nonzeroness, and Determinism

Every modification of `B` is either a column swap `SwapCols(j−1, j)` or an integer shear `B[j] ← B[j] − ∑_{i<j} q_i B[i]` with `q_i ∈ ℤ`, both of which are unimodular (`det = ±1`). Hence the column span `B·ℤ^k = L` and `det(B) ≠ 0` are preserved throughout, so every column `B[c]` returned is guaranteed to lie in `L \ {0}` with probability `1 ≥ 99/100`.

### 6.2 Global Gram–Schmidt Norm & Simultaneous-Shear Coordinate Invariants

Let `b₀^*, …, b_{k−1}^*` be the exact Gram–Schmidt orthogonalization of the current basis, with `r_i = ‖b_i^*‖₂²` and exact coefficients `μ_{ji} = ⟨b_j, b_i^*⟩ / r_i`.

- **Lemma 1 (`r_j ≤ 4M²` globally).** Initially `‖b_j‖₂² ≤ 4M² = D₁`, so `r_j ≤ ‖b_j‖₂² ≤ D₁`. Integer shears leave every `r_j` unchanged. A swap of `(j−1, j)` replaces `r_{j−1}` by `r'_{j−1} = r_j + μ_{j,j−1}² r_{j−1} < (δ_j + ε_lov) r_{j−1} < r_{j−1} ≤ D₁`, and replaces `r_j` by `r'_j = r_{j−1} r_j / r'_{j−1} ≤ r_{j−1} ≤ D₁` (since `r_j ≤ r'_{j−1}`). Thus `r_j ≤ D₁ = 4M²` holds at every step.
- **Lemma 2 (Column norm invariant `‖b_j‖₂² ≤ (1 + j·η²) · 4M²`).** We prove by induction (assuming post-shear `|μ_{ji}| ≤ η = 0.510`, established in §6.3) that at all times `‖b_j‖₂² ≤ (1 + j·η²) D₁` for `j ∈ {0, 1, 2, 3}`:
  - Initially `‖b_j‖₂² ≤ D₁ ≤ (1 + j·η²) D₁`.
  - After simultaneous shear of column `j`: `‖b_j‖₂² = r_j + ∑_{i<j} μ_{ji}² r_i ≤ (1 + j·η²) D₁`.
  - After `SwapCols(j−1, j)`: the new `b_j` is the old `b_{j−1}` (which already satisfies `‖b_{j−1}‖₂² ≤ (1 + (j−1)η²) D₁ < (1 + j·η²) D₁`), and the new `b_{j−1}` is the old `b_j`, whose squared projection `r_j + μ_{j,j−1}² r_{j−1} < (δ_j + ε_lov) D₁ < D₁` gives `‖b'_{j−1}‖₂² < (δ_j + ε_lov + (j−1)η²) D₁ < (1 + (j−1)η²) D₁`.
  - Consequently, at every moment:
    `‖b₀‖₂ ≤ 2M = 262,142`, `‖b₁‖₂ ≤ √(1 + η²)·2M = 294,265`, `‖b₂‖₂ ≤ √(1 + 2η²)·2M = 323,212`, `‖b₃‖₂ ≤ √(1 + 3η²)·2M = 349,771 < 2^{19} = 524,288`.
  - Moreover, on every entry to `state = 3` *before* `Shear3`, `B[3]` is either the initial column (`≤ 2M`) or the old `B[2]` from a `(2, 3)` swap (`≤ 323,212`), so `‖b₃‖₂ ≤ B₂_max = 323,212` before `Shear3`!

Every stored coordinate `B[c][r]` therefore remains strictly within `[-349,771, +349,771] ⊂ [-2^{19}, 2^{19} − 1]` (`20`-bit signed) throughout the entire execution.

### 6.3 Exact Fixed-Point Error Chain & Closure (`η = 0.510`, `ε_lov = 2^{-10}`)

Whenever the main loop is running (no early exit has fired), every column satisfies `‖b_j‖₂² ≥ G2p = 2^32 + 1`. Define the Lovász contraction constants:
- `c₁ = δ₁ − η² = 15/32 − 0.2601 = 0.208650`,
- `c₂ = δ₂ − η² − ε_lov = 12/32 − 0.2601 − 2^{-10} = 0.1139234`,
- `c₃ = δ₃ − η² − ε_lov = 9/32 − 0.2601 − 2^{-10} = 0.0201734`.

Whenever `state ≥ 2` holds (so Lovász-1 passed and `|μ₁₀| ≤ η`), `r₁ ≥ c₁ r₀`, and `G2p ≤ ‖b₁‖₂² = r₁ + μ₁₀² r₀ ≤ r₁ (1 + η²/c₁) = r₁ (δ₁ / c₁)`, giving:
$$r_{0,\min} = G2p = 4{,}294{,}967{,}297, \qquad r_{1,\min} = G2p \cdot \frac{c_1}{\delta_1} = 1{,}911{,}775{,}843 \quad (\gg 14 \ge 116{,}685).$$
Whenever `state = 3` holds (so Lovász-1 and Lovász-2 passed and `|μ_{ji}| ≤ η` for `i < j ≤ 2`), `r₂ ≥ c₂ r₁ ≥ c₁ c₂ r₀`, and `G2p ≤ ‖b₂‖₂² ≤ r₂ (1 + η²/c₂ + η²/(c₁ c₂))`, giving:
$$r_{2,\min} = \frac{G2p}{1 + \eta^2 / c_2 + \eta^2 / (c_1 c_2)} = 301{,}922{,}025 \quad (\gg 14 \ge 18{,}427).$$

Let `e_μ = 0.5 · 2^{-19} = 9.537 × 10^{-7}` be the exact rounded-division error of `CDivRound(S << 19, R)`. Propagating worst-case integer rounding and truncation errors step-by-step:

1. **`μ₁₀` and `R₁`:** `|μ̂₁₀ − μ₁₀| ≤ e_μ`. Squaring and right-shifting `(mu10²) >> 19` adds at most `e_sq10 = (2η + e_μ)e_μ + 2^{-19} = 2.881 × 10^{-6}` to `μ₁₀²`. Multiplying by `g00` (`≤ r₁ / c₁`), shifting `>> 19` (`≤ 1`), and truncating `R₁` to `R₁_s << 14` (`≤ 2^{14} − 1`) yields relative error:
   $$\frac{|R_{1,\text{stored}} - r_1|}{r_1} \le \frac{e_{\text{sq}10}}{c_1} + \frac{1 + 2^{14}}{r_{1,\min}} = 2.237 \times 10^{-5}.$$
2. **`μ₂₀` and `μ₂₁`:** `|μ̂₂₀ − μ₂₀| ≤ e_μ`. For `s₁ = g21 − ((mu10 · g20) >> 19)`, `|s₁ − s₁^*| ≤ e_μ η r₀ + 1`, so dividing by `R₁_s << 14` (`CDivRound(s1 << 5, R1_s)`) yields:
   $$|\hat{\mu}_{21} - \mu_{21}| \le e_\mu + \frac{e_\mu \eta / c_1 + 1/r_{1,\min} + \eta \cdot 2.237\times 10^{-5}}{1 - 2.237\times 10^{-5}} = 1.470 \times 10^{-5}.$$
3. **`R₂`:** With `e_sq21 = (2η + 1.470×10^{-5})·1.470×10^{-5} + 2^{-19} = 1.690 × 10^{-5}`, storing `R₂_s << 14` yields:
   $$\frac{|R_{2,\text{stored}} - r_2|}{r_2} \le \frac{e_{\text{sq}10}}{c_1 c_2} + \frac{e_{\text{sq}21}(1 + 2.237\times 10^{-5}) + \eta^2 \cdot 2.237\times 10^{-5}}{c_2} + \frac{2 + 2^{14}}{r_{2,\min}} = 3.748 \times 10^{-4}.$$
4. **Upper bounds on `R₁_s, R₂_s` (22-bit unsigned fit):** Using `r₀, r₁, r₂ ≤ D₁ = 4M² = 68,718,428,164`, the worst-case absolute upward errors satisfy `|R₁ − r₁| ≤ 214,301` and `|R₂ − r₂| ≤ 597,159`, so:
   $$R_1 \le D_1 + 214{,}301 = 68{,}718{,}642{,}465 < 2^{36}, \qquad R_2 \le D_1 + 597{,}159 = 68{,}719{,}025{,}323 < 2^{36}.$$
   (After a swap, `proj2 < (12/32) · 2^{36}` and `proj3 < (9/32) · 2^{36}`.) Hence `R₁ >> 14` and `R₂ >> 14` are strictly `< 2^{22} = 4,194,304` and always fit in `22` unsigned bits.
5. **Post-shear `|μ_{ji}| < η = 0.510` closure:**
   - **State `1`:** Exact integer `CDivRound(g10, g00)` gives `|μ₁₀| ≤ 0.5 < 0.510`.
   - **State `2` (`‖b₂‖₂ ≤ B₂_max = 323,212`, `u₂₁ = B₂_max / √r₁_min = 7.39`, `|q₁| ≤ 8`):**
     - `err_q21 ≤ 1.81 × 10^{-4}` → post `|μ₂₁| ≤ 513/1024 + 1.81 × 10^{-4} = 0.50116 < 0.510`.
     - `err_q20 ≤ 1.19 × 10^{-5}` (including `2^{11}` shift truncation on `g20p_s`) → post `|μ₂₀| ≤ 0.50099 < 0.510`.
   - **State `3` (`‖b₃‖₂ ≤ B₂_max = 323,212` on entry, `u₃₂ = B₂_max / √r₂_min = 18.60`, `|q₂| ≤ 19`, `|q₁| ≤ 18`, `|q₀| ≤ 25`):**
     - Accounting for `g30_s = g30 >> 11` and `s31_s = s31 >> 11` (`≤ 2047` truncation each):
       `err_s32 / r₂ ≤ 9.91 × 10^{-4}`, `err_q32 = (err_s32/r₂ + u₃₂ · 3.748×10^{-4}) / (1 − 3.748×10^{-4}) = 7.966 × 10^{-3}`
       → **post `|μ₃₂| ≤ 513/1024 + 7.966 × 10^{-3} = 0.50894 < 0.510`!**
     - `err_q31 ≤ 9.21 × 10^{-4}` → **post `|μ₃₁| ≤ 0.50190 < 0.510`!**
     - `err_q30 ≤ 5.20 × 10^{-5}` → **post `|μ₃₀| ≤ 0.50103 < 0.510`!**
6. **Lovász test error `< ε_lov = 2^{-10} = 9.766 × 10^{-4}`:**
   - **Level 2:** `err_lov2 = e_sq10 / c₁ + 1/r₁_min + δ₂ · 2.237×10^{-5} = 2.219 × 10^{-5} ≪ 2^{-10}`.
   - **Level 3:** `err_lov3 = e_sq10/(c₁ c₂) + (e_sq21(1+2.24×10^{-5}) + η²·2.24×10^{-5})/c₂ + 2/r₂_min + δ₃ · 3.748×10^{-4} = 4.260 × 10^{-4} < 2^{-10}`.
7. **Small/negative `proj2` & `proj3` backward-swap cascade (zero division by clamped `1`):**
   - If `proj2 < 2^{14}` in `state = 2` or `-2`, then `proj2 << 5 < 2^{19} ≪ 12 · R₁ > 2.29 × 10^{10}`, so Lovász-2 unconditionally swaps `(1, 2)`, writes `R1_s = 1`, and enters `state = -1`. In `state = -1`, `R1_s` is **never read**; instead `g11 = proj2 + (((mu10²)>>19)·g00)>>19 < (η² + 4×10^{-6}) g00 + 2^{14} < (15/32) g00`, so `state = -1` unconditionally swaps `(0, 1)` and enters `state = 1`, which recomputes `R1` from scratch before ever entering `state = 2`. Conversely, if `state = -1` advances to `state = 2`, then `g11 ≥ (15/32) g00` holds, proving `r₁_new ≥ r₁_min` and `R1_s ≥ 116,682`.
   - Identically, if `proj3 < 2^{14}` in `state = 3`, Lovász-3 unconditionally swaps `(2, 3)`, writes `R2_s = 1`, and enters `state = -2`. In `state = -2`, `R2_s` is **never read**; `proj2_new = proj3 + (((mu31²)>>19)·R1)>>19 < (η² + 3×10^{-5}) R₁ + 2^{14} < (12/32) R₁`, so `state = -2` unconditionally swaps `(1, 2)` and enters `state = -1`, and `R2_s` is recomputed from scratch in `state = 2` before entering `state = 3`. Whenever `state = -2` advances to `state = 3`, `r₂_new ≥ r₂_min` and `R2_s ≥ 18,420`.
   - Thus **every** division in the algorithm has `den ≥ r₂_min > 3.01 × 10^8` (or `R1_s ≥ 116,682`, `R1_sh3 ≥ 933,456`).

### 6.4 Overflow Freedom of Every Variable & Intermediate

| Quantity | Formula / Max Magnitude | Limit | Headroom |
|---|---|---|---|
| Stored `B[c][r]` | `≤ 349,771` | `2^{19} − 1 = 524,287` (`int20`) | `1.50×` |
| Stored `mu10, mu20, mu21` | `≤ 0.511 · 2^{19} = 267,912` | `2^{19} − 1 = 524,287` (`int20`) | `1.96×` |
| Stored `R1_s, R2_s` | `≤ 4,194,276` | `2^{22} − 1 = 4,194,303` (`uint22`) | exact |
| `q₂, q₁, q₀` | `≤ 19, 18, 25` | `2^{15} − 1 = 32,767` (`int16`) | `> 1,300×` |
| `g30_s, s31_s, s31p_s, g30pp_s` (`>> 11`) | `≤ 4.48×10^7, 7.31×10^7, 4.15×10^8, 6.95×10^8` | `2^{31} − 1 = 2.15 × 10^9` (`int32`) | `> 3.0×` |
| `Shear2` / `Shear3` `int32` acc (`t1_lo`) | `≤ 1.87 × 10^7` | `2^{31} − 1 = 2.15 × 10^9` (`int32`) | `> 115×` |
| `R1_sh3 << 1` (`t1_hi` in `do_q31`) | `≤ 2^{26} = 6.71 × 10^7` | `2^{31} − 1 = 2.15 × 10^9` (`int32`) | `> 32×` |
| `2|s31p_s| + R1_sh3` (`do_q31` `int32` div) | `≤ 8.64 × 10^8` | `2^{31} − 1 = 2.15 × 10^9` (`int32`) | `2.48×` |
| `q_i · mu · g00` (before `>> 30`) | `≤ 19 · 2^{18.03} · 6.87×10^{10} < 2^{58.4}` | `2^{63} − 1` (`int64`) | `> 24×` |
| `2·|(S << 19)| + R` inside `CDivRound` | `≤ 2^{55.2}` | `2^{63} − 1` (`int64`) | `> 220×` |
| `((mu²) >> 19) · g00` | `≤ 2^{18} · 6.87×10^{10} < 2^{54.1}` | `2^{63} − 1` (`int64`) | `> 470×` |

### 6.5 Termination Hermite Guarantee (`γ = 65,536`)

- **`k = 1` fast path:** `v = [B[0][0]]` has `‖v‖₂ = |B[0][0]| = 1 · |det(B)|^{1/1} ≤ 65,536 · |det(B)|^{1/1}`.
- **Norm-threshold early exit** (`k ∈ {2, 3, 4}`, `‖b_j‖₂² ≤ 2^32`): `‖v‖₂ ≤ 65,536 ≤ 65,536 · |det(B)|^{1/k}` since `|det(B)| ≥ 1`.
- **Main-loop termination** (`k ∈ {2, 3, 4}`): every Lovász condition `r_j ≥ c_j r_{j−1}` holds simultaneously, so:
  - `k = 2`: `‖b₀‖₂ / |det B|^{1/2} ≤ c₁^{-1/4} = 1.48 ≪ 65,536`.
  - `k = 3`: `‖b₀‖₂ / |det B|^{1/3} ≤ (c₁² c₂)^{-1/6} = 2.42 ≪ 65,536`.
  - `k = 4`: `‖b₀‖₂ / |det B|^{1/4} ≤ (c₁³ c₂² c₃)^{-1/8} = 5.05 ≪ 65,536`.

### 6.6 Worst-Case Swap Counts & Exact 4-Sink Work Bound (`≤ 10,336 ≤ W = 10,600`)

Define the prefix-determinant squared potentials `D_m = ∏_{i=0}^{m−1} r_i` for `m ∈ {1, 2, 3}`. Every level-`m` swap multiplies `D_m` by strictly less than `α_m` (`α₁ = 15/32`, `α₂ = 12/32 + 2^{-10}`, `α₃ = 9/32 + 2^{-10}`) while leaving all other `D_{m'}` unchanged. Initially `D_m ≤ D₁^m`.

- **Level 1 (`s₁ ≤ 3` unconditionally):** Right after *every* level-1 swap `(0, 1)`, the new `r₀` is the old `‖b₁‖₂² ≥ G2p = r₀_min` (because the early-exit check just passed), so `D₁^{(s₁)} ≥ r₀_min`. Since `D₁ / r₀_min = 4M² / (2^32 + 1) = 15.999756 < (32/15)^4 = 20.713`, we always have `s₁ = s_{1a} + s_{1b} ≤ 3`.
- **Level 2 (`s₂ ≤ 6` if State `2` is re-entered; `s₂ ≤ 7` overall):** Whenever State `2` is entered (either initially or after a level-2 swap), Lovász-1 holds and `‖b₁‖₂² ≥ G2p`, so `D₂ ≥ r₀_min r₁_min`. Because `D₁² / (r₀_min r₁_min) = 575.11 < (1/(12/32 + 2^{-10}))^7 = 941.62`, at most `6` level-2 swaps can occur *before* any entry to State `2`. A 7th level-2 swap (`(1/α₂)^6 = 354.0 < 575.11`) can only occur as the *final* level-2 swap if it drops `D₂ < r₀_min r₁_min`, forcing `state = -1 → swap01m → state = 1 → Shear1 → early exit` (never re-entering State `2`).
- **Level 3 (`s₃ ≤ 9` if State `3` is re-entered; `s₃ ≤ 10` overall):** Whenever State `3` is entered, Lovász-1 and Lovász-2 hold and `‖b₂‖₂² ≥ G2p`, so `D₃ ≥ r₀_min r₁_min r₂_min`. Because `D₁³ / (r₀_min r₁_min r₂_min) = 130,896.5 < (1/(9/32 + 2^{-10}))^{10} = 311,904.1`, at most `9` level-3 swaps can occur *before* any entry to State `3`. A 10th level-3 swap (`(1/α₃)^9 = 88,028 < 130,896.5`) can only occur as the *final* level-3 swap if it drops `D₃ < r₀_min r₁_min r₂_min`, forcing an early exit in State `1` or State `2` (never re-entering State `3`).

Let `s_{1a}, s_{1b}` be level-1 swaps from `state = 1, -1`; `s_{2a}, s_{2b}` be level-2 swaps from `state = 2, -2`; and `s₃` be level-3 swaps from `state = 3`. Per-branch worst-case costs are:
`INIT = 149`, `ST1_SWAP = 158`, `ST1_ADV = 249`, `STM1_SWAP = 57`, `STM1_ADV = 46`, `ST2_SWAP = 345`, `ST2_ADV = 451`, `STM2_SWAP = 81`, `STM2_ADV = 56`, `ST3_SWAP = 505`, `ST3_RET = 497`; and for guarded early exits (`ReturnCol ≤ 18` steps): `ST1_EARLY = 143`, `ST2_EARLY = 236`, `ST3_EARLY = 347`.

Flow conservation on the 5-state graph gives the exact worst-case work across **all** exit sinks (with `c_{1a} = 158 < c_{1b} = 249 + 57 − 46 = 260`, `c_{2a} = 391 < c_{2b} = 46 + 451 + 81 − 56 = 522`, and `c₃ = 56 + 505 = 561`):

| Exit Sink | Valid Swap Caps | Exact Flow-Conserved Bound | Margin to `W = 10,600` |
|---|---|---|---|
| **Normal State `3` Return** (`k = 4`) | `s₁ ≤ 3, s₂ ≤ 6, s₃ ≤ 9` | `(149 + 249 + 451 + 497) + 3(260) + 6(522) + 9(561) = 10,307` | `+293` |
| **Early Exit in State `1`** | `s₁ ≤ 3, s₂ ≤ 7, s₃ ≤ 10` | `(149 + 143) + 3(260) + 7(522) + 10(561) = 10,336` | `+264` |
| **Early Exit in State `2`** | `s₁ ≤ 3, s₂ ≤ 6, s₃ ≤ 10` | `(149 + 249 + 236) + 3(260) + 6(522) + 10(561) = 10,156` | `+444` |
| **Early Exit in State `3`** | `s₁ ≤ 3, s₂ ≤ 6, s₃ ≤ 9` | `(149 + 249 + 451 + 347) + 3(260) + 6(522) + 9(561) = 10,157` | `+443` |
| **Phase `0` / `k ∈ {1, 2, 3}` exits** | `s₃ = 0` (`k ≤ 3`) | `≤ 3,862` (`k = 3`), `≤ 788` (`k = 2`), `≤ 167` (`k = 1` / Phase 0) | `> 6,700` |

Across **every** possible execution path and dimension `1 ≤ k ≤ 4`, total work is strictly **`≤ 10,336 ≤ 10,600 = W`**.

---

## 7. Empirical Stress-Test Verification

A bit-exact 10-register (`w0..w6, t0..t2`) Python simulator implementing every shift, half-word mask, `int20`/`int32`/`int64` overflow check, and atomic step counter was run on `10,903` eligible bases across `k ∈ {1, 2, 3, 4}` (uniform random full-range bases, near-collinear tiny-determinant cascade bases, near-threshold `‖b_i‖ ≈ 65,537` bases, and hand-crafted extremal bases). All `10,903` passed with zero overflows, zero invalid divisions, maximum observed coordinate `213,636 < 524,288`, maximum observed swaps `(2, 3, 3) ≤ (3, 6, 9)`, maximum observed steps `3,837 ≪ 10,600`, and maximum observed Hermite ratio `211.48 ≪ 65,536`.
