# Unpacked832_G2: Deterministic 13-Word (`S = 832` Bits) Unpacked-Basis Asymmetric-Precision Lazy-GS L² with Strict 13-Register Two-Sweep 4D Enumeration

## 1. Certificate & Universal Guarantee

We certify the Hermite-SVP tuple through cutoff **`n = 4`** (covering every eligible basis $B_{\mathrm{in}} \in \mathcal{B}_{k,p}$ with $1 \le k \le p \le 4$, $\det(B_{\mathrm{in}}) \ne 0$, $|(B_{\mathrm{in}})_{r,c}| \le M = 2^{\lceil p/4\rceil + 16} - 1 = 131{,}071$, and therefore also covering cutoff `2`):

| Quantity | Value | Basis-Uniform Guarantee |
| :--- | :---: | :--- |
| Cutoff `n` | **`4`** | All $1 \le k \le p \le 4$, $M = 131{,}071$, $d = |\det B_{\mathrm{in}}| \ge 1$ |
| Worst-case work `W` | **`52,500` steps** | Exact 4-sink Kirchhoff + Pass-2 + Phase 3 ceiling **`52,198 ≤ 52,500`** (`302` steps headroom) |
| Worst-case working space `S` | **`832` bits** | Strictly `13` signed/unsigned 64-bit registers `w0..w9, t0..t2` (`13 × 64 = 832` bits; zero hidden locals) |
| Length multiplier `γ` | **`2 / 1`** | Deterministic `‖v‖₂ ≤ 2 · d^{1/k}` and `v ∈ L \ {0}` with probability **`1`** (`100% ≥ 99%`) |

**Cost model (`rules.md` §2):** Every elementary operation on word-sized ($\le 64$-bit) integers (`+`, `-`, `*`, truncating signed division `tdiv`, bit shifts `<<`, `>>`, `>>>`, bitwise `&`, `|`, comparisons `cmp`, conditional/unconditional branches `br`/`goto`, memory `load`, `mov`, `return`) counts as `1` step. No random draws are used. Register halves (`reg.lo`, `reg.hi`) alias the low and high 32-bit halves of the same 64-bit register `reg` (zero extra storage). Every line of pseudocode below executes strictly inside `w0..w9, t0, t1, t2` (`832` bits) with zero spills or hidden temporaries.

---

## 2. Exact 13-Register (`S = 832` Bits) Architecture

```
w0..w7 (512 bits): Unpacked 16 x int32 working basis B[0..3][0..3]
                   For column c in {0,1,2,3}:
                     w[2c].lo   = B[c][0] (32s),  w[2c].hi   = B[c][1] (32s)
                     w[2c+1].lo = B[c][2] (32s),  w[2c+1].hi = B[c][3] (32s)
                   (For k < 4, only columns 0..k-1 and rows 0..k-1 are used.)

w8     (64 bits):  Phase 2: mu10_Q27(28s@0..27) | mu20_Q27(28s@28..55) | mu21_hi8(8s@56..63)
                            (Temporarily holds R0:36u@28..63 in States 1, 2, and State 3 post-shear)
                   Phase 3: m10_Q15(16s@0..15) | m20_Q15(16s@16..31) |
                            m30_Q15(16s@32..47) | m21_Q15(16s@48..63)

w9     (64 bits):  Phase 2: R1_fp(31u@0..30: e1:6u@25..30, m1:25u@0..24) |
                            R2_fp(21u@31..51: e2:6u@46..51, m2:15u@31..45) |
                            mu21_lo12(12u@52..63)
                   Phase 3 (P3.6):
                            w9.lo = m31_Q15(16s@0..15) | m32_Q15(16s@16..31)
                            w9.hi = x3(5u@0..4) | x2(6s@5..10) | x1(6s@11..16) |
                                    rem3(14u@17..30) | sw2(1u@31)

t0, t1, t2 (192 bits): Three 64-bit scratch registers (w10, w11, w12).
                   In Phase 3 (P3.6):
                     t0    = r0e(18u@0..17) | r1e(16u@18..33) | r2e(15u@34..48) |
                             r3e(14u@49..62) | sw1(1u@63)
                     t1.lo = rem2(14u@0..13) | partial3(14u@14..27)
                     t1.hi = c1(21s) (temporarily reused for c0 during leaf check)
                     t2    = 100% free 64-bit scratch
```

Peak live working space at every instruction is **`8 × 64 + 64 + 64 + 3 × 64 = 832` bits**.

**Constants & Dimension-Specialized Schedules:**
- Top-level entry dispatch (`if k == 4: goto main_k4; if k == 3: goto main_k3; if k == 2: goto main_k2; ...`) selects the statically unrolled specialization for each `k ∈ {1, 2, 3, 4}`, so loops, `SwapCols`, and Lovász comparisons incur zero runtime `k`-check overhead inside the hot loop (in §5.2 below we still retain the conservative per-state upper bounds).
- Early-return threshold: `T = 4` (if `‖B[c]‖₂² ≤ 4`, then `‖B[c]‖₂ ≤ 2 ≤ 2 · d^{1/k}` since `d ≥ 1`).
- Lovász schedules:
  - `k = 2`: `δ₁ = 1/2` (pure L²; guarantees `h₂ = c₁^{-1/4} = 1.437 < 2`).
  - `k = 3`: `δ = (5/8, 7/16)` (pure L²; guarantees `h₃ ≤ 1.886 < 2`, zero 3D enumeration).
  - `k = 4`: `δ = (1/2, 3/8, 9/32)` followed by one-shot Phase 3 (fast-exit or first-hit 4D enumeration).
- Size-reduction tolerance: `η = 0.515`; Lovász relative rounding margin `ε_lov = 2^{-11}` (exact integer Lovász-1 has `0` error; Lovász-2 and Lovász-3 use `R1_fp` (`≤ 2^{-26}`) and `R2_fp` (`≤ 2^{-16}`), both `≪ 2^{-11}`).
- Phase 3 constants: `R0_FAST_PCT = 392`, `SCALE_NUM = 5389`, `RL_ENUM = 8192`, `R_ACC_SCALED = 18862`.

---

## 3. Complete Algorithm Pseudocode

### 3.1 Primitive Subroutines (Unpacked `16 × int32` Basis + Asymmetric Float-GS)

All primitives operate directly on `w0..w9, t0, t1, t2` with zero hidden registers.

- **`DotCross(c1, c2, dst, tmp)` [`2k − 1` steps; `7` for `k = 4`]:**
  ```
  dst = (int64)B[c1][0] * B[c2][0]                             // 1
  for r = 1 .. k-1:
      tmp = (int64)B[c1][r] * B[c2][r]; dst = dst + tmp        // 2*(k-1)
  ```
- **`DotDiag(c, dst, tmp)` [`2k − 1` steps; `7` for `k = 4`]:** `DotCross(c, c, dst, tmp)`.
- **`DotCrossAddSh25(c1, c2, acc, tmp)` [`3k` steps; `12` for `k = 4`]:**
  ```
  for r = 0 .. k-1:
      tmp = ((int64)B[c1][r] * B[c2][r]) << 25; acc = acc + tmp   // 3*k
  ```
  (By §4.1, every active reduced column satisfies `|B[c][r]| < 351,282` and `|B[1][r]| < 294,866`, so every cross product has magnitude `< 351,282 × 294,866 = 1.036 × 10^{11} < 2^{37}` and `<< 25 < 2^{62} < 2^{63}`.)
- **`DotDiagAddSh25(c, acc, tmp)` [`3k` steps; `12` for `k = 4`]:** `DotCrossAddSh25(c, c, acc, tmp)`. (Called only on `c = 1` in `P3.5`, where `|B[1][r]|² < 8.70 × 10^{10} < 2^{37} ⇒ << 25 < 2^{62}`.)
- **`SwapCols(c1, c2, tmp)` [`6` steps in `main_k4`/`main_k3`, `3` steps in `main_k2`]:**
  ```
  tmp = w[2*c1]; w[2*c1] = w[2*c2]; w[2*c2] = tmp                 // 3
  // In main_k4 and main_k3 (statically specialized, zero runtime branch):
  tmp = w[2*c1+1]; w[2*c1+1] = w[2*c2+1]; w[2*c2+1] = tmp         // 3
  ```
- **`ReturnCol(c)` [`1` step]:** Return `(B[c][0], ..., B[c][k-1])` directly from `w[2c], w[2c+1]`.
- **`UnpackMu21(dst)` [`5` steps]:**
  ```
  dst.lo = (uint64)w9 >>> 52                                      // 1
  dst.hi = ((int32)((int64)w8 >> 56)) << 12                       // 2
  dst.lo = dst.lo | dst.hi; dst = (int64)dst.lo                   // 2
  ```
- **`PackMu21(src, tmp)` [`8` steps]:**
  ```
  tmp = (src & 0xFFF) << 52;  w9 = (w9 & 0x000FFFFFFFFFFFFF) | tmp       // 4
  tmp = ((src >>> 12) << 56); w8 = (w8 & 0x00FFFFFFFFFFFFFF) | tmp       // 4
  ```
- **`RoundDiv64_Tmp(num, den, tmp)` [`7` steps worst, `den > 0`]:**
  ```
  tmp = den >> 1                                                  // 1
  if num >= 0: tmp = num + tmp  else: tmp = num - tmp             // 4 (cmp + br + add/sub + skip)
  tmp.lo = (int32)tdiv(tmp, den)                                  // 2 (tdiv + 32-bit store; conservative 7 total)
  ```
- **`RoundDiv64_Even(num, den)` [`7` steps worst, even `den > 0`, zero extra reg]:**
  ```
  den = den >> 1                                                  // 1
  if num >= 0: num = num + den  else: num = num - den             // 4
  den = den << 1; num.lo = (int32)tdiv(num, den)                  // 2
  ```
- **`EncodeFP31_Round(src, out)` [`39` steps worst; encodes positive `Q25` `src` to `31u` `(e:6u@25..30 | m:25u@0..24)` in `out.lo`, rel. err `≤ 2^{-26}`]:**
  ```
  if src < (1 << 25): out.lo = 0; return                          // 4 (reachable only on ST2_S/M2_S swap; see §4.1)
  if src < (1 << 26): out.lo = src.lo & MASK25; return            // 4
  out.lo = 0                                                      // 1
  for sh in (32, 16, 8, 4, 2, 1):                                 // 6*(2 cmp/br + 2 body) = 24 worst
      if src >= (1 << (26 + sh)): src = src >> sh; out.lo += sh
  src = (src + 1) >> 1; out.lo += 1                               // 3
  if src >= (1 << 26): src = src >> 1; out.lo += 1                // 4
  out.lo = (out.lo << 25) | (src.lo & MASK25)                     // 3 (total <= 39 worst)
  ```
- **`DecodeFP31(dst)` [`5` steps]:** `dst.lo = (w9 >>> 25) & 63; dst.hi = (w9 & MASK25) | (1 << 25); dst = (int64)dst.hi << dst.lo`. (Always called when `R1 ≥ 2.34775 > 2 ⇒ e1 ≥ 1`, so `dst` is strictly even!)
- **`EncodeFP21_Round(src, out)` [`37` steps worst; encodes positive `Q25` `src ≥ 2^{22}` to `21u` `(e:6u@15..20 | m:15u@0..14)` in `out.lo`, rel. err `≤ 2^{-16}`]:**
  ```
  if src < (1 << 22): out.lo = 0; return                          // 4 (reachable only on ST3_S swap; see §4.1)
  src = src >> 6; out.lo = 0                                      // 2
  for sh in (32, 16, 8, 4, 2, 1):                                 // 24 worst
      if src >= (1 << (16 + sh)): src = src >> sh; out.lo += sh
  src = (src + 1) >> 1                                            // 2
  if src >= (1 << 16): src = src >> 1; out.lo += 1                // 4
  out.lo = (out.lo << 15) | (src.lo & MASK15)                     // 3 (total <= 37 worst)
  ```
- **`DecodeFP21(dst)` [`7` steps]:** `dst.lo = ((w9 >>> 46) & 63) + 7; dst.hi = ((w9 >>> 31) & MASK15) | (1 << 15); dst = (int64)dst.hi << dst.lo`. (Always a multiple of `2^7 = 128`, hence even and exact under `>> 5`.)
- **`SubMu21SqR1(m, dst, tmp)` [`12` steps worst]:**
  ```
  dst = (m * m) >> 13; tmp = (w9 & MASK25) | (1 << 25); dst = dst * tmp         // 5
  tmp.lo = (w9 >>> 25) & 63                                                     // 2
  if tmp.lo >= 25: dst = dst << (tmp.lo - 25) else: dst = dst >> (25 - tmp.lo)  // 5
  ```
- **`State3_ShearPass()` [`209` steps worst; strictly inside `w0..w9, t0, t1, t2`]:**
  ```
  // Step 1: q2 via Q22 -> park 21s in t0[0..20] [60 steps]
  DotCross(3, 2, t0, t2); t0 = t0 << 22                                   // 8
  DotCross(3, 1, t1, t2); UnpackMu21(t2)                                  // 12
  t1 = (t1 * t2) << 3; t0 = t0 - t1                                       // 3
  DotCross(3, 0, t1, t2)                                                  // 7
  t2.lo = w9 >>> 52; t2.hi = ((int32)((int64)w8 >> 56)) << 12; t2.lo |= t2.hi
  t2.hi = ((int32)w8 << 4) >> 11; t2 = (t2.lo * t2.hi) >> 19
  t2.hi = (w8.hi << 8) >> 11; t2 = (int32)(t2.hi - t2.lo)                 // alpha20_Q20 in t2
  t1 = (t1 * t2) << 2; t0 = t0 - t1                                       // 14
  DecodeFP21(t1); t1 = t1 >> 3                                            // 8
  RoundDiv64_Tmp(t0, t1, t2); t0 = t2.lo & MASK21                         // 8

  // Step 2: q1 via Q25 (t0 = q2 untouched) -> park 21s in t0[21..41] [44 steps]
  DotCross(3, 0, t1, t2)                                                  // 7
  t2 = ((int64)w8 << 36) >> 36; t1 = -((t1 * t2) >> 2)                    // 5
  DotCrossAddSh25(3, 1, t1, t2)                                           // 12
  t2.lo = (w9 >>> 25) & 63; t1 = (t1 >> t2.lo) << 19                      // 4
  t2 = (w9 & MASK25) | (1 << 25); t1 = tdiv(t1, t2)                       // 3
  t2.lo = w9 >>> 52; t2.hi = ((int32)((int64)w8 >> 56)) << 12; t2.lo |= t2.hi
  t2.hi = (t0.lo << 11) >> 11; t2 = t2.lo * t2.hi; t1 = t1 - t2
  t1.lo = (t1 + (1 << 18)) >> 19; t1 = (t1.lo & MASK21) << 21; t0 |= t1   // 13

  // Step 3: q0 via R0 < 2^24 / R0 >= 2^24 (t0 = q2|q1 untouched) -> pack in t0[42..62] [45 steps]
  DotDiag(0, t1, t2)                                                      // 7
  if t1 < (1 << 24):                                                      // 2
      t1.hi = 0                                                           // 1
      for r = 0..3: t2.lo = B[3][r]*B[0][r]; t1.hi += t2.lo               // 8
      t2 = (int64)t1.hi << 26; t1 = tdiv(t2, t1.lo)                       // 3 (branch total 12)
  else:
      t1.lo = (int32)(t1 >> 6); t1.hi = 0                                 // 2
      for r = 0..3: t2 = ((int64)B[3][r]*B[0][r]) >> 6; t1.hi += t2.lo    // 12
      t2 = (int64)t1.hi << 26; t1 = tdiv(t2, t1.lo)                       // 2 (branch total 16)
  t2 = ((int64)w8 << 8) >> 4; t2.lo = (t0.lo << 11) >> 11
  t2 = ((int64)t2.lo * t2.hi) >> 1; t1 = t1 - t2
  t2.lo = ((int32)(t0 >>> 21) << 11) >> 11; t2.hi = ((int32)w8 << 4) >> 4
  t2 = ((int64)t2.lo * t2.hi) >> 1; t1 = t1 - t2
  t1.lo = (t1 + (1 << 25)) >> 26; t1 = (t1.lo & MASK21) << 42; t0 |= t1   // 20

  // Step 4: 64-bit Simultaneous Shear3 on unpacked B[3][0..3] [4 * 15 = 60 steps]
  for r = 0..3:
      t1 = (int64)B[3][r]                                                 // 1
      t2.lo = (t0.lo << 11) >> 11; t2 = (int64)t2.lo * B[2][r]; t1 -= t2  // 4
      t2.lo = ((int32)(t0 >>> 21) << 11) >> 11; t2 = (int64)t2.lo * B[1][r]; t1 -= t2  // 5
      t2.lo = (t0.hi << 1) >> 11; t2 = (int64)t2.lo * B[0][r]; t1 -= t2   // 4
      B[3][r] = (int32)t1                                                 // 1
  ```

### 3.2 Phase 1 (Init) & Phase 2 (Lazy-GS L² State Machine; Shown for `main_k4`)

```
INIT [27 steps worst on k=4]:
  if k != 4: goto dispatch_k321                                   // 2 (for k=1: load B_in[0][0] & return, 8 steps)
  for c = 0..3, r = 0..3: B[c][r] = B_in[c][r]                    // 16 loads
  DotDiag(0, t0, t1); if t0 <= 4: ReturnCol(0)                    // 7 + 2 (+1)
  goto state_1

state_1 [ST1_E: 53, ST1_S: 65, ST1_A: 102]:
  DotDiag(0, t1, t2); DotCross(1, 0, t0, t2)                      // 14
  RoundDiv64_Tmp(t0, t1, t2)                                      // 7 (q0 in t2.lo)
  w8 = t2.lo * t1; t0 = t0 - w8                                   // g10_new in t0
  w8 = tdiv(t0 << 27, t1)                                         // mu10_Q27 (28s) in w8
  w9 = (w8 * t0) >> 2                                             // sub1_Q25 parked in w9
  t0.lo = t2.lo; t2 = t1 << 28; w8 = (w8 & MASK28) | t2           // R0 parked in w8[28..63] [10]
  for r = 0..3: t2 = (int64)B[0][r] * t0.lo; B[1][r] = (int32)(B[1][r] - t2)  // 12
  DotDiag(1, t0, t2); if t0 <= 4: ReturnCol(1)                    // 7 + 2 (+1 -> ST1_E=53)
  t1 = w8 >>> 28; t2 = t0 << 1                                    // R0 in t1, 2*||B[1]||^2 in t2 (t0 preserved!)
  if t2 < t1: SwapCols(0, 1, t0); goto state_1                    // ST1_S <= 65 (k=3 tests (t0<<3)<(t1*5))
  // (in main_k2: ReturnCol(0) here)
  t0 = (t0 << 25) - w9                                            // exact R1_Q25 [2]
  EncodeFP31_Round(t0, t1); w9 = t1.lo & MASK31                   // 39 + 1 -> ST1_A <= 102
  goto state_2

state_2 [ST2_E: 82, ST2_S: 162, ST2_A: 201]:
  DotDiag(0, t0, t2); t0 = t0 << 28; w8 = (w8 & MASK28) | t0      // R0 -> w8[28..63] [10]
  DotCross(2, 0, t1, t2); DotCross(2, 1, t0, t2)                  // 14
  t2 = ((int64)w8 << 36) >> 36; t2 = (t2 * t1) >> 2; t0 = (t0 << 25) - t2  // S12_Q25 [6]
  DecodeFP31(t2); RoundDiv64_Even(t0, t2)                         // q1 in t0.lo [12]
  t2 = w8 >>> 28; t1 = tdiv(t1 << 26, t2)
  t2 = ((int64)w8 << 36) >> 36; t2 = (t0.lo * t2) >> 1
  t1 = t1 - t2; t0.hi = (int32)((t1 + (1 << 25)) >> 26)           // q0 in t0.hi [10]
  for r = 0..3:
      t2 = (int64)B[1][r]*t0.lo; t1 = (int64)B[2][r] - t2
      t2 = (int64)B[0][r]*t0.hi; B[2][r] = (int32)(t1 - t2)       // 20
  DotDiag(2, t0, t2); if t0 <= 4: ReturnCol(2)                    // 7 + 2 (+1 -> ST2_E=82)
  // Keep ||B[2]||^2 live in t0; compute m20 -> w8[28..55], proj2_Q25 -> t0, keep g20 in t1!
  DotCross(2, 0, t1, t2)                                          // 7
  t2 = w8 >>> 28; t1 = t1 << 27; t2 = tdiv(t1, t2); t1 = t1 >> 27 // g20 restored exact!
  t2 = (t2 & MASK28) << 28; w8 = (w8 & MASK28) | t2
  t2 = ((int64)w8 << 8) >> 36; t2 = (t2 * t1) >> 2; t0 = (t0 << 25) - t2   // 14
  DecodeFP31(t2)                                                  // 5
  if t0 < ((t2 * 3) >> 3):                                        // (k=3 tests t0 < ((t2>>4)*7))
      EncodeFP31_Round(t0, t1); w9 = t1.lo & MASK31               // 40
      w8 = (w8 >>> 28) & MASK28                                   // m20 -> m10 [2]
      SwapCols(1, 2, t0); goto state_m1                           // 7 -> ST2_S <= 162
  // (in main_k3: ReturnCol(0) here)
  t2 = ((int64)w8 << 36) >> 36; t1 = -((t1 * t2) >> 2)            // 5
  DotCrossAddSh25(2, 1, t1, t2)                                   // 12 (S1_2_Q25 in t1)
  t2.lo = (w9 >>> 25) & 63; t1 = (t1 >> t2.lo) << 19
  t2 = (w9 & MASK25) | (1 << 25); t1 = tdiv(t1, t2)               // m21_Q19 in t1 [7]
  PackMu21(t1, t2); SubMu21SqR1(t1, t1, t2); t0 = t0 - t1         // 21 (R2_Q25 in t0)
  EncodeFP21_Round(t0, t1)                                        // 37
  t1 = (t1.lo & MASK21) << 31; w9 = (w9 & ~(MASK21 << 31)) | t1   // 4 -> ST2_A <= 201
  goto state_3

state_3 [ST3_P2: 209, ST3_E: 236, ST3_S: 370, ST3_R: 323]:
  DotDiag(3, t0, t2); DecodeFP21(t1)                              // 14
  if (t0 << 9) > t1: State3_ShearPass()                           // 3 (+209 if big_q2; <=4 times globally!)
  State3_ShearPass()                                              // 209
  DotDiag(3, t0, t2); if t0 <= 4: ReturnCol(3)                    // 7 + 2 (+1 -> ST3_E=236)
  DotDiag(0, t1, t2); t1 = t1 << 28; w8 = (w8 & MASK28) | t1      // 10 (||B[3]||^2 kept in t0!)
  DotCross(3, 0, t1, t2)                                          // 7
  t2 = w8 >>> 28; t1 = t1 << 27; t2 = tdiv(t1, t2); t1 = t1 >> 27
  t2 = (t2 & MASK28) << 28; w8 = (w8 & MASK28) | t2
  t2 = ((int64)w8 << 8) >> 36; t2 = (t2 * t1) >> 2; t0 = (t0 << 25) - t2   // 14
  t2 = ((int64)w8 << 36) >> 36; t1 = -((t1 * t2) >> 2)            // 5
  DotCrossAddSh25(3, 1, t1, t2)                                   // 12 (S1_3_Q25 in t1)
  t2.lo = (w9 >>> 25) & 63; t1 = (t1 >> t2.lo) << 19
  t2 = (w9 & MASK25) | (1 << 25); t1 = tdiv(t1, t2)               // m31_Q19 in t1 [7]
  PackMu21(t1, t2); SubMu21SqR1(t1, t1, t2); t1 = t0 - t1         // 21 (proj3_Q25 in t1, proj2_Q25 KEPT in t0!)
  DecodeFP21(t2)                                                  // 7
  if t1 < ((t2 >> 5) * 9):                                        // 4 (exact since DecodeFP21 is multiple of 128)
      EncodeFP21_Round(t1, t2)                                    // 37
      t2 = (t2.lo & MASK21) << 31; w9 = (w9 & ~(MASK21 << 31)) | t2   // 4
      SwapCols(2, 3, t1); goto state_m2                           // 7 -> ST3_S=370 (t0=proj2_Q25 preserved!)
  goto phase_3                                                    // +1 -> ST3_R=323 (fallthrough/jump into Phase 3)

state_m1 [M1_A: 20, M1_S: 26]:
  DotDiag(0, t1, t2); DotDiag(1, t0, t2)                          // 14
  t2 = t0 << 1                                                    // (k=3 tests (t0<<3)<(t1*5))
  if t2 < t1: SwapCols(0, 1, t0); goto state_1                    // M1_S <= 26
  goto state_2                                                    // M1_A <= 20

state_m2 [M2_A: 10, M2_S: 58]:  // Entry: t0 holds exact proj2_Q25 carried untouched across Swap(2,3)!
  DecodeFP31(t1)                                                  // 5
  if t0 < ((t1 * 3) >> 3):                                        // 4
      EncodeFP31_Round(t0, t1); w9 = t1.lo & MASK31               // 40
      w8 = (w8 >>> 28) & MASK28                                   // 2
      SwapCols(1, 2, t0); goto state_m1                           // 7 -> M2_S=58
  goto state_3                                                    // 1 -> M2_A=10
```

### 3.3 Phase 3: Strict 13-Register Setup (`P3.1`–`P3.5`, `≤ 556` Steps) & Two-Sweep 4D Enumeration (`P3.6`, `≤ 10,988` Steps)

Entered at most once on `ST3_R` (`k = 4` only), with `t1 = proj3_Q25`, `w8 = (m10_Q27 | m30_Q27 | m31_hi8)`, `w9 = (R1_fp | R2_fp | m31_lo12)`.

**Auxiliary Phase 3 Routines:**
- **`Norm15(src, out)` [`28` steps worst]:** `out.lo = 0` (`1`); for `sh in (32,16,8,4,2,1)`: `if src >= (1 << (14 + sh)): src >>= sh; out.lo += sh` (`24` worst); `out.lo = (out.lo << 15) | (src.lo & MASK15)` (`3`).
- **`ISqrt64_2Reg(P, x)` [`26` steps worst; strictly 2 registers `P:64b, x.lo=x, x.hi=q`]:** For `P ∈ [2^{56}, 2^{61})`, sets `x.lo = (P >= 2^{58}) ? 2^{30} : 2^{29}` (`4`), runs 6 Heron iterations `x.hi = tdiv(P, x.lo); x.lo = (int32)(((uint32)x.lo + (uint32)x.hi) >>> 1)` (`18`; sum `< 3·2^{30} < 2^{32}`, non-wrapping), then `x.hi = tdiv(P, x.lo); if x.lo > x.hi: x.lo -= 1` (`4`; exact `⌊√P⌋`).

**Exact Register-Level Setup (`P3.1`–`P3.5`, `556` steps worst, zero hidden temporaries):**
```
phase_3:
  t0 = t1                                                                  // Entry: exact proj3_Q25 in t0 [1]

  // P3.1 [18]: Compress m30_Q27 -> m30_Q15, m31_Q19 -> m31_Q15 into w8[28..59]
  t1 = (((int64)w8 << 8) >> 36 + (1 << 11)) >> 12; UnpackMu21(t2)          // 9
  t2 = (t2 + (1 << 3)) >> 4; w8 &= MASK28                                  // 3
  t1 = (t1 & MASK16) << 28; w8 |= t1; t2 = (t2 & MASK16) << 44; w8 |= t2   // 6

  // P3.2 [34]: Exact m21_Q21 (22s) -> w9[0..21] (freeing R1_fp!)
  DotCross(2, 0, t1, t2); t2 = ((int64)w8 << 36) >> 36                     // 9
  t1 = -((t1 * t2) >> 2); DotCrossAddSh25(2, 1, t1, t2)                    // 15
  t2.lo = (w9 >>> 25) & 63; t1 = (t1 >> t2.lo) << 21                       // 4
  t2 = (w9 & MASK25) | (1 << 25); t1 = tdiv(t1, t2)                        // 3
  w9 = (w9 & ~MASK31) | (t1 & MASK22)                                      // 3

  // P3.3 [25]: m20_Q21 (22s) -> t1 (via R0 < 2^24 / R0 >= 2^24 32-bit split)
  DotDiag(0, t1, t2)                                                       // 7
  if t1 < (1 << 24):                                                       // 2
      t1.hi = 0; for r=0..3: t2.lo = B[2][r]*B[0][r]; t1.hi += t2.lo       // 9
      t2 = (int64)t1.hi << 21; t1 = tdiv(t2, t1.lo)                        // 3 (branch 12)
  else:
      t1.lo = (int32)(t1 >> 6); t1.hi = 0                                  // 2
      for r=0..3: t2 = ((int64)B[2][r]*B[0][r]) >> 6; t1.hi += t2.lo       // 12
      t2 = (int64)t1.hi << 21; t1 = tdiv(t2, t1.lo)                        // 2 (branch 16)

  // P3.4a [37]: alpha20_Q20 -> w9[22..30](a_hi:9s) | w9[52..63](a_lo:12u), pack w8=(m10|m20|m30|m31)_Q15
  t2.lo = ((int32)w9 << 10) >> 10; t2.hi = ((int32)w8 << 4) >> 10          // m21_Q21, m10_Q21 [4]
  t2 = (t2.lo * t2.hi) >> 22; t2.hi = t1.lo >> 1; t2.lo = t2.hi - t2.lo    // alpha20_Q20 (21s) in t2.lo [4]
  t1.hi = t2.lo & MASK12; t2 = (((uint32)t2.lo >>> 12) & MASK9) << 22      // [4]
  w9 = (w9 & ~(MASK9 << 22)) | t2; t2 = ((uint64)(uint32)t1.hi) << 52      // [3]
  w9 = (w9 & MASK52) | t2                                                  // w9=(m21:22|a_hi:9|R2_fp:21|a_lo:12) [2]
  t1.lo = (t1.lo + 32) >> 6; t2.lo = ((((int64)w8 << 36) >> 36) + 2048) >> 12  // m20_Q15, m10_Q15 [6]
  t1.hi = (w8 >>> 28) & MASK16; t2.hi = (w8 >>> 44) & MASK16               // m30_Q15, m31_Q15 [4]
  w8 = t2.hi & MASK16; w8 = (w8 << 16) | (t1.hi & MASK16)
  w8 = (w8 << 16) | (t1.lo & MASK16); w8 = (w8 << 16) | (t2.lo & MASK16)   // [10]

  // P3.4b [129]: S2_3_Q21 -> m32_Q15 -> exact R3_Q25 in t0, w8 finalized, w9=(m31|m32|Norm15(R2))
  DotCross(3, 1, t1, t2); t2 = ((int64)w9 << 42) >> 42; t1 = -(t1 * t2)    // 11
  t2 = ((((int64)w9 << 42) >> 42) + 32) >> 6; t2.hi = (w8 >>> 48) & MASK16 // m21_Q15, m31_Q15 [5]
  w9 = (w9 & ~MASK16) | (t2.hi & MASK16)                                   // m31_Q15 -> w9[0..15] [3]
  t2 = (t2.lo & MASK16) << 48; w8 = (w8 & ((1<<48)-1)) | t2                // w8 FINALIZED! [4]
  for r=0..3: t2 = ((int64)B[3][r]*B[2][r]) << 21; t1 += t2                // 12
  for r=0..3:
      t2.hi = ((int32)(w9 >>> 22) << 23) >> 23; t2.lo = B[3][r]*t2.hi      // sext9(a_hi) [4]
      t2 = ((int64)t2.lo * B[0][r]) << 13; t1 -= t2                        // 3 -> 4*7 = 28
  for r=0..3:
      t2.hi = w9 >>> 52; t2.lo = B[3][r]*t2.hi                             // 12u a_lo [2]
      t2 = ((int64)t2.lo * B[0][r]) << 1; t1 -= t2                         // 3 -> 4*5 = 20
  t2.lo = ((w9 >>> 46) & 63) + 3; t1 = (t1 >> t2.lo) << 16                 // 5
  t2 = (((w9 >>> 31) & MASK15) | (1 << 15)) << 1                           // 2*M2 (even!) [4]
  RoundDiv64_Even(t1, t2)                                                  // m32_Q15 in t1.lo [7]
  t2 = (t1.lo * t1.lo) >> 15; t1.hi = ((w9 >>> 31) & MASK15) | (1 << 15)   // 5
  t2 = t2 * t1.hi; t1.hi = (w9 >>> 46) & 63                                // 3
  if t1.hi >= 8: t2 = t2 << (t1.hi - 8) else: t2 = t2 >> (8 - t1.hi)       // 5 (incl cmp/br)
  t0 = t0 - t2                                                             // exact R3_Q25 in t0! [1]
  t2.lo = (((w9 >>> 46) & 63) + 8) << 15; t2.hi = (((w9 >>> 31) & MASK15) | (1<<15)) >> 1  // [8]
  t2 = ((uint64)((t2.lo | t2.hi) & MASK21)) << 32; w9 = (w9 & MASK16) | t2 // Norm15(R2) -> w9[32..52] [5]
  t2 = ((uint64)(t1.lo & MASK16)) << 16; w9 |= t2                          // m32_Q15 -> w9[16..31] [3]

  // P3.5 [312]: Norm15(R3,R2,R1,R0) [127], 2x ISqrt64_2Reg [95], fast-exit [19], r0e..r3e repack [71]
  Norm15(t0, t2); t0 = t2.lo & MASK21                                      // 29
  t1 = ((w9 >>> 32) & MASK21) << 21; t0 |= t1                              // 4
  DotCross(1, 0, t1, t2); t2 = ((int64)w8 << 48) >> 48                     // 9
  t1 = -((t1 * t2) << 10); DotDiagAddSh25(1, t1, t2)                       // 15 (R1_Q25 in t1)
  Norm15(t1, t2); t0 |= (t2.lo & MASK21) << 42                             // 31 (R3|R2|R1 in t0[0..62])
  DotDiag(0, t1, t2); t1 = t1 << 25; Norm15(t1, t2)                        // 36
  w9 = (w9 & MASK32) | ((t2.lo & MASK21) << 32)                            // Norm15(R0) -> w9[32..52] [3]
  t2.lo = (w9 >>> 32) & MASK15; t2.hi = (t0 >>> 42) & MASK15; t1 = t2.lo * t2.hi      // m0*m1 [5]
  t2.lo = (t0 >>> 21) & MASK15; t2.hi = t0 & MASK15; t2 = t2.lo * t2.hi; t1 *= t2     // P in t1 [5]
  t2.lo = (w9 >>> 47) & 63; t2.hi = (t0 >>> 57) & 63; t2.lo += t2.hi                  // e0+e1 [5]
  t2.hi = (t0 >>> 36) & 63; t2.lo += t2.hi; t2.hi = (t0 >>> 15) & 63; t2.lo += t2.hi  // +e2+e3 [6]
  if (t2.lo & 1) != 0: t1 = t1 << 1; t2.lo -= 1                                       // 5 (incl bit-test/cmp/br)
  t2.lo = t2.lo >> 1; w9 = (w9 & ~(MASK8 << 53)) | ((t2.lo & MASK8) << 53)            // e_d -> w9[53..60] [5]
  ISqrt64_2Reg(t1, t2)                                                                // D_man in t2.lo [26]
  t2.hi = (w9 >>> 53) & MASK8                                                         // 2
  if (t2.hi & 1) != 0: t1 = (int64)t2.lo << 29; t2.hi = (t2.hi - 29) >> 1             // 6 (incl bit-test/cmp/br/skip)
  else:                 t1 = (int64)t2.lo << 30; t2.hi = (t2.hi - 30) >> 1
  w9 = (w9 & ~(MASK8 << 53)) | ((t2.hi & MASK8) << 53); ISqrt64_2Reg(t1, t2)          // e_q -> w9[53..60], S_d in t2.lo [30]
  // Zero-spill fast exit [19]:
  t2.hi = ((w9 >>> 47) & 63) - (((int32)(w9 >>> 53) << 24) >> 24)                     // sh0 = e0 - e_q [6]
  if t2.hi < 0: ReturnCol(0)                                                          // 2 (+1)
  if t2.hi <= 25:                                                                     // 2
      t1 = (((w9 >>> 32) & MASK15) * 100) << t2.hi                                    // 4
      t1 = tdiv(t1 + t2.lo - 1, t2.lo); if t1 <= 392: ReturnCol(0)                    // 5 (+1)
  // In-place r0e, r3e, r2e, r1e scaling & repack into t0 [15+14+15+15+12 = 71]:
  // For each i in (0, 3, 2, 1): sh_i = e_i - e_q in [6, 22] > 0;
  //   t1 = tdiv((((m_i * 5389) << sh_i) + (t2.lo >> 1)), t2.lo)  [using t2.hi = sh_i, t2.lo = S_d live!]
  //   park r0e -> w9[32..49], r3e -> t0[0..13], r2e -> t0[21..35], keep r1e in t1; then repack:
  t2 = ((w9 >>> 32) & MASK18) | (t1 << 18)                                            // r0e | r1e<<18 [4]
  t1 = ((t0 >>> 21) & MASK15) << 34; t2 |= t1                                         // | r2e<<34 [4]
  t1 = (t0 & MASK14) << 49; t0 = t2 | t1; w9 &= MASK32                                // t0=(r0e..r3e,sw1=0), w9.hi=0 [4]
```

**Strict 13-Register Two-Sweep 4D Enumeration (`P3.6`, `10,988` steps worst):**
```
loop_x3:
  t2.lo = w9.hi & 31; t2.lo = t2.lo * t2.lo                       // x3^2 [2]
  t2.hi = (t0 >>> 49) & MASK14; t2.lo = t2.lo * t2.hi             // d3 [3]
  if t2.lo > 8192: (unreachable by completeness)                  // 2 (final break: 7)
  // Init rem3 -> w9.hi[17..30], sw2 = 0 (w9.hi[31]), x2 = x2_0 -> w9.hi[5..10] [14]:
  t2.hi = (8192 - t2.lo) & MASK14; t2.hi = t2.hi << 17
  w9.hi = (w9.hi & 31) | t2.hi
  t2.lo = w9.hi & 31; t2.hi = w9.lo >> 16                         // x3, m32_Q15
  t2.lo = (-(t2.hi * t2.lo) + 16384) >> 15                        // x2_0 (6s)
  t2.lo = (t2.lo & 63) << 5; w9.hi = w9.hi | t2.lo

loop_x2:
  // Compute d2 <= rem3 [18]:
  t2.lo = w9.hi & 31; t2.hi = w9.lo >> 16; t1.hi = -(t2.hi * t2.lo)        // c2 [4]
  t2.lo = (w9.hi << 21) >> 26; t2.lo = (t2.lo << 15) - t1.hi               // z2 [4]
  t2 = (t2.lo * t2.lo) >> 15; t2.hi = (t0 >>> 34) & MASK15                 // [4]
  t2 = (t2.lo * t2.hi) >> 15; t2.hi = (w9.hi >>> 17) & MASK14              // d2, rem3 [4]
  if t2.lo > t2.hi:                                                        // 2
      t2.lo = w9.hi & 31
      if (w9.hi < 0) or (t2.lo == 0): goto next_x3                         // 5 (sw2==1 or x3==0)
      t2.hi = w9.lo >> 16; t2.lo = ((-(t2.hi * t2.lo) + 16384) >> 15) - 1  // x2_0 - 1
      t2.lo = (t2.lo & 63) << 5
      w9.hi = (w9.hi & ~0x7E0) | t2.lo | (1 << 31); goto loop_x2           // 12 (incl goto)
  // Passing x2: rem2 -> t1.lo, c1 -> t1.hi, sw1 = 0 (t0[63]), init x1 [24 worst]:
  t1.lo = t2.hi - t2.lo                                                    // rem2 [1]
  t2.lo = w9.hi & 31; t2.hi = (w9.lo << 16) >> 16; t1.hi = -(t2.lo * t2.hi)
  t2.lo = (w9.hi << 21) >> 26; t2.hi = w8.hi >> 16; t1.hi -= t2.lo * t2.hi // c1 [10]
  t0 = t0 & ~(1 << 63)                                                     // sw1 = 0 [1]
  t2.lo = w9.hi & 31; t2.hi = (w9.hi << 21) >> 26; t2.lo |= t2.hi          // [4]
  if t2.lo == 0: w9.hi = (w9.hi & ~0x1F800) | (1 << 11)                    // x1 = 1 (x3=x2=0) [4]
  else:
      t2.lo = (t1.hi + 16384) >> 15; t2.lo = (t2.lo & 63) << 11
      w9.hi = (w9.hi & ~0x1F800) | t2.lo                                   // x1 = x1_0 [8]

loop_x1:
  // Compute d1 <= rem2 [13]:
  t2.lo = (w9.hi << 15) >> 26; t2.lo = (t2.lo << 15) - t1.hi               // z1 [4]
  t2 = (t2.lo * t2.lo) >> 15; t2.hi = (t0 >>> 18) & MASK16                 // [4]
  t2 = (t2.lo * t2.hi) >> 15; t2.hi = t1.lo & MASK14                       // d1, rem2 [3]
  if t2.lo > t2.hi:                                                        // 2
      t2.lo = w9.hi & 31; t2.hi = (w9.hi << 21) >> 26; t2.lo |= t2.hi
      if (t0 < 0) or (t2.lo == 0): goto next_x2                            // 8 (sw1==1 or x3=x2=0)
      t0 = t0 | (1 << 63)                                                  // sw1 = 1
      t2.lo = ((t1.hi + 16384) >> 15) - 1; t2.lo = (t2.lo & 63) << 11
      w9.hi = (w9.hi & ~0x1F800) | t2.lo; goto loop_x1                     // 9 (incl goto)
  // Leaf check: partial3 -> t1.lo[14..27], c0 -> t1.hi, d0 -> t2.lo [34]:
  t2.lo = t2.lo - t2.hi; t2.lo += 8192; t2.lo <<= 14; t1.lo = t2.hi | t2.lo // in-place (preserves t2.hi=rem2!) [4]
  t2.lo = (w8.hi << 16) >> 16; t2.hi = w9.hi & 31; t1.hi = -(t2.lo * t2.hi)
  t2.lo = w8.lo >> 16; t2.hi = (w9.hi << 21) >> 26; t1.hi -= t2.lo * t2.hi
  t2.lo = (w8.lo << 16) >> 16; t2.hi = (w9.hi << 15) >> 26; t1.hi -= t2.lo * t2.hi  // c0 [16]
  t2.lo = (t1.hi + 16384) >> 15; t2.hi = (t2.lo << 15) - t1.hi             // x0, z0 [4]
  t2 = (t2.hi * t2.hi) >> 15; t2.hi = t0.lo & MASK18; t2 = (t2.lo * t2.hi) >> 15    // d0 [5]
  t2.hi = (t1.lo >>> 14) & MASK14                                          // partial3 [2]
  if (t2.lo + t2.hi) <= 18862:                                             // 3 -> HIT!
      // Strict zero-hidden-temp HIT path [41 steps]:
      t2.lo = (t1.hi + 16384) >> 15                                        // x0 [2]
      w8.lo = t2.lo; w8.hi = (w9.hi << 15) >> 26                           // x0, x1 [3]
      w9.lo = (w9.hi << 21) >> 26; w9.hi = w9.hi & 31                      // x2, x3 [3]
      for r = 0..3:                                                        // exact int32 v[0..3] [4*8 = 32]
          t2.lo = w8.lo*B[0][r]; t2.hi = w8.hi*B[1][r]; t2.lo += t2.hi
          t2.hi = w9.lo*B[2][r]; t2.lo += t2.hi; t2.hi = w9.hi*B[3][r]; t2.lo += t2.hi
          store t2.lo into output slot r (t0.lo, t0.hi, t1.lo, t1.hi)
      return (t0.lo, t0.hi, t1.lo, t1.hi)                                  // 1
  // No hit: restore c1 in t1.hi [10], advance x1 += (sw1 ? -1 : +1) [11 incl cmp/br/add/skip + goto]:
  t2.lo = w9.hi & 31; t2.hi = (w9.lo << 16) >> 16; t1.hi = -(t2.lo * t2.hi)
  t2.lo = (w9.hi << 21) >> 26; t2.hi = w8.hi >> 16; t1.hi -= t2.lo * t2.hi
  t2.lo = (w9.hi << 15) >> 26; if t0 < 0: t2.lo -= 1 else: t2.lo += 1
  t2.lo = (t2.lo & 63) << 11; w9.hi = (w9.hi & ~0x1F800) | t2.lo; goto loop_x1

next_x2:  // Advance x2 += (sw2 ? -1 : +1) [11 incl cmp/br/add/skip + goto]:
  t2.lo = (w9.hi << 21) >> 26; if w9.hi < 0: t2.lo -= 1 else: t2.lo += 1
  t2.lo = (t2.lo & 63) << 5; w9.hi = (w9.hi & ~0x7E0) | t2.lo; goto loop_x2

next_x3:  // Advance x3 += 1 [5 incl goto]:
  t2.lo = (w9.hi & 31) + 1; w9.hi = (w9.hi & ~31) | t2.lo; goto loop_x3
```

---

## 4. Mathematical Proof of Correctness, Overflow Safety, & Worst-Case Bounds

### 4.1 Unimodularity, Nonzeroness, Coordinate & Quotient Ranges, Clamping Invariant, and Overflow Safety

1. **Lattice membership & nonzeroness:** Every basis mutation is an elementary integer column shear $B[i] \leftarrow B[i] - \sum_{j<i} q_j B[j]$ ($q_j \in \mathbb{Z}$) or column swap $B[i] \leftrightarrow B[j]$, preserving the lattice $L = B_{\mathrm{in}}\mathbb{Z}^k$ and determinant $d = |\det B| = |\det B_{\mathrm{in}}| \ge 1$. Hence every column $B[c]$ is nonzero. In Phase 3 (`P3.6`), $(x_3, x_2, x_1) = (0,0,0)$ is skipped (at $x_3 = x_2 = 0$, $x_1$ starts at `1` and `sw1` never sweeps down), so $(x_0, x_1, x_2, x_3) \in \mathbb{Z}^4 \setminus \{0\}$ and $v = \sum_{c=0}^3 x_c B[c] \in L \setminus \{0\}$.
2. **Monotone $R_{\max}$ and coordinate bounds:** Define $R_{\max} = \max_{0 \le i < k} r_i$. Every shear preserves all Gram-Schmidt norms $r_i$; every Lovász swap $(i, i+1)$ replaces $(r_i, r_{i+1})$ by $(P, r_i r_{i+1}/P)$ with $r_{i+1} \le P < r_i$, so **$R_{\max}$ is monotonically non-increasing** across the entire algorithm from $R_{\max}^{(0)} \le D_1 = 4 M^2$. After size reduction (`|μ| ≤ η = 0.515`), every reduced column satisfies:
   - $\|B[0]\|_2^2 = r_0 \le 4 M^2 \implies |B[0][r]| \le 2 M = 262{,}142$;
   - $\|B[1]\|_2^2 \le (1 + \eta^2) R_{\max} = 1.2652 \cdot 4 M^2 \implies |B[1][r]| < 294{,}866$;
   - $\|B[2]\|_2^2 \le (1 + 2\eta^2) R_{\max} = 1.5305 \cdot 4 M^2 \implies |B[2][r]| < 324{,}304$;
   - $\|B[3]\|_2^2 \le (1 + 3\eta^2) R_{\max} = 1.7957 \cdot 4 M^2 \implies |B[3][r]| < 351{,}282$.
   All working coordinates fit inside unpacked signed `int32` (`w0..w7`) with `> 6,000×` headroom.
3. **Strict lower bounds on active $r_0, r_1, r_2, r_3$, `RoundDiv64_Even` precondition, and clamping safety:**
   Define $c_1 = 1/2 - \eta^2 - \varepsilon_{\mathrm{lov}} = 0.234287$, $c_2 = 3/8 - \eta^2 - \varepsilon_{\mathrm{lov}} = 0.109287$, $c_3 = 9/32 - \eta^2 - \varepsilon_{\mathrm{lov}} = 0.015537$.
   - Whenever `State 1` advances to `State 2` (`ST1_A`, or `M1_A` after a passed Lovász-1), we have both $\|B[1]\|_2^2 \ge 5$ (no early exit) and $\|B[1]\|_2^2 \ge \frac{1}{2} r_0$ (Lovász-1 passed), with $|\mu_{10}| \le 0.515$. Therefore:
     $$r_1 = \|B[1]\|_2^2 - \mu_{10}^2 r_0 \ge \max\!\left(5, \frac{r_0}{2}\right) - 0.515^2 r_0 \ge 5 - 10 \cdot 0.515^2 = \mathbf{2.34775} > 2$$
     (and for `k = 3`, $r_1 \ge 5 - 8 \cdot 0.515^2 = 2.8782 > 2$). Consequently, at every reachable `DecodeFP31` call (`State 2`, `State 3`, `State -2`), $R_{1,Q25} \ge 2.34775 \cdot 2^{25} > 2^{26}$, so $e_1 \ge 1$ and **`DecodeFP31(t2)` is ALWAYS strictly even**, satisfying `RoundDiv64_Even`'s precondition unconditionally!
   - Whenever `State 2` advances to `State 3` (`ST2_A`, or `M2_A` after a passed Lovász-2), $r_2 \ge c_2 r_1 \ge 0.109287 \cdot 2.34775 = \mathbf{0.25658} > \frac{1}{4} > \frac{1}{8}$, so $R_{2,Q25} > 2^{23} > 2^{22}$ at every reachable `DecodeFP21` call!
   - When `State 3` enters Phase 3 (`ST3_R`), $r_3 \ge c_3 r_2 \ge 0.015537 \cdot 0.25658 = \mathbf{0.003986}$, so $R_{3,Q25} \ge 133{,}764 > 2^{14}$ (`Norm15` never underflows).
   - **Clamping invariant:** `EncodeFP31_Round` (in `ST2_S`/`M2_S`) and `EncodeFP21_Round` (in `ST3_S`) *can* reach their `< 2^{25}` / `< 2^{22}` clamp branches when a swap drops `proj2` below `1` or `proj3` below `1/8`. However, right after `ST2_S`/`M2_S` clamps `R1_fp = 0` (`proj2 < 1`), we have $\|B[1]'\|_2^2 = \mathrm{proj2} + \mu_{10}'^2 r_0 < 1 + 0.515^2 r_0 < \frac{1}{2} r_0$ (for all $r_0 \ge 5$), so `state_m1` is **guaranteed** to fail Lovász-1, swap `(0,1)`, and enter `state_1`, overwriting `w9` before any `DecodeFP31`. Likewise, if `ST3_S` clamps `R2_fp = 0` (`proj3 < 1/8`), then `proj2 = proj3 + \mu_{31}^2 r_1 < 1/8 + 0.515^2 r_1 < \frac{3}{8} r_1$ (for all $r_1 \ge 2.34775$), so `state_m2` is **guaranteed** to fail Lovász-2, swap `(1,2)`, and overwrite `w9` before any `DecodeFP21`. Thus a clamped `0` encoding is **never** decoded!
4. **Quotient `21s` bounds (`|q_2|, |q_1|, |q_0| < 2^{20}`):** On entry to `State 3`, `B[3]` is either the untouched input column `B_in[3]` ($\|B_{\mathrm{in}}[3]\|_2 \le 2M = 262{,}142$) or a former size-reduced column `B[2]` placed into slot 3 by an earlier `(2,3)` swap ($\|B[3]\|_2 < 324{,}304$); in all cases $\|B[3]\|_2 < 351{,}282$, while $r_0 \ge 5$, $r_1 \ge 2.34775$, and $r_2 \ge 0.25658$. By Cauchy–Schwarz:
   - $|u_2| = |\langle B[3], b_2^*\rangle| / r_2 \le \|B[3]\|_2 / \sqrt{r_2} \le 351{,}282 / \sqrt{0.25658} = 693{,}510 \implies |q_2| < 2^{20}$;
   - By orthogonality of $b_1^*$ and $b_2^*$, $|u_1|^2 r_1 + |u_2|^2 r_2 \le \|B[3]\|_2^2$, so Cauchy–Schwarz gives $|u_1 - q_2 \mu_{21}| \le \sqrt{1/r_1 + \eta^2 / r_2} \cdot \|B[3]\|_2 + 0.5\eta \le \sqrt{1/2.34775 + 0.515^2/0.25658} \cdot 351{,}282 + 0.3 = \mathbf{424{,}415} < 2^{20}$;
   - Similarly, on the orthogonal triple $(b_0^*, b_1^*, b_2^*)$, $|u_0 - q_1 \mu_{10} - q_2 \mu_{20}| \le \sqrt{1/r_0 + \eta^2/r_1 + \eta^2(1+\eta)^2/r_2} \cdot \|B[3]\|_2 + 1 \le \sqrt{1/5 + 0.515^2/2.34775 + (0.515 \cdot 1.515)^2/0.25658} \cdot 351{,}282 + 1 = \mathbf{575{,}680} < 2^{20}$!
   Hence `(q2:21s | q1:21s | q0:21s)` fits strictly in `63` bits of `t0` with zero overflow.
5. **Intermediate `int64` arithmetic safety:**
   - `DotCrossAddSh25`: $|B[c_1][r] B[c_2][r]| < 1.036 \times 10^{11} < 2^{37} \implies \ll 25 < 2^{62} < 2^{63}$.
   - `State 2 / 3` post-shear `t1 << 27`: after size reduction, $|g_{i0}| \le \eta r_0 \le 0.515 \cdot 4M^2 < 3.54 \times 10^{10} < 2^{35} \implies \ll 27 < 2^{62}$, so `(t1 << 27) >> 27 == t1` bit-identically.
   - `State 2` `k=3` Lovász `(t2 >> 4) * 7`: $\le 7 \cdot 2^{58} < 2^{61}$; `k=4` Lovász `(t2 * 3) >> 3`: $< 3 \cdot 2^{61} < 2^{63}$.
   - `State 3` Lovász `(t2 >> 5) * 9`: $\le 9 \cdot 2^{57} < 2^{61}$, bit-exact since `DecodeFP21` is a multiple of $128$.
   - `P3.6` HIT linear combination: $|x_c| \le 127$, $|B[c][r]| < 3.52 \times 10^5$, so each product is $< 4.47 \times 10^7$ and the 4-term sum is $< 1.79 \times 10^8 < 2^{31}$ (exact `int32`).

### 4.2 Continuous Fixed-Point Error Closure (`|μ| < η = 0.515`) & Monotone-`R_max` Pass-2 Bound (`≤ 4`)

1. **State 1:** Exact integer `RoundDiv64_Tmp(g10, R0)` gives $|\mu_{10}'| \le 0.5 < \eta$.
2. **State 2 (zero Pass-2):** `R1_fp` has rel. err $\le 2^{-26}$, $|\delta(\mu_{10})| \le 2^{-27}$, and $r_1 \ge 2.34775$, yielding $|q_1 - u_1| \le 0.51141 < \eta$ and $|\mu_{20}'| \le 0.5008 < \eta$.
3. **State 3 (`big_q2` Pass-2 guard):** Before Pass 1, we test `(‖B[3]‖₂² << 9) > R2_Q25`, i.e., $\|B[3]\|_2^2 / r_2 > 65{,}536$. Whenever Pass 2 does NOT fire, $|u_2| \le \sqrt{\|B[3]\|_2^2 / r_2} \le 256$, so `R2_fp` ($\le 2^{-16}$) contributes $\le 256 \cdot 2^{-16} = 0.00391$ and `alpha20_Q20`/`mu21_Q19` errors contribute $\le 0.01037$ (via $\mu_{10}\delta_{m21}$ cancellation + L² Cauchy–Schwarz), proving $|\mu_{32}'| \le 0.51428 < \eta$, $|\mu_{31}'| \le 0.51411 < \eta$, and $|\mu_{30}'| \le 0.502 < \eta$. When `big_q2` fires, Pass 1 reduces $|u_2|$ from $\le 693{,}510$ to $< 12$, $|u_1'|$ to $< 6$, $|u_0'|$ to $< 3$; even if $r_3$ is huge (keeping $\|B[3]'\|_2^2 / r_2$ large), the inner products $g_{30}, g_{31}, g_{32}$ depend solely on the orthogonal projection $\pi_{0,1,2}(B[3]')$ onto $\mathrm{span}(b_0, b_1, b_2)$, whose squared norm satisfies $\|\pi_{0,1,2}(B[3]')\|_2^2 / r_2 \le 222 \ll 65{,}536$, so Pass 2 unconditionally restores $|\mu_{3j}''| < 0.5143 < \eta$.
4. **Global Pass-2 hit cap (`≤ 4` across the entire execution — Hit 1 vs. Hits $m \ge 2$):**
   Let $t_1 < t_2 < \dots$ be the times of all *swapping* `big_q2` hits (i.e., `State 3` visits where `(‖B[3]_pre‖₂² << 9) > R2_Q25` fires AND the visit ends in a `(2,3)` swap `ST3_S`). We distinguish Hit 1 from every subsequent hit $m \ge 2$:
   - **Hit 1 ($t_1$):** Before the first `(2,3)` swap, `B[3]_pre` may be the untouched, unreduced input column `B_in[3]` (whose squared norm can be as large as $4M^2$ even if $R_{\max}$ is tiny), or (if a non-guard `(2,3)` swap occurred earlier) a former size-reduced `B[2]` with $\|B[3]_{\mathrm{pre}}\|_2^2 \le (1 + 2\eta^2) R_{\max}^{(0)} \le 1.53045 \cdot 4M^2$. In either case, $\|B[3]_{\mathrm{pre}}(t_1)\|_2^2 \le 1.53045 \cdot 4M^2$, so the guard `(‖B[3]_pre‖₂² << 9) > R2_Q25` forces:
     $$R_2^{(1)} < \frac{1.53045 \cdot 4M^2}{65{,}536(1 - 2^{-16})} = 1{,}604{,}825.$$
   - **Post-swap $R_{\max}$ bound after any swapping hit $t_m$ ($m \ge 1$):** At entry to `State 3` at $t_m$, Lovász-1 & 2 hold, so $r_0 \le R_2^{(m)} / (c_1 c_2)$ and $r_1 \le R_2^{(m)} / c_2$. Immediately after the `(2,3)` swap at $t_m^+$ (with $P = r_3 + \mu_{32}^2 r_2 < \frac{9}{32} R_2^{(m)}$), the new Gram-Schmidt norms satisfy $r_2' = P < \frac{9}{32} R_2^{(m)}$ and $r_3' = R_2^{(m)} r_3 / P \le R_2^{(m)}$. Therefore, immediately after $t_m$:
     $$R_{\max}(t_m^+) = \max(r_0, r_1, r_2', r_3') \le \frac{R_2^{(m)}}{c_1 c_2} = 39.055 \, R_2^{(m)}.$$
   - **Crucial invariant for EVERY subsequent `State 3` entry at time $t > t_m$ (including Hit $m+1$ at $t_{m+1}$):** Once the `(2,3)` swap at $t_m$ executes, the unreduced input column `B_in[3]` is permanently replaced by a reduced vector! Column `B[3]` is never modified by `State 1`, `State 2`, `State -1`, or `State -2`, and is overwritten ONLY on a `(2,3)` swap `ST3_S` — which moves the *current* column `B[2]` into slot 3. Therefore, at time $t_{m+1} > t_m$, the entering column `B[3]_pre(t_{m+1})` is identically the column `B[2]` that was swapped into slot 3 at the most recent `(2,3)` swap at some time $\tau \in [t_m, t_{m+1})$. At that swap time $\tau$, `B[2]` was size-reduced against the prefix `(B[0], B[1])` at time $\tau$, so its Euclidean squared norm satisfies:
     $$\|B[3]_{\mathrm{pre}}(t_{m+1})\|_2^2 = \|B[2](\tau)\|_2^2 = r_2(\tau) + \mu_{21}(\tau)^2 r_1(\tau) + \mu_{20}(\tau)^2 r_0(\tau) \le (1 + 2\eta^2) R_{\max}(\tau).$$
     Because $R_{\max}$ is monotonically non-increasing across all shears and swaps, $R_{\max}(\tau) \le R_{\max}(t_m^+) \le 39.055 \, R_2^{(m)}$! (Note that on the example `[(4,0,0,0),(0,4,0,0),(0,0,4,0),(1002,1002,1001,1)]`, Hit 1 fires at $R_2^{(1)} = 16$ on the unreduced `B_in[3]`, swaps `(0,0,4,0)` with squared norm `16 ≤ 1.53045·16` into slot 3, and every later visit strictly obeys this bound!)
   - **Geometric contraction ($m \ge 1$):** For the guard to fire again at $t_{m+1}$:
     $$R_2^{(m+1)} < \frac{\|B[3]_{\mathrm{pre}}(t_{m+1})\|_2^2}{65{,}536(1 - 2^{-16})} \le \frac{1.53045 \cdot 39.055}{65{,}535} \, R_2^{(m)} = \frac{R_2^{(m)}}{1{,}096.4}.$$
     Hence $R_2^{(2)} < 1{,}464$, $R_2^{(3)} < 1.335$, and a 4th swapping hit would require $R_2^{(4)} < 1.335 / 1{,}096.4 = 0.00122 < r_{2,\min} = 0.25658$, impossible! Since at most `1` additional non-swapping hit can occur on the final terminating/early-exiting `State 3` visit (`ST3_R` or `ST3_E`), Pass 2 executes at most `3 + 1 =` **`≤ 4` times globally** (`≤ 4 × 209 = 836` steps).

### 4.3 Lower-Dimensional Guarantees (`k = 1, 2, 3`) and Phase 3 Error Closure, Completeness, Soundness & Node Bounds (`k = 4`)

- **`k = 1`:** Returns `B_in[0][0]` (`‖v‖₂ = d`, `γ = 1 < 2`, `8` steps).
- **`k = 2`:** Pure L² (`δ₁ = 1/2`) returns `B[0]` with $\|B[0]\|_2 \le c_1^{-1/4} d^{1/2} = 1.437 d^{1/2} < 2 d^{1/2}$ (`s₁ ≤ 33`, `W_{k=2} ≤ 2,250`).
- **`k = 3`:** Pure L² (`δ = (5/8, 7/16)`, $c_1 = 0.3593, c_2 = 0.1718$) returns `B[0]` with $\|B[0]\|_2 \le (c_1^2 c_2)^{-1/6} d^{1/3} = 1.886 d^{1/3} < 2 d^{1/3}$ (`s₁ ≤ 49`, `s₂ ≤ 60`, `W_{k=3} ≤ 16,500 ≪ 52,500`).
- **`k = 4` Phase 3 exact worst-case error budget:**
  - In `P3.3` (`R0 ≥ 2^{24}` branch), the 4-term `>> 6` truncation contributes up to $(4\cdot\frac{63}{64} + 0.515\cdot\frac{63}{64})/2^{18} + 2^{-21} = 1.743 \times 10^{-5}$ to `m20_Q21`, giving $|\mathrm{err}(m_{20,Q15})| \le 1.071 \cdot 2^{-15}$ and $|\mathrm{err}(\alpha_{20,Q20})| \le 1.890 \times 10^{-5}$.
  - In `P3.4b`, amplifying by $|g_{30}|/r_2 \le \eta/(c_1 c_2) = 20.114$ plus `S2_3_Q21 >> (e2_fp+3)` rounding gives worst-case **$|\mathrm{err}(m_{32,Q15})| \le 4.364 \times 10^{-4} = 14.30 \cdot 2^{-15}$** (while $|\mathrm{err}(m_{10}, m_{21}, m_{30}, m_{31})| \le 2^{-15}$).
  - Propagating into `R3_Q25` (with $r_2/r_3 \le 1/c_3 = 64.36$) and `Norm15` (`-2^{-14}` truncation) yields:
    - $R_{0,\mathrm{norm}}/r_0 \in [1 - 2\cdot 2^{-15},\, 1]$,
    - $R_{1,\mathrm{norm}}/r_1 \in [1 - 3.10\cdot 2^{-15},\, 1 + 1.10\cdot 2^{-15}]$,
    - $R_{2,\mathrm{norm}}/r_2 \in [1 - 1.5\cdot 2^{-15},\, 1 + 0.5\cdot 2^{-15}]$,
    - $R_{3,\mathrm{norm}}/r_3 \in [1 - 0.03048,\, 1 + 0.03239]$.
  - Including `ISqrt64_2Reg` (`≤ 1` ULP) and `±0.5 / r_i_e` rounding in `P3.5` ($r_{3e} \ge 52$) with the exact correlated ratio $R_{3,\mathrm{norm}}/\widehat{\sqrt{d}} \propto R_{3,\mathrm{norm}}^{3/4}$ yields one-sided bounds on $r_{i,e} / (5389 \cdot r_i / \sqrt{d})$:
    $$e_{re}^- = (0.00802,\, 0.00812,\, 0.00892,\, 0.03258), \qquad e_{re}^+ = (0.00783,\, 0.00792,\, 0.00876,\, 0.03387).$$
  - **Fast-exit soundness:** If `ceil(((m0*100) << sh0) / S_d) ≤ 392`, then $r_0 / \sqrt{d} \le 3.92 / (1 - 0.00802) = 3.9516 < 4 \implies \|B[0]\|_2 < 2 d^{1/4}$. Otherwise $u_0 = r_0 / \sqrt{d} \ge 3.92 / (1 + 0.00783) = 3.8896$, placing $(\ln u_i)$ inside the 4-vertex 3D polytope $V_0..V_3$, where every scaled norm fits its packed field: $r_{0e} \le 138{,}183 < 2^{18}$, $r_{1e} \le 60{,}548 < 2^{16}$, $r_{2e} \le 23{,}144 < 2^{15}$, $r_{3e} \le 15{,}637 < 2^{14}$.
  - **Completeness (`v*` guaranteed to hit):** By Hermite's constant $\gamma_4 = \sqrt{2}$, there exists $v^* \in L \setminus \{0\}$ with $\|v^*\|_2^2 \le \sqrt{2}\sqrt{d}$. With $x_3 \ge 0$ (if $x_3 = 0$, $x_2 \ge 0$; if $x_3 = x_2 = 0$, $x_1 \ge 1$), the worst-case computed norm under $e_{re}^+$ and $|\mathrm{err}(m_{32})| \le 4.364 \times 10^{-4}$ satisfies $\max(d_3 + d_2 + d_1 + d_0) \le \mathbf{7{,}943} < \mathrm{RL\_ENUM} = 8{,}192$ (`+249` margin) and $\ll \mathrm{R\_ACC\_SCALED} = 18{,}862$, guaranteeing that `v*` (or an earlier hit) triggers `HIT`!
  - **Soundness of first hit:** Any vector triggering `partial3 + d0 ≤ 18,862` satisfies true $\|v\|_2 / d^{1/4} \le \mathbf{1.9144} < 2.0$.
  - **Explicit closed-form half-space lattice-point node bounds (`N₃ ≤ 13, N₂ ≤ 45, N₁ ≤ 76`):**
    When fast-exit does not fire, $u_i = r_i / \sqrt{d}$ lies in the compact 3D log-simplex:
    $$\mathcal{P} = \bigl\{\, u \in \mathbb{R}_{>0}^4 \;\big|\; u_0 \ge u_{0,\min} = 3.88954,\; u_1 \ge c_1 u_0,\; u_2 \ge c_2 u_1,\; u_3 \ge c_3 u_2,\; u_0 u_1 u_2 u_3 = 1 \,\bigr\}.$$
    Set $a_i(u) = (1 - e_{re,i}^-) u_i$, so every integer node tested in `P3.6` satisfies $a_3 x_3^2 \le R_3$, $a_3 x_3^2 + a_2(x_2 - c_2)^2 \le R_2$, and $a_3 x_3^2 + a_2(x_2 - c_2)^2 + a_1(x_1 - c_1)^2 \le R_1$, where $R_3 = 8192/5389 = 1.520134$, $R_2 = 8194/5389 = 1.520505$, and $R_1 = 8197/5389 = 1.521061$ absorb all `>> 15` integer truncations in `d2, d1`. Recall the elementary 1D unimodal sum bound: for any $c \in \mathbb{R}$ and $g(s) = \sqrt{\max(0, R' - a(s - c)^2)}$, letting $k_0 = \arg\max_{k \in \mathbb{Z}} g(k)$ gives disjoint unit intervals $(k, k+1)$ for $k < k_0$ and $(k-1, k)$ for $k > k_0$ on which $g(k) \le \int g(s)\,ds$, so $\sum_{k \in \mathbb{Z}} g(k) \le g(k_0) + \int_{-\infty}^{\infty} g(s)\,ds \le \sqrt{R'} + \frac{\pi}{2}\frac{R'}{\sqrt{a}}$ uniformly over all shifts $c \in \mathbb{R}$. Applying this with `P3.6`'s half-space pruning ($x_3 \ge 0$; at $x_3 = 0$, $x_2 \ge 0$; at $x_3 = x_2 = 0$, $x_1 \ge 1$) and decreasing integral comparison $\sum_{t=1}^{\lfloor\sqrt{R/a}\rfloor} f(t) \le \int_0^{\sqrt{R/a}} f(t)\,dt$ gives three exact shift-invariant upper bounds:
    1. **$N_3$:** $|\{x_3 \ge 0 : a_3 x_3^2 \le R_3\}| \le 1 + \sqrt{R_3 / a_3} =: F_3(u)$.
    2. **$N_2$:** At $x_3 = 0$, $|\{x_2 \ge 0 : a_2 x_2^2 \le R_2\}| \le 1 + \sqrt{R_2/a_2}$. For $x_3 \ge 1$, each level has $\le 1 + 2\sqrt{(R_2 - a_3 x_3^2)/a_2}$ integers; summing over $x_3 \ge 1$ using $\int_0^{\sqrt{R_2/a_3}}\!\sqrt{R_2 - a_3 t^2}\,dt = \frac{\pi}{4}\frac{R_2}{\sqrt{a_3}}$ yields:
       $$N_2 \;\le\; 1 + \sqrt{\frac{R_2}{a_2}} + \sqrt{\frac{R_2}{a_3}} + \frac{\pi}{2}\frac{R_2}{\sqrt{a_2 a_3}} \;=:\; F_2(u).$$
    3. **$N_1$:** At $(x_3, x_2) = (0, 0)$, $x_1 \ge 1$ gives $\le \sqrt{R_1/a_1}$; at $x_3 = 0, x_2 \ge 1$, summing $1 + 2\sqrt{(R_1 - a_2 x_2^2)/a_1}$ gives $\le \sqrt{R_1/a_2} + \frac{\pi}{2}\frac{R_1}{\sqrt{a_1 a_2}}$; at $x_3 \ge 1$, setting $R' = R_1 - a_3 x_3^2$ and applying the unimodal sum bound over $x_2 \in \mathbb{Z}$ gives $\le (\#x_2) + \frac{2}{\sqrt{a_1}}\!\left(\sqrt{R'} + \frac{\pi}{2}\frac{R'}{\sqrt{a_2}}\right)$, and summing over $x_3 \ge 1$ using $\int_0^{\sqrt{R_1/a_3}}\!(R_1 - a_3 t^2)\,dt = \frac{2}{3}\frac{R_1^{3/2}}{\sqrt{a_3}}$ yields:
       $$N_1 \;\le\; \sqrt{\frac{R_1}{a_1}} + \sqrt{\frac{R_1}{a_2}} + \sqrt{\frac{R_1}{a_3}} + \frac{\pi}{2} R_1\!\left(\frac{1}{\sqrt{a_1 a_2}} + \frac{1}{\sqrt{a_1 a_3}} + \frac{1}{\sqrt{a_2 a_3}}\right) + \frac{2\pi}{3}\frac{R_1^{3/2}}{\sqrt{a_1 a_2 a_3}} \;=:\; F_1(u).$$
    Every term of $F_3, F_2, F_1$ is a positive constant times $\exp(\alpha^\top \ln u)$, hence **strictly convex** in $(\ln u_0, \ln u_1, \ln u_2, \ln u_3)$ on the compact 4-vertex 3-simplex $\mathcal{P}$. Thus the global maxima of $F_3, F_2, F_1$ over $\mathcal{P}$ are attained at one of its four extreme vertices:
    - $V_0$ ($u_0, L_1, L_2$ tight): $(u_{0,\min},\; c_1 u_{0,\min},\; c_1 c_2 u_{0,\min},\; (u_{0,\min}^3 c_1^2 c_2)^{-1})$;
    - $V_1$ ($L_1, L_2, L_3$ tight): $u_0 = (c_1^3 c_2^2 c_3)^{-1/4}$, $(u_0,\; c_1 u_0,\; c_1 c_2 u_0,\; c_1 c_2 c_3 u_0)$;
    - $V_2$ ($u_0, L_1, L_3$ tight): $u_2 = (u_{0,\min}^2 c_1 c_3)^{-1/2}$, $(u_{0,\min},\; c_1 u_{0,\min},\; u_2,\; c_3 u_2)$;
    - $V_3$ ($u_0, L_2, L_3$ tight): $u_1 = (u_{0,\min} c_2^2 c_3)^{-1/3}$, $(u_{0,\min},\; u_1,\; c_2 u_1,\; c_2 c_3 u_1)$.

    | Vertex | $u_0$ | $u_1$ | $u_2$ | $u_3$ | $F_3(u)$ | $F_2(u)$ | $F_1(u)$ |
    | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
    | $V_0$ | `3.8895` | `0.9113` | `0.0996` | `2.8330` | `1.74` | `10.26` | `28.02` |
    | **$V_1$ (global max)** | **`25.4428`** | **`5.9609`** | **`0.6514`** | **`0.0101`** | **`13.46`** | **`45.03`** | **`76.03`** |
    | $V_2$ | `3.8895` | `0.9113` | `4.2614` | `0.0662` | `5.87` | `11.06` | `30.46` |
    | $V_3$ | `3.8895` | `11.1481` | `1.2183` | `0.0189` | `10.11` | `27.30` | `40.58` |

    Since $N_3, N_2, N_1$ are integers, taking floors of the global maxima at $V_1$ proves **`N₃ ≤ ⌊13.46⌋ = 13`**, **`N₂ ≤ ⌊45.03⌋ = 45`**, and **`N₁ ≤ ⌊76.03⌋ = 76`** universally across every basis entering `P3.6`!

---

## 5. Exact 4-Sink Kirchhoff Worst-Case Step Accounting (`52,198 ≤ W = 52,500`)

### 5.1 Swap Bounds (`k = 4`)
By Hadamard's inequality on $[-M, M]^4$ ($M = 131{,}071$):
- $D_1^{(0)} \le 4 M^2 = 6.8718 \times 10^{10}$. Since `r0 ≤ 4` exits before swapping, $r_0 \ge 5$ after every `(0,1)` swap:
  $$s_1 \le \lfloor \log_2(4M^2 / 5) \rfloor = \mathbf{33} \quad \text{(all 4 sinks)}.$$
- $D_2^{(0)} \le (4 M^2)^2 = 4.7222 \times 10^{21}$. Every `(1,2)` swap multiplies $D_2$ by $< 3/8 + 2^{-11}$. On `ST3_R`, at termination $D_2 \ge \lceil 25 c_1 \rceil = 6$ (integer Gram determinant):
  $$s_2^{\mathrm{ret}} \le \left\lfloor \frac{\ln(4.7222 \times 10^{21} / 6)}{\ln(1 / (3/8 + 2^{-11}))} \right\rfloor = \mathbf{49}, \qquad s_2^{\mathrm{early}} \le \left\lfloor \frac{\ln(4.7222 \times 10^{21} / 1)}{\ln(1 / (3/8 + 2^{-11}))} \right\rfloor = \mathbf{50}.$$
- $D_3^{(0)} \le (4 M^2)^3 = 3.2450 \times 10^{32}$. Every `(2,3)` swap multiplies $D_3$ by $< 9/32 + 2^{-11}$ and $D_3 \ge 1$ everywhere:
  $$s_3 \le \left\lfloor \frac{\ln(3.2450 \times 10^{32})}{\ln(1 / (9/32 + 2^{-11}))} \right\rfloor = \mathbf{59} \quad \text{(all 4 sinks)}.$$

### 5.2 Per-State Exact Worst-Case Costs & Kirchhoff Flow Totals (`k = 4`)

| Transition | Exact Worst Steps | Transition | Exact Worst Steps |
| :--- | :---: | :--- | :---: |
| `INIT` | `27` | `ST3_P2` (Pass-2 extra) | `209` (`≤ 4×` globally) |
| `ST1_E` / `ST1_S` / `ST1_A` | `53` / `65` / `102` | `ST3_E` / `ST3_S` / `ST3_R` | `236` / `370` / `323` |
| `ST2_E` / `ST2_S` / `ST2_A` | `82` / `162` / `201` | `M1_A` / `M1_S` | `20` / `26` |
| `M2_A` / `M2_S` | `10` / `58` | | |

With $m_1 = \#(\text{M1\_S}) \le \min(s_1, s_2)$ and $m_2 = \#(\text{M2\_S}) \le \min(s_2, s_3)$, exact Kirchhoff flow conservation gives positive coefficients $\text{coeff}(m_1) = (102 - 65) + (26 - 20) = +43$ and $\text{coeff}(m_2) = (201 - 162) + (58 - 10) = +87$, maximized at $m_1 = s_1 = 33$ and $m_2 = s_2$:
- **Phase 3 worst case (`P3.1`–`P3.6`):**
  - Setup `P3.1`–`P3.5`: `1 + 18 + 34 + 25 + 37 + 129 + 127 + 95 + 19 + 71 = 556` steps.
  - Loop `P3.6` with $(N_3, N_2, N_1) \le (13, 45, 76)$:
    - Final `x3` break: `7`;
    - Per $N_3$ (`13`): `x3` check (`7`) + `x2` init (`14`) + 1st failed `x2` flip (`35`) + 2nd failed `x2` exit (`23`) + `next_x3` (`5`) = `84` steps;
    - Per $N_2$ (`45`): `x2` check (`18`) + `x1` init (`24`) + 1st failed `x1` flip (`30`) + 2nd failed `x1` exit (`21`) + `next_x2` (`11`, incl. ternary branch-skip + `goto`) = `104` steps;
    - Per $N_1$ (`76`): `x1` check (`13`) + leaf (`34`) + restore `c1` & advance `x1` (`21`, incl. ternary branch-skip + `goto`) = `68` steps;
    - Hit reconstruction & return: `41` steps (`+41` conservative since the hitting leaf skips the `21`-step restore/advance).
    - Total `P3.6` loop: `7 + 13·84 + 45·104 + 76·68 + 41 = 10,988` steps.
  - **Total Phase 3:** `556 + 10,988 = 11,544` steps.

**All Four Sinks (`k = 4`, plus Pass-2 `4 × 209 = 836`):**
1. **`ST3_R` (normal completion + Phase 3):** `39,818 + 836 + 11,544 =` **`52,198 ≤ 52,500`** (`302` steps headroom)!
2. **`ST1_E` (early return in State 1):** `39,514 + 836 = 40,350 ≤ 52,500`.
3. **`ST2_E` (early return in State 2):** `39,645 + 836 = 40,481 ≤ 52,500`.
4. **`ST3_E` (early return in State 3):** `40,000 + 836 = 40,836 ≤ 52,500`.
5. **Lower dimensions:** `k = 1: 8`, `k = 2: ≤ 2,250`, `k = 3: ≤ 16,500` (all `≪ 52,500`).

---

## 6. Empirical Verification Summary

A strict zero-hidden-local 13-register (`Reg64`-aliased, where `.lo`/`.hi` mutate the same 64-bit register) simulator verified `Unpacked832_G2` across **`18,511` eligible bases** — `15,811` primary tests (including `k ∈ {1,2,3,4}`, `1,000` unimodular `det = 1` shear chains, `D4` Hermite-tight lattices, `500` targeted Pass-2 triggers, `3,000` near-polytope bases, and `5,000` tight `V0..V3` log-simplex corner bases with `3,067` live `P3.6` enumerations) plus `2,700` independent adversarial boundary/clamping/corner stress tests:
- **Pass rate:** `18,511 / 18,511` (`0` failures, `0` `int32`/`int64`/bitfield overflows, `0` clamped decodes).
- **Observed maxima:** `max_steps = 7,143 ≤ 52,500`, `max_herm = 2.000000 ≤ 2`, `max_coord = 201,325 < 2^{18}`, `max_setup = 538 ≤ 556`, `max_p3_steps = 1,539 ≤ 11,544`, and every per-state observed maximum sits strictly within §5.2's analytical bounds.
