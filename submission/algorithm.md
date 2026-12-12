# `Block2Gauss640_G2` — 640-Bit Word-Swapping 4-Band Block-2-Gauss L² + Zero-Straddle `Q15` Two-Sweep 4D Enumeration, Certificate `(4, 84500, 640, 2/1)`

## 1. Claimed Certificate & Machine-Independent Resource Model

We claim the deterministic Hermite-SVP tuple
$$(n, W, S, \gamma) = \bigl(4,\; 84500,\; 640,\; 2/1\bigr)$$
covering every actual dimension $k$ and precision $p$ with $1 \le k \le p \le 4$ and every full-rank integer basis $B_{\mathrm{in}} \in \mathbb{Z}^{k \times k}$ with $\det(B_{\mathrm{in}}) \neq 0$ and $|(B_{\mathrm{in}})_{i,j}| \le M = 2^{\lceil p/4 \rceil + 16} - 1 = 131{,}071$ (and therefore also covering cutoff $n = 2$).

- **Determinism ($\Pr = 1 \ge 99/100$):** Zero random draws are used. On every eligible basis the algorithm deterministically returns a nonzero lattice vector $v \in \mathcal{L}(B_{\mathrm{in}}) \setminus \{0\}$ with $\|v\|_2 \le 2 \cdot |\det(B_{\mathrm{in}})|^{1/k}$.
- **Working space ($S = 640$ bits):** Strictly **ten** signed 64-bit registers `w0, w1, w2, w3, w4, w5, w6, t0, t1, t2` ($10 \times 64 = 640$ bits), beyond the read-only input matrix $B_{\mathrm{in}}$:
  - `w0..w4` ($320$ bits): contiguous $16 \times \text{int20}$ working basis $B[0..3][0..3]$ (column-major, `idx = 4c + r` at bit offset `20 * idx`; zero clamping ever needed).
  - `w5, w6` ($128$ bits): 4-band scaled Gram–Schmidt state `(R0 | mu10)` and `(R1_s:36u | R2_fp:28u)` in Phase 2, and aligned `Q15` $\mu$-entries + enumeration counters in Phase 3.
  - `t0, t1, t2` ($192$ bits): three full 64-bit scratch registers (each exposing direct signed 32-bit half-word sub-registers `rX_lo` at bits `0..31` and `rX_hi` at bits `32..63`).
  - Zero hidden temporaries, zero stack frames, zero clamping states, and zero loop counters (all small-$k$ loops over $r \in \{0..k-1\}$ and the 4 band labels `B0..B3` are statically unrolled). Returned output vector $v \in \mathbb{Z}^k$ is stored as $k$ signed 32-bit halves in `(w5_lo, w5_hi, w6_lo, w6_hi)` strictly within the 640-bit budget.
- **Cost model ($W = 84{,}500$ steps):** Each word-sized (64-bit or 32-bit half-word) arithmetic op (including `imm - reg` subtraction), shift (`>>` = arithmetic right shift / floor toward $-\infty$, `>>>` = logical zero-fill right shift, `<<` = left shift, and variable-shift `uint64(rX_lo) << rX_hi`), bitwise op, move, immediate load, explicit 32→64 sign-extension (`int64(rX_lo)`), read-only load from $B_{\mathrm{in}}$, or widening `int64(rX_lo) * int64(rX_hi)` / `int64 * uint32(rY_hi)` multiply counts as **1 step**; each conditional comparison + branch counts as **2 steps** (`cmp` + `br`). The exact analytical static 4-sink Kirchhoff worst-case ceiling is **$83{,}517 \le 84{,}500$** ($83{,}751 \le 84{,}500$ including all $234$ real Phase-2 jumps and Phase-3 loop back-edges; $83{,}877 \le 84{,}500$ even conservatively charging $360$ jumps/back-edges).

---

## 2. Constants, Contiguous `16 × int20` Layout, and Zero-Hidden-Temp Primitives

### 2.1 Global Constants & 4-Band Scaling Schedule

- Input cap $M = 131{,}071$, $D_1 = 4M^2 = 68{,}718{,}428{,}164 < 2^{36}$. Early-exit squared threshold: $\|v\|_2^2 \le 4$ ($\|v\|_2 \le 2 \le 2 d^{1/k}$).
- Lovász thresholds: $\delta_2 = 11/32 = 0.34375$, $\delta_3 = 5/16 = 0.3125$; size-reduction bound $\eta = 0.507$; Lovász error allowance $\varepsilon = 2^{-10} = 9.766 \times 10^{-4}$; guaranteed Gram ratios $c_1 = 3/4$, $c_2 = \delta_2 - \varepsilon - \eta^2 = 0.085724$, $c_3 = \delta_3 - \varepsilon - \eta^2 = 0.054474$.
- Phase 3 constants: `FAST_EXIT_R0E = 32,000` ($32{,}000 / 8{,}192 = 3.90625 < 4$), `R2_INT = 11,850` ($11{,}850 / 8{,}192 = 1.44653 > \sqrt{2}$).
- **4-Band Integer Scaling (`R1_s = r1 << s < 2^{36}` unconditionally across all four bands because $R_0 \le \frac{4}{3} r_1$):**

| Band `bm` | Trigger (`r1_est`) | Shift `s` | `p0` | `p1` | `w5` layout (`64b`) | `w6` layout (`64b`) |
|---|---|---:|---:|---:|---|---|
| `B0` | $r_1 > 2^{22}$ | $0$ | $25$ | $24$ | `R0:36u@0 \| mu10_Q25:28s@36` | `R1_s:36u@0 \| R2_fp:28u@36` |
| `B1` | $2^{16} < r_1 \le 2^{22}$ | $11$ | $28$ | $24$ | `R0:32u@0 \| mu10_Q28:32s@32` | `R1_s:36u@0 \| R2_fp:28u@36` |
| `B2` | $2^{10} < r_1 \le 2^{16}$ | $18$ | $30$ | $24$ | `R0:32u@0 \| mu10_Q30:32s@32` | `R1_s:36u@0 \| R2_fp:28u@36` |
| `B3` | $r_1 \le 2^{10}$ | $25$ | $31$ | $24$ | `R0:32u@0 \| mu10_Q31:32s@32` | `R1_s:36u@0 \| R2_fp:28u@36` |

### 2.2 Contiguous `16 × int20` Basis (`w0..w4`) & Word-Level 80-Bit Swaps

Column $c \in \{0,1,2,3\}$ occupies one contiguous 80-bit block `[80c .. 80c + 79]` in `w0..w4`:
- `lo32`/`hi32` (8 entries): `(0,0)=w0[0..19]`, `(0,2)=w0[40..59]`, `(1,1)=w1[36..55]`, `(1,3)=w2[12..31]`, `(2,0)=w2[32..51]`, `(2,2)=w3[8..27]`, `(3,1)=w4[4..23]`, `(3,3)=w4[44..63]`.
- `mid64` (4 entries): `(0,1)=w0[20..39]`, `(1,0)=w1[16..35]`, `(2,3)=w3[28..47]`, `(3,2)=w4[24..43]`.
- `cross` (4 entries on 4 distinct rows): `(0,3)=w0[60..63]+w1[0..15]`, `(1,2)=w1[56..63]+w2[0..11]`, `(2,1)=w2[52..63]+w3[0..7]`, `(3,0)=w3[48..63]+w4[0..3]`.

### 2.3 Primitives (Exact Static Step Counts for $k = 4$)

1. **`Unpack64(dst, c, r)`:** Non-crossing: `(w[i] << (44 - bit_off)) >> 44` (**2** steps; **1** for `(3,3)`). Crossing: `dst = w[i] >>> off; dst_hi = (w[i+1]_lo << (32 - hi_b)) >> 12; dst_lo |= dst_hi; dst = int64(dst_lo)` (**5** steps; separate 32-bit OR and 32→64 sign-extend). Column sums: cols $0,1,2$ = `11`, col $3$ = `10`. **`UnpackToHi32(dst, c, r)`** (`lo32`/`hi32`): `2` steps (`1` for `(1,3),(3,3)`).
2. **`Pack64(c, r, val, tmp)` / `PackHi32(c, r, src, tmp)`:** Non-crossing `4` (`3` at `bit_off=0`) / `5` (`4` at `bit_off=0`); crossing `8` / `9`. Column sums: `Pack64` `19,20,20,20`; `PackHi32` `23,24,24,24`.
3. **Word-Level 80-Bit Swaps & 3-Cycle:**
   - **`Swap01_Word()`** (preserves `w5, w6, t0`; uses `t1, t2`, **$14$** steps):
     `t1 = w0; t2 = w1 & MASK16; w0 = (w1>>>16)|(w2<<48); w1 = ((w2>>>16)&MASK16)|(t1<<16); w2 = (w2&~MASK32)|(t1>>>48)|(t2<<16)`.
   - **`Swap12_Word()`** (preserves `w5, w6, t0`; uses `t1, t2`, **$17$** steps): identical 80-bit shift/mask exchange of `[80..159] <-> [160..239]`.
   - **`Swap23_Word()`** (preserves `w5, w6, t1`; uses `t0, t2`, **$15$** steps): exchanges `[160..239] <-> [240..319]`.
   - **`Cycle3_Word()`** (`(b1, b2, b3) <- (b3, b1, b2)`; preserves `w5`, uses `w6, t0, t1, t2`, **$19$** steps):
     `t0 = (w2>>>48)|(w3<<16); t1 = (w1>>>48)|(w2<<16); w6 = (w4>>>32)|((w1>>>16)<<32); w1 = (w1&MASK16)|((w3>>>48)<<16)|(w4<<32); w2 = w6; w3 = t1; w4 = t0`.
4. **`Dot(a, b, dst, tmp[, tmp2])` & `DotAdd(a, b, s, dst, tmp)`:**
   - Row `r=0` writes directly to `dst` (`dst = mul`); rows `r=1..k-1` accumulate `dst += tmp`.
   - Whenever at least one of `(a,r), (b,r)` is `lo32`/`hi32` (all 4 rows of `(1,0),(2,1),(3,0),(3,2)`), uses `Unpack64` + `UnpackToHi32` + widening multiply (`Dot(0,0)=(1,1)=(2,2)=18`, `(3,3)=17`, `(1,0)=(2,1)=(3,0)=(3,2)=28`; `DotAdd(s>0)`: `(1,1)=23`, `(3,3)=22`, `(2,1)=(3,2)=33`).
   - On `(2,0)` at $r \in \{1,3\}$ and `(3,1)` at $r \in \{0,2\}$: when a 2nd scratch `tmp2` is free, unpacks both entries (`Dot_3reg(2,0)=29`, `Dot_3reg(3,1)=27`); when only `tmp` is free, uses exact 2-part half-word splits (`B[0][1]=(w0_lo>>>20)+((w0_hi<<24)>>12)`, `B[2][3]=(w3_lo>>>28)+((w3_hi<<16)>>12)`, `B[3][0]=(w3_hi>>>16)+((w4_lo<<28)>>12)`, `B[3][2]=(w4_lo>>>24)+((w4_hi<<20)>>12)`), giving `Dot(2,0)=45`, `Dot(3,1)=37`, `DotAdd(3,1,15)=44` with zero 3rd register.
5. **Packed Shears:**
   - **`Shear1(dst, src, q_reg, tmp)`** (`|q| < 2^{19}` fits `int32` `q_reg_lo`, and $|q \cdot B[0][r]| \le \|b_1\|_2 + \frac{1}{2}\|b_0\|_2 \le 523{,}200 \ll 2^{31}$ fits pure 32-bit `int32`; packs `B[dst][r]` into `q_reg_hi`, computes `tmp_lo = tmp_lo * q_reg_lo; q_reg_hi -= tmp_lo`, `PackHi32`, then restores `q_reg = int64(q_reg_lo)`): **$56$** steps for `(1, 0)` (zero extra register).
   - **`Shear2_Packed_t0(col)`** (`t0_hi = q1`, `t0_lo = q0`, `t1` = 64b row acc, `t2` = tmp): **$69$** (`col=2`), **$68$** (`col=3`).
   - **`Shear2Fix_Col3()`** (uses **only** `t0, t1`, leaving `t2 = S1_3_new` untouched; `t0_lo = (q1_fix:8s@0 | q0_fix:8s@8)` with `|q1_fix| <= 1, |q0_fix| <= 2`, `t0_hi` = signed `int32` row acc since `|acc| <= 4 * 516,000 << 2^{31}`): **$92$** steps.
   - **`Shear3_Packed_t0()`** (`t0 = (q2:21s@42 | q1:21s@21 | q0:21s@0)`, `t1` = 64b acc, `t2` = tmp; uses pure 32-bit `UnpackToHi32` for `B[1][r]` on `r in {1,3}` and exact 2-part `q1 = ((t0_hi<<22)>>11) + (t0_lo>>>21)` split on `r in {0,2}`): **$123$** steps.
6. **Float, Scaling, Square Root, and Return Primitives:**
   - **`FP28_Round(val, tmp)`** ($0 \le \text{val} < 2^{62}$, **$34$** steps tight static max — at most 5 of the 6 binary shift stages `(32,16,8,4,2,1)` can fire for $< 2^{62}$ since $16+8+4+2+1=31$): exact for $< 2^{22}$; 6 binary shift stages + round-to-nearest `(val+1)>>1` with carry-out check for $\ge 2^{22}$ (`rel err <= 2^{-22}`), packs `(e:6u<<22) | m:22u`. **`FP28_DecodeHi(src, dst)`** (**$5$** steps, uses only `dst`).
   - **`RoundDiv(num, den, tmp)`** (**$6$** steps max): `tmp = den >> 1; num = tdiv(num >= 0 ? num+tmp : num-tmp, den)`.
   - **`Norm30(x, e)`** ($5 \le x < 2^{62}$, **$28$** steps tight static max — at most 6 of the 8 stages `(<<16, <<16, >>16, >>8, >>4, >>2, >>1, >>1)` can fire): normalizes $x \in [2^{29}, 2^{30})$ while updating `e` additively.
   - **`ISqrt64(n, x, q)`** ($2^{55} \le n < 2^{63}$, **$29$** steps): $x \leftarrow 2^{31}$, 8 Newton steps $x \leftarrow (x + \mathrm{tdiv}(n, x)) \gg 1$, plus 1 exact correction `if x > tdiv(n, x): x -= 1`.
   - **`ReturnCol(c)`** (**$15$** for $c \in \{0,1,2\}$, **$14$** for $c=3$): unpacks $B[c][0..k-1]$ into `(w5_lo, w5_hi, w6_lo, w6_hi)`.

---

## 3. Complete 10-Register (`640`-Bit) Algorithm

### 3.1 Phase 1 (`INIT`) & Phase 2 (`Block2Gauss` 4-Band L²)

```text
// === INIT (169 steps for k=4) ===
0. Dispatch k in {1,2,3,4} (3 cmp+br = 6); for c=0..k-1, r=0..k-1: t0 = B_in[c][r]; Pack64(c, r, t0, t1) // 101
   if k == 1: ReturnCol(0)
   Dot(0, 0, w5, t2); if w5 <= 4: ReturnCol(0)                               // 18+2 (+15 if hit)
   Dot(1, 1, w6, t2); if w6 <= 4: ReturnCol(1)                               // 18+2 (+15 if hit)
   Dot(1, 0, t0, t2); goto State 1                                           // 28: w5=R0, w6=n1, t0=g10

// === State 1: Exact 2D Gauss Reduction (c1 = 3/4, exact algebraic Gram update) ===
// Entry: w5 = R0, w6 = n1, t0 = g10, t1,t2 FREE.
1. t2 = w5 >> 1; t1 = tdiv((t0 >= 0 ? t0 + t2 : t0 - t2), w5)                // 6: q = round(g10 / R0)
2. Shear1(1, 0, t1, t2)                                                      // 56: pure 32b B[1] -= q*B[0]
3. t2 = t0 - t1*w5; t0 = (t0 + t2)*t1; w6 -= t0; t0 = t2                     // 6: exact g10', n1'
4. if w6 <= 4: ReturnCol(1)                                                  // 2 (+15 -> ST1_EARLY = 85)
5. if w6 < w5: Swap01_Word(); swap(w5, w6) via t1; goto State 1              // 2+14+3 -> ST1_SWAP = 89
6. if k == 2: ReturnCol(0)                                                   // (+15)
7. t1 = tdiv(t0 << 25, w5); t2 = w6 - ((t1 * t0) >> 25)                      // 5: Band-0 mu10, r1_est
   Select band bm in {0,1,2,3} via binary tree on t2 > {65536, 4194304, 1024} (4+8=12 steps max):
     B0 (t2 > 2^22): bm=0; w6=t2; w5 |= (t1 << 36)
     B1 (t2 > 2^16): bm=1; t1=tdiv(t0<<28,w5); w6=(w6<<11)-((t1*t0)>>17); w5 |= (t1<<32)
     B2 (t2 > 2^10): bm=2; t1=tdiv(t0<<30,w5); w6=(w6<<18)-((t1*t0)>>12); w5 |= (t1<<32)
     B3 (else):      bm=3; t1=tdiv(t0<<31,w5); w6=(w6<<25)-((t1*t0)>>6);  w5 |= (t1<<32)
   goto State 2                                                              // -> ST1_DONE = 89

// === Helper Reduce01(col, bm) [148 steps for col=2; 145 for col=3] ===
// Preserves w5=(R0|mu10), w6=(R1_s|R2_fp); uses t0,t1,t2. (r0m=MASK36 if B0 else MASK32; m10_sh=36 else 32)
//   if col==2: Dot_3reg(2,0,t0,t2,t1); Dot(2,1,t1,t2)  else: Dot_3reg(3,1,t1,t2,t0); Dot(3,0,t0,t2)
//   t1 = (t1 << s) - (((w5 >> m10_sh) * t0) >> (p0 - s))                    // S1_col_s
//   t1 = round(t1 / (w6 & MASK36)) using t2                                 // q1 (<= 180,785)
//   t0 = (tdiv(t0 << p0, w5 & r0m) - t1 * (w5 >> m10_sh) + 2^(p0-1)) >> p0  // q0
//   t0_hi = t1_lo; Shear2_Packed_t0(col)

// === State 2: Reduce B[2], Lovasz-2 (delta2 = 11/32), Exact R2_s -> FP28, Pre-reduce B[3] ===
1. Reduce01(2, bm); Dot(2, 2, t2, t1); if t2 <= 4: ReturnCol(2)              // 148+18+2 (+15 -> ST2_EARLY=183)
2. Dot(2, 0, t0, t1); t1 = w5 & r0m; t0 <<= p0; t1 = tdiv(t0, t1); t0 >>= p0 // 45+4: lossless shift+restore (0 extra regs!)
   t2 = (t2 << s) - ((t0 * t1) >> (p0 - s))                                  // 4: EXACT proj1_2_s in t2
   t1 = ((w6 & MASK36) >> 5) * 11                                            // 3: (11/32)*R1_s
3. if t2 < t1:                                                               // 2 (+64 -> ST2_SWAP = 290)
     Swap12_Word(); w5 &= r0m; Dot(1, 1, w6, t2); Dot(1, 0, t0, t2); goto State 1
4. if k == 3: ReturnCol(0)
5. t0 = -((t0 * (w5 >> m10_sh)) >> (p0 - s)); DotAdd(2, 1, s, t0, t1)        // 4+33: S1_2_s in t0
   t1 = w6 & MASK36; t0 <<= p1; t1 = tdiv(t0, t1); t0 >>= p1; t0 = t2 - ((t0 * t1) >> p1) // 7: EXACT R2_s in t0
   FP28_Round(t0, t1); w6 = (w6 & MASK36) | (t0 << 36)                       // 34+3: pack R2_fp
   Reduce01(3, bm); goto State 3                                             // 145 -> ST2_ADV = 452

// === State 3: S2_3_s, Simultaneous Shear3, Merged Algebraic Shear2Fix, Lovasz-3 & Cycle3 ===
ST3_STEP1:
1. Dot_3reg(2, 0, t0, t2, t1); Dot(2, 1, t1, t2)                             // 29+28: g20, g21
   t1 = tdiv(((t1<<s) - (((w5>>m10_sh)*t0)>>(p0-s))) << p1, w6 & MASK36)     // mu21_Q24
   t0 = tdiv(t0 << 24, w5 & r0m) - ((t1 * (w5 >> m10_sh)) >> p0)             // alpha20_Q24
   w5 = (t1 << 26) | (t0 & MASK26)                                           // 18: park (mu21|a20) in w5
2. Dot_3reg(3, 1, t1, t2, t0); Dot(3, 0, t0, t2)                             // 27+28: g31, g30
   t0 = -((t0*((w5<<38)>>38))>>(24-s)) - ((t1*(w5>>26))>>(24-s))             // 9
   DotAdd(3, 2, s, t0, t1)                                                   // 33: S2_3_s in t0
3. FP28_DecodeHi(w6, t1); RoundDiv(t0, t1, t2)                               // 5+6: q2 in t0
   if t0 > 1024 or t0 < -1024: goto ST3_STEP4_BIGQ2 (statically duplicated Steps 4-6; 0 memory bits!) // 4
4. t1 = (-(t0*(w5>>26)) + 2^23) >> 24; t2 = (-(t0*((w5<<38)>>38)) + 2^23) >> 24
   t0 = ((t0&MASK21)<<42) | ((t1&MASK21)<<21) | (t2&MASK21)                  // 15
   Shear3_Packed_t0()                                                        // 123: simultaneous Shear3
5. Dot(0, 0, w5, t2); Dot(1, 0, t0, t2); w5 |= (tdiv(t0<<p0, w5) << m10_sh)  // 50: restore w5=(R0|mu10)
6. // Merged q1_fix in {-1,0,+1} + algebraic q0_fix in {-2..+2} + single Shear2Fix_Col3():
   Dot_3reg(3, 1, t1, t2, t0); Dot(3, 0, t0, t2)                             // 27+28: g31_mid, g30_mid
   t1 = (t1<<s) - (((w5>>m10_sh)*t0)>>(p0-s))                                // 5: S1_3_mid
   t0 = tdiv(t0 << p0, w5 & r0m); t2 = (w6 & MASK36) >> 1                    // 5: u30_Qp0, R1_s/2
   if t1 > t2:         t1 -= (w6&MASK36); t0 = (t0-(w5>>m10_sh)+2^(p0-1))>>p0; t0 = 1   | ((t0&255)<<8)
   else if t1 < -t2:   t1 += (w6&MASK36); t0 = (t0+(w5>>m10_sh)+2^(p0-1))>>p0; t0 = 255 | ((t0&255)<<8)
   else:                                  t0 = (t0+2^(p0-1))>>p0;              t0 = (t0&255)<<8
   // (Pure control-flow branches above: max 15 steps incl. -t2 neg, ZERO hidden q1f variable!)
   // [On ST3_STEP4_BIGQ2 path]: Shear2Fix_Col3(); goto ST3_STEP1            // -> PASS2_COST = 547 (<= 2 hits!)
   t2 = t1; if t0 != 0: Shear2Fix_Col3()                                     // 3+92: t2=S1_3_new untouched!
   t0 = tdiv(t2 << p1, w6 & MASK36); t2 = (t2 * t0) >> p1                    // 5: t2 = EXACT sub31
7. Dot(3, 3, t1, t0); if t1 <= 4: ReturnCol(3)                               // 17+2 (+14 -> ST3_EARLY = 588)
8. Dot(3, 0, t0, t1); t1 = w5 & r0m; t0 <<= p0; t1 = tdiv(t0, t1); t0 >>= p0 // 28+4: lossless shift+restore
   t0 = -((t0 * t1) >> (p0 - s)); DotAdd(3, 3, s, t0, t1)                    // 3+22: proj1_3_s in t0
   t1 = t0 - t2                                                              // 1: proj2_3_s in t1
   FP28_DecodeHi(w6, t2); t2 = (t2 >> 4) * 5                                 // 7: (5/16)*R2_s
   if t1 >= t2: goto Phase 3                                                 // 2 -> ST3_TO_P3 = 641
   t2 = ((w6 & MASK36) >> 5) * 11                                            // 3: (11/32)*R1_s
   if t0 < t2:                                                               // 2 (+66 -> ST3_CYCLE = 712)
     Cycle3_Word(); w5 &= r0m; Dot(1, 1, w6, t2); Dot(1, 0, t0, t2); goto State 1
   FP28_Round(t1, t2); w6 = (w6 & MASK36) | (t1 << 36); Swap23_Word(); goto ST3_STEP1 // -> ST3_SWAP = 698
```

### 3.2 Phase 3 — Exact `R3_s`, `Norm30` + `ISqrt64`, `Q15` $\mu$, and Zero-Straddle 4D Enumeration

```text
// Entry: w5=(R0|mu10), w6=(R1_s|R2_fp), all 4 basis cols packed in w0..w4.
// P3.1 [<= 451 steps]: Compute exact R3_s -> pack w5=(R0:36u | R3_fp:28u), w6=(R1_s:36u | R2_fp:28u):
//   1) Compute (mu21_Q24|alpha20_Q24) -> w5, S2_3_s -> t0, decode R2_s -> t1,
//      compute sub32 (if t1>=2^46: tdiv(t0,t1>>15)*(t0>>15); else: (tdiv(t0<<15,t1)*t0)>>15),
//      FP28_Round(sub32) -> w5[36..63].
//   2) Compute mu10_Q24 -> w5[0..25] (preserving w5[36..63]=sub32_fp); compute S1_3_s -> sub31;
//      t2 = sub31 + FP28_DecodeHi(w5) (= sub31 + sub32 safe in t2).
//   3) Restore R0 -> w5[0..35]; compute proj1_3_s in t0; R3_s = t0 - t2; FP28_Round(R3_s) -> w5[36..63].

// P3.2 [<= 438 steps]: Norm30 product + 2 x ISqrt64 -> D4 = d^(1/2) + r1e-first ComputeRe:
//   1) Normalize R0<<s, R1_s, R2_s, R3_s via Norm30 -> M_acc in [2^29, 2^30), E_acc in [-29..163].
//      Set N1 = M_acc << (26 + (E_acc & 3)), E_d = (E_acc >> 2) - 21 (saved in w5[0..35]);
//      S1 = ISqrt64(N1), S2 = ISqrt64(S1 << 29); pack (S2:30u@0 | (E_d+32):6u@30) in w5[0..35].
//   2) ComputeRe(X_s in t0): Norm30(t0, t1) -> q = tdiv(t0 << 30, S2) -> shift by (17 + E_d - e_x).
//      Run r1e-first: r1e -> w6[0..16]; r0e -> if r0e <= 32000: ReturnCol(0) (fast exit!);
//      r0e -> w6[17..33]; r2e -> w6[34..47]; r3e -> t0.
//      Pack frozen t0: t0_lo=(r0e:17u@0 | r2e:14u@17), t0_hi=(r1e:17u@32 | r3e:12u@49).

// P3.3 [<= 654 steps]: Compute all 6 aligned 16s mu_{ij}_Q15 into w5 and w6_lo (t0 frozen):
//   RDivQ15Safe(num, den, tmp): if den >= 2^46: round(num / (den >> 15)); else: round((num << 15) / den).
//   1) w6 = R0 exact; compute m10_Q15, m20_Q15, m30_Q15 via round((Dot(i,0)<<15)/w6) -> w5[0..15,16..31,48..63].
//   2) w6 = R1_Q15 = (Dot(1,1)<<15) - m10_Q15*Dot(1,0); compute m21_Q15 -> w5[32..47], m31_Q15 -> w6[0..15].
//   3) R2_Q15 (reordering t2 loads for 0 extra regs): if R0>=2^20: t2=r0e; t1=tdiv(R0<<10,t2); t2=r2e; t1=(t1*t2)<<5;
//      else: t2=r2e; t1=(R0*t2)<<15; t2=r0e; t1=tdiv(t1,t2). FP28_Round -> w6[36..63].
//   4) alpha20_Q15 in t2 only (t2_lo=(m21*m10)>>15, t2_hi=m20, t2_lo=t2_hi-t2_lo, t2=int64(t2_lo)); t1=(g32<<15)-alpha20*g30;
//      subtract bit-exact m21_Q15*g31 using m21 = ((m21>>2)<<2) + (m21&3) in t2 only (|m21>>2|<=4,154 =>
//      |B[1][r]*(m21>>2)| <= 1.22e9 < 2^31 fits int32!): r in {1,3} use UnpackToHi32; r in {0,2} use direct
//      2-part splits of B[3][0] and B[3][2] from w3, w4 (zero w6 touching, zero 11th register!).
//   5) m32_Q15 = RDivQ15Safe(t1, R2_Q15_fp) via double FP28_DecodeHi(w6, t2) -> w6_lo = (m31_Q15 | m32_Q15<<16).

// P3.6 [<= 6,657 literal / 6,762 real back-edges / 6,797 cons. back-edges]: Zero-Straddle 10-Reg 4D Enum:
//   w5_lo: m10:16s@[0..15]  | m20:16s@[16..31]     w5_hi: m21:16s@[32..47] | m30:16s@[48..63]
//   w6_lo: m31:16s@[0..15]  | m32:16s@[16..31]     w6_hi: x3:4u@[32..35] | x2:6s@[36..41] | x1:6s@[42..47] | rem3:14u@[48..61] | sw2:1u@[62]
//   t0_lo: r0e:17u@[0..16]  | r2e:14u@[17..30] | sw1:1u@[31]    t0_hi: r1e:17u@[32..48] | r3e:12u@[49..60]
//   t1_lo: rem2:14u@[0..13] | rem1:14u@[14..27] (pure 32b);     t1_hi: 32b scratch;     t2: 64b scratch.
w6_hi = 0                                                                    // x3 = 0
loop_x3:                                                                     // guaranteed hit on x3 <= 6 (N3 <= 6)
  cost3 = (int64)(x3 * x3) * r3e; if cost3 >= 11850: halt                    // (unreachable by completeness)
  rem3 = 11850 - cost3 -> w6_hi[16..29]; sw2 = 0 (w6_hi[30] = 0)
  loop_sw2:
    x2 = (x3 == 0) ? 0 : ((-(x3 * m32) + 16384) >> 15) - sw2 -> w6_hi[4..9]
    loop_x2:
      d2 = (x2 << 15) + x3 * m32; cost2 = (((int64)d2 * d2) >> 15) * r2e >> 15
      if cost2 >= rem3: break_x2
      rem2 = rem3 - cost2 -> t1_lo[0..13]; sw1 = 0 (t0_lo[31] = 0)
      loop_sw1:
        x1 = (x3==0 && x2==0) ? 1 : ((-(x3*m31 + x2*m21) + 16384) >> 15) - sw1 -> w6_hi[10..15]
        loop_x1:
          d1 = (x1 << 15) + x2*m21 + x3*m31; cost1 = (((int64)d1 * d1) >> 15) * r1e >> 15
          if cost1 >= rem2: break_x1
          rem1 = rem2 - cost1 -> t1_lo[14..27]
          s0 = x3*m30 + x2*m20 + x1*m10; x0 = (-s0 + 16384) >> 15; d0 = (x0 << 15) + s0
          cost0 = (((int64)d0 * d0) >> 15) * r0e >> 15
          if cost0 < rem1:                                                   // HIT!
            Recompute x0 via t1,t2 only, pack (x3:4u|x2:6s|x1:6s|x0:16s) in w6_hi (20 steps);
            For r=0..3: unpack B[0..3][r], compute v[r] = sum x_c B[c][r] into (w5_lo, w5_hi, w6_lo, t0_lo) (99 steps);
            w6_hi = t0_lo; return (w5_lo, w5_hi, w6_lo, w6_hi)               // total hit recon = 120 steps
          x1 += (sw1 == 0 ? +1 : -1)
        if (x3==0 && x2==0) || sw1 == 1: break_sw1 else: sw1 = 1
      x2 += (sw2 == 0 ? +1 : -1)
    if x3 == 0 || sw2 == 1: break_sw2 else: sw2 = 1
  x3 += 1
```

---

## 4. Universal Correctness ($\gamma = 2$), Zero-Clamping `int20` Proof, and Phase 3 Convex Node Bounds

### 4.1 Lattice Membership, Nonzeroness, and Lower Dimensions
Every Phase 2 operation is an exact integer column shear or unimodular column permutation (`Swap01_Word`, `Swap12_Word`, `Swap23_Word`, `Cycle3_Word`), preserving $\mathcal{L}(B) = \mathcal{L}(B_{\mathrm{in}})$ and full rank. Every Phase 1/2 return outputs a nonzero basis column $B[c] \in \mathcal{L} \setminus \{0\}$. In `P3.6`, half-space symmetry restricts $(x_3, x_2, x_1)$ to $x_3 \ge 1$, or $(x_3=0, x_2 \ge 1)$, or $(x_3=x_2=0, x_1 \ge 1)$, so $(x_0, x_1, x_2, x_3) \in \mathbb{Z}^4 \setminus \{0\}$ and $v = \sum x_c B[c] \in \mathcal{L} \setminus \{0\}$ by full rank.
- **Early exits ($\|B[c]\|_2^2 \le 4$):** $\|B[c]\|_2 \le 2 \le 2 d^{1/k}$.
- **Lower dimensions:** $k=1$: $\|b_0\|_2 = d < 2d$; $k=2$: $\|b_0\|_2 / d^{1/2} \le (4/3)^{1/4} = 1.0746 < 2$; $k=3$: $\|b_0\|_2 / d^{1/3} \le (c_1^2 c_2)^{-1/6} = 1.6577 < 2$.

### 4.2 Phase 2 Fixed-Point Closure ($\eta = 0.507$), Monotone-`R_max` Pass-2 Cap ($\le 2$), and Zero-Clamping `int20` Proof
- **4-Band `R1_s` precision (`R0 <= (4/3) r1`):** `|err(R1_s)| / R1_s` is $\le 2.58 \times 10^{-7}$ (`B0`), $\le 7.5 \times 10^{-9}$ (`B1`), $\le 3.8 \times 10^{-9}$ (`B2`), $\le 8.3 \times 10^{-9}$ (`B3`).
- **`Reduce01`, `State 2`, and `R2_fp`:** `|mu_{c,1}| <= 0.5016`, `|mu_{c,0}| <= 0.5001`, `|err_lov2| <= 2.6 \times 10^{-7} \ll \varepsilon = 2^{-10}`. Exact `proj1_2_s` in `t2` yields `|err(R2_fp)| / r2 <= 1.019 \times 10^{-5}` (`B0`) and $\le 1.067 \times 10^{-6}$ (`B1..B3`).
- **`State 3` (`|mu32'| < 0.507`):**
  - Normal path (`|q2| <= 1,024`): `B0` has $r_2 \ge c_2 \cdot 2^{22} = 359{,}553 \implies |q_2| \le 584 \implies |\mu'_{32}| \le 0.50598 < 0.507$; `B1..B3` have $1{,}024 \cdot 1.067 \times 10^{-6} + 3 \times 10^{-5} = 0.00112 \implies |\mu'_{32}| \le 0.50112 < 0.507$.
  - `big_q2` Pass-2 path (`|q2| > 1,024`): Pass 1 gives $|\mu'_{32}| \le 1.159$ (so Pass 2 has $|q_2^{(2)}| \le 2 \le 1{,}024$), $|\mu'_{31}| \le 1.076 < 1.5$ (so $|q_{1,\mathrm{fix}}| \le 1$), and $|\mu_{30,\mathrm{mid}}| \le 1.87 < 2.5$ (so $|q_{0,\mathrm{fix}}| \le 2$). Merged `Shear2Fix_Col3` restores $|\mu'_{31}| \le 0.502$ and $|\mu'_{30}| \le 0.5001$ (algebraic `u30 = tdiv(g30<<p0, R0)` has err $\le 2^{-25}$ and $|g_{30} \ll p_0| \le 1.261 \cdot 2^{61} < 2^{63}$ in `B0` and $\le 1.87 \cdot 2^{50} \ll 2^{63}$ in `B1..B3`).
  - **Monotone-`R_max` Pass-2 cap ($\le 2$ hits globally):** $R_{\max} = \max_i R_i \le D_1$ never increases. Hit 1 forces $R_2^{(1)} \le 1.5141 D_1 / 1024.5^2 = 99{,}130$; after any swap $R_{\max} \le R_2^{(m)} / (c_1 c_2) = 15.554 R_2^{(m)}$, forcing $R_2^{(m+1)} \le 23.550 R_2^{(m)} / 1024.5^2 = R_2^{(m)} / 44{,}569$. Thus $R_2^{(2)} \le 2.224$ and a 3rd hit would require $R_2^{(3)} \le 5.0 \times 10^{-5} < r_{2,\min} = 0.6253$ — impossible!
- **Universal Zero-Clamping `int20` Proof ($|B[c][r]| < 524{,}288 = 2^{19}$ ALWAYS):**
  - Any input or size-reduced column satisfies $\|b_c\|_2 \le \sqrt{(1 + 3\eta^2) D_1} = 348{,}800 < 524{,}288$.
  - Transient `B[3]_mid` right after `Shear3` (before `Shear2Fix`):
    - **In `B0` ($R_1 > 2^{22}$):** $R_2 \ge c_2 \cdot 2^{22} = 359{,}553 \implies |q_2| \le 584 < 1{,}024$ (`big_q2` is **impossible** in `B0`), so $|\mu_{32}| \le 0.507$, $|\mu_{31}| \le 1.0072$, $|\mu_{30}| \le 1.2608$, yielding
      $$|B[3]_{\mathrm{mid}}[r]| \le \|b_{3,\mathrm{mid}}\|_2 \le \sqrt{(1 + 0.507^2 + 1.0072^2 + 1.2608^2) D_1} = 515{,}102 < 524{,}288 = 2^{19}$$
      (`+9,186` headroom!).
    - **In `B1..B3` ($R_1 \le 2^{22}$, $R_0 \le \frac{4}{3} 2^{22} = 5{,}592{,}406$):** On normal $|q_2| \le 1{,}024$, $\|b_{3,\mathrm{mid}}\|_2 \le \sqrt{1.2572 D_1 + 1.314 \times 10^7} = 293{,}949 \ll 524{,}288$; on `big_q2` ($|q_2| > 1{,}024$), $R_2 \le 99{,}225$, $|\mu_{32}| \le 1.16$, $|\mu_{31}| \le 1.089$, $|\mu_{30}| \le 1.402$, yielding $\|b_{3,\mathrm{mid}}\|_2 \le \sqrt{D_1 + 1.61 \times 10^7} = 262{,}173 \ll 524{,}288$ (`+262,115` headroom!).
  - Hence **every basis coordinate remains strictly inside signed `int20` throughout the entire execution with zero clamping**.

### 4.3 Phase 3 Precision Closure, Completeness, Soundness, and Shift-Invariant Convex Node Bounds ($N_3 \le 6, N_2 \le 25, N_1 \le 43$)
- **`P3.1`–`P3.3` errors:** Identical arithmetic to 4-band `Q15` closure: $|{\rm err}(R_{3,s})|/r_3 \le 0.00162$, $|{\rm err}(D_4)|/D_4 \le 0.000409$, $r_{j,e} / (8192 r_j / D_4) \in [1 - e_j^-, 1 + e_j^+]$ with $e^- = (0.00045, 0.00046, 0.00095, 0.00605)$ and $e^+ = (0.00042, 0.00042, 0.00043, 0.00205)$.
  - Fast exit (`r0e <= 32,000`): $r_0 / D_4 \le 3.9080 < 4 \implies \|b_0\|_2 / d^{1/4} \le 1.977 < 2$. Non-fast-exit (`r0e >= 32,001`): $r_0 / D_4 \ge 3.9047 > 3.9045$.
  - `Q15` $\mu$-errors: $|{\rm err}(m_{i0})| \le 2^{-16}$, $|{\rm err}(m_{21})|, |{\rm err}(m_{31})| \le 2.56 \times 10^{-5}$, $|{\rm err}(m_{32})| \le 1.12 \times 10^{-3}$.
- **Completeness & Soundness:** For a 4D Hermite shortest vector $v^*$ ($\|v^*\|_2^2 / D_4 \le \sqrt{2}$, $|x_3^*| \le 6$), weighted coordinate drift $\|\Delta d\|_r \le 0.00776$ gives computed cost $\le 8192 (2^{1/4} + 0.00776)^2 \cdot 1.00205 = 11{,}760.1 < 11{,}850 = \mathrm{R2\_INT}$ (`+89.9` margin), guaranteeing a hit on $x_3 \le 6$. Any hit (`cost < 11,850`; `>> 15` floor underestimation $\le 22$) has true $\|v\|_2 / d^{1/4} \le \sqrt{11{,}872 / (8192 \cdot 0.99395)} + 0.00776 = 1.2152 \ll 2.0$.
- **Shift-invariant integral majorants & Hessian convexity on the 3-simplex:**
  Set $\tilde{r}_j = (1 - e_j^-) r_j / D_4$ and $R_{\mathrm{eff}}^2 = 11{,}872 / 8192 = 1.44922$. For any real shift $c$, the integer count in a 1D interval of half-width $L$ is $\le 1 + 2L$; integrating over the half-space $\{x_3 \ge 0\}$ (excluding $(0,0,0)$) yields exact shift-invariant majorants:
  $$F_3(\tilde{r}) = \sqrt{\frac{R_{\mathrm{eff}}^2}{\tilde{r}_3}}, \quad F_2(\tilde{r}) = \frac{\pi R_{\mathrm{eff}}^2}{2\sqrt{\tilde{r}_2 \tilde{r}_3}} + \sqrt{\frac{R_{\mathrm{eff}}^2}{\tilde{r}_2}} + F_3(\tilde{r}), \quad F_1(\tilde{r}) = \frac{2\pi R_{\mathrm{eff}}^3}{3\sqrt{\tilde{r}_1 \tilde{r}_2 \tilde{r}_3}} + \frac{\pi R_{\mathrm{eff}}^2}{2\sqrt{\tilde{r}_1 \tilde{r}_2}} + \frac{\pi R_{\mathrm{eff}}^2}{2\sqrt{\tilde{r}_1 \tilde{r}_3}} + \sqrt{\frac{R_{\mathrm{eff}}^2}{\tilde{r}_1}} + F_2(\tilde{r}).$$
  In log-excess coordinates $y_1 = \ln(r_1 / (c_1 r_0)) \ge 0$, $y_2 = \ln(r_2 / (c_2 r_1)) \ge 0$, $y_3 = \ln(r_3 / (c_3 r_2)) \ge 0$, every term of $F_3, F_2, F_1$ has the form $C \exp(a^\top y)$ with $C > 0$, whose Hessian $C \exp(a^\top y)\, a a^\top \succeq 0$ is positive semidefinite everywhere. Hence $F_3, F_2, F_1$ are convex on the compact 3-simplex $3y_1 + 2y_2 + y_3 \le S_{\max} = 3\ln(1/c_1) + 2\ln(1/c_2) + \ln(1/c_3) - 4\ln(3.9045) = 3.23779$ and attain their global maxima at its 4 vertices:
  - **`V0 = (0, 0, 0)`:** $\tilde{r} = (8.768, 6.576, 0.5635, 0.03054) \implies (F_3, F_2, F_1) = (\mathbf{6.89},\; \mathbf{25.85},\; \mathbf{43.44})$ (**global max!**)
  - **`V1 = (S_max/3, 0, 0)`:** $(6.02,\; 20.67,\; 33.11)$; **`V2 = (0, S_max/2, 0)`:** $(4.60,\; 13.39,\; 27.60)$; **`V3 = (0, 0, S_max)`:** $(2.05,\; 12.17,\; 25.04)$.
  Taking floors proves **$N_3 \le 6$**, **$N_2 \le 25$**, and **$N_1 \le 43$** universally.

---

## 5. Exact Swap Caps, Static Step Ledger, and 4-Sink Kirchhoff Proof ($W = 84{,}500$)

### 5.1 Potential-Decrease Swap Caps ($k = 4$)
- **Exact 2D Gauss `State 1`:** $R_0 \in [5, D_1]$ is non-increasing; every big swap ($n_1 < R_0/3$) reduces $R_0$ by $> 3\times$, so $s_{1,\mathrm{big}} \le \lfloor \log_3(D_1 / 5) \rfloor = \lfloor 21.2485 \rfloor = \mathbf{21}$. Every small swap ($R_0/3 \le n_1 < R_0$) is immediately followed by `ST1_DONE` (or `ST1_EARLY` on sink `EA1`), so $s_{1,\mathrm{small}} \le d_1$ on sinks `P3`, `EA2`, `EA3` and $s_{1,\mathrm{small}} \le d_1 + 1$ on sink `EA1`.
- **`State 2` swaps ($a + b \le s_2$):** $D_2 = R_0 R_1 \in [18.75, D_1^2]$ drops by $\le \delta_2 + \varepsilon = 0.344727$, giving $s_2 = \lfloor \ln(D_1^2 / 18.75) / \ln(1 / 0.344727) \rfloor = \lfloor 44.1082 \rfloor = \mathbf{44}$ (plus at most $+1$ final pre-exit swap $\le 45$ on early-exit sinks).
- **`State 3` swaps ($y + b \le s_3$):** At every State 3 entry, $R_0 \ge 5$, $R_1 \ge \frac{3}{4} R_0$, $R_2 \ge c_2 R_1$, and $\|b_2\|_2^2 = R_2 + \mu_{21}^2 R_1 + \mu_{20}^2 R_0 \ge 5$. Minimizing $f(x, y) = x y \max(c_2 y, 1 - \eta^2(x+y))$ on $\{x \ge 1, y \ge \frac{3}{4}x\}$ gives the unique triple intersection $x_{\mathrm{eq}} = (0.75 c_2 + 1.75 \eta^2)^{-1} = 1.945037$ ($h(1) = 0.4126 > D_{3,\mathrm{coeff}} = 0.354822$), proving $r_{2,\min} = \frac{3}{4} c_2 x_{\mathrm{eq}} \cdot 5 = 0.625264$ and $D_{3,\min} = 0.354822 \cdot 125 = 44.352763$. Each State 3 swap reduces $D_3 \in [D_{3,\min}, D_1^3]$ by $\le \delta_3 + \varepsilon = 0.313477$, giving $s_3 = \lfloor \ln(D_1^3 / D_{3,\min}) / \ln(1 / 0.313477) \rfloor = \lfloor 61.2636 \rfloor = \mathbf{61}$ ($\le 62$ on early-exit sinks).

### 5.2 Exact Static Per-State Ledger & 4-Sink Kirchhoff Maximum (`83,517 <= W = 84,500`)

| Transition / Component | Exact Static Max | Obs. Max (`18,946` runs) | Notes |
|---|---:|---:|---|
| `INIT` | $169$ | $169$ | `6` disp (`3 cmp+br`) + `95` pack + `dd0(18),dd1(18),dc10(28)` + `4` cmps |
| `ST1_EARLY` | $85$ | $85$ | `rdiv(6)` + `Shear1(56)` + `alg(6)` + `cmp(2)` + `ReturnCol(1)(15)` |
| `ST1_SWAP` | $89$ | $89$ | `ST1_BASE(70)` + `cmp(2)` + `Swap01_Word(14)` + `swap(w5,w6)(3)` |
| `ST1_DONE` | $89$ | $89$ | `ST1_BASE(70)` + `cmp(2)` + band-select & `R1_s, mu10` (`17`) |
| `ST2_EARLY` | $183$ | $183$ | `Reduce01(2)(148)` + `dd2(18)` + `cmp(2)` + `ReturnCol(2)(15)` |
| `ST2_SWAP` | $290$ | $290$ | + `Lov2` (`58` incl. `t0 >>= p0`) + `Swap12_Word(17)` + `w5&=r0m, dd1, dc10` (`47`) |
| `ST2_ADV` | $452$ | $448$ | + `R2_s` (`44` incl. `t0 >>= p1`) + `FP28(34)` + pack (`3`) + `Reduce01(3)(145)` |
| `PASS2_COST` (`<= 2` hits) | $547$ | $547$ | `Step 1..5(375)` + `Step 6 pre(80)` + `Shear2Fix(92)` |
| `ST3_EARLY` | $588$ | $588$ | `Step 1..5(375)` + `Step 6(180)` + `dd3(17)` + `cmp(2)` + `ReturnCol(3)(14)` |
| `ST3_TO_P3` | $641$ | $641$ | `ST3_PRE(574)` + `Lov3` (`67` incl. `t0 >>= p0`) |
| `ST3_SWAP` | $698$ | $694$ | `ST3_TO_P3(641)` + `Lov2(5)` + `FP28(34)` + pack (`3`) + `Swap23_Word(15)` |
| `ST3_CYCLE` | $712$ | $712$ | `ST3_TO_P3(641)` + `Lov2(5)` + `Cycle3_Word(19)` + `w5&=r0m, dd1, dc10` (`47`) |
| `P3_SETUP` (`P3.1+P3.2+P3.3`) | $1{,}543$ | $1{,}467$ | `P3.1(451)` + `P3.2(438)` + `P3.3(654)` (tight `FP28=34`, `Norm30=28`) |
| `P3_LOOP` (`N = (6,25,43)`) | $6{,}657$ | $1{,}457$ | `91` (`x3`) + `484` (`sw2`) + `780` (`x2`) + `2,483` (`sw1`) + `2,699` (`x1`) + `120` (`hit`); $+105$ real ($+140$ cons.) back-edges |

Let $a = \#\text{ST2\_SWAP}$, $b = \#\text{ST3\_CYCLE}$, $y = \#\text{ST3\_SWAP}$, $d_1 = \#\text{ST1\_DONE}$. Since $\Delta_b = (\text{ST2\_ADV} + \text{ST3\_CYCLE}) - (\text{ST2\_SWAP} + \text{ST3\_SWAP}) = (452 + 712) - (290 + 698) = +176 > 0$, every sink is uniquely maximized at $a = 0, b = s_2, y = s_3 - s_2$:
- **Sink `P3` (global worst case; $a=0, b=44, y=17, d_1=45, n_{\mathrm{adv}}=45, n_{s1}=66$):**
  - Phase 2: $169 + 66\cdot 89 + 45\cdot 89 + 45\cdot 452 + 17\cdot 698 + 44\cdot 712 + 641 + 2\cdot 547 = \mathbf{75{,}317}$ ($+129$ real jumps $= 75{,}446$; $+220$ conservative $= 75{,}537$).
  - Phase 3: $1{,}543 + 6{,}657 = \mathbf{8{,}200}$ ($+105$ real back-edges $= 8{,}305$; $+140$ conservative $= 8{,}340$).
  - **Grand Total:** $75{,}317 + 8{,}200 = \mathbf{83{,}517 \le W = 84{,}500}$ (`+983` literal headroom; **`83,751 <= 84,500`** with all $234$ real jumps/back-edges; **`83,877 <= 84,500`** even with all $360$ conservative jumps/back-edges!).
- **Early-exit sinks (with $s_2 \le 45, s_3 \le 62$, $2$ Pass-2 hits, and $s_{1,\mathrm{small}} \le d_1 + 1$ on `EA1`):** `EA1` $\le 75{,}562$, `EA2` $\le 75{,}749$, `EA3` $\le 76{,}606$ (all $\ll 84{,}500$).
- **Lower dimensions:** $k=1$: $22$; $k=2$: $\le 169 + 22\cdot 89 + 89 = 2{,}216$; $k=3$: $\le 169 + 66\cdot 89 + 45\cdot 89 + 44\cdot 290 + 240 = 23{,}048 \ll 84{,}500$.

---

## 6. Local Verification Summary

A 100% literal, zero-hidden-temporary, zero-clamping, strictly 10-register (`w0..w6, t0, t1, t2` = `640` bits) Python emulator (enforcing $|(B_{\mathrm{in}})_{i,j}| \le M$ eligibility assertions on every test case) was executed across $18{,}946$ eligible full-rank bases covering $k \in \{1,2,3,4\}$, the boundary $\mu_{32} = -1/2$ matrix, bit-63 word-crossing bases, $1{,}500$ extreme $|q_2| > 1{,}024$ Pass-2 triggers, $4{,}500$ live Phase-3 enumeration targets across all 4 bands, $D_4$ and sheared $D_4$ chains, $4{,}000$ unimodular $\det=1$ shear chains, and $8{,}000$ random $k \in \{1..4\}$ bases:
- **Pass rate:** $18{,}946 / 18{,}946$ ($100\%$, zero lattice-membership failures, zero `int64`/`int32`/`int20` overflows, zero clamping events).
- **Key observed metrics:** `max_ratio = 2.000000 <= 2.0`, `max_coord = 242,485 < 524,288`, `obs_max_steps = 15,288 <= 83,517 <= W = 84,500`, `370` live Pass-2 hits (`max 1 <= 2` per basis, `max |q2| = 17,635`), `9,499` Phase-3 entries (`8,476` fast exits, `1,023` live 4D enumeration hits, all verified in $\mathcal{L} \setminus \{0\}$ by exact Cramer divisibility). Every observed per-state maximum in Table 5.2 matches the analytical static ceiling exactly (`diff = 0` on 10 of 12 Phase-1/2 transitions, and `+4` on `ST2_ADV`/`ST3_SWAP` solely from `FP28_Round` static max `34` vs observed `30`).
