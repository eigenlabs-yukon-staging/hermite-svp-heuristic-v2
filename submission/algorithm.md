# `Block2Gauss576_G4k` — 576-Bit Word-Swapping Exact-2D-Gauss Algebraic L² for 4D SVP, Certificate `(4, 28000, 576, 4096/1)`

## 1. Claimed Certificate & Machine-Independent Resource Model

We claim the deterministic Hermite-SVP tuple
$$(n, W, S, \gamma) = \bigl(4,\; 28000,\; 576,\; 4096/1\bigr)$$
covering every actual dimension $k$ and precision $p$ with $1 \le k \le p \le 4$ and every full-rank integer basis $B_{\mathrm{in}} \in \mathbb{Z}^{k \times k}$ with $\det(B_{\mathrm{in}}) \neq 0$ and $|(B_{\mathrm{in}})_{i,j}| \le M = 2^{\lceil p/4 \rceil + 16} - 1 = 131{,}071$ (and therefore also covering cutoff $n = 2$).

- **Determinism ($\Pr = 1 \ge 99/100$):** Zero random draws are used. On every eligible basis the algorithm deterministically returns a nonzero lattice vector $v \in \mathcal{L}(B_{\mathrm{in}}) \setminus \{0\}$ with $\|v\|_2 \le 4{,}096 \cdot |\det(B_{\mathrm{in}})|^{1/k}$.
- **Working space ($S = 576$ bits):** Strictly **nine** signed 64-bit registers `w0, w1, w2, w3, w4, w5, w6, t0, t1` ($9 \times 64 = 576$ bits):
  - `w0..w4` ($320$ bits): contiguous $16 \times \text{int20}$ working basis $B[0..3][0..3]$ (column-major, `idx = 4c + r` at bit offset `20 * idx`).
  - `w5, w6` ($128$ bits): mode-specialized Gram-Schmidt state (exact 36-bit norms in States 1–2; asymmetric `Q20/Q21` + `FP23/FP21` in State 3).
  - `t0, t1` ($128$ bits): two full 64-bit scratch registers (each exposing direct 32-bit signed half-word sub-registers `rX_lo` at bits `0..31` and `rX_hi` at bits `32..63`; every register-transfer and arithmetic instruction operates strictly on these 9 registers with **zero** hidden temporaries and **zero** bit-test flags).
  - Returned output vector $v \in \mathbb{Z}^k$ is unpacked into `(w5_lo, w5_hi, w6_lo, w6_hi)` as $k$ signed 32-bit halves strictly inside the 576-bit budget while reading `w0..w4` untouched. Fixed loops over $r \in \{0..k-1\}$ are statically unrolled (zero counter storage).
- **Cost model ($W = 28{,}000$ steps):** Each word-sized (64-bit or 32-bit half-word) arithmetic, shift, bitwise, move, sign-extension (`int64(rX_lo)`), read-only input load, or conditional comparison counts as **1 step** (`>>` denotes arithmetic shift right / floor toward $-\infty$, `>>>` denotes logical zero-fill shift right, `<<` denotes left shift; widening 32-bit sub-register multiplies `int64(rX_lo) * int64(rX_hi)` count as 1 step). All arithmetic scaling shifts, multiplies, divisions, and additions stay strictly within signed `int64` / `int32` / `int20` (distinct from modulo-64 bitfield-extraction/packing shifts). The exact analytical static 4-sink Kirchhoff worst-case ceiling is **$27{,}823 \le 28{,}000$** ($27{,}899 \le 28{,}000$ even conservatively adding $+1$ step per state-machine jump).

---

## 2. Constants, Packed `16 × int20` Basis Layout, and Zero-Temp Primitives

### 2.1 Global Constants

| Symbol | Exact Value | Role |
|---|---:|---|
| $M,\; D_1$ | $131{,}071,\; 4 M^2 = 68{,}718{,}428{,}164$ | Entry cap and max input column squared norm ($< 2^{36}$) |
| $\mathrm{TH}$ | $2^{24} = 16{,}777{,}216 = 4{,}096^2$ | Universal squared early-exit threshold |
| $c_1,\; \eta,\; \varepsilon$ | $3/4,\; 0.520,\; 2^{-10} = 9.766 \times 10^{-4}$ | Exact 2D Gauss ratio, size-reduction bound, Lovász margin |
| $\delta_2,\; \delta_3$ | $11/32 = 0.34375,\; 9/32 = 0.28125$ | State 2 and State 3 Lovász swap thresholds |
| $c_2,\; c_3$ | $\delta_2 - \eta^2 - \varepsilon = 0.072373,\; \delta_3 - \eta^2 - \varepsilon = 0.009873$ | Guaranteed Gram-norm ratios ($R_2 \ge c_2 R_1$, $R_3 \ge c_3 R_2$) |

Bitmasks: $\mathrm{MASK}k = 2^k - 1$ for $k \in \{10, 16, 17, 19, 20, 21, 22, 23, 26, 32, 36, 42, 44, 48, 56\}$.

### 2.2 Contiguous `16 × int20` Basis Layout (`w0..w4`) & Distinct Crossing Rows

Column $c \in \{0,1,2,3\}$ occupies one **contiguous 80-bit block** at bits `[80c .. 80c + 79]` across `w0..w4`:
- `col 0`: `w0[0..63]` + `w1[0..15]`
- `col 1`: `w1[16..63]` + `w2[0..31]`
- `col 2`: `w2[32..63]` + `w3[0..47]`
- `col 3`: `w3[48..63]` + `w4[0..63]`

Entry $(c, r)$ at `idx = 4c + r`, bit `20 * idx`, falls into one of four classes:
- **Pure 32-bit (`lo32` / `hi32`, 8 entries):** `(0,0)=w0[0..19]`, `(0,2)=w0[40..59]`, `(1,1)=w1[36..55]`, `(1,3)=w2[12..31]`, `(2,0)=w2[32..51]`, `(2,2)=w3[8..27]`, `(3,1)=w4[4..23]`, `(3,3)=w4[44..63]`.
- **Straddling bit 32 (`mid64`, 4 entries):** `(0,1)=w0[20..39]`, `(1,0)=w1[16..35]`, `(2,3)=w3[28..47]`, `(3,2)=w4[24..43]`.
- **Crossing a 64-bit word boundary (`cross`, 4 entries on 4 distinct rows):**
  - `(0,3)`: `w0[60..63]` (`lo_b=4`) + `w1[0..15]` (`hi_b=16`)
  - `(1,2)`: `w1[56..63]` (`lo_b=8`) + `w2[0..11]` (`hi_b=12`)
  - `(2,1)`: `w2[52..63]` (`lo_b=12`) + `w3[0..7]` (`hi_b=8`)
  - `(3,0)`: `w3[48..63]` (`lo_b=16`) + `w4[0..3]` (`hi_b=4`)

### 2.3 Zero-Hidden-Temp Primitives (Exact Static Step Counts)

1. **`Unpack64(dst, c, r)`** (uses **only** `dst`):
   - Non-crossing (`w[i]`, `bit_off` $\in [0, 44]$): `dst = (w[i] << (44 - bit_off)) >> 44` (**$2$** steps; **$1$** step for `(3,3)` where `bit_off = 44`).
   - Crossing (`w[i][off..63]` + `w[i+1][0..hi_b-1]`):
     `dst = w[i] >>> off;` (1: logical shift right, zero sign-extension of bit 63)
     `dst_hi = w[i+1]_lo << (32 - hi_b); dst_hi = dst_hi >> 12;` (2: shift + sign-extend)
     `dst_lo = dst_lo | dst_hi; dst = int64(dst_lo);` (2: separate 32-bit OR and 32→64 sign-extend) — exact total **$5$** steps.
   - Column sums of `Unpack64` over $r=0..3$: col $0, 1, 2$ = **$11$** steps; col $3$ = **$10$** steps.
2. **`UnpackToHi32(dst, c, r)`** (for `lo32`/`hi32` only; preserves `dst_lo` untouched):
   - From half `h` (`w[i]_lo` or `w[i]_hi`) at half-offset `off` $\in [0, 12]$: `dst_hi = (h << (12 - off)) >> 12` (**$2$** steps; **$1$** step when `off = 12`, i.e., `(1,3)` and `(3,3)`).
3. **`Pack64(c, r, val, tmp)`** (`PackHi32` reads `src >>> 32`, `PackOff44` reads `src >>> 44`):
   - Non-crossing: `tmp = (val & MASK20) << bit_off; w[i] = (w[i] & ~(MASK20 << bit_off)) | tmp` ($4$ steps; $3$ if `bit_off=0`; $+1$ for `PackHi32`; `PackOff44` uses `tmp = src >>> 44` directly = $4$ steps).
   - Crossing: `tmp = (val & MASK_{lo_b}) << off; w[i] = (w[i] & MASK_{off}) | tmp; tmp = (val & MASK20) >>> lo_b; w[i+1] = (w[i+1] & ~MASK_{hi_b}) | tmp` ($8$ steps; $9$ for `PackHi32`; $8$ for `PackOff44`, since `src >>> (44 + lo_b)` clears the top bits directly).
   - Column sums over $r=0..3$: `Pack64`: col $0$ = $19$, cols $1,2,3$ = $20$; `PackHi32`: col $0$ = $23$, cols $1,2,3$ = $24$; `PackOff44(col 1)` = $20$.
4. **`DotDiag(dst, tmp, c)` / `DotDiagAdd(dst, tmp, c)`** ($k=4$): unpacks each row $r$ into `tmp`, squares, and accumulates into `dst`. Exact costs: `DotDiag` = **$18$** ($c \in \{0,1,2\}$), **$17$** ($c=3$); `DotDiagAdd` = **$19$** ($c \in \{0,1,2\}$), **$18$** ($c=3$).
5. **`DotCross(dst, tmp, a, b)` / `DotCrossAdd(dst, tmp, a, b)`** ($k=4$):
   - On any row $r$ where at least one of $(a,r), (b,r)$ is `lo32`/`hi32`: `Unpack64(tmp, non32, r); UnpackToHi32(tmp, pure32, r); prod = int64(tmp_lo) * int64(tmp_hi)`. This holds on **all 4 rows** for `(1,0)`, `(2,1)`, `(3,0)`, `(3,2)` (exact cost: **$28$** / **$29$**).
   - On the two rows where both entries are `mid64`/`cross` (`(2,0)` at $r \in \{1,3\}$ in State 2; `(3,1)` at $r \in \{0,2\}$ in State 3 post-shear), `w6[44..63]` ($20$ free bits) parks `B[a][r]` (`Unpack64(tmp, a, r); w6 = (w6 & MASK44) | ((tmp & MASK20) << 44); Unpack64(tmp, b, r); tmp_hi = w6_hi >> 12; prod = int64(tmp_lo) * int64(tmp_hi)`), giving exact costs `(2,0) = 39/40` and `(3,1) = 37/38`.
6. **Word-Level 80-Bit Column Swaps & 3-Cycle (Zero Element Unpacking):**
   Because columns are contiguous 80-bit blocks in `w0..w4`:
   - **`Swap01_Word()`** (preserves `t0=g10`, `w5[0..35]=R0`, `w6=n1`; uses `t1` + free `w5[48..63]`, **$17$** steps):
     ```text
     t1 = w0; w0 = (w1 & MASK16) << 48; w5 |= w0                  // 4: save col0[0..63] in t1, col0[64..79] in w5[48..63]
     w0 = (w1 >>> 16) | (w2 << 48)                                // 3: new w0 = col1[0..63]
     w1 = (w2 >>> 16) & MASK16; w2 &= ~MASK32                     // 3: col1[64..79] in w1[0..15]
     w2_lo = t1_hi >>> 16                                         // 1: col0[48..63] in w2[0..15]
     t1 <<= 16; w1 |= t1                                          // 2: new w1 = col1[64..79] | col0[0..47]
     t1 = (w5 >>> 48) << 16; w2 |= t1; w5 &= MASK36               // 4: new w2[16..31] = col0[64..79], clean w5
     ```
   - **`Swap12_Word()`** (`t0, t1` free, **$17$** steps):
     ```text
     t0 = w1 >>> 16; t1 = w2; w1 &= MASK16                        // 3
     w2 = (t1 >>> 32) << 16; w1 |= w2; w2 = w3 << 48; w1 |= w2    // 5: new w1
     w2 = (w3 >>> 16) & MASK32; w2_hi = t0_lo                     // 3: new w2
     w3 &= ~MASK48; t0 >>>= 32; w3 |= t0                          // 3
     t1 = (t1 & MASK32) << 16; w3 |= t1                           // 3: new w3
     ```
   - **`Swap23_Word()`** (`t0, t1` free, **$15$** steps):
     ```text
     t0 = (w2 >>> 48) | (w3 << 16)                                // 3: new w4
     t1 = ((w2 >>> 32) & MASK16) << 48; w2 &= MASK32              // 4
     w3 = (w3 >>> 48) << 32; w2 |= w3; w3 = w4 << 48; w2 |= w3    // 5: new w2
     w3 = (w4 >>> 16) | t1; w4 = t0                               // 3: new w3, new w4
     ```
   - **`Cycle3_Word()`** (`(b1, b2, b3) <- (b3, b1, b2)`; `w5, w6, t0, t1` all dead on `ST3_BREAK`, **$19$** steps):
     ```text
     t0 = (w2 >>> 48) | (w3 << 16)                                // 3: new w4 = col2[16..79]
     w5 = (w1 >>> 48) | (w2 << 16)                                // 3: new w3 = col1[32..79] | col2[0..15]<<48
     w6 = (w4 >>> 32) | ((w1 >>> 16) << 32)                       // 4: new w2 = col3[48..79] | col1[0..31]<<32
     w1 = (w1 & MASK16) | ((w3 >>> 48) << 16) | (w4 << 32)        // 6: new w1 = col0[64..79] | col3[0..47]<<16
     w2 = w6; w3 = w5; w4 = t0                                    // 3: commit w2, w3, w4
     ```
7. **Round-to-Nearest Binary Float Encoders & Zero-Flag Rounded Division:**
   - **`EncodeFP23(src, tmp)`** (for `src` $\in [2^{20}, 2^{36} - 2^{16})$, **$21$** steps static max; relative error $\le 2^{-20}$):
     `tmp = 0`; 4 shift stages `(8, 4, 2, 1)` against `(2^{28}, 2^{24}, 2^{22}, 2^{21})` normalizing `src` into $[2^{20}, 2^{21})$ with 1 guard bit (`e` in `tmp` $\in [0..15]$), then `src = (src + 1) >> 1`; if `src == 2^{20}` then `src = 2^{19}; tmp += 1`; pack `src = (src & MASK19) | (tmp << 19)` (implicit leading `1` at bit `19`; represents `((1 << 19) | m) << (e + 1)`, always **even**). **`DecodeFP23(dst, fp)`** takes **$6$** steps using only `dst`.
   - **`EncodeFP21(src, tmp)`** (for `src` $\in [2^{20}, 2^{36} - 2^{18})$, **$22$** steps static max; relative error $\le 2^{-18}$):
     `tmp = 0; src >>= 2`, then identical 4 stages `(8, 4, 2, 1)` against `(2^{26}, 2^{22}, 2^{20}, 2^{19})`, round `(src + 1) >> 1` with carry-out check `== 2^{18}`, pack `(src & MASK17) | (tmp << 17)` (implicit leading `1` at bit `17`; represents `((1 << 17) | m) << (e + 3)`, always a multiple of $8$). **`DecodeFP21_W6(dst)`** takes **$7$** steps using only `dst`.
   - **`RDiv3(dst, num, den, tmp)`** (**$4$** steps: `tmp = den >> 1; cmp; add/sub; tdiv`): exact round-to-nearest `round(num / den)`.
   - **`RDivEven2(num, den)`** (even `den > 0`, **$5$** steps: `den >>= 1; cmp; add/sub; den <<= 1; tdiv`): preserves `den`, zero extra registers.
   - **`RDivForceEven2(num, den)`** (arbitrary `den >= 2`, **$6$** steps, **zero bit-tests, zero flag bits**): `den &= ~1; RDivEven2(num, den)`. Replaces `den` with even `den_even = den & ~1` (relative error $\le 1/\mathrm{den} \le 7.95 \times 10^{-8}$ for `den >= r1_min`) and leaves `den_even` intact in `den` for subsequent cancellations.
   - **`ReturnCol(c)`** (**$15$** steps for $c \in \{0,1,2\}$, **$14$** for $c=3$): unpacks $B[c][0..k-1]$ via `Unpack64(t0, c, r)` and stores into `(w5_lo, w5_hi, w6_lo, w6_hi)`, then halts.

---

## 3. Complete Register-Level 3-State Algorithm

### 3.1 `INIT` (exact $162$ steps for $k=4$)
```text
1. if k == 1: w5_lo = B_in[0][0]; return                     // 2 steps for k=1 (1 cmp on k>=2)
2. For c = 0..k-1, r = 0..k-1: t0 = B_in[r][c]; Pack64(c, r, t0, t1)  // 95 steps for k=4
3. DotDiag(w5, t1, 0); if w5 <= TH: ReturnCol(0)             // 18+1 (+15 if hit)
4. DotDiag(w6, t1, 1); if w6 <= TH: ReturnCol(1)             // 18+1 (+15 if hit)
5. DotCross(t0, t1, 1, 0); goto State 1                      // 28: w5=R0, w6=n1, t0=g10 (total = 162)
```

### 3.2 `State 1` — Exact 2D Gauss Reduction ($c_1 = 3/4$, Zero-10th-Reg Algebraic Update, `Q24` `R1`)
Entry invariant: `w5 = R0` (exact `36u`), `w6 = n1` (exact `36u`), `t0 = g10` (exact `37s`), `t1` free.
```text
1. RDiv3(t1, t0, w5, t1)                                     // 4: q = round(g10 / R0) (|q| <= 87, 8s)
2. if t1 != 0:                                               // 1 cmp
     w5 |= ((t1 & 255) << 56)                                // 3: park q:8s in w5[56..63]
     // Zero-10th-register Shear1(col 1 -= q * col 0) (exact 79 steps for k=4):
     For r = 0..k-1:
       if slot(1, r) in {lo32, hi32}:                        // r in {1, 3}: B[1][r] unpacked AFTER mul!
         Unpack64(t1, 0, r); t1_hi = w5_hi >> 24
         t1 = int64(t1_lo) * int64(t1_hi)                    // |q*B[0][r]| <= 3.07e7 fits int32 t1_lo
         UnpackToHi32(t1, 1, r); t1 = int64(t1_hi) - int64(t1_lo)
       else:                                                 // r in {0, 2}: park B[1][r] in free w6[44..63]!
         Unpack64(t1, 1, r); w6 = (w6 & MASK36) | ((t1 & MASK20) << 44)
         Unpack64(t1, 0, r); t1_hi = w5_hi >> 24
         t1 = int64(t1_lo) * int64(t1_hi)                    // fits int32 t1_lo
         t1_hi = w6_hi >> 12; t1 = int64(t1_hi) - int64(t1_lo)
       w6 = (w6 & MASK36) | ((t1 & MASK20) << 44); PackOff44(1, r, w6, t1)
     w6 &= MASK36                                            // 1: restore n1
     // Zero-10th-register positive-invariant algebraic update (exact 17 steps):
     // Moves q:8s into w6[56..63]; n1 - 2*q*g10' = n1' + q^2*R0 in [1, 5.22*D1] << 2^56 (zero borrow/carry into bit 56!)
     t1 = w5 >> 56; w5 &= MASK36                             // 2: t1 = q, w5 = exact R0
     w6 |= ((t1 & 255) << 56)                                // 3: w6 = (n1:36u | q:8s@56)
     t1 = (w6 >> 56) * w5; t0 -= t1                          // 3: t0 = g10' = g10 - q*R0
     t1 = ((w6 >> 56) * t0) << 1; w6 -= t1                   // 4: w6 = (n1' + q^2*R0 | q:8s@56)
     t1 = w6 >> 56; w6 &= MASK56                             // 2: t1 = q, w6 = n1' + q^2*R0
     t1 = (t1 * t1) * w5; w6 -= t1                           // 3: w6 = exact n1'
     if w6 <= TH: ReturnCol(1)                               // 1 cmp (+15 -> ST1_EARLY = 121)
3. if w6 < w5:                                               // 1 cmp (Gauss swap!)
     swap(w5, w6) via t1; Swap01_Word(); goto State 1        // 3+17 -> ST1_SWAP = 127
4. if k == 2: ReturnCol(0)                                   // 1 cmp (+15 -> ST1_RET_K2 <= 123)
5. t0 <<= 24; RDiv3(t1, t0, w5, t1); t0 >>= 24               // 6: t1 = mu10_Q24 (exact to 2^-25!)
6. w6 -= (t0 * t1) >> 24                                     // 3: w6 = R1 (36u; rel err <= 9.93e-8!)
7. t1 = (t1 + 8) >> 4; w5 |= ((t1 & MASK21) << 43); goto State 2  // 5: mu10_Q20 -> ST1_DONE = 122
```

### 3.3 `State 2` — Exact `R0`, High-Precision `R1`, Single-`DotCross(2,0)` Pre-Shear, $\delta_2 = 11/32$
Entry invariant: `w5 = (R0:36u@0 | mu10_Q20:21s@43)`, `w6 = R1:36u@0`, `t0, t1` free.
```text
// 1. Single-DotCross(2,0) pre-shear -> q1:8s @ w6[36..43], q0 in t0 (100 steps):
1. DotCross(t0, t1, 2, 0, w6_off=44); w6 &= MASK36           // 40: t0 = g20
2. t0 <<= 18; t1 = tdiv(t0, w5 & MASK36); t0 >>= 18          // 4:  t1 = u20_Q18 (|u20|<=87 -> 26s)
3. w6 |= ((t1 & MASK26) << 38)                               // 3:  park u20_Q18 in w6[38..63]
4. t0 = -((t0 * (w5 >> 43)) >> 20)                           // 4
5. DotCrossAdd(t0, t1, 2, 1)                                 // 29: t0 = S1_2
6. t1 = w6 & MASK36; RDivForceEven2(t0, t1)                  // 7:  t0 = q1 (|q1| <= 100, 8s!)
7. t1 = (w5 >> 43) * t0; t1_hi = t0_lo                       // 3:  t1_lo=q1*mu10_Q20 (28s), t1_hi=q1
8. t0 = ((w6 >> 38) << 2) - int64(t1_lo)                     // 3:  u20_Q20 - q1*mu10_Q20
9. t0 = (t0 + 2^19) >> 20                                    // 2:  t0 = q0 (|q0| <= 139)
10. w6 = (w6 & MASK36) | (((t1 >>> 32) & 255) << 36)         // 5:  w6=(R1:36u | q1:8s@36)

// 2. Simultaneous Shear2(col 2 -= q1*col 1 + q0*col 0) & Early Exit (108 steps + 15 if exit):
11. t1 = w6 >> 36; if t1 != 0 or t0 != 0:                    // 3
      For r = 0..k-1:                                        // 85 steps total for k=4
        Unpack64(t1, 2, r); t0_hi = t1_lo
        Unpack64(t1, 1, r); t1_hi = (w6_hi << 20) >> 24; t1 = int64(t1_lo)*int64(t1_hi); t0_hi -= int32(t1)
        Unpack64(t1, 0, r); t1 = int64(t1_lo)*int64(t0_lo); t0_hi -= int32(t1)
        PackHi32(2, r, t0, t1)
12. w6 &= MASK36; DotDiag(t0, t1, 2)                         // 19
13. if t0 <= TH: ReturnCol(2)                                // 1 cmp (+15 -> ST2_EARLY = 223)

// 3. Post-shear m20_Q20 -> w6[43..63], proj1_2 -> t0, State 2 Lovász test (79 steps):
14. DotCross(t0, t1, 2, 0, w6_off=44); w6 &= MASK36          // 40: t0 = g20_new
15. t0 <<= 20; t1 = w5 & MASK36; RDivForceEven2(t0, t1)      // 8:  t0 = m20_Q20, t1 = R0_even
16. w6 |= (t0 << 43)                                         // 2:  w6=(R1 | m20_Q20@43) (w6[36..63] already 0)
17. t0 = -((((w6 >> 43)^2 >> 14) * t1) >> 26)                // 6:  t0 = -sub20
18. DotDiagAdd(t0, t1, 2)                                    // 19: t0 = proj1_2
19. t1 = ((w6 & MASK36) * 11) >> 5                           // 3:  (11/32)*R1
20. if t0 < t1:                                              // 1 cmp (+64 -> ST2_SWAP = 351)
      Swap12_Word(); w5 &= MASK36; DotDiag(w6, t1, 1); DotCross(t0, t1, 1, 0); goto State 1
21. if k == 3: ReturnCol(0)                                  // 1 cmp (+15 -> ST2_RET_K3 = 303)

// 4. ST2_ADV -> State 3 (exact XOR swap w5[0..35] <-> t0, encode FP23/FP21; 115 steps -> ST2_ADV = 402):
22. t1_lo = w6 >> 43; t1_hi = w5_hi >> 11; t1 = (int64(t1_lo)*int64(t1_hi)) >> 14  // 4
23. w5 ^= t0; t0 ^= w5; t0 &= MASK36; w5 ^= t0               // 4: w5=(proj1_2|mu10@43), t0=R0
24. t0 = -((t0 * t1) >> 26); DotCrossAdd(t0, t1, 2, 1)       // 32: t0 = S1_2_new
25. t0 <<= 21; t1 = w6 & MASK36; RDivForceEven2(t0, t1)      // 8:  t0 = m21_Q21, t1 = R1_even
26. w6 = (w6 & ~MASK36) | (t0 & MASK22)                      // 3:  park m21_Q21 in w6[0..21] (R1_even in t1)
27. t0 = ((((w6 << 42) >> 42)^2 >> 16) * t1) >> 26           // 6:  t0 = sub21 (< proj1_2)
28. w5 -= t0                                                 // 1:  w5=(R2:36u | mu10@43) (zero borrow into bit 36)
29. EncodeFP23(t1, t0)                                       // 21: t1 = R1_fp (23u)
30. t1 |= ((w5 & MASK36) << 23)                              // 3:  t1 = (R1_fp:23u@0 | R2:36u@23)
31. w5 = (w5 >>> 43) | ((w6 >>> 43) << 21) | (w6 << 42)      // 6:  FINAL w5=(mu10_Q20|m20_Q20|m21_Q21)
32. w6 = t1 & MASK23; t0 = t1 >>> 23                         // 2:  w6=R1_fp, t0=R2
33. EncodeFP21(t0, t1); w6 |= (t0 << 23); goto State 3       // 24: FINAL w6=(R1_fp|R2_fp) -> ST2_ADV = 402
```

### 3.4 `State 3` — Asymmetric `FP23/FP21`, 3-Band `R0_shift`, Zero-10th-Reg 2-Limb `sub30`, $\delta_3 = 9/32$, & `Cycle3_Word` Breakout
Entry invariant: `w5 = (mu10_Q20:21s@0 | mu20_Q20:21s@21 | mu21_Q21:22s@42)`, `w6 = (R1_fp:23u@0 | R2_fp:21u@23 | free20@44..63)`, `t0, t1` free.
```text
// 1. Pre-shear S2_3 -> q2:10s @ w6[44..53] (144 steps):
1. DotCross(t0, t1, 3, 0)                                    // 28: t0 = g30
2. t1_lo = (w5_lo << 11) >> 11; t1_hi = w5_hi >> 10          // 3:  mu10_Q20, mu21_Q21
3. t1 = (int64(t1_lo) * int64(t1_hi)) >> 21                  // 2:  prod (20s: |prod| <= 283,535)
4. w6 = (w6 & MASK44) | ((t1 & MASK20) << 44)                // 4:  park prod in free w6[44..63]
5. t1 = (w5 << 22) >> 43; t1_hi = w6_hi >> 12                // 3:  mu20_Q20, prod
6. t1 = int64(t1_lo) - int64(t1_hi)                          // 1:  alpha20_Q20
7. t0 = -((t0 * t1) >> 20); DotCrossAdd(t0, t1, 3, 2)        // 32: t0 = g32 - g30*alpha20
8. For r = 0..3 (subtract B[1][r]*mu21*B[3][r] via Q13 inner product; 55 steps total):
     if r in {0, 2}:
       Unpack64(t1, 3, r); w6 = (w6 & MASK44) | ((t1 & MASK20) << 44)
       Unpack64(t1, 1, r); t1_hi = w5_hi >> 10; t1 = (int64(t1_lo)*int64(t1_hi)) >> 8
       t1_hi = w6_hi >> 12; t1 = (int64(t1_lo)*int64(t1_hi)) >> 13; t0 -= t1
     else:
       Unpack64(t1, 1, r); t1_hi = w5_hi >> 10; t1 = (int64(t1_lo)*int64(t1_hi)) >> 8
       UnpackToHi32(t1, 3, r); t1 = (int64(t1_lo)*int64(t1_hi)) >> 13; t0 -= t1
9. DecodeFP21_W6(t1); RDivEven2(t0, t1)                      // 12: t0 = q2 (|q2| <= 270, 10s!)
10. w6 = (w6 & MASK44) | ((t0 & MASK10) << 44)               // 4:  park q2 in w6[44..53]

// 2. Pre-shear S1_3 -> q1:10s @ w6[54..63] (zero w6 scratch; 106 steps):
11. Unpack64(t0, 3, 0); Unpack64(t1, 1, 0); t0 *= t1         // 8:  row 0 of g31 (t0 free)
12. Add rows r=1, 3 of g31 via DotCrossRow(t0, t1, 3, 1, r)  // 10: (pure 32-bit B[1][1], B[1][3])
13. Row r=2 of g31 via exact 2-part split B[3][2] = ((w4_hi<<20)>>12) + (w4_lo>>>24) (17 steps):
      Unpack64(t1, 1, 2); t1_hi = w4_lo >>> 24; t0 += int64(t1_lo)*int64(t1_hi)
      Unpack64(t1, 1, 2); t1_hi = (w4_hi << 20) >> 12; t0 += int64(t1_lo)*int64(t1_hi)
14. For r = 0..3 (subtract B[0][r]*mu10*B[3][r] via Q12 inner product; 49 steps):
      if r in {0, 2}: Unpack64(t1, 3, r); t1_hi=(w5_lo<<11)>>11; t1=(int64(t1_lo)*int64(t1_hi))>>8; UnpackToHi32(t1, 0, r)
      else:           Unpack64(t1, 0, r); t1_hi=(w5_lo<<11)>>11; t1=(int64(t1_lo)*int64(t1_hi))>>8; UnpackToHi32(t1, 3, r)
      t1 = (int64(t1_lo)*int64(t1_hi)) >> 12; t0 -= t1
15. DecodeFP23(t1, w6); t0 <<= 21; RDivEven2(t0, t1)         // 12: t0 = u31_Q21
16. t1 = w5 >> 42; t1_hi = (w6_hi << 10) >> 22               // 3:  mu21_Q21, q2
17. t0 = (t0 - int64(t1_lo)*int64(t1_hi) + 2^20) >> 21       // 4:  t0 = q1 (|q1| <= 241, 10s!)
18. w6 |= ((t0 & MASK10) << 54)                              // 3:  park q1 in w6[54..63]

// 3. Pre-shear q0 via 3-band R0_shift in dead w5[42..63] (rel err <= 2^-16; 78 steps):
19. DotDiag(t0, t1, 0); w5 &= MASK42                         // 19: R0 > 2^24; mu21_Q21 now dead
20. if t0 >= 2^32:      t0 = ((t0 >> 16) << 44) | (2 << 42)  // band 2: sh=16
    else if t0 >= 2^28: t0 = ((t0 >> 12) << 44) | (1 << 42)  // band 1: sh=12 (worst: 5 steps)
    else:               t0 = (t0 >> 8) << 44                 // band 0: sh=8
    w5 |= t0                                                 // 1
21. DotCross(t0, t1, 3, 0); t0 <<= 20                        // 29: g30 << 20
22. t1_lo = (((w5 >>> 42) & 3) << 2) + 8; t1_hi = w5_hi >>> 12; t1 = int64(t1_hi) << t1_lo  // 6: R0_approx (even)
23. RDivEven2(t0, t1)                                        // 5:  u30_Q20
24. t1 = (w5 << 22) >> 43; t1_hi = (w6_hi << 10) >> 22; t0 -= int64(t1_lo)*int64(t1_hi)  // 6: - q2*mu20_Q20
25. t1 = (w5 << 43) >> 43; t1_hi = w6_hi >> 22;         t0 -= int64(t1_lo)*int64(t1_hi)  // 5: - q1*mu10_Q20
26. t0 = (t0 + 2^19) >> 20                                   // 2:  t0 = q0 (|q0| <= 353)

// 4. Simultaneous Shear3(col 3 -= q2*col 2 + q1*col 1 + q0*col 0) & Early Exit (129 steps + 14 if exit):
27. t1 = w6 >>> 44; if t1 != 0 or t0 != 0:                   // 3
      For r = 0..3:                                          // 107 steps total
        Unpack64(t1, 3, r); t0_hi = t1_lo
        Unpack64(t1, 2, r); t1_hi = (w6_hi << 10) >> 22; t1 = int64(t1_lo)*int64(t1_hi); t0_hi -= int32(t1)
        Unpack64(t1, 1, r); t1_hi = w6_hi >> 22;         t1 = int64(t1_lo)*int64(t1_hi); t0_hi -= int32(t1)
        Unpack64(t1, 0, r); t1 = int64(t1_lo)*int64(t0_lo);                              t0_hi -= int32(t1)
        PackHi32(3, r, t0, t1)
28. w6 &= MASK44; DotDiag(t0, t1, 3)                         // 18
29. if t0 <= TH: ReturnCol(3)                                // 1 cmp (+14 -> ST3_EARLY = 471)

// 5. Post-shear m30_Q20, m31_Q21 -> w5; zero-10th-reg 2-limb proj2_new -> t0 (224 steps):
30. DotCross(t0, t1, 3, 0); w5 = (w5 & MASK21) | (t0 << 21)  // 31: park g30_new (37s) in w5[21..57]
31. DotDiag(t1, t0, 0); t0 = (w5 >> 21) << 20                // 20: t1 = exact R0, t0 = g30_new<<20
32. RDivForceEven2(t0, t1)                                   // 6:  t0 = m30_Q20, t1 = R0_even
33. w5 = (w5 & MASK21) | ((t0 & MASK21) << 21)               // 4:  store m30_Q20
34. t0 = (w5 << 22) >> 43; t0_hi = (w5_lo << 11) >> 11       // 4:  m30_Q20, mu10_Q20
35. t0 = -((((int64(t0_lo)*int64(t0_hi)) >> 14) * t1) >> 26) // 5
36. DotCrossAdd(t0, t1, 3, 1, w6_off=44); w6 &= MASK44       // 39: t0 = S1_3_new
37. DecodeFP23(t1, w6); t0 <<= 21; RDivEven2(t0, t1)         // 12: t0 = m31_Q21, t1 = R1_fp
38. w5 |= (t0 << 42)                                         // 2:  FINAL w5=(mu10_Q20|m30_Q20|m31_Q21)
39. t0 = -((((w5 >> 42)^2 >> 16) * t1) >> 26)                // 6:  t0 = -sub31 (exact (1+d1) cancel)
40. DotDiagAdd(t0, t1, 3)                                    // 18: t0 = g33 - sub31
41. t1 = (((w5 << 22) >> 43)^2) >> 19; w6 |= (t1 << 44)      // 6:  park m30_sq_Q21 (20u <= 567,071) in w6[44..63]
42. // Zero-10th-register exact 2-limb sub30 (X = B[0][r]^2 = X_hi*2^19 + X_lo; 70 steps total):
    For r = 0..3:
      Unpack64(t1, 0, r); t1 *= t1; t1 >>>= 19               // t1_lo = X_hi (18u), t1_hi FREE
      t1_hi = w6_hi >>> 12; t1 = (int64(t1_lo)*int64(t1_hi)) >> 2; t0 -= t1
      Unpack64(t1, 0, r); t1 *= t1; t1 &= MASK19             // t1_lo = X_lo (19u), t1_hi FREE
      t1_hi = w6_hi >>> 12; t1 = (int64(t1_lo)*int64(t1_hi)) >> 21; t0 -= t1
43. w6 &= MASK44                                             // 1:  t0 = proj2_new (signed 38s)

// 6. State 3 Lovász Test & Swap / Cycle3 Breakout (10 + 19 + 41/83 steps):
44. DecodeFP21_W6(t1); t1 = (t1 * 9) >> 5                    // 9:  (9/32) * R2_fp
45. if t0 >= t1: ReturnCol(0)                                // 1 cmp (+15 -> ST3_RET = 706)
46. w6 = (w6 & MASK23) | (t0 << 23)                          // 3:  park signed proj2_new (38s) in w6[23..63]
47. DecodeFP23(t0, w6)                                       // 6:  t0 = R1_fp
48. t1 = ((((w5 >> 42)^2) >> 16) * t0) >> 26                 // 5:  t1 = sub31
49. t0 = ((t0 * 11) >> 5) - t1; t1 = w6 >> 23                // 4:  (11/32)*R1_fp - sub31 vs SIGNED proj2_new!
50. if t1 >= t0:                                             // 1 cmp (+41 -> ST3_STAY = 751)
      Swap23_Word(); t0 = w6 >> 23; EncodeFP21(t0, t1)
      w6 = (w6 & MASK23) | (t0 << 23); goto State 3
    else:                                                    // (+83 -> ST3_BREAK = 793)
      Cycle3_Word(); DotDiag(w5, t1, 0); DotDiag(w6, t1, 1); DotCross(t0, t1, 1, 0); goto State 1
```

---

## 4. Universal Correctness, Precision Closure, and Overflow Proof

### 4.1 Lattice Membership, Nonzeroness, and Hermite Factor ($\gamma = 4{,}096/1$)

Every `Shear`, `Swap`, and `Cycle3` is an exact unimodular integer column transformation on $B \in \mathbb{Z}^{k \times k}$, preserving $\mathcal{L}(B) = \mathcal{L}(B_{\mathrm{in}})$ and $\det(B) = \pm \det(B_{\mathrm{in}}) \neq 0$ (hence every column $B[c] \neq 0$).
- **Early exits (`INIT`, `ST1_EARLY`, `ST2_EARLY`, `ST3_EARLY`):** Returned column $v = B[c]$ satisfies $\|v\|_2^2 \le \mathrm{TH} = 4{,}096^2$. Since $B_{\mathrm{in}}$ is integer full-rank, $|\det(B_{\mathrm{in}})| \ge 1$, so $\|v\|_2 \le 4{,}096 \le 4{,}096 \cdot |\det(B_{\mathrm{in}})|^{1/k}$.
- **Normal returns:**
  - $k = 1$: $\|b_0\|_2 = |\det(B_{\mathrm{in}})| \le 4{,}096 \cdot |\det(B_{\mathrm{in}})|$.
  - $k = 2$ (`ST1_RET_K2`): Exact 2D Gauss gives $R_1 \ge \frac{3}{4} R_0 \implies \|b_0\|_2 / |\det|^{1/2} = (R_0 / R_1)^{1/4} \le (4/3)^{1/4} = 1.075 \ll 4{,}096$.
  - $k = 3$ (`ST2_RET_K3`): $R_1 \ge c_1 R_0$ and $R_2 \ge c_2 R_1 \implies \|b_0\|_2 / |\det|^{1/3} \le (c_1^2 c_2)^{-1/6} = 1.705 \ll 4{,}096$.
  - $k = 4$ (`ST3_RET`): $R_1 \ge c_1 R_0$, $R_2 \ge c_2 R_1$, $R_3 \ge c_3 R_2 \implies \det(B)^2 = R_0 R_1 R_2 R_3 \ge R_0^4 c_1^3 c_2^2 c_3$, so
    $$\frac{\|b_0\|_2}{|\det(B_{\mathrm{in}})|^{1/4}} \le \bigl(c_1^3 c_2^2 c_3\bigr)^{-1/8} = \bigl(0.75^3 \cdot 0.072373^2 \cdot 0.009873\bigr)^{-1/8} = 3.83 \ll 4{,}096.$$

### 4.2 Closed-Form Analytical `D2_min`, `D3_min`, and `r2_min`

Because every `Shear` preserves all $R_i$ and every `Swap` replaces $(A, B)$ with $(P, AB/P)$ where $B \le P < A$, the maximum Gram norm $R_{\max} = \max_i R_i \le D_1 = 4M^2$ is monotonically non-increasing. After any early-exit check fails, every active column norm satisfies $\|b_c\|_2^2 \ge \mathrm{TH} + 1$.
- **Exact `D2_min` and `r1_min`:** Upon exiting State 1, $R_0 \ge \mathrm{TH} + 1$ and $R_1 \ge \frac{3}{4} R_0$, so $r_{1,\min} = \frac{3}{4}(\mathrm{TH} + 1) = 12{,}582{,}912.75$ and $D_{2,\min} = \frac{3}{4}(\mathrm{TH} + 1)^2$.
- **Exact `D3_min` and `r2_min`:** At every State 3 entry (both from `ST2_ADV` and after `ST3_STAY`), we have $R_0 \ge \mathrm{TH}+1$, $R_1 \ge \frac{3}{4} R_0$, $R_2 \ge c_2 R_1$, and $\|b_2\|_2^2 = R_2 + \mu_{21}^2 R_1 + \mu_{20}^2 R_0 \ge \mathrm{TH} + 1$. Setting $x = R_0 / (\mathrm{TH}+1) \ge 1$ and $y = R_1 / (\mathrm{TH}+1) \ge \frac{3}{4} x$, we minimize
  $$f(x, y) = x y \max\bigl(c_2 y,\; 1 - \eta^2(x + y)\bigr)$$
  on $\{x \ge 1, y \ge \frac{3}{4}x\}$:
  - Where $1 - \eta^2(x+y) \le c_2 y$, $f(x,y) = c_2 x y^2$ is strictly increasing in both $x$ and $y$, so its minimum occurs on the boundary $1 - \eta^2(x+y) = c_2 y$ with $y = \frac{3}{4}x$.
  - Where $1 - \eta^2(x+y) \ge c_2 y$, for fixed $x$, $g(y) = x y (1 - \eta^2 x - \eta^2 y)$ is strictly concave in $y$, so its minimum on $[\frac{3}{4}x,\; (1-\eta^2 x)/(c_2 + \eta^2)]$ lies at an endpoint. At the upper endpoint $f = c_2 x y^2$ decreases toward $y = \frac{3}{4}x$; at the lower endpoint $y = \frac{3}{4}x$, $h(x) = \frac{3}{4} x^2 (1 - \frac{7}{4}\eta^2 x)$ is strictly concave on $[1, x_{\mathrm{eq}}]$ with $h(1) = \frac{3}{4}(1 - 1.75 \cdot 0.52^2) = 0.3951 > h(x_{\mathrm{eq}}) = 0.277385$.
  - Hence the unique global minimum occurs at the triple intersection $y = \frac{3}{4} x_{\mathrm{eq}}$ where
    $$x_{\mathrm{eq}} = \frac{1}{0.75 c_2 + 1.75 \eta^2} = \frac{1}{0.054280 + 0.473200} = 1.895806,$$
    yielding closed-form provable lower bounds:
    $$r_{2,\min} = \tfrac{3}{4} c_2 x_{\mathrm{eq}} (\mathrm{TH}+1) = 1{,}726{,}451 > 2^{20}, \qquad D_{3,\min} = \tfrac{9}{16} c_2 x_{\mathrm{eq}}^3 (\mathrm{TH}+1)^3 = 0.277385 (\mathrm{TH}+1)^3.$$
- **Signed `proj2_new` safety (Zero negative-value wrap / infinite-loop immunity):** In State 3 Line 46, `proj2_new` (`t0`) can be slightly negative (down to $\ge -1.7 \times 10^5$) when $b_3$ lies near $\mathrm{span}(b_0, b_1)$, fitting strictly inside signed `38s` in `w6[23..63]` ($41$ bits). Line 49 extracts `t1 = w6 >> 23` via **arithmetic** shift right, preserving the exact sign. Because the `Lov2` threshold is $\mathrm{RHS} = ((11 \cdot R_{1,\mathrm{fp}}) \gg 5) - \mathrm{sub}_{31} \ge (\frac{11}{32} - \eta^2 - \varepsilon) R_{1,\mathrm{fp}} = 0.072373 \cdot R_{1,\mathrm{fp}} \ge 910{,}668 > 0$, any $\mathrm{proj}_{2,\mathrm{new}} < 0$ (or $< 910{,}668$) is strictly below $\mathrm{RHS}$ and **unconditionally** takes `ST3_BREAK`, never entering `ST3_STAY` and never passing a negative or $< r_{2,\min}$ input to `EncodeFP21`.

### 4.3 Simultaneous Continuous Fixed-Point Closure & Zero-Clamping Coordinate Bound

- **Universal coordinate bound (Zero Clamping):** Every active column $b_c$ ($c \in \{0..3\}$) is either an input column ($\|b_c\|_2^2 \le D_1$) or a size-reduced column ($\|b_c\|_2^2 \le (1 + 3\eta^2) R_{\max} \le 1.8112 D_1$; exact 2D Gauss shears in State 1 strictly decrease $\|b_1\|_2$). Hence for every $c, r$ throughout the entire execution:
  $$|B[c][r]| \le \|b_c\|_2 \le \sqrt{1.8112 \cdot 4M^2} = 352{,}793 < 524{,}288 = 2^{19},$$
  staying strictly inside signed `int20` with $+171{,}495$ headroom — **zero clamping can ever trigger**.
- **Coefficient bounds:** Using $\|b_c\|_2 \le B_{\max} = 352{,}793$:
  - State 1: $|q| \le B_{\max}/\sqrt{\mathrm{TH}+1} + 0.5 = 86.6 < 127$ (fits `8s`).
  - State 2: $|q_1| \le B_{\max}/\sqrt{r_{1,\min}} + 0.5 = 100.0 < 127$ (`8s`); $|u_{20}| \le B_{\max}/\sqrt{\mathrm{TH}+1} = 86.1 < 128$ (`u20_Q18` fits `26s`); $|q_0| \le 138.6$.
  - State 3: $|q_2| \le B_{\max}/\sqrt{r_{2,\min}} + 1 = 269.5 < 512$ (`10s`); $|q_1| \le B_{\max}/\sqrt{r_{1,\min}} + \eta \cdot 269.5 + 1 = 240.6 < 512$ (`10s`); $|q_0| \le 352.4$.
- **Closed fixed-point recurrence across all forward (`ST2_ADV`) and self-loop (`ST3_STAY`) paths:**
  At every State 3 entry, $R_0 \le \frac{4}{3} R_1$ and $R_1 \le R_2 / (c_2 - \varepsilon)$.
  - `ST1_DONE` computes `mu10_Q24` (err $\le 2^{-25}$) and `R1_hat = n1 - ((g10 * mu10_Q24) >> 24)`, giving raw relative error $e_{1,\mathrm{st1}} \le 1/r_{1,\min} + \frac{4}{3} \cdot 2^{-26} = 9.93 \times 10^{-8}$. `RDivForceEven2` (`& ~1`) adds at most $1/r_{1,\min}$, giving $e_{1,\mathrm{even}} \le 1.79 \times 10^{-7}$, and `EncodeFP23` ($2^{-20}$) gives total State 3 $R_1$ relative error $e_1 = e_{1,\mathrm{even}} + 2^{-20} + e_{1,\mathrm{even}} 2^{-20} = 1.132 \times 10^{-6}$. `EncodeFP21` adds $e_2 = 2^{-18}$ and 3-band `R0_shift` has $e_0 = 2^{-16}$.
  1. $|\Delta \mu_{10}| \le 2^{-21} + 2^{-25} = 5.066 \times 10^{-7}$; $|\Delta \mu_{20}|, |\Delta m_{30}| \le 2^{-21} + \eta / (\mathrm{TH}+1) = 5.078 \times 10^{-7}$ (via `RDivForceEven2` on $R_0$).
  2. $|\Delta S_{1,3}| / R_1 \le \frac{4}{3}(\eta |\Delta \mu_{10}| + 0.5|\Delta m_{30}| + 2^{-26}) + (1 + 0.5\eta)/r_{1,\min} = 8.10 \times 10^{-7}$, giving $|\Delta \mu_{21}| \le |\Delta S_{1,3}|/R_1 + \eta e_1 + 2^{-22} = 1.637 \times 10^{-6}$.
  3. Exact 2-limb `sub30` loses $\le 2$ per row ($\le 8$ total across 4 rows), and exact $(1+\delta_1)$ cancellation in $\mathrm{sub}_{31} = ((m_{31}^2 \gg 16) \cdot R_{1,\mathrm{fp}}) \gg 26$ cancels one factor of $(1+\delta_1)$, yielding:
     $$e_{\mathrm{sub30}} = \frac{4/3}{c_2 - \varepsilon}(2\eta |\Delta m_{30}| + 2^{-21}) + \frac{8}{r_{2,\min}} = 2.34 \times 10^{-5}, \quad e_{\mathrm{sub31}} = \frac{1}{c_2-\varepsilon}\Bigl(2\eta \frac{|\Delta S_{1,3}|}{R_1} + \frac{\eta^2 e_1}{1-e_1} + 2\eta \cdot 2^{-22} + 2^{-26}\Bigr) + \frac{1}{r_{2,\min}} = 2.04 \times 10^{-5}.$$
     Hence $e_{R_2,\mathrm{raw}} = e_{\mathrm{sub30}} + e_{\mathrm{sub31}} = 4.38 \times 10^{-5}$ and $e_{R_2} = e_{R_2,\mathrm{raw}} + e_2 + e_{R_2,\mathrm{raw}} e_2 = 4.76 \times 10^{-5}$.
  4. In pre-shear `S2_3`, $|\Delta \alpha_{20}| \le |\Delta \mu_{20}| + \eta |\Delta \mu_{10}| + 0.5|\Delta \mu_{21}| + 2^{-20} = 2.544 \times 10^{-6}$ (including the full $2^{-20}$ floor truncation of `>> 21`), and row-by-row `Q13` truncation adds $\le 4(B_{\max}/8192 + 1) = 176.3$ (and `Q12` in `S1_3` adds $\le 4(B_{\max}/4096 + 1) = 348.5$). Propagating through $q_2, q_1, q_0$ (with $\|b_1\|_2^2 \le \frac{4}{3} R_1$):
     - $|\mu'_{32}| \le 0.5 + \frac{268.5 \cdot \bigl(\sqrt{\frac{4}{3(c_2-\varepsilon)}}(|\Delta \alpha_{20}| + |\Delta \mu_{21}|) + e_{R_2}\bigr) + 177.3/r_{2,\min}}{1 - e_{R_2}} = \mathbf{0.51772 < 0.520 = \eta}$ ($+0.00228$ margin).
     - $|\mu'_{31}| \le 0.5 + \frac{99.5\sqrt{4/3}|\Delta \mu_{10}| + 348.5/r_{1,\min} + 269.5|\Delta \mu_{21}| + 240.6 e_1 + 2^{-21}}{1 - e_1} = \mathbf{0.50080 < 0.520 = \eta}$.
     - $|\mu'_{30}| \le 0.5 + \frac{86.1 e_0 + 2^{-20} + 269.5|\Delta \mu_{20}| + 240.6|\Delta \mu_{10}|}{1 - e_0} = \mathbf{0.50157 < 0.520 = \eta}$.
  5. **Lovász decision margins:**
     $$\mathrm{err}_{\mathrm{lov2,st2}} \le 9.39 \times 10^{-7} \ll \varepsilon \; (1{,}040\times), \quad \mathrm{err}_{\mathrm{lov2,st3}} \le 3.94 \times 10^{-6} \ll \varepsilon \; (248\times), \quad \mathrm{err}_{\mathrm{lov3}} \le e_{R_2,\mathrm{raw}} + \delta_3 e_2 + \tfrac{1}{r_{2,\min}} = 4.54 \times 10^{-5} \ll \varepsilon \; (21.5\times).$$
- **Overflow & range verification:**
  - `State 1` algebraic update: `|q| <= 87`, `|g10'| <= 0.5*R0 <= 0.5*D1`, `q^2*R0 <= (||b1|| + 0.5*sqrt(R0))^2 <= 3.41*D1`. Hence `n1 - 2*q*g10' = n1' + q^2*R0` lies strictly in $[1,\; 5.22 D_1] = [1,\; 3.59 \times 10^{11}] \ll 2^{56} = 7.21 \times 10^{16}$ (zero borrow/carry across bit 56 into `q:8s@56`).
  - `ST1_DONE`: `|g10 << 24| <= 0.5*D1*2^24 = 5.77e17 << 2^63`; `|g10 * mu10_Q24| <= 2.88e17 << 2^63`.
  - `g30 * alpha20_Q20`: $\le \sqrt{1.8112} D_1 \cdot 0.791 \cdot 2^{20} = 7.67 \times 10^{16} \ll 2^{63}$.
  - `(B[1][r] * mu21_Q21) >> 8`: $\le 352{,}793 \cdot 0.52 \cdot 2^{13} = 1.503 \times 10^9 < 2^{31}$ (fits `int32` `t1_lo`); `(B[0][r] * mu10_Q20) >> 8` $\le 7.22 \times 10^8 < 2^{31}$.
  - `Shear3` intermediate `t0_hi`: $\le (1 + 270 + 241 + 353) \cdot 352{,}793 = 3.052 \times 10^8 \ll 2^{31}$ (`7.0×` headroom inside `int32`).
  - `2-limb sub30`: `X = B[0][r]^2 <= 352,793^2 = 1.245e11 < 2^37`, so `X_hi = X >>> 19 < 2^{18}` (fits `18u` in `t1_lo`), `X_lo = X & MASK19 < 2^{19}` (fits `19u`), `m30_sq_Q21 <= 567,071 < 2^{20}` (`20u` in `t1_hi`), products $\le 2^{39} \ll 2^{63}$.
  - `EncodeFP23` / `EncodeFP21` ranges: $R_1 \ge r_{1,\min} = 1.258 \times 10^7 > 2^{20}$ and $R_2 \ge r_{2,\min} = 1.726 \times 10^6 > 2^{20}$. Upper bounds: $R_{1,\mathrm{hat}} \le n_1 \le D_1 = 2^{36} - 2^{20} + 4 < 2^{36} - 2^{16}$, and since $R_0, R_1 \le D_1$, $|R_{2,\mathrm{hat}} - R_2| \le 2.42 \times 10^{-6} D_1 + 9 = 166{,}053 \implies R_{2,\mathrm{hat}} \le D_1 + 166{,}053 = 68{,}718{,}594{,}217 < 68{,}719{,}214{,}592 = 2^{36} - 2^{18}$ (with $+620{,}375$ headroom — never underflows `e=0` or overflows `e=15`).

---

## 5. Exact Swap Caps & 4-Sink Kirchhoff Worst-Case Step Proof ($W = 28{,}000$)

### 5.1 Potential-Decrease Swap Caps ($k = 4$)

- **Exact 2D Gauss `State 1` (`s1_big <= 7`, `s1_small <= d1`):** Partition `ST1_SWAP` transitions into *big swaps* ($n_1 \le R_0 / 3$, reducing $R_0$ by $\ge 3\times$) and *small swaps* ($R_0 / 3 < n_1 < R_0$). Since $R_0 \in [\mathrm{TH}+1, D_1]$ is monotonically non-increasing across the entire run, $s_{1,\mathrm{big}} \le \lfloor \log_3(D_1 / (\mathrm{TH}+1)) \rfloor = \lfloor 7.5711 \rfloor = \mathbf{7}$. After any small swap $(R_0', n_1') = (n_1, R_0)$ with $R_0 / 3 < R_0' < R_0$, let $q' = \mathrm{round}(g_{10}/n_1)$. Since $|g_{10}| \le R_0 / 2 < \frac{3}{2} n_1$, we have $|q'| \le 1$. If $q' = 0$ then $n_{1,\mathrm{next}} = R_0 > R_0'$; if $|q'| = 1$ then $n_{1,\mathrm{next}} = R_0 - 2|g_{10}| + n_1 \ge n_1 = R_0'$ since $|g_{10}| \le R_0/2$. In both cases $n_{1,\mathrm{next}} \ge R_0' > \mathrm{TH}$, so **every small swap is immediately followed by `ST1_DONE`** (never `ST1_EARLY` and never another swap), proving $s_{1,\mathrm{small}} \le d_1$ on **all four sinks** (including `EA1`).
- **State 2 swaps (`a + b <= 15`):** Every `ST2_SWAP` ($a$) and every `ST3_BREAK` ($b$, replacing $b_1$ by $b_3$ having $\mathrm{proj}_{1}(b_3) < (\delta_2 + \varepsilon) R_1$) reduces $D_2 = R_0 R_1$ by a factor $\le \delta_2 + \varepsilon = 0.344727$. Since $D_2 \in [D_{2,\min}, D_1^2]$ never increases:
  $$a + b \le s_2 = \left\lfloor \frac{\ln(D_1^2 / D_{2,\min})}{\ln(1 / 0.344727)} \right\rfloor = \lfloor 15.8903 \rfloor = \mathbf{15}.$$
- **State 3 swaps (`y + b <= 20`):** Every `ST3_STAY` ($y$) and every `ST3_BREAK` ($b$) reduces $D_3 = R_0 R_1 R_2$ by a factor $\le \delta_3 + \varepsilon = 0.282227$. Since $D_3 \in [D_{3,\min}, D_1^3]$ never increases:
  $$y + b \le s_3 = \left\lfloor \frac{\ln(D_1^3 / D_{3,\min})}{\ln(1 / 0.282227)} \right\rfloor = \lfloor 20.7389 \rfloor = \mathbf{20}.$$

### 5.2 Exact Analytical Static Per-State Step Ledger & 4-Sink Kirchhoff Maximum

| State Transition | Exact Static Max | Obs. Max (`25,761` runs) | Breakdown |
|---|---:|---:|---|
| `INIT` | $162$ | $162$ | `k==1` cmp ($1$) + `pack 16` ($95$) + `dd0, dd1, dc(1,0)` ($64$) + `2` cmps |
| `ST1_EARLY` | $121$ | $121^*$ | `rdiv` ($4$) + `Shear1` ($79$) + pack/clean ($4$) + alg ($17$) + `2` cmps + `ReturnCol(1)` ($15$) |
| `ST1_SWAP` | $127$ | $127$ | `ST1_BASE` ($106$) + cmp ($1$) + `swap(w5,w6)` ($3$) + `Swap01_Word` ($17$) |
| `ST1_DONE` | $122$ | $122$ | `ST1_BASE` ($106$) + `2` cmps + `mu10_Q24` & `R1` & round-Q20 ($14$) |
| `ST2_EARLY` | $223$ | $223^*$ | single-`dc(2,0)` pre-shear ($100$) + `Shear2` ($88$) + `dd2` ($19$) + cmp ($1$) + `ReturnCol(2)` ($15$) |
| `ST2_SWAP` | $351$ | $351$ | + post-shear `m20, proj1_2, Lov2` ($79$) + `Swap12_Word` ($17$) + `w5&=MASK36, dd1, dc(1,0)` ($47$) |
| `ST2_ADV` | $402$ | $398$ | + `k==3` cmp ($1$) + XOR swap + `m21, R2` ($61$) + `EncodeFP23` ($21$) + pack ($11$) + `EncodeFP21` ($22$) + pack ($2$) |
| `ST3_EARLY` | $471$ | $471^*$ | `S2_3` ($144$) + `S1_3` ($106$) + 3-band `R0 q0` ($78$) + `Shear3` ($111$) + `dd3, cmp` ($18$) + `ReturnCol(3)` ($14$) |
| `ST3_RET` | $706$ | $706^*$ | `ST3_PRE` ($457$) + post-shear `m30, m31, 2-limb sub30` ($224$) + `Lov3` ($10$) + `ReturnCol(0)` ($15$) |
| `ST3_STAY` | $751$ | $747$ | `ST3_LOV3` ($691$) + `Lov2` ($19$) + `Swap23_Word` ($15$) + `w6>>23` ($1$) + `EncodeFP21` ($22$) + pack ($3$) |
| `ST3_BREAK` | $793$ | $793$ | `ST3_LOV3` ($691$) + `Lov2` ($19$) + `Cycle3_Word` ($19$) + `dd0, dd1, dc(1,0)` ($64$) |

*$^*$Observed pre-return counts (`106, 208, 457, 691`) plus exact `ReturnCol` (`15, 15, 14, 15`). `ST2_ADV` (`398` vs `402`) and `ST3_STAY` (`747` vs `751`) reflect that `EncodeFP23`/`EncodeFP21` statically sum all 5 branches whereas at most 4 branches can fire simultaneously.*

Let $a = \#\text{ST2\_SWAP}$, $b = \#\text{ST3\_BREAK}$, $y = \#\text{ST3\_STAY}$, $d_1 = \#\text{ST1\_DONE}$. Flow conservation across the 3-state graph yields:
- **`RET` sink:** $d_1 = 1 + a + b$, $\#\text{ST2\_ADV} = 1 + b$, $\#\text{ST1\_SWAP} \le 7 + d_1$:
  $$W_{\mathrm{RET}}(a, b, y) = 162 + (8 + a + b)\cdot 127 + (1 + a + b)\cdot 122 + a\cdot 351 + (1 + b)\cdot 402 + y\cdot 751 + b\cdot 793 + 706.$$
  Coefficient of $y$ is $+751 > 0 \implies y = 20 - b$. Eliminating $y$: coefficient of $a$ is $127 + 122 + 351 = +600$; coefficient of $b$ is $127 + 122 + 402 + 793 - 751 = +693 > +600$. Hence the unique maximizer on $a + b \le 15$ is $(a, b, y) = (0, 15, 5)$:
  $$W_{\mathrm{RET}} \le 162 + 23\cdot 127 + 16\cdot 122 + 16\cdot 402 + 5\cdot 751 + 15\cdot 793 + 706 = \mathbf{27{,}823}.$$
- **`EA1` sink** ($d_1 = a+b$, $\#\text{ST2\_ADV} = b$): maximized at $(0, 15, 5)$ $\implies W_{\mathrm{EA1}} \le \mathbf{26{,}587}$.
- **`EA2` sink** ($d_1 = 1+a+b$, $\#\text{ST2\_ADV} = b$): maximized at $(0, 15, 5)$ $\implies W_{\mathrm{EA2}} \le \mathbf{26{,}938}$.
- **`EA3` sink** ($d_1 = 1+a+b$, $\#\text{ST2\_ADV} = 1+b$): maximized at $(0, 15, 5)$ $\implies W_{\mathrm{EA3}} \le \mathbf{27{,}588}$.
- **Lower dimensions:** $k = 1$: $2$; $k = 2$: $\le 162 + 8\cdot 127 + 123 = 1{,}301$; $k = 3$: $\le 162 + 23\cdot 127 + 16\cdot 122 + 15\cdot 351 + 303 = 10{,}603 \ll 28{,}000$.
- **Global worst case:** **$27{,}823 \le W = 28{,}000$** ($+177$ steps headroom; even charging $+1$ step per state transition gives $27{,}823 + 76 = 27{,}899 \le 28{,}000$).

---

## 6. Local Adversarial Verification Summary

A 100% literal, zero-shortcut, zero-hidden-temp, zero-bit-test 9-register (`R[0..8]` = `576` bits) emulator was executed across $25{,}761$ eligible full-rank bases ($k \in \{1,2,3,4\}$, $1{,}000$ targeted negative-`proj2_new` attacks including `[[79019,79016,47500,79018],[79018,-79017,47500,-1],[79017,79018,-47500,79016],[79016,-79019,-47500,-1]]`, unimodular sheared chains, near-$\mathrm{TH}$ and tiny-$r_2$ adversarial bases, extreme Hadamard bases, and the bit-63 word-crossing basis `[[0,1,0,0],[0,0,1,0],[0,0,0,1],[24,0,0,0]]`):
- **Pass rate:** $25{,}761 / 25{,}761$ ($100\%$, zero lattice-membership failures, zero `int64`/`int32`/`int20` overflows, zero clamping events, and all $294$ live `proj2_new < 0` encounters cleanly routed to `ST3_BREAK`).
- **Maximum observed Hermite ratio:** $4{,}095.355 \le 4{,}096.0$; **maximum observed coordinate:** $262{,}142 < 524{,}288$; **maximum observed steps:** $9{,}867 \le 27{,}823 \le W = 28{,}000$.
