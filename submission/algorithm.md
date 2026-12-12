# `DetOrCol256_G11586`: Strictly 4-Word (`256`-Bit) Row-0 Cofactor-Split Bit-12 Exact Adjugate–First-Column Crossover — Certificate `(n = 4, W = 175, S = 256, γ = 11586/1)`

## 1. Certificate and Universal Guarantee

We present the deterministic, loop-free, division-free, zero-heuristic algorithm **`DetOrCol256_G11586`** certifying the tuple

$$(n,\; W,\; S,\; \gamma) = (4,\; 175,\; 256,\; 11586/1).$$

For every actual dimension $k$ and precision setting $p$ with $1 \le k \le p \le 4$ (so $b(p) = \lceil p/4 \rceil + 16 = 17$ and $M = 2^{17} - 1 = 131{,}071$) and every full-rank integer basis $B_{\mathrm{in}} \in \mathbb{Z}^{k \times k}$ with $\det(B_{\mathrm{in}}) \ne 0$ and $|B_{\mathrm{in}}[r, c]| \le M$ for all $0 \le r, c < k$, **`DetOrCol256_G11586`** deterministically (success probability $1 \ge 99/100$) returns a nonzero lattice vector $v \in L \setminus \{0\}$ ($L = B_{\mathrm{in}}\mathbb{Z}^k$) satisfying

$$\|v\|_2 \le \gamma \cdot d^{1/k}, \qquad d = |\det(B_{\mathrm{in}})| \ge 1, \qquad \gamma = \frac{11586}{1},$$

using at most **$W = 175$ elementary word-sized integer steps** in the worst case (counting an explicit load into a named working register for every read from $B_{\mathrm{in}}$, with zero memory-operand shortcuts) and at most **$S = 256$ bits of working space** beyond the read-only input $B_{\mathrm{in}}$ (strictly four 64-bit working words `R0..R3`, with zero heap/stack memory, zero basis copy, zero loop counters, zero bit-packing, and zero hidden temporaries). Because the guarantee holds universally for every $1 \le k \le p \le 4$, it also covers cutoff $n = 2$.

---

## 2. Working-Space Architecture (`S = 256` Bits Exact)

The entire working state consists strictly of **four 64-bit words `R0, R1, R2, R3`** ($4 \times 64 = 256$ bits). Under the machine-independent cost model of `rules.md`, this 256-bit working space is equivalently 8 natively addressable 32-bit words (32 bytes), where each `int64` value occupies an aligned 64-bit word (`R_i`) and each `int32` value occupies a single native 32-bit slot (`R_i.lo` or `R_i.hi`) with zero sub-word bit-packing and zero shift-extract overhead.

| Physical Slot | Width | $k = 4$: `C00` (3 Sub-Minors) | $k = 4$: `C01, C02, C03` (Triple-Product Stream) | $k = 4$: Phase 3 (Decision & Return) | $k = 3$ (Streamed Row-0) | $k = 2$ |
|---|---:|---|---|---|---|---|
| `R0` | 64 | `C00` (`int64`) -> `acc_hi` (`int64`) | `acc_hi` (`int64`) | `acc_hi` -> `v0` (`RET_DET`) / `v0, v1` (`RET_COL`) | `d` (`int64`) / `v0, v1` | `d` (`int64`) |
| `R1` | 64 | `mj` (`int64`) -> `acc_lo` (`R1.lo`), `b00` (`R1.hi`) | `acc_lo` (`R1.lo`, `int32`), `e` / `b0j` (`R1.hi`, `int32`) | `acc_lo` (`R1.lo`) / `v1, v2` (`RET_DET`) / `v2, v3` (`RET_COL`) | `mj` (`int64`) / `v2` (`R1.lo`) | `tmp` (`int64`) |
| `R2` | 64 | `tmp` (`int64`) | `C` (`int64`, holds `C01`, `C02`, or `C03`) | `v3` (`R2.lo`, `RET_DET`) | `tmp` (`int64`) | `b00, b01` (`2 x int32`) |
| `R3` | 64 | `t1, t2` (`2 x int32`) / `clo` (`R3.lo`) | `tmp` (`int64`, triple product) / `clo` (`R3.lo`, `int32`) | `tmp` (`int64`, carry & range test) | `t1, t2` (`2 x int32`) | `b10, b11` (`2 x int32`) |

**Exact Peak Liveness Check Across Every Instruction:**
- **$k = 4$, `C00`:** Before `acc_hi` and `acc_lo` exist, `R0` accumulates `C00` (`64`), `R1` holds each $2\times 2$ minor `mj` (`64`), `R2` holds `tmp` (`64`), and `R3` holds the two loaded `int32` entries `(t1, t2)` (`64`) -> **`256` bits exact**. During the bit-12 split of `C00`, `R0` (`64`) + `R1.hi=b00` (`32`) + `R1.lo=acc_lo` (`32`) + `R3.lo=clo` (`32`) = `160` bits.
- **$k = 4$, `C01, C02, C03`:** `R0 = acc_hi` (`64`) and `R1.lo = acc_lo` (`32`) stay live (`96` bits). The remaining `160` bits (`R1.hi`, `R2`, `R3`) evaluate each $3\times 3$ minor as 6 signed triple products $b_{1,c_1} b_{2,c_2} b_{3,c_3}$: Triple 0 writes directly into `R2` (`C`), and Triples 1–5 compute in `R3` (`tmp`) loading each multiplier into `R1.hi` (`e`) -> `64 + 32 + 32 + 64 + 64` = **`256` bits exact**. During bit-12 split-accumulate, `R0` (`64`) + `R1.lo` (`32`) + `R1.hi=b0j` (`32`) + `R2=C` (`64`) + `R3.lo=clo` (`32`) = **`224` bits**.
- **$k = 4$, Phase 3:** `R0` (`64`) + `R1.lo` (`32`) + `R3=tmp` (`64`) = **`160` bits** (`RET_DET` returns `160` bits in `R0, R1.lo, R1.hi, R2.lo` — equivalently `128` bits if `R0` is narrowed to `R0.lo`; `RET_COL` returns `128` bits in `R0.lo, R0.hi, R1.lo, R1.hi`).
- **$k = 1, 2, 3$:** Peak live is `32` bits ($k = 1$), `256` bits ($k = 2$: `d` in `R0`, `tmp` in `R1`, `b00..b11` in `R2, R3`), and `256` bits ($k = 3$: `d` in `R0`, `mj` in `R1`, `tmp` in `R2`, `(t1, t2)` in `R3`).

Thus the worst-case working space across all $1 \le k \le 4$ is **strictly $S = 256$ bits**.

---

## 3. Complete Straight-Line Algorithm (`DetOrCol256_G11586`)

Input: dimension $k \in \{1, 2, 3, 4\}$ and read-only matrix $B_{\mathrm{in}} \in \mathbb{Z}^{k \times k}$ with $|B_{\mathrm{in}}[r, c]| \le 131{,}071$ and $\det(B_{\mathrm{in}}) \ne 0$.
Output: $k$-entry integer vector $v \in L \setminus \{0\}$.
Cost model (`rules.md`): every load from $B_{\mathrm{in}}$ into a register, elementary arithmetic/shift/mask op, immediate store, compare, conditional jump, and `return` counts as **1 step** (each `if cond: goto L` counts **2 steps**: 1 compare + 1 branch). Every read of $B_{\mathrm{in}}[r, c]$ is explicitly loaded into a named slot in `R0..R3` before use. All right shifts `>>` are exact signed arithmetic right shifts ($\lfloor x / 2^s \rfloor$).

```text
// ===== Dispatch (2 steps on k = 4 critical path) =====
if k != 4: goto K_SMALL                                   // 2 steps (cmp, jnz)

// ===== k = 4, Minor C00 = b11*(b22*b33-b23*b32) - b12*(b21*b33-b23*b31) + b13*(b21*b32-b22*b31) =====
// (29 steps for C00 + 5 steps for bit-12 split-init = 34 steps)
t1 = B_in[2,2]; t2 = B_in[3,3]; R0 = t1 * t2              // 3 steps  (R3.lo, R3.hi -> R0)
t1 = B_in[2,3]; t2 = B_in[3,2]; R2 = t1 * t2; R0 = R0 - R2 // 4 steps (R3 -> R2, R0)
t1 = B_in[1,1]; R0 = R0 * t1                              // 2 steps  (R0 = b11*n23)

t1 = B_in[2,1]; t2 = B_in[3,3]; R1 = t1 * t2              // 3 steps  (R1 = b21*b33)
t1 = B_in[2,3]; t2 = B_in[3,1]; R2 = t1 * t2; R1 = R1 - R2 // 4 steps (R1 = n13)
t1 = B_in[1,2]; R1 = R1 * t1; R0 = R0 - R1                // 3 steps  (R0 -= b12*n13)

t1 = B_in[2,1]; t2 = B_in[3,2]; R1 = t1 * t2              // 3 steps  (R1 = b21*b32)
t1 = B_in[2,2]; t2 = B_in[3,1]; R2 = t1 * t2; R1 = R1 - R2 // 4 steps (R1 = n12)
t1 = B_in[1,3]; R1 = R1 * t1; R0 = R0 + R1                // 3 steps  (R0 = exact C00)

// Bit-12 split & init acc_hi (R0), acc_lo (R1.lo) with +b00 (5 steps)
b0j = B_in[0,0]                                           // 1 load   (R1.hi = b00, int32)
clo = R0 & 4095                                           // 1 op     (R3.lo = C00 & 4095, int32)
R0 = R0 >> 12; R0 = R0 * b0j                              // 2 ops    (R0 = acc_hi, int64)
acc_lo = clo * b0j                                        // 1 op     (R1.lo = acc_lo, int32)

// ===== Helper Macro TRIPLE_COF(j, sgn0, triples[0..5]): 35 + 7 = 42 steps each =====
// Given live R0 = acc_hi (int64) and R1.lo = acc_lo (int32), evaluates C_{0,j} in R2 using
// strictly R1.hi (e/b0j, int32), R2 (C, int64), R3 (tmp/clo, int64/int32):
//   Triple 0 (c1,c2,c3, +):  R2 = B_in[1,c1]; e = B_in[2,c2]; R2 *= e; e = B_in[3,c3]; R2 *= e       // 5 steps
//   Triples 1..5 (c1,c2,c3, s): R3 = B_in[1,c1]; e = B_in[2,c2]; R3 *= e; e = B_in[3,c3]; R3 *= e; R2 += s*R3 // 6 steps x 5 = 30
//   Bit-12 split-accumulate (7 steps):
//     b0j = B_in[0,j]; clo = R2 & 4095                   // 1 load (R1.hi), 1 op (R3.lo)
//     R2 = R2 >> 12; R2 = R2 * b0j; R0 = R0 + sgn0 * R2  // 3 ops (R0 = acc_hi; R2 now dead)
//     clo = clo * b0j; acc_lo = acc_lo + sgn0 * clo      // 2 ops (int32; R1.lo = acc_lo)

// --- Minor C01 (-b01 * C01): 42 steps ---
// Triples: +(0,2,3), -(0,3,2), -(2,0,3), +(2,3,0), +(3,0,2), -(3,2,0)
TRIPLE_COF(1, -1, [(0,2,3,+1), (0,3,2,-1), (2,0,3,-1), (2,3,0,+1), (3,0,2,+1), (3,2,0,-1)])

// --- Minor C02 (+b02 * C02): 42 steps ---
// Triples: +(0,1,3), -(0,3,1), -(1,0,3), +(1,3,0), +(3,0,1), -(3,1,0)
TRIPLE_COF(2, +1, [(0,1,3,+1), (0,3,1,-1), (1,0,3,-1), (1,3,0,+1), (3,0,1,+1), (3,1,0,-1)])

// --- Minor C03 (-b03 * C03): 42 steps ---
// Triples: +(0,1,2), -(0,2,1), -(1,0,2), +(1,2,0), +(2,0,1), -(2,1,0)
TRIPLE_COF(3, -1, [(0,1,2,+1), (0,2,1,-1), (1,0,2,-1), (1,2,0,+1), (2,0,1,+1), (2,1,0,-1)])

// ===== k = 4, Phase 3: Carry Normalization & Exact Single-Branch Decision (6 + <= 7 steps) =====
R3 = acc_lo >> 12                                         // 1 op     (signed arithmetic shift, sign-extended to int64)
R0 = R0 + R3                                              // 1 op     (exact normalized acc_hi)
R3 = R0 + 64                                              // 1 op     (maps [-64, +63] <-> [0, 127])
R3 = R3 >> 7                                              // 1 op     (0 iff acc_hi in [-64, +63])
if R3 != 0: goto RET_COL                                  // 2 steps  (cmp, jnz)

// Fallthrough RET_DET: acc_hi in [-64, +63] => det(B_in) in [-262144, +262143] \ {0} (7 steps)
R0 = R0 << 12                                             // 1 op     (exact in [-262144, +258048])
acc_lo = acc_lo & 4095                                    // 1 op     (exact in [0, 4095])
R0 = R0 + acc_lo                                          // 1 op     (exact det(B_in) in [-262144, +262143] \ {0})
R1.lo = 0; R1.hi = 0; R2.lo = 0                           // 3 ops    (v1 = v2 = v3 = 0)
return (R0, R1.lo, R1.hi, R2.lo)                          // 1 step   (TOTAL = 2 + 34 + 126 + 6 + 7 = 175 steps)

RET_COL:                                                  // det(B_in) >= +262144 or det(B_in) <= -262145 (5 steps)
R0.lo = B_in[0,0]; R0.hi = B_in[1,0]                      // 2 loads
R1.lo = B_in[2,0]; R1.hi = B_in[3,0]                      // 2 loads
return (R0.lo, R0.hi, R1.lo, R1.hi)                       // 1 step   (TOTAL = 2 + 34 + 126 + 6 + 5 = 173 steps)

// ===== k in {1, 2, 3} Branches (strictly <= 256 bits) =====
K_SMALL:
if k == 1:                                                // 2 steps
    R0.lo = B_in[0,0]; return (R0.lo)                     // 2 steps  (TOTAL = 6 steps, 32 bits)
if k == 2:                                                // 2 steps
    R2.lo = B_in[0,0]; R2.hi = B_in[0,1]                  // 2 loads  (b00, b01)
    R3.lo = B_in[1,0]; R3.hi = B_in[1,1]                  // 2 loads  (b10, b11)
    R0 = R2.lo * R3.hi; R1 = R2.hi * R3.lo; R0 = R0 - R1  // 3 ops    (R0 = d, |d| <= 2*M^2)
    if R0 < 0: R0 = -R0                                   // <= 3 steps
    if R0 <= 185362:                                      // 2 steps
        R2.lo = R0; R3.lo = 0; return (R2.lo, R3.lo)      // 3 steps  (TOTAL <= 21 steps, 256 bits)
    return (R2.lo, R3.lo)                                 // 1 step   (TOTAL <= 19 steps, 256 bits)

// k == 3: streamed row-0 cofactor expansion in 4 words R0..R3 (256 bits)
// Term 0: +b00*(b11*b22 - b12*b21) into R0 (9 steps)
t1 = B_in[1,1]; t2 = B_in[2,2]; R0 = t1 * t2              // 3 steps  (R3.lo, R3.hi -> R0)
t1 = B_in[1,2]; t2 = B_in[2,1]; R2 = t1 * t2; R0 = R0 - R2 // 4 steps
t1 = B_in[0,0]; R0 = R0 * t1                              // 2 steps
// Term 1: -b01*(b10*b22 - b12*b20) (10 steps)
t1 = B_in[1,0]; t2 = B_in[2,2]; R1 = t1 * t2              // 3 steps
t1 = B_in[1,2]; t2 = B_in[2,0]; R2 = t1 * t2; R1 = R1 - R2 // 4 steps
t1 = B_in[0,1]; R1 = R1 * t1; R0 = R0 - R1                // 3 steps
// Term 2: +b02*(b10*b21 - b11*b20) (10 steps)
t1 = B_in[1,0]; t2 = B_in[2,1]; R1 = t1 * t2              // 3 steps
t1 = B_in[1,1]; t2 = B_in[2,0]; R2 = t1 * t2; R1 = R1 - R2 // 4 steps
t1 = B_in[0,2]; R1 = R1 * t1; R0 = R0 + R1                // 3 steps  (|R0| <= 6*M^3 < 2^54)
if R0 < 0: R0 = -R0                                       // <= 3 steps
if R0 <= 227021:                                          // 2 steps
    R0.lo = R0; R0.hi = 0; R1.lo = 0; return (R0.lo, R0.hi, R1.lo) // 4 steps (TOTAL <= 44 steps)
R0.lo = B_in[0,0]; R0.hi = B_in[1,0]; R1.lo = B_in[2,0]   // 3 loads
return (R0.lo, R0.hi, R1.lo)                              // 1 step   (TOTAL <= 44 steps, 256 bits)
```

---

## 4. Exact Mathematical Correctness Proof (Zero Heuristics)

### 4.1 Algebraic Identity for `det(B_in)` and Exact Bit-12 Split

For $k = 4$, expanding $\det(B_{\mathrm{in}})$ along row 0 gives

$$\det(B_{\mathrm{in}}) = b_{00} C_{00} - b_{01} C_{01} + b_{02} C_{02} - b_{03} C_{03},$$

where each unsigned row-0 $3\times 3$ minor $C_{0,j}$ ($j \in \{0, 1, 2, 3\}$) expands over the three remaining columns $(a < b < c)$ as

$$C_{0,j} = b_{1,a}(b_{2,b}b_{3,c} - b_{2,c}b_{3,b}) - b_{1,b}(b_{2,a}b_{3,c} - b_{2,c}b_{3,a}) + b_{1,c}(b_{2,a}b_{3,b} - b_{2,b}b_{3,a}).$$

- For $j = 0$, $(a, b, c) = (1, 2, 3)$, computed in factored form via 3 $2\times 2$ minors.
- For $j = 1, 2, 3$, $(a, b, c)$ equals $(0, 2, 3)$, $(0, 1, 3)$, and $(0, 1, 2)$ respectively, and `TRIPLE_COF` sums the exact 6 signed triple products $+(a,b,c), -(a,c,b), -(b,a,c), +(b,c,a), +(c,a,b), -(c,b,a)$, matching $C_{0,j}$ identically.

In exact signed two's-complement arithmetic, every integer $C$ decomposes identically as $C = 4096 \cdot (C \gg 12) + (C \mathbin{\&} 4095)$ with $C \mathbin{\&} 4095 \in [0, 4095]$. Letting $s_j = (-1)^j$, $\mathrm{acc\_hi\_raw} = \sum_{j=0}^{3} s_j b_{0,j} (C_{0,j} \gg 12)$ and $\mathrm{acc\_lo\_raw} = \sum_{j=0}^{3} s_j b_{0,j} (C_{0,j} \mathbin{\&} 4095)$ satisfy $\det(B_{\mathrm{in}}) = 4096 \cdot \mathrm{acc\_hi\_raw} + \mathrm{acc\_lo\_raw}$. After carry normalization $\mathrm{acc\_hi} = \mathrm{acc\_hi\_raw} + (\mathrm{acc\_lo\_raw} \gg 12)$ and $\mathrm{rem} = \mathrm{acc\_lo\_raw} \mathbin{\&} 4095 \in [0, 4095]$,

$$\det(B_{\mathrm{in}}) = 4096 \cdot \mathrm{acc\_hi} + \mathrm{rem}, \qquad \mathrm{rem} \in [0, 4095].$$

### 4.2 Zero-Overflow Verification for Every Intermediate Value

With $|B_{\mathrm{in}}[r, c]| \le M = 131{,}071 = 2^{17} - 1$:

| Quantity | Exact Worst-Case Bound | Register Width & Limit | Safety Margin |
|---|---|---|---|
| $b_{r,c}$ | $\le M = 131{,}071$ | `int32` ($2^{31}-1 = 2{,}147{,}483{,}647$) | $16{,}384\times$ |
| $b_{1,c_1} b_{2,c_2}$ or $b_{2,a} b_{3,b}$ | $\le M^2 = 17{,}179{,}607{,}041$ | `int64` ($2^{63}-1 = 9{,}223{,}372{,}036{,}854{,}775{,}807$) | $5.37 \times 10^8\times$ |
| Triple product $b_{1,c_1} b_{2,c_2} b_{3,c_3}$ | $\le M^3 = 2{,}251{,}748{,}274{,}470{,}911$ | `int64` | $4{,}096\times$ |
| Running sum for $C_{0,j}$ (and $k=3$ $\det$) | $\le 6 M^3 = 13{,}510{,}489{,}646{,}825{,}466$ | `int64` | $682.7\times$ |
| $C_{0,j} \mathbin{\&} 4095$ | $\in [0, 4{,}095]$ | `int32` | $5.24 \times 10^5\times$ |
| $(C_{0,j} \mathbin{\&} 4095) \cdot b_{0,j}$ | $\le 4{,}095 M = 536{,}735{,}745$ | `int32` | $4.00\times$ |
| $\mathrm{acc\_lo\_raw}$ (sum of 4 terms) | $\le 4 \cdot 4{,}095 M = 2{,}146{,}942{,}980$ | `int32` ($[-2{,}147{,}483{,}648, +2{,}147{,}483{,}647]$) | $+540{,}667$ exact |
| $\mathrm{carry} = \mathrm{acc\_lo\_raw} \gg 12$ | $\in [-524{,}157, +524{,}156]$ | `int32` / `int64` | $1.76 \times 10^{13}\times$ |
| $C_{0,j} \gg 12$ | $\in [-3{,}298{,}459{,}386{,}432, +3{,}298{,}459{,}386{,}431]$ | `int64` | $2.80 \times 10^6\times$ |
| $(C_{0,j} \gg 12) \cdot b_{0,j}$ | $\le 432{,}332{,}370{,}239{,}028{,}672$ | `int64` | $21.3\times$ |
| $\mathrm{acc\_hi\_raw}$ (sum of 4 terms) | $\le 1{,}729{,}329{,}480{,}956{,}114{,}688$ | `int64` | $5.33\times$ |
| $\mathrm{acc\_hi} = \mathrm{acc\_hi\_raw} + \mathrm{carry}$ | $\le 1{,}729{,}329{,}480{,}956{,}638{,}845$ | `int64` | $5.33\times$ |
| $\mathrm{acc\_hi} + 64$ | $\le 1{,}729{,}329{,}480{,}956{,}638{,}909$ | `int64` | $5.33\times$ |
| $(\mathrm{acc\_hi} \ll 12) + \mathrm{rem}$ on `RET_DET` | $\in [-262{,}144, +262{,}143]$ | `int64` / `int32` | $8{,}192\times$ in `int32` |

No operation overflows its assigned `int32` or `int64` width on any eligible input basis.

### 4.3 Lattice Membership, Nonzeroness, and Exact Single-Branch Cutoff (`γ = 11586/1`)

For every eligible full-rank integer basis $B_{\mathrm{in}} \in \mathbb{Z}^{k \times k}$ ($d = |\det(B_{\mathrm{in}})| \ge 1$):

1. **First-column candidate $v_{\mathrm{col}} = B_{\mathrm{in}}[:, 0] = B_{\mathrm{in}} e_0$:** Since $e_0 \in \mathbb{Z}^k \setminus \{0\}$ and $\det(B_{\mathrm{in}}) \ne 0$, $v_{\mathrm{col}} \in L \setminus \{0\}$ universally, with $\|v_{\mathrm{col}}\|_2^2 \le k M^2$.
2. **Adjugate candidate $v_{\mathrm{det}} = (\det(B_{\mathrm{in}}), 0, \dots, 0)^T = \det(B_{\mathrm{in}}) e_0$ (or $d \cdot e_0$ for $k \in \{2, 3\}$):** By Cramer's identity $B_{\mathrm{in}} \operatorname{adj}(B_{\mathrm{in}}) = \det(B_{\mathrm{in}}) I_k$, $v_{\mathrm{det}} = B_{\mathrm{in}} (\operatorname{adj}(B_{\mathrm{in}}) e_0) \in L \setminus \{0\}$ (and $d \cdot e_0 = B_{\mathrm{in}} (\operatorname{sgn}(\det B_{\mathrm{in}}) \operatorname{adj}(B_{\mathrm{in}}) e_0) \in L \setminus \{0\}$) because $\operatorname{adj}(B_{\mathrm{in}}) \in \mathbb{Z}^{k \times k}$ has purely integer entries and $\det(B_{\mathrm{in}}) \ne 0$. Its Euclidean norm is $\|v_{\mathrm{det}}\|_2 = d$.

**Exact Single-Branch Cutoff for $k = 4$:**
Because $|\mathrm{acc\_hi}| < 2^{61}$, $(\mathrm{acc\_hi} + 64) \gg 7 = 0$ holds **if and only if** $\mathrm{acc\_hi} \in [-64, +63]$. Since $\det(B_{\mathrm{in}}) = 4096 \cdot \mathrm{acc\_hi} + \mathrm{rem}$ ($\mathrm{rem} \in [0, 4095]$) and $\det(B_{\mathrm{in}}) \ne 0$:

- **`RET_DET` ($\mathrm{acc\_hi} \in [-64, +63]$):** $\det(B_{\mathrm{in}}) \in [-262{,}144, +262{,}143] \setminus \{0\}$, so $1 \le d \le 262{,}144$. Returning $v = (\det(B_{\mathrm{in}}), 0, 0, 0)^T \in L \setminus \{0\}$ yields
  $$\frac{\|v\|_2^4}{d} = d^3 \le 262{,}144^3 = 18{,}014{,}398{,}509{,}481{,}984 < 18{,}019{,}141{,}539{,}276{,}816 = 11586^4,$$
  i.e., $\|v\|_2 / d^{1/4} \le 262{,}144^{3/4} \approx 11{,}585.2375 < 11{,}586$.
- **`RET_COL` ($\mathrm{acc\_hi} \ge +64$ or $\mathrm{acc\_hi} \le -65$):** Either $\det(B_{\mathrm{in}}) \ge +262{,}144$ or $\det(B_{\mathrm{in}}) \le -262{,}145$, so $d \ge 262{,}144$ universally. Returning $v = B_{\mathrm{in}}[:, 0] \in L \setminus \{0\}$ yields
  $$\|v\|_2^4 \le (2M)^4 = 4{,}722{,}222{,}369{,}330{,}828{,}410{,}896 < 4{,}723{,}609{,}839{,}672{,}181{,}653{,}504 = 11586^4 \cdot 262{,}144 \le 11586^4 \cdot d,$$
  i.e., $\|v\|_2 / d^{1/4} \le 262{,}142 / 262{,}144^{1/4} \approx 11{,}585.1491 < 11{,}586$.

**Exact Crossover Inequalities for $k \in \{1, 2, 3\}$:**
- **$k = 1$:** $\|v\|_2 / d = 1 < 11{,}586$.
- **$k = 2$ ($T_2 = 185{,}362$):** For $d \le 185{,}362$, $d < 134{,}235{,}396 = 11586^2$ ($\le 430.54$); for $d \ge 185{,}363$, $2M^2 = 34{,}359{,}214{,}082 < 24{,}882{,}275{,}708{,}748 = 11586^2 \cdot 185{,}363$ ($\le 430.54$).
- **$k = 3$ ($T_3 = 227{,}021$):** For $d \le 227{,}021$, $d^2 \le 51{,}538{,}534{,}441 < 1{,}555{,}251{,}298{,}056 = 11586^3$ ($\le 3{,}721.44$); for $d \ge 227{,}022$, $(3M^2)^3 = 136{,}899{,}997{,}872{,}733{,}578{,}756{,}698{,}599{,}587{,}867 < 124{,}662{,}845{,}507{,}828{,}240{,}130{,}334{,}405{,}253{,}869{,}824 = 11586^6 \cdot 227{,}022^2$ ($\le 3{,}721.45$).

---

## 5. Exact Worst-Case Step Ledger (`W = 175`)

Because the algorithm is strictly straight-line (zero loops, zero retries), there are 7 exit classes (11 distinct control-flow paths splitting the $d < 0$ sign branch in $k \in \{2, 3\}$):

| Exit Class | Condition | Exact Step Breakdown | Max Steps | Peak Space |
|---|---|---|---:|---:|
| `k = 1` | $k = 1$ | `2` (`k!=4`) + `2` (`k==1`) + `1` (load) + `1` (`ret`) | **6** | `32` bits |
| `k = 2, RET_COL` | $k = 2, d \ge 185{,}363$ | `6` (dispatch) + `4` (loads) + `3` (`det2`) + `<=3` (`abs`) + `2` (`<=T2`) + `1` (`ret`) | **19** | `256` bits |
| `k = 2, RET_DET` | $k = 2, d \le 185{,}362$ | same + `2` (`b00=d, b10=0`) + `1` (`ret`) | **21** | `256` bits |
| `k = 3, RET_COL` | $k = 3, d \ge 227{,}022$ | `6` (dispatch) + `9+10+10` (streamed `det3`) + `<=3` (`abs`) + `2` (`<=T3`) + `3` (loads) + `1` (`ret`) | **44** | `256` bits |
| `k = 3, RET_DET` | $k = 3, d \le 227{,}021$ | same + `3` (`v0=d, v1=0, v2=0`) + `1` (`ret`) | **44** | `256` bits |
| `k = 4, RET_COL` | $k = 4, \det \notin [-262144, 262143]$ | `2` (`k!=4`) + `34` (`C00` + init) + `3 x 42` (`C01..C03`) + `6` (carry + branch) + `4` (loads) + `1` (`ret`) | **173** | `256` bits |
| `k = 4, RET_DET` | $k = 4, \det \in [-262144, 262143] \setminus \{0\}$ | `2` (`k!=4`) + `34` (`C00` + init) + `3 x 42` (`C01..C03`) + `6` (carry + branch) + `3` (`<<12`, `&4095`, `+`) + `3` (`v1=v2=v3=0`) + `1` (`ret`) | **175** | `256` bits |

Thus the global worst-case work across all eligible bases through cutoff $n = 4$ is **exactly $175$ steps $= W$**, and the global worst-case working space is **exactly $256$ bits $= S$**.
