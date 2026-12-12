# `DetOrCol640_G11586`: Straight-Line Row-0 Cofactor-Split Bit-12 Exact Adjugate–First-Column Crossover — Certificate `(n = 4, W = 92, S = 640, γ = 11586/1)`

## 1. Certificate and Universal Guarantee

We present the deterministic, loop-free, division-free, zero-heuristic algorithm **`DetOrCol640_G11586`** certifying the tuple

$$(n,\; W,\; S,\; \gamma) = (4,\; 92,\; 640,\; 11586/1).$$

For every actual dimension $k$ and precision setting $p$ with $1 \le k \le p \le 4$ (so $b(p) = \lceil p/4 \rceil + 16 = 17$ and $M = 2^{17} - 1 = 131{,}071$) and every full-rank integer basis $B_{\mathrm{in}} \in \mathbb{Z}^{k \times k}$ with $\det(B_{\mathrm{in}}) \ne 0$ and $|B_{\mathrm{in}}[r, c]| \le M$ for all $0 \le r, c < k$, **`DetOrCol640_G11586`** deterministically (success probability $1 \ge 99/100$) returns a nonzero lattice vector $v \in L \setminus \{0\}$ ($L = B_{\mathrm{in}}\mathbb{Z}^k$) satisfying

$$\|v\|_2 \le \gamma \cdot d^{1/k}, \qquad d = |\det(B_{\mathrm{in}})| \ge 1, \qquad \gamma = \frac{11586}{1},$$

using at most **$W = 92$ elementary word-sized integer steps** in the worst case and at most **$S = 640$ bits of working space** beyond the read-only input $B_{\mathrm{in}}$ (exactly ten 64-bit working words `R0..R9`, with zero heap/stack memory, zero working basis copy, zero loop counters, zero bit-packing, and zero hidden temporaries). Because the guarantee holds universally for every $1 \le k \le p \le 4$, it also covers cutoff $n = 2$.

---

## 2. Working-Space Architecture (`S = 640` Bits Exact)

The working state consists strictly of **ten 64-bit words `R0, R1, ..., R9`** ($10 \times 64 = 640$ bits). Under the machine-independent cost model of `rules.md`, this 640-bit working space is equivalently 20 natively addressable 32-bit words (80 bytes), where each `int64` value occupies an aligned 64-bit word (`R_i`) and each `int32` value occupies a single native 32-bit slot (`R_i.lo` or `R_i.hi`) with zero sub-word bit-packing and zero shift-extract overhead.

| Physical Slot | Width | $k = 4$ Phase 1 (Rows 2–3 Minors) | $k = 4$ Phase 2 (`C00`, `C01` Peak) | $k = 4$ Phase 2 (`C02`, `C03`) | $k = 4$ Phase 3 (Decision & Return) | $k \le 3$ Max Usage |
|---|---:|---|---|---|---|---|
| `R0` | 64 | `n23` (`int64`) | `n23` -> overwritten in-place by `C01` (`int64`) | `b11` (`R0.lo`, `int32`, dies in `C03`) | free | `d` (`int64`) |
| `R1` | 64 | `n13` (`int64`) | `n13` (`int64`) | `n13` -> overwritten in-place by `C02` (`int64`) | free | `m0`/`m1`/`m2` (`int64`) |
| `R2` | 64 | `n12` (`int64`) | `n12` (`int64`) | `n12` -> overwritten in-place by `C03` (`int64`) | free | `tmp` (`int64`) |
| `R3` | 64 | `n03` (`int64`) | `n03` (`int64`) | `n03` (dies mid-`C02`) | free | `b00, b01` (`2 x int32`) |
| `R4` | 64 | `b20, b30` (`2 x int32`, dies after `n01`) | `acc_hi` (`int64`, holds `C00` then `acc_hi`) | `acc_hi` (`int64`) | `acc_hi` (`int64`) -> `v0` on `RET_DET` | `b02, b10` (`2 x int32`) |
| `R5` | 64 | unused in Phase 1 | `b12` (`R5.lo`), `b13` (`R5.hi`) (`2 x int32`) | `b12` (`R5.lo`), `b13` (`R5.hi`, dies mid-`C02`) | `b00` (`R5.lo`), `b20` (`R5.hi`) on `RET_COL` | `b11, b12` (`2 x int32`) |
| `R6` | 64 | `b23, b33` (`2 x int32`, dies after `n03`) -> `n02` (`int64`) | `n02` (`int64`) | `n02` (dies mid-`C03`) | free | `b20, b21` (`2 x int32`) |
| `R7` | 64 | `b22, b32` (`2 x int32`, dies after `n02`) -> `n01` (`int64`) | `n01` (`int64`) | `n01` (dies mid-`C03`) | free | `b22` (`R7.lo`, `int32`) |
| `R8` | 64 | `b21, b31` (`2 x int32`, dies after `n01`) | `acc_lo` (`R8.lo`, `int32`), `b11` -> `b10` (`R8.hi`, `int32`) | `acc_lo` (`R8.lo`, `int32`), `b10` (`R8.hi`, `int32`) | `acc_lo` (`R8.lo`), `b10` (`R8.hi`) / `v1, v2` | unused |
| `R9` | 64 | `tmp` (`int64`) | `tmp` (`int64`) or `tmp_lo, tmp_hi` (`2 x int32`) | `tmp` (`int64`) or `tmp_lo, tmp_hi` (`2 x int32`) | `tmp` (`int64`) / `b30` (`R9.lo`) / `v3` (`R9.lo`) | unused |

**Exact Peak Liveness Check Across Every Single Instruction (Zero Register Moves):**
- **$k = 4$, Phase 1:** `b23, b33` occupy `R6`, `b22, b32` occupy `R7`, `b21, b31` occupy `R8`, `b20, b30` occupy `R4`, and `tmp` occupies `R9` throughout (`R5` stays completely unused!). Computing `n23, n13, n12, n03` fills `R0..R3`; immediately after `n03`, `b23, b33` (`R6`) are dead, so `n02` writes directly into `R6`; immediately after `n02`, `b22, b32` (`R7`) are dead, so `n01` writes directly into `R7`; immediately after `n01`, `b21, b31` (`R8`), `b20, b30` (`R4`), and `tmp` (`R9`) are dead. Peak live across Phase 1 is strictly **`576` bits** (`9` of `10` slots; `R5` unused).
- **$k = 4$, Phase 2 (`C00`):** Entering Phase 2, the 6 minors occupy `{R0=n23, R1=n13, R2=n12, R3=n03, R6=n02, R7=n01}` (`384` bits), and `{R4, R5, R8, R9}` are free. Loading `b11 -> R8.hi`, `b12 -> R5.lo`, `b13 -> R5.hi`, computing `C00` in `R4` (freeing `b11` in `R8.hi` after the first multiply), and accumulating `acc_hi` in `R4` and `acc_lo` in `R8.lo` peaks at **`608` bits** (`R8.hi` free once `acc_lo` is written).
- **$k = 4$, Phase 2 (`C01` — global peak):** `b10` loads into the free `R8.hi` (`32` bits). `C01` overwrites `n23` (`R0`) in place (since `n23` is only used in `C00` and `C01`). Peak live = `C01` (`R0`, `64`) + `n13, n12, n03, n02, n01` (`R1, R2, R3, R6, R7`, `320`) + `acc_hi` (`R4`, `64`) + `b12, b13` (`R5`, `64`) + `acc_lo, b10` (`R8`, `64`) + `tmp` / `(tmp_lo, tmp_hi)` (`R9`, `64`) = **`640` bits exact** (100% mapped onto `R0..R9` with zero overlap and zero moves).
- **$k = 4$, Phase 2 (`C02`, `C03`):** `R0` dies at the end of `C01` (`-64` bits), so reloading `b11` into `R0.lo` (`32` bits, leaving `R0.hi` free) keeps peak live at **`608` bits** during `C02` (`C02` overwrites `n13` in `R1`) and **`448` bits** during `C03` (`C03` overwrites `n12` in `R2`, while `n03` in `R3` and `b13` in `R5.hi` are already dead).
- **$k = 4$, Phase 3 (Decision & Return):** Live = `acc_hi` (`R4`, `64`) + `acc_lo, b10` (`R8`, `64`) + `tmp` (`R9`, `64`) = **`192` bits** (and `128` bits on `RET_COL` for `b00, b10, b20, b30`, or `160` bits on `RET_DET` for `acc_hi` in `R4` plus `v1, v2, v3` in `R8.lo, R8.hi, R9.lo` — equivalently `128` bits if `acc_hi` is narrowed to `R4.lo`, since $\det \in [-262{,}144, +262{,}143]$ fits in `int32`).
- **$k = 1, 2, 3$:** Peak live is `32` bits ($k = 1$), `256` bits ($k = 2$), and `480` bits ($k = 3$: `b00..b22` = `288` bits + `d, m_j, tmp` = `192` bits).

Hence the worst-case working space across all $1 \le k \le 4$ and all instructions is **strictly $S = 640$ bits**.

---

## 3. Complete Straight-Line Algorithm (`DetOrCol640_G11586`)

Input: dimension $k \in \{1, 2, 3, 4\}$ and read-only matrix $B_{\mathrm{in}} \in \mathbb{Z}^{k \times k}$ with $|B_{\mathrm{in}}[r, c]| \le 131{,}071$ and $\det(B_{\mathrm{in}}) \ne 0$.
Output: $k$-entry integer vector $v \in L \setminus \{0\}$.
Notation: every elementary load, arithmetic op (`+`, `-`, `*`, `&`, `<<`, `>>`, unary `-`), immediate store, comparison, conditional jump, and `return` is counted as **1 step** (each `if cond: goto L` counts **2 steps**: 1 compare + 1 conditional branch). All right shifts `>>` are exact signed arithmetic right shifts ($\lfloor x / 2^s \rfloor$).

```text
// ===== Dispatch (2 steps on k = 4 critical path) =====
if k != 4: goto K_SMALL                                   // 2 steps (cmp, jnz)

// ===== k = 4, Phase 1: 6 exact 2x2 minors of rows 2 & 3 (8 loads + 18 ops = 26 steps) =====
b23 = B_in[2,3]; b33 = B_in[3,3]                          // 2 loads  (R6.lo, R6.hi)
b22 = B_in[2,2]; b32 = B_in[3,2]                          // 2 loads  (R7.lo, R7.hi)
n23 = b22 * b33; tmp = b23 * b32; n23 = n23 - tmp         // 3 ops    (R0, R9)

b21 = B_in[2,1]; b31 = B_in[3,1]                          // 2 loads  (R8.lo, R8.hi)
n13 = b21 * b33; tmp = b23 * b31; n13 = n13 - tmp         // 3 ops    (R1, R9)
n12 = b21 * b32; tmp = b22 * b31; n12 = n12 - tmp         // 3 ops    (R2, R9)

b20 = B_in[2,0]; b30 = B_in[3,0]                          // 2 loads  (R4.lo, R4.hi)
n03 = b20 * b33; tmp = b23 * b30; n03 = n03 - tmp         // 3 ops    (R3, R9); b23,b33 (R6) now dead
n02 = b20 * b32; tmp = b22 * b30; n02 = n02 - tmp         // 3 ops    (R6, R9); b22,b32 (R7) now dead
n01 = b20 * b31; tmp = b21 * b30; n01 = n01 - tmp         // 3 ops    (R7, R9); b20,b30 (R4), b21,b31 (R8) dead
// End of Phase 1: {R0=n23, R1=n13, R2=n12, R3=n03, R6=n02, R7=n01} (384 bits); R4, R5, R8, R9 free, zero moves!

// ===== k = 4, Phase 2: 4 Row-0 minors (unsigned cofactors) + bit-12 split (9 loads + 20 + 22 ops = 51 steps) =====
// Live entering Phase 2: R0=n23, R1=n13, R2=n12, R3=n03, R6=n02, R7=n01 (384 bits).
// Free slots: R4, R5, R8, R9 (256 bits).

// --- Cofactor C00 = b11*n23 - b12*n13 + b13*n12, accumulate +b00 * C00 (4 loads + 9 ops = 13 steps) ---
b11 = B_in[1,1]; b12 = B_in[1,2]; b13 = B_in[1,3]         // 3 loads  (R8.hi, R5.lo, R5.hi)
acc_hi = b11 * n23                                        // 1 op     (R4 = C00; b11 in R8.hi now dead!)
tmp = b12 * n13; acc_hi = acc_hi - tmp                    // 2 ops    (R9, R4)
tmp = b13 * n12; acc_hi = acc_hi + tmp                    // 2 ops    (R9, R4; acc_hi now holds exact C00)
tmp_hi = B_in[0,0]                                        // 1 load   (R9.hi = b00, int32)
tmp_lo = acc_hi & 4095                                    // 1 op     (R9.lo = C00 & 4095, int32)
acc_hi = acc_hi >> 12; acc_hi = acc_hi * tmp_hi           // 2 ops    (R4 = acc_hi, int64)
acc_lo = tmp_lo * tmp_hi                                  // 1 op     (R8.lo = acc_lo, int32; R9 now dead)

// --- Cofactor C01 = b10*n23 - b12*n03 + b13*n02, accumulate -b01 * C01 (2 loads + 11 ops = 13 steps) ---
// Peak live = 640 bits: R0=n23->C01, R1=n13, R2=n12, R3=n03, R4=acc_hi, R5=(b12,b13), R6=n02, R7=n01, R8=(acc_lo,b10), R9=tmp
b10 = B_in[1,0]                                           // 1 load   (R8.hi = b10, int32)
n23 = n23 * b10                                           // 1 op     (R0 overwritten in-place; n23 unused after C01)
tmp = b12 * n03; n23 = n23 - tmp                          // 2 ops    (R9, R0)
tmp = b13 * n02; n23 = n23 + tmp                          // 2 ops    (R9, R0; R0 now holds exact C01)
tmp_hi = B_in[0,1]                                        // 1 load   (R9.hi = b01, int32)
tmp_lo = n23 & 4095                                       // 1 op     (R9.lo = C01 & 4095, int32)
n23 = n23 >> 12; n23 = n23 * tmp_hi; acc_hi = acc_hi - n23 // 3 ops   (R0 now dead forever!)
tmp_lo = tmp_lo * tmp_hi; acc_lo = acc_lo - tmp_lo        // 2 ops    (int32; R9 now dead)

// --- Cofactor C02 = b10*n13 - b11*n03 + b13*n01, accumulate +b02 * C02 (2 loads + 11 ops = 13 steps) ---
b11 = B_in[1,1]                                           // 1 load   (R0.lo = b11, single reload saves 32 bits)
n13 = n13 * b10                                           // 1 op     (R1 overwritten in-place; n13 unused after C02)
tmp = b11 * n03; n13 = n13 - tmp                          // 2 ops    (R9, R1; n03 in R3 now dead)
tmp = b13 * n01; n13 = n13 + tmp                          // 2 ops    (R9, R1; b13 in R5.hi now dead; R1 = C02)
tmp_hi = B_in[0,2]                                        // 1 load   (R9.hi = b02, int32)
tmp_lo = n13 & 4095                                       // 1 op     (R9.lo = C02 & 4095, int32)
n13 = n13 >> 12; n13 = n13 * tmp_hi; acc_hi = acc_hi + n13 // 3 ops   (R1 now dead forever!)
tmp_lo = tmp_lo * tmp_hi; acc_lo = acc_lo + tmp_lo        // 2 ops    (int32; R9 now dead)

// --- Cofactor C03 = b10*n12 - b11*n02 + b12*n01, accumulate -b03 * C03 (1 load + 11 ops = 12 steps) ---
n12 = n12 * b10                                           // 1 op     (R2 overwritten in-place)
tmp = b11 * n02; n12 = n12 - tmp                          // 2 ops    (R9, R2; b11, n02 now dead)
tmp = b12 * n01; n12 = n12 + tmp                          // 2 ops    (R9, R2; b12, n01 now dead; R2 = C03)
tmp_hi = B_in[0,3]                                        // 1 load   (R9.hi = b03, int32)
tmp_lo = n12 & 4095                                       // 1 op     (R9.lo = C03 & 4095, int32)
n12 = n12 >> 12; n12 = n12 * tmp_hi; acc_hi = acc_hi - n12 // 3 ops   (R2 now dead)
tmp_lo = tmp_lo * tmp_hi; acc_lo = acc_lo - tmp_lo        // 2 ops    (int32; only R4=acc_hi, R8=(acc_lo,b10) live)

// ===== k = 4, Phase 3: Carry Normalization & Single-Branch Decision (6 + <= 7 steps) =====
tmp = acc_lo >> 12                                        // 1 op     (signed arithmetic shift, sign-extended to int64)
acc_hi = acc_hi + tmp                                     // 1 op     (exact high limb: det = acc_hi*4096 + (acc_lo & 4095))
tmp = acc_hi + 64                                         // 1 op     (maps [-64, +63] <-> [0, 127])
tmp = tmp >> 7                                            // 1 op     (0 iff acc_hi in [-64, +63])
if tmp != 0: goto RET_COL                                 // 2 steps  (cmp, jnz)

// Fallthrough RET_DET: acc_hi in [-64, +63] => det(B_in) in [-262144, +262143] \ {0} (7 steps)
acc_hi = acc_hi << 12                                     // 1 op     (exact in [-262144, +258048])
acc_lo = acc_lo & 4095                                    // 1 op     (exact in [0, 4095])
acc_hi = acc_hi + acc_lo                                  // 1 op     (exact det(B_in) in [-262144, +262143] \ {0})
v1 = 0; v2 = 0; v3 = 0                                    // 3 ops    (R8.lo, R8.hi, R9.lo)
return (acc_hi, v1, v2, v3)                               // 1 step   (TOTAL = 2 + 26 + 51 + 6 + 7 = 92 steps)

RET_COL:                                                  // det(B_in) >= +262144 or det(B_in) <= -262145 (4 steps)
b00 = B_in[0,0]; b20 = B_in[2,0]; b30 = B_in[3,0]         // 3 loads  (R5.lo, R5.hi, R9.lo; b10 already live in R8.hi!)
return (b00, b10, b20, b30)                               // 1 step   (TOTAL = 2 + 26 + 51 + 6 + 4 = 89 steps)

// ===== k in {1, 2, 3} Branches =====
K_SMALL:
if k == 1:                                                // 2 steps
    v0 = B_in[0,0]                                        // 1 load
    return (v0)                                           // 1 step   (TOTAL = 6 steps)
if k == 2:                                                // 2 steps
    b00 = B_in[0,0]; b01 = B_in[0,1]; b10 = B_in[1,0]; b11 = B_in[1,1]  // 4 loads
    d = b00 * b11; tmp = b01 * b10; d = d - tmp           // 3 ops    (|d| <= 2*M^2 < 2^36)
    if d < 0: d = -d                                      // <= 3 steps (2 cmp/jge + 1 neg)
    if d <= 185362:                                       // 2 steps
        b00 = d; b10 = 0; return (b00, b10)               // 3 steps  (TOTAL <= 21 steps)
    return (b00, b10)                                     // 1 step   (TOTAL <= 19 steps)

// k == 3 (remaining case)
load b00..b22 = B_in[0..2, 0..2]                          // 9 loads  (9 x int32 = 288 bits)
m0 = b11 * b22; tmp = b12 * b21; m0 = m0 - tmp            // 3 ops    (|m0| <= 2*M^2)
d = b00 * m0                                              // 1 op     (|d| <= 2*M^3)
m1 = b10 * b22; tmp = b12 * b20; m1 = m1 - tmp            // 3 ops
tmp = b01 * m1; d = d - tmp                               // 2 ops
m2 = b10 * b21; tmp = b11 * b20; m2 = m2 - tmp            // 3 ops
tmp = b02 * m2; d = d + tmp                               // 2 ops    (|d| <= 6*M^3 < 2^54 << 2^63)
if d < 0: d = -d                                          // <= 3 steps
if d <= 227021:                                           // 2 steps
    b00 = d; b10 = 0; b20 = 0; return (b00, b10, b20)     // 4 steps  (TOTAL <= 38 steps)
return (b00, b10, b20)                                    // 1 step   (TOTAL <= 35 steps)
```

---

## 4. Exact Mathematical Correctness Proof (Zero Heuristics)

### 4.1 Algebraic Identity for `det(B_in)` and Exactness of Bit-12 Splitting

For $k = 4$, let $n_{ij} = B_{\mathrm{in}}[2, i] B_{\mathrm{in}}[3, j] - B_{\mathrm{in}}[2, j] B_{\mathrm{in}}[3, i]$ for $0 \le i < j \le 3$. Expanding along row 0 and then row 1 gives the exact expansion in terms of the four unsigned row-0 $3\times 3$ minors $C_{00}, C_{01}, C_{02}, C_{03}$ (with alternating signs $(-1)^j$ applied externally):

$$\det(B_{\mathrm{in}}) = b_{00} C_{00} - b_{01} C_{01} + b_{02} C_{02} - b_{03} C_{03},$$

where

$$C_{00} = b_{11} n_{23} - b_{12} n_{13} + b_{13} n_{12}, \qquad C_{01} = b_{10} n_{23} - b_{12} n_{03} + b_{13} n_{02},$$
$$C_{02} = b_{10} n_{13} - b_{11} n_{03} + b_{13} n_{01}, \qquad C_{03} = b_{10} n_{12} - b_{11} n_{02} + b_{12} n_{01}.$$

In exact two's-complement arithmetic, every signed integer $C$ decomposes identically as

$$C = (C \gg 12) \cdot 2^{12} + (C \mathbin{\&} 4095), \qquad C \mathbin{\&} 4095 \in [0, 4095],$$

where $C \gg 12 = \lfloor C / 4096 \rfloor$. Letting $s_j = (-1)^j$, `acc_hi_raw` $= \sum_{j=0}^{3} s_j b_{0,j} (C_{0,j} \gg 12)$ and `acc_lo_raw` $= \sum_{j=0}^{3} s_j b_{0,j} (C_{0,j} \mathbin{\&} 4095)$ satisfy

$$\det(B_{\mathrm{in}}) = 4096 \cdot \mathrm{acc\_hi\_raw} + \mathrm{acc\_lo\_raw}.$$

Writing $\mathrm{acc\_lo\_raw} = 4096 \cdot (\mathrm{acc\_lo\_raw} \gg 12) + (\mathrm{acc\_lo\_raw} \mathbin{\&} 4095)$ with $\mathrm{rem} = \mathrm{acc\_lo\_raw} \mathbin{\&} 4095 \in [0, 4095]$, the normalized high limb $\mathrm{acc\_hi} = \mathrm{acc\_hi\_raw} + (\mathrm{acc\_lo\_raw} \gg 12)$ satisfies the exact integer identity

$$\det(B_{\mathrm{in}}) = 4096 \cdot \mathrm{acc\_hi} + \mathrm{rem}, \qquad \mathrm{rem} \in [0, 4095].$$

### 4.2 Zero-Overflow Verification for Every Intermediate Value

With $|B_{\mathrm{in}}[r, c]| \le M = 131{,}071 = 2^{17} - 1$:

| Quantity | Exact Worst-Case Bound | Register Width & Limit | Safety Margin |
|---|---|---|---|
| $b_{r,c}$ | $\le M = 131{,}071$ | `int32` ($2^{31}-1 = 2{,}147{,}483{,}647$) | $16{,}384\times$ |
| $b_{2,i} b_{3,j}$ | $\le M^2 = 17{,}179{,}607{,}041$ | `int64` ($2^{63}-1 = 9{,}223{,}372{,}036{,}854{,}775{,}807$) | $5.37 \times 10^8\times$ |
| $n_{ij}$ | $\le 2 M^2 = 34{,}359{,}214{,}082$ | `int64` | $2.68 \times 10^8\times$ |
| $b_{1,a} n_{ij}$ | $\le 2 M^3 = 4{,}503{,}496{,}548{,}941{,}822$ | `int64` | $2{,}048\times$ |
| $C_{0,j}$ (and $k=3$ $\det$) | $\le 6 M^3 = 13{,}510{,}489{,}646{,}825{,}466$ | `int64` | $682.7\times$ |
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

No operation can ever overflow its assigned `int32` or `int64` width on any eligible input basis.

### 4.3 Lattice Membership, Nonzeroness, and Exact Single-Branch Cutoff (`γ = 11586/1`)

For every eligible full-rank integer basis $B_{\mathrm{in}} \in \mathbb{Z}^{k \times k}$ ($d = |\det(B_{\mathrm{in}})| \ge 1$):

1. **First-column candidate $v_{\mathrm{col}} = B_{\mathrm{in}}[:, 0] = B_{\mathrm{in}} e_0$:** Because $e_0 \in \mathbb{Z}^k \setminus \{0\}$ and $\det(B_{\mathrm{in}}) \ne 0$, $v_{\mathrm{col}} \in L \setminus \{0\}$ universally, and $\|v_{\mathrm{col}}\|_2^2 = \sum_{r=0}^{k-1} B_{\mathrm{in}}[r, 0]^2 \le k M^2$.
2. **Adjugate candidate $v_{\mathrm{det}} = (\det(B_{\mathrm{in}}), 0, \dots, 0)^T = \det(B_{\mathrm{in}}) e_0$ (or $d \cdot e_0$ for $k \in \{2, 3\}$):** By Cramer's identity $B_{\mathrm{in}} \operatorname{adj}(B_{\mathrm{in}}) = \det(B_{\mathrm{in}}) I_k$, we have $v_{\mathrm{det}} = B_{\mathrm{in}} \cdot (\operatorname{adj}(B_{\mathrm{in}}) e_0)$ (and $d \cdot e_0 = B_{\mathrm{in}} \cdot (\operatorname{sgn}(\det B_{\mathrm{in}}) \operatorname{adj}(B_{\mathrm{in}}) e_0)$). Since $\operatorname{adj}(B_{\mathrm{in}}) \in \mathbb{Z}^{k \times k}$ has purely integer entries (signed $(k-1)\times(k-1)$ minors of $B_{\mathrm{in}}$) and $\det(B_{\mathrm{in}}) \ne 0$, both $v_{\mathrm{det}}$ and $d \cdot e_0$ lie in $L \setminus \{0\}$ universally, with $\|v_{\mathrm{det}}\|_2 = d$.

**Exact Single-Branch Cutoff Analysis for $k = 4$:**
Because $|\mathrm{acc\_hi}| \le 1.73 \times 10^{18} < 2^{61}$, adding $64$ never wraps, so $(\mathrm{acc\_hi} + 64) \gg 7 = 0$ holds **if and only if** $\mathrm{acc\_hi} + 64 \in [0, 127]$, i.e., $\mathrm{acc\_hi} \in [-64, +63]$. Since $\det(B_{\mathrm{in}}) = 4096 \cdot \mathrm{acc\_hi} + \mathrm{rem}$ with $\mathrm{rem} \in [0, 4095]$ and $\det(B_{\mathrm{in}}) \ne 0$:

- **`RET_DET` branch ($\mathrm{acc\_hi} \in [-64, +63]$):** $\det(B_{\mathrm{in}}) \in [-262{,}144, +262{,}143] \setminus \{0\}$, so $1 \le d = |\det(B_{\mathrm{in}})| \le 262{,}144$. The algorithm returns $v = (\det(B_{\mathrm{in}}), 0, 0, 0)^T \in L \setminus \{0\}$ with $\|v\|_2 = d$, so
  $$\frac{\|v\|_2^4}{d} = d^3 \le 262{,}144^3 = 18{,}014{,}398{,}509{,}481{,}984 < 18{,}019{,}141{,}539{,}276{,}816 = 11586^4,$$
  giving $\|v\|_2 / d^{1/4} \le 262{,}144^{3/4} \approx 11{,}585.2375 < 11{,}586$.
- **`RET_COL` branch ($\mathrm{acc\_hi} \ge +64$ or $\mathrm{acc\_hi} \le -65$):** If $\mathrm{acc\_hi} \ge +64$, then $\det(B_{\mathrm{in}}) \ge 64 \cdot 4096 + 0 = +262{,}144$; if $\mathrm{acc\_hi} \le -65$, then $\det(B_{\mathrm{in}}) \le -65 \cdot 4096 + 4095 = -262{,}145$. Thus $d = |\det(B_{\mathrm{in}})| \ge 262{,}144$ universally. The algorithm returns $v = B_{\mathrm{in}}[:, 0] \in L \setminus \{0\}$ with $\|v\|_2 \le 2M = 262{,}142$, so
  $$\|v\|_2^4 \le (2M)^4 = 4{,}722{,}222{,}369{,}330{,}828{,}410{,}896 < 4{,}723{,}609{,}839{,}672{,}181{,}653{,}504 = 11586^4 \cdot 262{,}144 \le 11586^4 \cdot d,$$
  giving $\|v\|_2 / d^{1/4} \le 262{,}142 / 262{,}144^{1/4} \approx 11{,}585.1491 < 11{,}586$.

**Exact Crossover Inequalities for $k \in \{1, 2, 3\}$:**
- **$k = 1$:** Returns $v = (B_{\mathrm{in}}[0, 0]) \in L \setminus \{0\}$, $\|v\|_2 / d = 1 < 11{,}586$.
- **$k = 2$ ($T_2 = 185{,}362$):**
  - If $d \le 185{,}362$: $\|v\|_2^2 / d = d \le 185{,}362 < 134{,}235{,}396 = 11586^2$ ($\le 430.54$).
  - If $d \ge 185{,}363$: $\|v\|_2^2 \le 2M^2 = 34{,}359{,}214{,}082 < 24{,}882{,}275{,}708{,}748 = 11586^2 \cdot 185{,}363 \le 11586^2 \cdot d$ ($\le 430.54$).
- **$k = 3$ ($T_3 = 227{,}021$):**
  - If $d \le 227{,}021$: $\|v\|_2^3 / d = d^2 \le 227{,}021^2 = 51{,}538{,}534{,}441 < 1{,}555{,}251{,}298{,}056 = 11586^3$ ($\le 3{,}721.44$).
  - If $d \ge 227{,}022$: $\|v\|_2^6 \le (3M^2)^3 = 136{,}899{,}997{,}872{,}733{,}578{,}756{,}698{,}599{,}587{,}867 < 124{,}662{,}845{,}507{,}828{,}240{,}130{,}334{,}405{,}253{,}869{,}824 = 11586^6 \cdot 227{,}022^2 \le 11586^6 \cdot d^2$ ($\le 3{,}721.45$).

Therefore $\|v\|_2 \le 11586 \cdot d^{1/k}$ holds deterministically on **every** eligible full-rank integer basis $B_{\mathrm{in}} \in \mathcal{B}_{k,p}$ for all $1 \le k \le p \le 4$.

---

## 5. Exact Worst-Case Step Ledger (`W = 92`)

Because the algorithm has zero loops and zero retries, there are finitely many (**7** exit classes, or **11** distinct straight-line control-flow paths when splitting the $d < 0$ sign branch in $k \in \{2, 3\}$):

| Path | Condition | Exact Step Breakdown | Total Steps | Peak Space |
|---|---|---|---:|---:|
| `k = 1` | $k = 1$ | `2` (`k!=4`) + `2` (`k==1`) + `1` (load) + `1` (`ret`) | **6** | `32` bits |
| `k = 2, RET_COL` | $k = 2, d \ge 185{,}363$ | `2+2+2` (dispatch) + `4` (loads) + `3` (`det2`) + `<=3` (`abs`) + `2` (`<=T2`) + `1` (`ret`) | **19** | `256` bits |
| `k = 2, RET_DET` | $k = 2, d \le 185{,}362$ | same + `2` (`b00=d, b10=0`) + `1` (`ret`) | **21** | `256` bits |
| `k = 3, RET_COL` | $k = 3, d \ge 227{,}022$ | `2+2+2` (dispatch) + `9` (loads) + `14` (`det3`) + `<=3` (`abs`) + `2` (`<=T3`) + `1` (`ret`) | **35** | `480` bits |
| `k = 3, RET_DET` | $k = 3, d \le 227{,}021$ | same + `3` (`b00=d, b10=0, b20=0`) + `1` (`ret`) | **38** | `480` bits |
| `k = 4, RET_COL` | $k = 4, \det \notin [-262144, 262143]$ | `2` (`k!=4`) + `26` (Phase 1: 8 loads + 18 ops) + `51` (Phase 2: 9 loads + 42 ops) + `6` (carry + branch) + `3` (loads `b00,b20,b30`) + `1` (`ret`) | **89** | `640` bits |
| `k = 4, RET_DET` | $k = 4, \det \in [-262144, 262143] \setminus \{0\}$ | `2` (`k!=4`) + `26` (Phase 1) + `51` (Phase 2) + `6` (carry + branch) + `3` (`<<12`, `&4095`, `+`) + `3` (`v1=v2=v3=0`) + `1` (`ret`) | **92** | `640` bits |

Phase 2 exact breakdown: `C00` = `3` loads (`b11,b12,b13`) + `5` cofactor ops + `1` load (`b00`) + `4` split-acc ops = `13`; `C01` = `1` load (`b10`) + `5` cofactor ops + `1` load (`b01`) + `6` split-acc ops = `13`; `C02` = `1` reload (`b11`) + `5` cofactor ops + `1` load (`b02`) + `6` split-acc ops = `13`; `C03` = `5` cofactor ops + `1` load (`b03`) + `6` split-acc ops = `12`; sum = `13 + 13 + 13 + 12 = 51` steps exact.

The global worst-case work across all eligible bases through cutoff $n = 4$ is **exactly $92$ steps $= W$**, and the global worst-case working space is **exactly $640$ bits $= S$**.
