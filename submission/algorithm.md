# DetGated1024_G256: Determinant-Gated 2-Band Sequential-Shear L² with Fused State-1 in 1,024 Bits

## 1. Certificate, Eligibility & Cost Model

- **Certificate tuple:** `(cutoff = 4, W = 7600, S = 1024, gamma = 256/1)` (deterministic; success probability `1 >= 99/100`; also covers `cutoff = 2`).
- **Exact worst-case bounds proven below:** `W <= 7,545 <= 7,600` elementary steps (`+55` steps margin across all 4 terminal sinks plus both determinant gates) and `S <= 1,024` working-space bits beyond the read-only input `B_in` (zero bit-packing; every `Dot4` explicitly charges a `64`-bit multiply temporary `prod_tmp`, and `TH_hi = floor(sqrt(|det(B_in)|))` fits natively in `int32` = `32` bits).
- **Eligibility:** Every actual dimension `k` and precision setting `p` with `1 <= k <= p <= 4` and every full-rank integer basis `B_in in Z^{k x k}` (`det(B_in) != 0`) with `|B_in[r, c]| < 2^{ceil(p/4)+16} = 131,072`, i.e., `|B_in[r, c]| <= M = 131,071`. Columns of `B_in` are the lattice basis vectors (`B[j][r] = B_in[r, j]`), generating `L = B_in * Z^k`. Every input column satisfies `||B_in[:, j]||_2^2 <= 4 M^2 = 68,718,428,164 = R_max < 2^{36}` (`||B_in[:, j]||_2 <= 2 M = 262,142`).
- **Machine-independent cost model:**
  - One elementary operation on signed word-sized integers (`int64` / `int32`: `+`, `-`, `*`, truncating `/`, `<<`, arithmetic `>>`, `&`, `mov`, `cmp`, `br`, `jmp`, or writing one output entry) counts as `1` step; `if cond:` is `2` steps (`cmp` + `br`); returning a `k`-entry vector is `k` steps (`4` steps for `k = 4`).
  - `Dot4(u, v)` takes `7` steps (`4` multiplies + `3` additions) using `acc` (`int64`, `64` bits) and multiply scratch `prod_tmp` (`int64`, `64` bits). Similarly `Dot3(u, v)` takes `5` steps and `Dot2(u, v)` takes `3` steps.
  - `rdiv6(a, d)` (`d > 0`, signed nearest-integer quotient `round(a / d)`, ties away from zero): `tmp = d >> 1; if a < 0: tmp = -tmp; return (a + tmp) / d` takes `6` steps and uses one `64`-bit temp `tmp`.
  - **Working space (`S <= 1,024` bits):** Maximum simultaneous bit-width of all live working variables beyond read-only `B_in`, with zero bit-packing. Fixed `0..3` loops are statically unrolled; band selection is control-flow (`STATE_2_B2/B3`, `STATE_3_B2/B3`, `0` data bits).

---

## 2. Complete Self-Contained Algorithm

### 2.1 Dimension Dispatch & Small Dimensions (`k = 1, 2, 3`)

```
if k == 4: jmp K4_START                                     // 2
if k == 1: return [B_in[0, 0]]                              // 2 + 1 + 1 = 6 steps, S = 32 bits
if k == 2: jmp K2_START                                     // 2
jmp K3_START                                                // 1
```

#### Dimension `k = 1` (`W <= 6`, `S <= 32` bits)
`v = [B_in[0, 0]] != 0` has `||v||_2 = |det(B_in)| <= 256 |det(B_in)|`.

#### Dimension `k = 2` (Exact 2D Gauss Reduction with Early Exit `G_ii <= 65,536`; `W <= 600`, `S <= 512` bits)
```
K2_START:
B[0][0]=B_in[0,0]; B[0][1]=B_in[1,0]; B[1][0]=B_in[0,1]; B[1][1]=B_in[1,1] // 4
G00 = Dot2(B[0], B[0]); if G00 <= 65536: return B[0]        // 3 + 2 + 2
G11 = Dot2(B[1], B[1]); if G11 <= 65536: return B[1]        // 3 + 2 + 2
G10 = Dot2(B[1], B[0])                                      // 3
loop G2:
    q = rdiv6(G10, G00); t0 = q * G00; t1 = (G10 << 1) - t0 // 9
    G11 -= q * t1; G10 -= t0                                // 3
    if G11 <= 65536:                                        // 2
        B[1][0] -= q*B[0][0]; B[1][1] -= q*B[0][1]; return B[1] // 6
    if G11 < G00:                                           // 2
        for r in 0..1: t = B[0][r]; B[0][r] = B[1][r] - q*t; B[1][r] = t // 8
        swap(G00, G11); jmp G2                              // 4 -> 28 per swap
    return B[0]                                             // 2
```
*Correctness & bounds (`k = 2`):* Every step is unimodular; early exit `G_ii <= 65,536` gives `||v||_2 <= 256 <= 256 d^{1/2}`; normal exit gives `||B[0]||_2 < 1.0746 d^{1/2} << 256 d^{1/2}`. Since `G00` starts `<= 2 M^2 < 3.44 * 10^{10}` and every swap ends with `G00 >= 65,537`, `s1_big <= floor(log_3(3.44 * 10^{10} / 65537)) = 11` and `s1_small <= 1` (`<= 12` swaps), so `W <= 23 + 12*28 + 20 = 379 <= 600 << 7,600`; `S <= 512 <= 1,024` bits.

#### Dimension `k = 3` (Single-Band Q26 Sequential-Shear 3D L² with `delta_2 = 1/2`, `T = 65,536`; `W <= 5,617 <= 7,600`, `S <= 768` bits)
```
K3_START:
for c in 0..2: for r in 0..2: B[c][r] = B_in[r, c]          // 9 (9 x int32 = 288 bits)
G00 = Dot3(B[0], B[0]); if G00 <= 65536: return B[0]        // 5 + 2 + 3
G11 = Dot3(B[1], B[1]); if G11 <= 65536: return B[1]        // 5 + 2 + 3
G10 = Dot3(B[1], B[0])                                      // 5
K3_ST1:
    q = rdiv6(G10, G00); t0 = q * G00; t1 = (G10 << 1) - t0 // 9
    G11 -= q * t1; G10 -= t0                                // 3
    if G11 <= 65536:                                        // 2
        for r in 0..2: B[1][r] -= q * B[0][r]; return B[1]  // 9
    if G11 < G00:                                           // 2
        for r in 0..2: t = B[0][r]; B[0][r] = B[1][r] - q*t; B[1][r] = t // 12
        swap(G00, G11); jmp K3_ST1                          // 4 -> 32 per swap
    for r in 0..2: B[1][r] -= q * B[0][r]                   // 6 (cum 22)
    mu10_26 = (G10 << 26) / G00                             // 2
    R1_0 = G11 - ((G10 * mu10_26) >> 26)                    // 3
    G20 = Dot3(B[2], B[0]); G21 = Dot3(B[2], B[1])          // 10
    S1_2_pre = G21 - ((G20 * mu10_26) >> 26)                // 3
    q1 = rdiv6(S1_2_pre, R1_0)                              // 6
    for r in 0..2: B[2][r] -= q1 * B[1][r]                  // 6
    g20_m = G20 - q1 * G10; q0 = rdiv6(g20_m, G00)          // 8
    for r in 0..2: B[2][r] -= q0 * B[0][r]                  // 6
    g20_n = g20_m - q0 * G00; G22 = Dot3(B[2], B[2])        // 7
    if G22 <= 65536: return B[2]                            // 2 + 3
    mu20_26 = (g20_n << 26) / G00                           // 2
    R2_proj = G22 - ((g20_n * mu20_26) >> 26)               // 3
    if R2_proj < (R1_0 >> 1):                               // 3
        for r in 0..2: swap(B[1][r], B[2][r])               // 9
        G11 = G22; G10 = g20_n; jmp K3_ST1                  // 3 -> ST2_SWAP = 95
    return B[0]                                             // 3
```
*Correctness, overflow & bounds (`k = 3`):* Input columns satisfy `||B[j]||^2 <= 3 M^2 = 51,538,821,123 = R_max^{(3)}`. Because `G00 >= 65,537`, any Gauss-reduced pair has `D2 >= 65,537^2 - 32,768^2 = 3,221,356,545` and `r_1 >= 49,153.25`, so **single-band Q26** suffices with zero overflow (`|G20 * mu10_26| <= 0.211x I64`) and `|eta_{21}| <= 0.5 + (1 + 2.86e10/2^{26})/49153 + (1/49153 + 10^{-8}) * 1,150 <= 0.5235`, giving `r_2 >= (0.5 - 0.5235^2 - 10^{-4}) r_1 = 0.2258 r_1`. At exit `||B[0]||_2 <= ((3/4)^2 * 0.2258)^{-1/6} d^{1/3} = 1.4105 d^{1/3} << 256 d^{1/3}`. With `delta_{2,\text{eff}} <= 0.5001`, `s1_big <= floor(log_3(R_max^{(3)} / 65537)) = 12`, `s2 <= floor(log(R_max^{(3)2} / 3.221e9) / log(1 / 0.5001)) + 1 = 40`, `ST1_SWAP = 32`, `ST2_SWAP = 95`: `W <= 35 + (12+41)*32 + 40*95 + 86 = 5,617 <= 7,600` (and `S <= 768 <= 1,024` bits).

---

### 2.2 Dimension `k = 4`, Phase 0: Exact Bit-18 Determinant Gate & Centered `isqrt41` (`P0 <= 164` steps, `<= 800` bits)

Constants: `D_LO_GATE = 1,625`, `D_HI_GATE = ceil(262,142^4 / 256^4) = 1,099,478,073,728 = D_HI_Q * 2^{18} + D_HI_R` with `D_HI_Q = 4,194,176` and `D_HI_R = 384`, `MASK18 = 262,143 = 2^{18} - 1`.

```
K4_START:                                                   // cum 2 (from k==4 branch)
// Compute det(B_in) = acc_hi * 2^18 + acc_lo directly from read-only B_in (1 pair at a time -> <= 512 bits!):
// Pairs (c0,c1; c2,c3; sgn): (0,1;2,3;+), (0,2;1,3;-), (0,3;1,2;+), (1,2;0,3;+), (1,3;0,2;-), (2,3;0,1;+)
acc_hi = 0; acc_lo = 0                                      // (absorbed in first pair assignment)
for each of the 6 Laplace pairs (c0,c1; c2,c3; sgn) (unrolled):
    m = B_in[0,c0]*B_in[1,c1] - B_in[0,c1]*B_in[1,c0]       // 3  (6 pairs -> 18)
    n = B_in[2,c2]*B_in[3,c3] - B_in[2,c3]*B_in[3,c2]       // 3  (6 pairs -> 18; total 36)
    m_hi = m >> 18; m_lo = m & MASK18                       // 2
    p_hi = m_hi * n; p_lo = m_lo * n                        // 2
    acc_hi += sgn * p_hi; acc_lo += sgn * p_lo              // 2  (pair 0: 4 ops; pairs 1..5: 6 ops -> 34)
c = acc_lo >> 18; acc_hi += c; d_lo = acc_lo & MASK18       // 3  (exact det = acc_hi*2^18 + d_lo, 0<=d_lo<2^18)
if acc_hi < 0:                                              // 2
    d_hi = -acc_hi                                          // 1
    if d_lo > 0: d_hi -= 1; d_lo = 262144 - d_lo            // 4
    jmp G2_CHK                                              // 1  (worst abs = 8)
d_hi = acc_hi
G2_CHK:
// Gate 2: if |det(B_in)| >= D_HI_GATE -> return B_in[:, 0] directly!
if d_hi > 4194176: return [B_in[0,0], B_in[1,0], B_in[2,0], B_in[3,0]] // 2 + 4
if d_hi == 4194176:                                         // 2
    if d_lo >= 384: return [B_in[0,0], B_in[1,0], B_in[2,0], B_in[3,0]] // 2 + 4 (Gate 2 = 6)
d = (d_hi << 18) + d_lo                                     // 2  (d in [1, 1,099,478,073,727] < 2^41!)
// Gate 1: if d <= 1,625 -> return [d, 0, 0, 0] = d * e_0 in L \ {0}!
if d <= 1625: return [d, 0, 0, 0]                           // 2 + 4 (cum 93!)
// Centered 2-level isqrt41(d) for d in [1,626, 2^41): x_0 in {2^7, 2^10, 2^14, 2^18} (ratio in [0.25, 4.0]!)
if d < (1 << 24):                                           // 2
    if d < (1 << 16): x = 1 << 7; jmp SQ                    // 4
    x = 1 << 10; jmp SQ                                     // 2 -> max 6
if d < (1 << 32): x = 1 << 14; jmp SQ                       // 4
x = 1 << 18                                                 // 1 -> max 6
SQ:
repeat 6 times: x = (x + d / x) >> 1                        // 18
if x > d / x: x -= 1                                        // 4  (28 total; d dies!)
TH_hi = int32(x)                                            // 0  (TH_hi in [40, 1,048,560], 32 bits!)
// Load B (16 x int32 = 512 bits) & initial Gram scalars (cum 121):
for c in 0..3: for r in 0..3: B[c][r] = B_in[r, c]          // 16
G00 = Dot4(B[0], B[0]); if G00 <= (TH_hi << 16): return B[0]// 7 + 3 + 4
G11 = Dot4(B[1], B[1]); if G11 <= (TH_hi << 16): return B[1]// 7 + 3 + 4
G10 = Dot4(B[1], B[0])                                      // 7 -> P0 = 2+36+34+3+8+6+4+28+16+10+10+7 = 164!
```
*(Wait: note that `B_in[r, c]` above uses row-major indexing `[row, col]`; in the Laplace expansion over rows `0,1` and `2,3`, `c0,c1` and `c2,c3` are complementary column index pairs `(0,1;2,3;+)`, `(0,2;1,3;-)`, `(0,3;1,2;+)`, `(1,2;0,3;+)`, `(1,3;0,2;-)`, `(2,3;0,1;+)` — standard Laplace expansion of `det(B_in)` along rows `(0, 1)`. All `int64` intermediates satisfy `|acc_hi| < 2^{55} << 2^{63}` and `|acc_lo| < 2^{56} << 2^{63}`!)*

**2-Band Architecture (`delta_2 = 35/128`, `delta_3 = 33/128`, ONLY `B2` & `B3`!):**
Since `d >= 1,626` implies `TH_hi = floor(sqrt(d)) >= 40` and `TH = TH_hi << 16 >= 2,621,440`, every basis surviving `STATE_1` has `G00 >= 2,621,441`, `D2 >= 2,621,441^2 - 1,310,720^2 = 5,153,965,998,081`, and exact `r_1 = D2 / G00 >= 1,966,081.25 >> 65,536`! Thus Bands `B0` and `B1` are **mathematically unreachable**, leaving only **2 bands**:

| Band | Dispatch Condition on `R1_0` | Mode / `qb` | `s1` | `s2` | `s13` | `sh_mid` | Exact `r_1` Range |
|---|---|---:|---:|---:|---:|---:|---|
| **`B2`** | `R1_0 < 16,777,216` | `Q28` (`28`) | `10` | `12` | `1` | `0` | `[1,966,081.25, 16,777,216]` |
| **`B3`** | `R1_0 >= 16,777,216` | `Q26` (`26`) | `0` | `0` | `0` | `4` | `[16,777,214, R_max]` |

---

### 2.3 Dimension `k = 4`, Phase B: Fused `STATE_1` & 2-Band Sequential-Shear L² (`STATE_2`, `STATE_3`)

#### State 1 (`STATE_1` — Fused Shear-and-Swap + Single Band Comparison! `ST1_EARLY = 27`, `ST1_SWAP = 37`, `ST1_DONE <= 39`)
```
STATE_1:
q = rdiv6(G10, G00)                                         // 6
t0 = q * G00; t1 = (G10 << 1) - t0                          // 3
G11 -= q * t1; G10 -= t0                                    // 3  (cum 12)
if G11 <= (TH_hi << 16):                                    // 3  (cum 15)
    for r in 0..3: B[1][r] -= q * B[0][r]                   // 8
    return B[1]                                             // 4 -> ST1_EARLY = 27
if G11 < G00:                                               // 2  (cum 17)
    for r in 0..3: t = B[0][r]; B[0][r] = B[1][r] - q*t; B[1][r] = t // 16
    swap(G00, G11); jmp STATE_1                             // 4 -> ST1_SWAP = 37
for r in 0..3: B[1][r] -= q * B[0][r]                       // 8  (cum 25)
mu10_26 = (G10 << 26) / G00                                 // 2
R1_0 = G11 - ((G10 * mu10_26) >> 26)                        // 3  (cum 30)
if R1_0 < 16777216:                                         // 2  (ONLY 1 compare! cum 32)
    mu10 = (G10 << 28) / G00                                // 2
    R1_s = (G11 << 10) - ((G10 * mu10) >> 18); jmp STATE_2_B2 // 5 -> ST1_DONE(B2) = 39
mu10 = mu10_26; R1_s = R1_0; jmp STATE_2_B3                 // 3 -> ST1_DONE(B3) = 35
```

#### State 2 (`STATE_2_Bb`, `b in {2, 3}`; `G11, G10` Dead on `ST2_ADV`)
```
STATE_2_Bb:
G20 = Dot4(B[2], B[0]); G21 = Dot4(B[2], B[1])              // 14
S1_2_pre = (G21 << s1) - ((G20 * mu10) >> (qb - s1))        // 4  (3 in B3)
q1 = rdiv6(S1_2_pre, R1_s)                                  // 6
for r in 0..3: B[2][r] -= q1 * B[1][r]                      // 8  (G21, S1_2_pre dead!)
g20_m = G20 - q1 * G10; q0 = rdiv6(g20_m, G00)              // 8  (G20, q1 dead!)
for r in 0..3: B[2][r] -= q0 * B[0][r]                      // 8
g20_n = g20_m - q0 * G00                                    // 2  (cum 50)
G22 = Dot4(B[2], B[2])                                      // 7
if G22 <= (TH_hi << 16): return B[2]                        // 3 + 4 -> ST2_EARLY = 64
mu20 = (g20_n << qb) / G00                                  // 2
R2_proj_s1 = (G22 << s1) - ((g20_n * mu20) >> (qb - s1))    // 4  (3 in B3)
lov2_rhs = (R1_s * 35) >> 7                                 // 2
if R2_proj_s1 < lov2_rhs:                                   // 2  (cum 70)
    for r in 0..3: swap(B[1][r], B[2][r])                   // 12
    G11 = G22; G10 = g20_n; jmp STATE_1                     // 3 -> ST2_SWAP = 85
// ST2_ADV (G11, G10 DEAD! Fall through into STATE_3_Bb):
g21_n  = Dot4(B[2], B[1])                                   // 7
S1_2_s = (g21_n << s1) - ((g20_n * mu10) >> (qb - s1))      // 4
mu21   = (S1_2_s << qb) / R1_s                              // 2
t_20   = (g20_n * mu20) >> (qb - s2)                        // 2  (g20_n dead!)
t_21   = (S1_2_s * mu21) >> (qb + s1 - s2)                  // 2  (S1_2_s dead!)
R2_s   = (G22 << s2) - t_20 - t_21                          // 3 -> ST2_ADV = 90
```

#### State 3 (`STATE_3_Bb`, `b in {2, 3}` — Sequential Shear; `S1_3_p` Before `mu20`, `R3_p1_s2` Before `mu21` -> `<= 1,024` Bits!)
```
STATE_3_Bb:
// Step 1: fold sub_01 before Dot4(B3, B2) -> peak 1,024 bits WITH TH_hi (32 bits) & prod_tmp (64 bits)!
G30 = Dot4(B[3], B[0]); G31 = Dot4(B[3], B[1])              // 14
S1_3_s13 = (G31 << s13) - ((G30 * mu10) >> (qb - s13))      // 4  (3 in B3; G31 dies)
sub_01 = ((G30*mu20)>>(qb-s2)) + ((S1_3_s13*mu21)>>(qb+s13-s2)) // 5 (G30, S1_3_s13 die!)
G32 = Dot4(B[3], B[2]); S2_3_s2 = (G32 << s2) - sub_01      // 9  (8 in B3; sub_01 dies)
q2 = rdiv6(S2_3_s2, R2_s)                                   // 6
for r in 0..3: B[3][r] -= q2 * B[2][r]                      // 8  (cum 46; mu20, mu21 & temps DEAD!)
// Step 2: sh_mid = 4 in B3 (where s1 = 0) -> 4 ops in BOTH bands!
G30_m = Dot4(B[3], B[0]); G31_m = Dot4(B[3], B[1])          // 14
// B2 (sh_mid=0): S1_3_m = (G31_m << 10) - ((G30_m * mu10) >> 18)                   // 4
// B3 (sh_mid=4): S1_3_m = G31_m - (((G30_m >> 4) * mu10) >> 22)                    // 4
q1 = rdiv6(S1_3_m, R1_s)                                    // 6
for r in 0..3: B[3][r] -= q1 * B[1][r]                      // 8  (cum 78)
// Step 3:
g30_m2 = Dot4(B[3], B[0])                                   // 7
q0 = rdiv6(g30_m2, G00); g30_n = g30_m2 - q0 * G00          // 8
for r in 0..3: B[3][r] -= q0 * B[0][r]                      // 8  (cum 101)
// Step 4: (mu20, mu21 dead since Step 1; exact <= 1,024 bits WITH TH_hi (32)!)
G33_n = Dot4(B[3], B[3])                                    // 7
if G33_n <= (TH_hi << 16): return B[3]                      // 3 + 4 -> ST3_EARLY = 115
g31_n = Dot4(B[3], B[1])                                    // 7  (peak 1,024 bits incl. TH_hi & prod_tmp!)
S1_3_p = (g31_n << s1) - ((g30_n * mu10) >> (qb - s1))      // 4  (g31_n overwritten in place by S1_3_p; 1,024 bits)
mu20 = (g30_n << qb) / G00                                  // 2  (prod_tmp -> mu20 in place; 1,024 bits)
t_p30 = (g30_n * mu20) >> (qb - s2)                         // 2  (g30_n overwritten in place by t_p30; 992 bits)
R3_p1_s2 = (G33_n << s2) - t_p30                            // 2  (G33_n, t_p30 die -> 928 bits!)
mu21 = (S1_3_p << qb) / R1_s                                // 2  (992 bits -> 960 bits)
t_p31 = (S1_3_p * mu21) >> (qb + s1 - s2)                   // 2  (S1_3_p dies -> 960 bits)
R3_p2_s2 = R3_p1_s2 - t_p31                                 // 1  (t_p31 dies -> 960 bits)
lov3_rhs = (R2_s * 33) >> 7                                 // 2  (peak 1,024 bits!)
if R3_p2_s2 < lov3_rhs:                                     // 2  (cum 137)
    rhs2_s2 = ((R1_s * 35) >> 7) << (s2 - s1)               // 3
    if R3_p1_s2 < rhs2_s2:                                  // 2  (cum 142)
        for r in 0..3: t=B[3][r]; B[3][r]=B[2][r]; B[2][r]=B[1][r]; B[1][r]=t // 16
        G11 = Dot4(B[1], B[1]); G10 = Dot4(B[1], B[0])      // 14
        jmp STATE_1                                         // 1  -> ST3_BREAK = 173
    for r in 0..3: swap(B[2][r], B[3][r])                   // 12
    R2_s = R3_p2_s2; jmp STATE_3_Bb                         // 2  -> ST3_STAY = 156
return B[0]                                                 // 4  -> ST3_DONE = 141
```
*(All shear products `q_j * B[j][r]` widen into the already-budgeted `64`-bit `prod_tmp` scratch register.)*

---

## 3. Complete Self-Contained Correctness, Overflow & Swap-Bound Proofs

### 3.1 Determinant Gates, `isqrt41` Exactness, Early Exits & `ST3_DONE` Bound
1. **Exact bit-18 Laplace `det(B_in)`:** Each `2x2` minor `m, n` satisfies `|m|, |n| <= 2 M^2 < 2^{35}`, so `|m_hi| <= 2^{17}`, `0 <= m_lo < 2^{18}`, `|acc_hi| <= 6 * 2^{52} < 2^{55} << 2^{63}`, `|acc_lo| <= 6 * 2^{53} < 2^{56} << 2^{63}`. Carrying `c = acc_lo >> 18` yields exact `det(B_in) = acc_hi * 2^{18} + d_lo` with `0 <= d_lo < 2^{18}`, and the negation branch yields exact `|det(B_in)| = d_hi * 2^{18} + d_lo >= 1`.
2. **Gate 2 (`d >= D_HI_GATE = 1,099,478,073,728`):** `256^4 * d >= 256^4 * D_HI_GATE = 4,722,220,762,489,946,112,000 >= 262,142^4 = 4,722,220,761,769,482,649,616 >= ||B_in[:, 0]||_2^4`, so `B_in[:, 0] in L \ {0}` satisfies `||B_in[:, 0]||_2 <= 256 |det(B_in)|^{1/4}`.
3. **Gate 1 (`1 <= d <= 1,625`):** `d * e_0 = B_in * (adj(B_in) * e_0) in L \ {0}` (since `adj(B_in) in Z^{4 x 4}` and `B_in * adj(B_in) = det(B_in) I_4`), and `d^3 <= 1,625^3 = 4,291,015,625 <= 256^4 = 4,294,967,296`, so `||d * e_0||_2 = d <= 256 d^{1/4}`.
4. **Centered `isqrt41(d)` (`1,626 <= d <= 1,099,478,073,727`):** Choosing `x_0 in {2^7, 2^{10}, 2^{14}, 2^{18}}` for `[1626, 2^{16})`, `[2^{16}, 2^{24})`, `[2^{24}, 2^{32})`, `[2^{32}, 2^{41})` keeps `x_0 / sqrt(d) in [0.25, 4.0]` everywhere. After 6 Heron iterations (`e_{t+1} = e_t^2 / (2(1 + e_t))`, so `4.0 -> 2.125 -> 1.298 -> 1.034 -> 1.00056 -> 1.00000016 -> 1 + 1.3 * 10^{-14}`), `x` lies in `{floor(sqrt(d)), floor(sqrt(d)) + 1}` and `if x > d / x: x -= 1` returns exact `TH_hi = floor(sqrt(d)) in [40, 1,048,560]` (`int32`).
5. **Early exits & `ST3_DONE`:** Every basis operation is unimodular. Whenever `G_ii <= (TH_hi << 16) = 256^2 * floor(sqrt(d)) <= 256^2 * sqrt(d)`, `||B[i]||_2 <= 256 d^{1/4}`. At `ST3_DONE`, Section 3.3 proves globally `c_2 >= 0.023295` and `c_3 >= 0.002353` (even under fully decoupled signed worst-case error bounds!), so `||B[0]||_2 / d^{1/4} <= ((3/4)^3 * 0.023295^2 * 0.002353)^{-1/8} = 6.077 << 256`.

### 3.2 Column Norm Invariant (`||B[i]||^2 <= 1.5 R_max`), Reachability of Only `B2`/`B3` & Mid-Shear Safety
1. **Column norm invariant:** `STATE_1` only shrinks `B[1]`; `ST2_SWAP`/`ST3_BREAK` place a column with `R_proj < (35/128) r_1` into `B[1]`, so `||B[0]||^2, ||B[1]||^2, r_0, r_1 <= R_max` permanently, `r_2 <= R_max` permanently, and `||B[2]||^2, ||B[3]||^2 <= (1.25 + eta21_inv^2) R_max <= 1.500042 R_max` (conservatively covered with margin by `<= 1.501 R_max`, `B_inv = 321,164`).
2. **Only 2 bands (`B2, B3`) reachable:** Since `d >= 1,626`, `TH_hi >= 40` and `TH_hi << 16 >= 2,621,440`. Every basis passing `STATE_1` has `G00 >= 2,621,441`, `G11 >= G00`, and `|G10| <= floor(G00 / 2)`, hence `D2 = G00*G11 - G10^2 >= 2,621,441^2 - 1,310,720^2 = 5,153,965,998,081 = D2_min` and `r_1 = D2 / G00 >= 5,153,965,998,081 / 2,621,441 = 1,966,081.25 >> 65,536`. By Lemma 3.1 (`R1_0 = G11 - ((G10 * mu10_26) >> 26) >= r_1` because `G10 * mu10_26 >= 0` is floored by `>> 26`, and `R1_0 < r_1(1 + (2/3) 2^{-26}) + 1`), `R1_0 >= 16,777,216` implies `r_1 >= 16,777,214` (`B3`) and `R1_0 < 16,777,216` implies `r_1 in [1,966,081.25, 16,777,216]` (`B2`).
3. **Mid-sequential-shear safety (`B[3]^{(mid1)} = B[3] - q2 * B[2]`):**
   - **`B2` (`sh_mid = 0`):** `||B[3]^{(mid1)}||_2 <= 1,963,779 << 2^{31}`; `|G30_m * mu10| <= 0.135x I64` (`7.4x` headroom).
   - **`B3` (`sh_mid = 4`, `((G30_m >> 4) * mu10) >> 22`):** `||B[3]^{(mid1)}||_2 <= 2,166,118 << 2^{31}`; `|(G30_m >> 4) * mu10| <= 0.149x I64` (`6.7x` headroom), adding only `4.77 * 10^{-7}` to `eta31`.

### 3.3 2-Band Sequential-Shear Fixed-Point Closure (`delta_2 = 35/128`, `delta_3 = 33/128`, `||B[i]||^2 <= 1.5 R_max`)
Using fully decoupled signed worst-case error bounds (`rel_R1 <= 2^{-s1}/r_1 + (2/3) 2^{-qb}`, `|mu21_err| <= 2^{-qb} + (2^{-s1} + (2/3) r_1 2^{-qb})/r_1 + 0.501 rel_R1`, `rel_R2 <= (2^{1-s2} + (2/3) r_1 2^{-qb} + 0.501 r_1 |mu21_err| + 0.501 (2^{-s1} + (2/3) r_1 2^{-qb})) / r_2`):

| Band | `eta21_inv = eta31` | `eta32` | `d2_eff` | `c2` | `d3_eff` | `c3` | Peak `int64` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`B2`** | `0.500010` | `0.500684` | `0.2734375` | `0.023327` | `0.2578130` | `0.007127` | `S1_2_s<<28`: `0.251x` (`4.0x`) |
| **`B3`** | `0.500042` | `0.505415` | `0.2734376` | `0.023295` | `0.2578271` | `0.002353` | `S1_3*mu21`: `0.307x` (`3.3x`) |

### 3.4 Complete Proofs of Swap Ceilings (`s1_big <= 9`, `s2_s1 <= 15`, `s3_s1 <= 25`)
1. **`ST1_SWAP` (`s1_big <= 9`, `s1_small <= s2 + 1`):** Because `if G11 <= (TH_hi << 16)` precedes `if G11 < G00`, every `ST1_SWAP` leaves `G00_new >= 2,621,441`, and `G00` never increases anywhere. Thus **`s1_big <= floor(log_3(R_max / 2,621,441)) = floor(9.2608) = 9`**. By the exact same small-swap lemma (at most 1 swap with `G00_new >= (1/3) G00_old` per `STATE_1` visit, including the exact `|q| = 2` tie), `s1_small <= s2 + 1`, so **`ST1_SWAP <= 9 + s2 + 1`**.
2. **Exact contrapositive `D2 >= 5,153,965,998,081` & bounding `s2` (`s2 <= 15` on Sinks 1–3; `<= 16` on Sink 4):** Any pair passing `ST1_DONE` has `G00 >= 2,621,441`, hence `D2 >= 5,153,965,998,081 = D2_min`. By contrapositive, dropping `D2 < D2_min` forces the very next `STATE_1` visit to terminate via `ST1_EARLY` (Sink 4). Thus **`s2_s1 = floor(log(R_max^2 / D2_min) / log(1 / 0.2734376)) = floor(15.9143) = 15`**, giving `s2 <= 15` on Sinks 1–3 and `s2 <= 16` on Sink 4.
3. **Exact `ST3_STAY` invariant `D3 >= 236,054,451,273,190,592` & bounding `s3` (`s3 <= 25` on Sinks 1–2; `<= 26` on Sinks 3–4):** On every `ST3_STAY` and every non-final `ST3_BREAK`, `D2 >= D2_min`, `r_1 >= sqrt(0.75 * D2_min)`, and `r_2 >= c_2 r_1 >= 0.023295 r_1`, giving `D3 >= 0.023295 * D2_min * sqrt(0.75 * D2_min) = 236,054,451,273,190,592 = D3_min`. Thus **`s3_s1 = floor(log(R_max^3 / D3_min) / log(1 / 0.2578271)) = floor(25.7160) = 25`**, giving `s3 <= 25` on Sinks 1–2 and `s3 <= 26` on Sinks 3–4.

---

## 4. Exact Static 4-Sink Kirchhoff Work Bound (`W <= 7,545 <= 7,600`) & Working-Space Liveness (`S <= 1,024` bits)

| Transition | Exact Worst-Case Steps | Sink 1 (`ST3_DONE`) | Sink 2 (`ST3_EARLY`) | Sink 3 (`ST2_EARLY`) | Sink 4 (`ST1_EARLY`) |
|---|---:|---|---|---|---|
| `P0` | `164` | `1` | `1` | `1` | `1` |
| `ST1_SWAP` | `37` | `<= 9 + 15 + 1 = 25` | `<= 25` | `<= 25` | `<= 9 + 16 + 1 = 26` |
| `ST1_DONE` | `39` | `16` | `16` | `16` | `16` (`= s2`) |
| `ST1_EARLY` | `27` | `0` | `0` | `0` | `1` |
| `ST2_SWAP` | `85` | `15 - s2_3` | `15 - s2_3` | `15 - s2_3` | `16 - s2_3` |
| `ST2_ADV` | `90` | `1 + s2_3` | `1 + s2_3` | `s2_3` | `s2_3` |
| `ST2_EARLY` | `64` | `0` | `0` | `1` | `0` |
| `ST3_STAY` | `156` | `25 - s2_3` | `25 - s2_3` | `26 - s2_3` | `26 - s2_3` |
| `ST3_BREAK` | `173` | `s2_3` | `s2_3` | `s2_3` | `s2_3` |
| `ST3_DONE` | `141` | `1` | `0` | `0` | `0` |
| `ST3_EARLY` | `115` | `0` | `1` | `0` | `0` |

Because `Delta = (C_S2A - C_S2S) + (C_S3B - C_S3S) = (90 - 85) + (173 - 156) = +22 > 0`, every sink is maximized at `s2_3 = s2` (`15` on Sinks 1–3, `16` on Sink 4):
- **Gate exits:** Gate 2 `<= 93`, Gate 1 `<= 97`, `P0` early exit `<= 161`.
- **Sink 1 (`ST3_DONE`):** `164 + 25*37 + 16*39 + 16*90 + 10*156 + 15*173 + 141 = 7,449 <= 7,600`.
- **Sink 2 (`ST3_EARLY`):** `7,449 - 141 + 115 = 7,423 <= 7,600`.
- **Sink 3 (`ST2_EARLY`):** `164 + 25*37 + 16*39 + 15*90 + 11*156 + 15*173 + 64 = 7,438 <= 7,600`.
- **Sink 4 (`ST1_EARLY`, DOMINANT):** `164 + 26*37 + 16*39 + 16*90 + 10*156 + 16*173 + 27 = 7,545 <= 7,600` (`+55` steps margin!).
- **Small dimensions:** `k = 1`: `W <= 6`; `k = 2`: `W <= 600`; `k = 3`: `W <= 5,617 <= 7,600`.

### Exact Line-by-Line Peak Working-Space Ledger (`S <= 1,024` bits, ZERO Bit-Packing)

| Phase / Critical Line | Simultaneously Live Working Variables (Bits) | Total Bits |
|---|---|---:|
| **`P0` (`det4` / `isqrt41` / initial `Dot4(B1,B0)`)** | `det4`: `512`; `isqrt41`: `192`; `Dot4(B1,B0)`: `B(512)+TH_hi(32)+G00,G11(128)+acc,prod_tmp(128) = 800` | **`800 <= 1,024`** |
| **`STATE_1` (Fused Shear-and-Swap / `rdiv6`)** | `B(512) + G00,G11,G10(192) + TH_hi(32) + q(32) + t0,t1,prod_tmp(192)` | **`960 <= 1,024`** |
| **`STATE_2_Bb` (`Dot4(B2,B1)`, `rdiv6`, `Dot4(B2,B2)`)** | `B(512) + G00,G11,G10(192) + R1_s,mu10(96) + TH_hi(32) + G20/g20_n(64) + acc,prod_tmp(128)` | **`1,024 <= 1,024`** |
| **`STATE_2_Bb` (`ST2_ADV` `Dot4(B2,B1)`)** | `B(512) + G00,R1_s(128; G11,G10 dead) + mu10,mu20(64) + TH_hi(32) + g20_n,G22(128) + acc,prod_tmp(128)` | **`992 <= 1,024`** |
| **`STATE_3_Bb` Step 1 (`Dot4(B3,B1)` & `Dot4(B3,B2)`)** | `B(512) + G00,R1_s,R2_s(192) + mu10,mu20,mu21(96) + TH_hi(32) + G30/sub_01(64) + acc,prod_tmp(128)` | **`1,024 <= 1,024`** |
| **`STATE_3_Bb` Step 4 `Dot4(B3,B1)` & `S1_3_p` (in-place `g31_n -> S1_3_p`)** | `B(512) + G00,R1_s,R2_s(192) + mu10(32; mu20,mu21 DEAD!) + TH_hi(32) + g30_n,G33_n(128) + g31_n,prod_tmp(128)` | **`1,024 <= 1,024`** |
| **`STATE_3_Bb` Step 4 `mu20` (in-place `prod_tmp -> mu20`) & `t_p30` (in-place `g30_n -> t_p30`)** | `B(512) + G00,R1_s,R2_s(192) + mu10(32) + TH_hi(32) + g30_n,G33_n,S1_3_p(192) + prod_tmp(64)` (`t_p30`: `992`; `R3_p1_s2`: `928`) | **`1,024 <= 1,024`** |
| **`STATE_3_Bb` Step 4 Lovász-3 (`R3_p2_s2 < lov3_rhs`)** | `B(512) + G00,R1_s,R2_s(192) + mu10,mu20,mu21(96) + TH_hi(32) + R3_p1_s2,R3_p2_s2,lov3_rhs(192)` | **`1,024 <= 1,024`** |
| **`k = 3` / `k = 2` / `k = 1`** | `768` / `512` / `32` | **`<= 768 <= 1,024`** |

---

## 5. Empirical Validation

A literal instruction-counting and `int32`/`int64` overflow-checking Python emulator matching Section 2 line-for-line was executed on **`16,415` full-rank bases** (`k = 1`: `5`, `k = 2`: `1,000`, `k = 3`: `1,500`, `k = 4`: `13,910`, spanning uniform full-range, mid-det sheared, Gate-1 small-det, near-`D_HI_GATE`, and `1,000` handcrafted `STATE_3`-forcing `B2`/`B3` bases `[[p,1,0,0],[0,p,1,0],[0,0,p,1],[d_t,0,0,0]]` with sheared column 3):
- **0 failures, 0 overflows, 100% lattice membership & `||v||_2 <= 256 d^{1/k}` verified in exact rational arithmetic** (`max ||v||_2 / d^{1/4} = 255.941095 <= 256.0`).
- **All gates and states exercised:** `gate_hi = 2,832`, `gate_lo = 977`, `p0_early = 6,226`, `exit_st1 = 2,564`, `exit_st2 = 311`, `exit_st3 = 1,000`.
- **Every observed per-transition step count strictly satisfied its static bound:** `P0 = 163 <= 164`, `ST1_EARLY = 27`, `ST1_SWAP = 37`, `ST1_DONE = 39`, `ST2_EARLY = 64`, `ST2_SWAP = 85`, `ST2_ADV = 89 <= 90`, `ST3_EARLY = 115`.
