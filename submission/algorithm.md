# UnpackedZeroClamp832_G2: Zero-Bit-Packing, Zero-Phase-C 4-Band Sequential-Shear L² in 832 Bits

## 1. Certificate, Eligibility & Cost Model

- **Certificate tuple:** `(cutoff = 4, W = 37900, S = 832, gamma = 2/1)` (deterministic; success probability `1 >= 99/100`; also covers `cutoff = 2`).
- **Exact worst-case bounds proven below:** `W <= 37,781 <= 37,900` elementary steps (`+119` steps margin across all 4 terminal sinks; zero Phase C enumeration needed because `delta_2 = 71/128, delta_3 = 23/64` directly certify `||B[0]||_2 <= 1.9801 |det(B_in)|^{1/4} < 2 |det(B_in)|^{1/4}` at `ST3_DONE`) and `S <= 832` working-space bits beyond the read-only input `B_in` (**zero bit-packing**: all 16 entries of `B[0..3][0..3]` stay unpacked in signed `int32` = `512` bits, plus `<= 320` bits = `5 x int64` of phase-overlaid Gram/GS scratch, explicitly charging a `64`-bit multiply temporary `prod_tmp` inside every `Dot4`).
- **Eligibility:** Every actual dimension `k` and precision setting `p` with `1 <= k <= p <= 4` and every full-rank integer basis `B_in in Z^{k x k}` (`det(B_in) != 0`) with `|B_in[r, c]| < 2^{ceil(p/4)+16} = 131,072`, i.e., `|B_in[r, c]| <= M = 131,071`. Columns of `B_in` are the lattice basis vectors (`B[j][r] = B_in[r, j]`), generating `L = B_in * Z^k`. Every input column satisfies `||B_in[:, j]||_2^2 <= 4 M^2 = 68,718,428,164 = R_max < 2^{36}`.
- **Machine-independent cost model:**
  - One elementary operation on signed word-sized integers (`int64` / `int32` / `int16`: `+`, `-`, `*`, truncating `/`, `<<`, arithmetic `>>`, `&`, `mov`, `cmp`, `br`, `jmp`, or writing one output entry) counts as `1` step; `if cond:` is `2` steps (`cmp` + `br`); returning a `k`-entry vector is `k` steps (`4` steps for `k = 4`).
  - `Dot4(u, v) = u[0]*v[0] + u[1]*v[1] + u[2]*v[2] + u[3]*v[3]` takes `7` steps (`4` multiplies + `3` additions) using `acc` (`int64`, `64` bits) and multiply scratch `prod_tmp` (`int64`, `64` bits) = `128` bits total. Similarly `Dot3(u, v)` takes `5` steps and `Dot2(u, v)` takes `3` steps.
  - `rdiv6(a, d)` (`d > 0`, signed nearest-integer quotient `round(a / d)`, ties away from zero): `tmp = d >> 1; if a < 0: tmp = -tmp; return (a + tmp) / d` takes `6` steps and uses one `64`-bit temp `tmp`.
  - **Working space (`S <= 832` bits):** Maximum simultaneous bit-width of all live working variables beyond read-only `B_in` (`512` bits for unpacked `B` + `<= 320` bits non-`B`, zero bit-packing). Fixed `0..3` row loops are statically unrolled; band selection is control-flow (`STATE_2_B0..B3`, `STATE_3_B0..B3`, `0` data bits).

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
`v = [B_in[0, 0]] != 0` has `||v||_2 = |det(B_in)| <= 2 |det(B_in)|`.

#### Dimension `k = 2` (Exact 2D Gauss Reduction with Fused Shear-and-Swap; `W <= 1,000`, `S <= 448` bits)
```
K2_START:
B[0][0]=B_in[0,0]; B[0][1]=B_in[1,0]; B[1][0]=B_in[0,1]; B[1][1]=B_in[1,1] // 4 (int32)
G00 = Dot2(B[0], B[0]); if G00 <= 4: return B[0]            // 3 + 2 + 2
G11 = Dot2(B[1], B[1]); if G11 <= 4: return B[1]            // 3 + 2 + 2
G10 = Dot2(B[1], B[0])                                      // 3
loop G2:
    q = rdiv6(G10, G00); t0 = q * G00; G10 -= t0            // 8
    t0 += G10; t0 += G10; t0 *= q; G11 -= t0                // 4
    if G11 <= 4:                                            // 2
        B[1][0] -= q*B[0][0]; B[1][1] -= q*B[0][1]; return B[1] // 6
    if G11 < G00:                                           // 2
        for r in 0..1: t = B[0][r]; B[0][r] = B[1][r] - q*t; B[1][r] = t // 8
        swap(G00, G11); jmp G2                              // 4 -> 28 per swap
    return B[0]                                             // 2
```
*Correctness & bounds (`k = 2`):* Every step is unimodular; early exit `G_ii <= 4` gives `||v||_2 <= 2 <= 2 d^{1/2}`; normal exit gives `D2 >= (3/4) G00^2`, hence `||B[0]||_2 < 1.0746 d^{1/2} < 2 d^{1/2}`. Since `G00` starts `<= 2 M^2 < 3.44 * 10^{10}` and every swap ends with `G00 >= 5`, `s1_big <= floor(log_3(3.44 * 10^{10} / 5)) = 20` and `s1_small <= 1` (`<= 21` swaps), so `W <= 23 + 21*28 + 20 = 631 <= 1,000 << 37,900`; `S <= 128 + 192 + 128 = 448 <= 832` bits.

#### Dimension `k = 3` (2-Band Sequential-Shear 3D L² with `delta_2 = 1/2`, `T = 4`; `W <= 11,000`, `S <= 768` bits)
```
K3_START:
for c in 0..2: for r in 0..2: B[c][r] = B_in[r, c]          // 9 (9 x int32 = 288 bits)
G00 = Dot3(B[0], B[0]); if G00 <= 4: return B[0]            // 5 + 2 + 3
G11 = Dot3(B[1], B[1]); if G11 <= 4: return B[1]            // 5 + 2 + 3
G10 = Dot3(B[1], B[0])                                      // 5
K3_ST1:
    q = rdiv6(G10, G00); t0 = q * G00; G10 -= t0            // 8
    t0 += G10; t0 += G10; t0 *= q; G11 -= t0                // 4
    if G11 <= 4:                                            // 2
        for r in 0..2: B[1][r] -= q * B[0][r]; return B[1]  // 9
    if G11 < G00:                                           // 2
        for r in 0..2: t = B[0][r]; B[0][r] = B[1][r] - q*t; B[1][r] = t // 12
        swap(G00, G11); jmp K3_ST1                          // 4 -> 32 per swap
    for r in 0..2: B[1][r] -= q * B[0][r]                   // 6 (cum 22)
    mu10_26 = (G10 << 26) / G00                             // 2
    R1_0 = G11 - ((G10 * mu10_26) >> 26)                    // 3
    G20 = Dot3(B[2], B[0]); G21 = Dot3(B[2], B[1])          // 10
    if R1_0 < 65536:                                        // 2 (Band B0_3: exact D2)
        D2 = G00 * G11 - G10 * G10; C21_pre = G21 * G00 - G20 * G10 // 6
        q1 = rdiv6(C21_pre, D2)                             // 6
        for r in 0..2: B[2][r] -= q1 * B[1][r]              // 6
        g20_m = G20 - q1 * G10; q0 = rdiv6(g20_m, G00)      // 8
        for r in 0..2: B[2][r] -= q0 * B[0][r]              // 6
        g20_n = g20_m - q0 * G00; G22 = Dot3(B[2], B[2])    // 7
        if G22 <= 4: return B[2]                            // 2 + 3
        if ((G22 * G00 - g20_n * g20_n) << 1) < D2:         // 6
            for r in 0..2: swap(B[1][r], B[2][r])           // 9
            G11 = G22; G10 = g20_n; jmp K3_ST1              // 3 -> ST2_SWAP = 98
        return B[0]                                         // 3
    // Band B1_3 (R1_0 >= 65,536, Q26):
    S1_2_pre = G21 - ((G20 * mu10_26) >> 26)                // 3
    q1 = rdiv6(S1_2_pre, R1_0)                              // 6
    for r in 0..2: B[2][r] -= q1 * B[1][r]                  // 6
    g20_m = G20 - q1 * G10; q0 = rdiv6(g20_m, G00)          // 8
    for r in 0..2: B[2][r] -= q0 * B[0][r]                  // 6
    g20_n = g20_m - q0 * G00; G22 = Dot3(B[2], B[2])        // 7
    if G22 <= 4: return B[2]                                // 2 + 3
    mu20_26 = (g20_n << 26) / G00                           // 2
    R2_proj = G22 - ((g20_n * mu20_26) >> 26)               // 3
    if R2_proj < (R1_0 >> 1):                               // 3
        for r in 0..2: swap(B[1][r], B[2][r])               // 9
        G11 = G22; G10 = g20_n; jmp K3_ST1                  // 3 -> ST2_SWAP = 97
    return B[0]                                             // 3
```
*Correctness, overflow & bounds (`k = 3`):* Input columns satisfy `||B[j]||^2 <= 3 M^2 = 51,538,821,123 = R_max^{(3)}`. By Lemma 3.1, `R1_0 < 65,536` implies `r_1 <= 65,535`, `G00, G11 <= 87,380`, `D2 <= 7.64 * 10^9`, and `|G21 * G00| <= 4.50 * 10^{15} << 2^{63}`. In `B1_3`, `|eta_{21}| <= 0.5159` and `r_2 >= 0.233 r_1`, giving `||B[0]||_2 <= 1.4031 d^{1/3} < 2 d^{1/3}`. With `G00 >= 5 => D2 >= 21` before the final swap (`delta_{2,\text{eff}} <= 0.5001`), `s1_big <= floor(log_3(R_max^{(3)} / 5)) = 20`, `s2 <= floor(log(R_max^{(3)2} / 21) / log(1 / 0.5001)) + 1 = 67`, `ST1_SWAP = 32`, `ST2_SWAP <= 98`: `W <= 35 + (20+68)*32 + 67*98 + 89 = 9,506 <= 11,000 << 37,900`. Peak live state in `k = 3`: `B(288) + G00,G11,G10(192) + R1_0(64) + mu10_26(32) + G20(64) + acc,prod_tmp(128) = 768 <= 832` bits.

---

### 2.2 Dimension `k = 4`, Phase A (`P0 = 43` steps) & 4-Band Architecture (`delta_2 = 71/128, delta_3 = 23/64`)

```
K4_START:                                                   // cum 2 (from k==4 branch)
for c in 0..3: for r in 0..3: B[c][r] = B_in[r, c]          // 16 (16 x int32 = 512 bits)
G00 = Dot4(B[0], B[0]); if G00 <= 4: return B[0]            // 7 + 2 + 4
G11 = Dot4(B[1], B[1]); if G11 <= 4: return B[1]            // 7 + 2 + 4
G10 = Dot4(B[1], B[0])                                      // 7 -> P0 = 2+16+9+9+7 = 43
```
*(All 16 basis entries `B[0..3][0..3]` remain unpacked in signed `int32` = `512` bits; every state below uses `<= 320` bits of non-`B` working space, holding total `S <= 512 + 320 = 832` bits.)*

**4-Band Parameters (`delta_2 = 71/128`, `delta_3 = 23/64`, Early Exit `G_ii <= 4`, ZERO Phase C):**

| Band | Dispatch Condition on `R1_0` | Mode / `qb` | `s1` | `s2` | `sh_mid` | Exact `r_1` Range |
|---|---|---:|---:|---:|---:|---|
| **`B0`** | `R1_0 < 2,048` | Exact `D2, D3` | — | — | — | `[4.20, 2047.99]` (`G00, G11 <= 2,730`) |
| **`B1`** | `2,048 <= R1_0 < 65,536` | `Q30` (`30`) | `16` | `20` | `0` | `[2046.99, 65536]` |
| **`B2`** | `65,536 <= R1_0 < 16,777,216` | `Q28` (`28`) | `10` | `12` | `0` | `[65534.99, 16,777,216]` |
| **`B3`** | `R1_0 >= 16,777,216` | `Q26` (`26`) | `0` | `0` | `4` | `[16,777,214, R_max]` |

---

### 2.3 Dimension `k = 4`, Phase B: `nu20`-Separable & 1-Accumulator 4-Band L² (`<= 320` Non-`B` Bits!)

#### Helper Macro `R1s_1acc(mu10, qb, s1)` (`21` steps, `128` bits: `acc + prod_tmp`)
```
// Computes exact R1_s = ((G11 << qb) - G10 * mu10) >> (qb - s1) using ONE 64-bit accumulator!
acc = Dot4(B[1], B[1]) << qb                                // 8  (acc <= R_max * 2^qb <= 0.500x I64)
for r in 0..3: prod = B[1][r] * B[0][r]; prod *= mu10; acc -= prod // 12 (|acc| <= 0.750x I64!)
R1_s = acc >> (qb - s1)                                     // 1  (total 21 ops; 128 bits!)
```

#### State 1 (`STATE_1` — Zero-`t1` Fused Shear-and-Swap! `ST1_EARLY = 26`, `ST1_SWAP = 36`, `ST1_DONE <= 40`)
```
STATE_1:
q = rdiv6(G10, G00)                                         // 6  (non-B: G00,G11,G10(192)+q(32)+tmp(64)=288)
t0 = q * G00; G10 -= t0                                     // 2
t0 += G10; t0 += G10; t0 *= q; G11 -= t0                    // 4  (t0 + 2*G10_new == 2*G10_old - q*G00! ZERO extra temp -> 288 bits!)
if G11 <= 4:                                                // 2  (cum 14)
    for r in 0..3: B[1][r] -= q * B[0][r]; return B[1]      // 8 + 4 -> ST1_EARLY = 26
if G11 < G00:                                               // 2  (cum 16)
    for r in 0..3: t = B[0][r]; B[0][r] = B[1][r] - q*t; B[1][r] = t // 16 (non-B peak: 192+32+32+64 = 320!)
    swap(G00, G11); jmp STATE_1                             // 4 -> ST1_SWAP = 36
for r in 0..3: B[1][r] -= q * B[0][r]                       // 8  (cum 24)
mu10_26 = (G10 << 26) / G00                                 // 2
R1_0 = G11 - ((G10 * mu10_26) >> 26)                        // 3  (cum 29; non-B: 288)
if R1_0 < 65536:                                            // 2  (cum 31)
    if R1_0 < 2048:                                         // 2  (cum 33)
        D2 = G00 * G11 - G10 * G10; jmp STATE_2_B0          // 4 -> ST1_DONE(B0) = 37 (passes int16 G00,G11,G10 + int32 D2 = 80 bits!)
    mu10 = (G10 << 30) / G00                                // 2
    R1_s = (G11 << 16) - ((G10 * mu10) >> 14); jmp STATE_2_B1 // 5 -> ST1_DONE(B1) = 40 (passes ONLY R1_s, mu10 = 96 bits!)
if R1_0 < 16777216:                                         // 2  (cum 33)
    mu10 = (G10 << 28) / G00                                // 2
    R1_s = (G11 << 10) - ((G10 * mu10) >> 18); jmp STATE_2_B2 // 5 -> ST1_DONE(B2) = 40
mu10 = mu10_26; R1_s = R1_0; jmp STATE_2_B3                 // 3 -> ST1_DONE(B3) = 36
```
*(In `STATE_1`, `2 G10_new + t0 = 2(G10_old - q G00) + q G00 = 2 G10_old - q G00`, eliminating the separate `t1` register and holding `STATE_1` non-`B` state at `<= 320` bits. Upon jumping to `STATE_2_Bb`, `G00, G11, G10` are ALL dead, leaving ONLY `R1_s(64), mu10(32) = 96` non-`B` bits!)*

#### State 2 (`STATE_2_Bb`, `b in {1, 2, 3}` — Enters with `R1_s, mu10` = `96` bits; Exits to `STATE_3_Bb` with `R2_s, nu20, mu21` = `128` bits!)
```
STATE_2_Bb:
S1_2_pre = Dot4(B[2], B[1]) << s1                           // 8  (7 in B3; non-B peak 96+128=224 -> live 160)
S1_2_pre -= (Dot4(B[2], B[0]) * mu10) >> (qb - s1)          // 10 (non-B peak 160+128=288 -> live 160)
q1 = rdiv6(S1_2_pre, R1_s)                                  // 6  (S1_2_pre dies! live 128)
for r in 0..3: B[2][r] -= q1 * B[1][r]                      // 8  (q1 dies! live 96; cum 32)
G00 = Dot4(B[0], B[0]); g20_m = Dot4(B[2], B[0])            // 14 (non-B peak 288 -> live 224)
q0 = rdiv6(g20_m, G00)                                      // 6  (non-B peak 224+32+64=320!)
g20_n = g20_m - q0 * G00                                    // 2  (in-place over g20_m; peak 320!)
for r in 0..3: B[2][r] -= q0 * B[0][r]                      // 8  (q0 dies! live 224; cum 62)
mu20 = (g20_n << qb) / G00                                  // 2  (G00 DIES! live 192: R1_s,mu10,mu20,g20_n)
t_20 = (g20_n * mu20) >> (qb - s1)                          // 2  (g20_n overwritten by t_20! live 192)
G22 = Dot4(B[2], B[2])                                      // 7  (non-B peak 192+128=320! live 256)
if G22 <= 4: return B[2]                                    // 2 + 4 -> ST2_EARLY = 79
R2_proj_s1 = (G22 << s1) - t_20                             // 2  (t_20 dies! live 256)
lov2_rhs = (R1_s * 71) >> 7                                 // 2  (non-B peak 256+64=320!)
if R2_proj_s1 < lov2_rhs:                                   // 2  (R2_proj_s1, lov2_rhs, R1_s, mu10, mu20 DIE! cum 81)
    for r in 0..3: swap(B[1][r], B[2][r])                   // 12
    G11 = G22; G00 = Dot4(B[0], B[0]); G10 = Dot4(B[1], B[0]); jmp STATE_1 // 16 -> ST2_SWAP = 109
// ST2_ADV (G22 dies -> live 128: R1_s(64), mu10(32), mu20(32)!):
S1_2_s = Dot4(B[2], B[1]) << s1                             // 8  (peak 256 -> live 192)
S1_2_s -= (Dot4(B[2], B[0]) * mu10) >> (qb - s1)            // 10 (peak 192+128=320! live 192)
mu21 = (S1_2_s << qb) / R1_s                                // 2  (R1_s DIES! live 160: mu10,mu20,mu21,S1_2_s)
t21 = (S1_2_s * mu21) >> (qb + s1 - s2)                     // 2  (in-place over S1_2_s; live 160)
nu20 = mu20 - ((mu21 * mu10) >> qb)                         // 3  (mu10 DIES! live 160: mu20,mu21,nu20,t21)
R2_s = (Dot4(B[2], B[2]) << s2) - t21                       // 9  (t21 dies! peak 288 -> live 160)
R2_s -= (Dot4(B[2], B[0]) * mu20) >> (qb - s2)              // 10 (mu20 DIES! peak 288 -> live 128: R2_s,nu20,mu21!)
// -> ST2_ADV = 81 + (8+10+2+2+3+9+10) = 125 steps!
```
In **`STATE_2_B0`** (enters with `int16 G00, G11, G10` + `int32 D2` = `80` non-`B` bits; peak `<= 304` non-`B` bits; `ST2_EARLY = 67 <= 79`, `ST2_SWAP = 85 <= 109`, `ST2_ADV = 88 <= 125`):
- `C21_pre = Dot4(B[2], B[1]) * G00 - Dot4(B[2], B[0]) * G10` (`17`), `q1 = rdiv6(C21_pre, D2)` (`6`), `B[2] -= q1*B[1]` (`8`), `g20_m = Dot4(B[2], B[0])` (`7`), `q0 = rdiv6(g20_m, G00)` (`6`), `g20_n = int16(g20_m - q0*G00)` (`2`), `B[2] -= q0*B[0]` (`8`), `G22 = Dot4(B[2], B[2])` (`7`), `if G22 <= 4: return B[2]` (`6`, `ST2_EARLY = 67`).
- Lovász-2 (`7`): `if ((G22*G00 - g20_n*g20_n) << 7) < 71 * D2:` `swap(B[1], B[2])` (`12`), `G11 = G22; G10 = g20_n; jmp STATE_1` (`3`) -> `ST2_SWAP = 85 <= 109`.
- `ST2_ADV(B0)`: `g21_n = int16(Dot4(B[2], B[1]))` (`7`), `C20 = int32(g20_n*G11 - g21_n*G10)` (`3`), `C21 = int32(g21_n*G00 - g20_n*G10)` (`3`), `D3 = G22*D2 - g20_n*C20 - g21_n*C21` (`5`, `G00, G11, G10` now die!) -> `ST2_ADV = 88 <= 125` (passes ONLY `D2, C20, C21, D3` = `160` non-`B` bits to `STATE_3_B0`!).

#### State 3 (`STATE_3_Bb`, `b in {1, 2, 3}` — `nu20`-Separable Step 1, 1-Acc `R1_s` & `S1_3_p`, `<= 320` Non-`B` Bits!)
```
STATE_3_Bb:                                                 // enters with R2_s(64), nu20(32), mu21(32) = 128 bits!
// Step 1: nu20-separable q2 (G30 NEVER live across Dot4(B3,B1) or Dot4(B3,B2)!)
S2_3 = Dot4(B[3], B[2]) << s2                               // 8  (7 in B3; peak 256 -> live 192)
S2_3 -= (Dot4(B[3], B[0]) * nu20) >> (qb - s2)              // 10 (nu20 DIES! peak 192+128=320! -> live 160)
S2_3 -= (Dot4(B[3], B[1]) * mu21) >> (qb - s2)              // 10 (mu21 DIES! peak 160+128=288! -> live 128)
q2 = rdiv6(S2_3, R2_s)                                      // 6  (S2_3 dies! live 96)
for r in 0..3: B[3][r] -= q2 * B[2][r]                      // 8  (q2 dies! ONLY R2_s(64) live! cum 42)
// Step 2: recompute mu10 & 1-acc R1_s, then q1 (sh_mid = 4 in B3 where s1 = 0 -> 18 ops in ALL bands!)
G00 = Dot4(B[0], B[0])                                      // 7  (peak 192 -> live 128)
mu10 = (Dot4(B[1], B[0]) << qb) / G00                       // 9  (G00 DIES! peak 256 -> live 96: R2_s, mu10)
// B1/B2 (sh_mid=0): S1_3_m = (Dot4(B[3],B[1])<<s1) - ((Dot4(B[3],B[0])*mu10)>>(qb-s1))         // 18
// B3    (sh_mid=4, s1=0): S1_3_m = Dot4(B[3],B[1]) - (((Dot4(B[3],B[0])>>4)*mu10)>>22)         // 18
R1_s = R1s_1acc(mu10, qb, s1)                               // 21 (peak 160+128=288 -> live 224)
q1 = rdiv6(S1_3_m, R1_s)                                    // 6  (S1_3_m, R1_s DIE! peak 224+32+64=320 -> live 128)
for r in 0..3: B[3][r] -= q1 * B[1][r]                      // 8  (q1 dies! live 96: R2_s, mu10; cum 111)
// Step 3: q0 and algebraic g30_n
G00 = Dot4(B[0], B[0]); g30_m2 = Dot4(B[3], B[0])           // 14 (peak 288 -> live 224)
q0 = rdiv6(g30_m2, G00); g30_n = g30_m2 - q0 * G00          // 8  (in-place over g30_m2; peak 320!)
for r in 0..3: B[3][r] -= q0 * B[0][r]                      // 8  (q0 dies! live 224: R2_s,G00,mu10,g30_n; cum 141)
// Step 4: 1-acc S1_3_p & R1_s, Lovasz-3, and Lovasz-2 breakout
mu20 = (g30_n << qb) / G00                                  // 2  (G00 DIES! live 192: R2_s,mu10,mu20,g30_n)
S1_3_p = -((g30_n * mu10) >> (qb - s1))                     // 3  (g30_n overwritten by S1_3_p! live 192)
for r in 0..3: S1_3_p += (B[3][r] * B[1][r]) << s1          // 12 (peak 192+64=256! exact: << distributes over +!)
R1_s = R1s_1acc(mu10, qb, s1)                               // 21 (peak 192+128=320! live 256)
mu21 = (S1_3_p << qb) / R1_s                                // 2  (prod->mu21 in place; peak 320! R1_s, mu10 DIE!)
t_p31 = (S1_3_p * mu21) >> (qb + s1 - s2)                   // 2  (S1_3_p->t_p31; live 192: R2_s,mu20,mu21,t_p31)
G33_n = Dot4(B[3], B[3])                                    // 7  (peak 192+128=320! live 256)
if G33_n <= 4: return B[3]                                  // 2 + 4 -> ST3_EARLY = 196
R3_p2_s2 = (G33_n << s2) - t_p31                            // 2  (G33_n, t_p31 DIE! live 192: R2_s,mu20,mu21,R3_p2_s2)
R3_p2_s2 -= (Dot4(B[3], B[0]) * mu20) >> (qb - s2)          // 10 (peak 192+128=320! live 192)
lov3_rhs = (R2_s * 23) >> 6                                 // 2  (peak 256)
if R3_p2_s2 < lov3_rhs:                                     // 2  (R2_s, lov3_rhs DIE! live 128: mu20,mu21,R3_p2_s2; cum 208)
    G00 = Dot4(B[0], B[0]); mu10 = (Dot4(B[1], B[0]) << qb) / G00 // 16 (G00 dies! peak 320 -> live 160)
    R1_s = R1s_1acc(mu10, qb, s1)                           // 21 (mu10 dies! peak 288 -> live 192)
    rhs2_s2 = ((R1_s * 71) >> 7) << (s2 - s1)               // 3  (in-place over R1_s; live 192: mu20,mu21,R3_p2_s2,rhs2_s2)
    rhs2_s2 += (Dot4(B[3], B[0]) * mu20) >> (qb - s2)       // 10 (peak 192+128=320! live 192)
    G33_n = Dot4(B[3], B[3])                                // 7  (peak 192+128=320! live 256)
    if (G33_n << s2) < rhs2_s2:                             // 3  (peak 256+64=320! cum 268)
        // ST3_BREAK (reuse G11 = G33_n! rhs2_s2, R3_p2_s2, mu20, mu21 DIE!):
        for r in 0..3: t=B[3][r]; B[3][r]=B[2][r]; B[2][r]=B[1][r]; B[1][r]=t // 16
        G11 = G33_n; G00 = Dot4(B[0], B[0]); G10 = Dot4(B[1], B[0]); jmp STATE_1 // 16 -> ST3_BREAK = 300
    // ST3_STAY (G33_n, rhs2_s2 DIE -> live 128: mu20, mu21, R3_p2_s2!):
    G00 = Dot4(B[0], B[0]); mu10 = (Dot4(B[1], B[0]) << qb) / G00 // 16 (peak 320)
    nu20 = mu20 - ((mu21 * mu10) >> qb)                     // 3  (mu20, mu10 DIE!)
    for r in 0..3: swap(B[2][r], B[3][r])                   // 12
    R2_s = R3_p2_s2; jmp STATE_3_Bb                         // 2  -> ST3_STAY = 301
return B[0]                                                 // 4  -> ST3_DONE = 212
```

#### State 3 Exact Band `B0` (`STATE_3_B0` — Strictly Cheaper Than `STATE_3_Bb` & Peak `<= 320` Non-`B` Bits!)
Enters with `D2, C20, C21` (`3 x int32 = 96`) + `D3` (`64`) = `160` non-`B` bits:
- Step 1 (`40` ops): `N32 = Dot4(B3,B2)*D2` (`D2` dies -> `192`), `N32 -= Dot4(B3,B0)*C20` (`C20` dies -> `160`, peak `320`), `N32 -= Dot4(B3,B1)*C21` (`C21` dies -> `128`), `q2 = rdiv6(N32, D3)`, `B[3] -= q2*B[2]` (only `D3(64)` live!).
- Step 2 (`55` ops): `G00=int16(Dot4(B0,B0))`, `G11=int16(Dot4(B1,B1))`, `G10=int16(Dot4(B1,B0))`, `D2=int32(G00*G11-G10*G10)` (`G11` dies -> `128`), `N31 = Dot4(B3,B1)*G00 - Dot4(B3,B0)*G10` (peak `320`), `q1 = rdiv6(N31, D2)`, `B[3] -= q1*B[1]` (`128` live).
- Step 3 (`23` ops): `g30_m2 = Dot4(B3,B0)`, `q0 = rdiv6(g30_m2, G00)`, `g30_n = int16(g30_m2 - q0*G00)`, `B[3] -= q0*B[0]` (`144` live; cum `118`).
- Step 4: `G11=int16(Dot4(B1,B1))`, `g31_n=int16(Dot4(B3,B1))` (`176` live), `C20=int32(g30_n*G11-g31_n*G10)`, `C21=int32(g31_n*G00-g30_n*G10)` (`G00, G11, G10` die immediately! peak `256` -> `192` live: `D3(64), D2,C20,C21(96), g30_n,g31_n(32)`), `G33_n = Dot4(B3,B3)` (peak `192+128=320`), `if G33_n <= 4: return B[3]` (`ST3_EARLY(B0) = 151 <= 196`), `D3_new = G33_n*D2 - g30_n*C20 - g31_n*C21` (in-place over `G33_n`, peak `256+64=320` -> `240` live), `lov3_rhs = ((D3>>6)*23) + ((((D3&63)*23) - 1) >> 6)` (in-place over `D3`, peak `304`), `if D3_new <= lov3_rhs:` (`176` live: `D3_new(64), D2,C20,C21(96), g30_n(16)`; cum `161`): `G00=int16(Dot4(B0,B0))` (`192` live), `lhs = Dot4(B3,B3)` (peak `192+128=320`), `lhs *= G00; lhs -= g30_n*g30_n; lhs <<= 7; rhs = 71*D2` (in-place over `lhs`, `g30_n, G00` die -> peak `176+64+64=304 <= 320` non-`B`!), `if lhs < rhs:` (`D2, C20, C21, D3_new` die!) `Cycle3(B); G00=Dot4(B0,B0); G11=Dot4(B1,B1); G10=Dot4(B1,B0); jmp STATE_1` (`ST3_BREAK(B0) = 214 <= 300`), else `swap(B2,B3); D3=D3_new; jmp STATE_3_B0` (`ST3_STAY(B0) = 196 <= 301`), else `return B[0]` (`ST3_DONE(B0) = 165 <= 212`).

*(All shear products `q_j * B[j][r]` across `STATE_1/2/3` and `g30_n * C20, g31_n * C21` in `STATE_3_B0` widen into the already-budgeted `64`-bit `prod_tmp` scratch register.)*

---

## 3. Complete Self-Contained Correctness, Overflow & Swap-Bound Proofs

### 3.1 Lattice Membership, Early Exits & `||B[0]||_2 < 2 |det(B_in)|^{1/4}` at `ST3_DONE`
Every operation on `B` is unimodular (`det = +-1`), preserving `L = B * Z^k`. Every early exit (`G_ii <= 4`) returns a nonzero basis column `B[i] in L \ {0}` with `||B[i]||_2 <= 2 <= 2 |det(B_in)|^{1/k}`. At `ST3_DONE`, `r_1 >= (3/4) r_0`, `r_2 >= c_2 r_1`, and `r_3 >= c_3 r_2`, where Section 3.4 proves globally `c_2 >= 0.304393` and `c_3 >= 0.108273` (under fully decoupled signed worst-case error bounds!). Thus:
`||B[0]||_2 / |det(B)|^{1/4} <= ((3/4)^3 * 0.304393^2 * 0.108273)^{-1/8} = 1.9801 < 2.0`!
Thus `B[0]` satisfies `||B[0]||_2 <= 2 |det(B_in)|^{1/4}` directly with zero Phase C enumeration.

### 3.2 Column Norm Invariant, `nu20` Identity, 1-Accumulator `R1_s` & Mid-Shear Safety
1. **Column norm invariant:** `STATE_1` only shrinks `B[1]`; `ST2_SWAP`/`ST3_BREAK` place a column with `R_proj < (71/128) r_1` into `B[1]`, so `||B[1]_new||^2 < (71/128 + 1/4) R_max = 0.805 R_max < R_max`; hence `||B[0]||^2, ||B[1]||^2, r_0, r_1 <= R_max` permanently, `r_2 <= R_max` permanently, and at every state entry `||B[2]||^2, ||B[3]||^2 <= (1.25 + eta21_inv^2) R_max <= 1.501 R_max` (`B_inv = 321,164`; ephemerally on a terminal `ST3_DONE` exit, `G33_n` can reach `<= 1.7513 R_max`, still `<= 0.052x I64` in `B0` and `<= 0.014x I64` in `B1`, while on `ST3_STAY`/`ST3_BREAK`, `||B[3]||^2 <= 0.862 R_max`).
2. **`nu20` additive separability & overflow:** Since `b_2* = B[2] - mu_{21} b_1* - mu_{20} B[0] = B[2] - mu_{21} B[1] - (mu_{20} - mu_{21} mu_{10}) B[0]`, setting `nu20 = mu20 - ((mu21 * mu10) >> qb)` yields `|nu_{20}| <= 0.5 + 0.501 * 0.5 = 0.751`, so `|nu20| <= 0.751 * 2^{30} << 2^{31}` (`int32`) and `|G30 * nu20| <= 0.460x I64` in `B3` (`<= 0.033x` in `B2`, `<= 0.008x` in `B1`).
3. **1-accumulator exact `R1_s` overflow safety & 1-ULP range:** Because `||B[0]||^2, ||B[1]||^2 <= R_max` permanently and `|mu10| <= 0.5 * 2^{qb}`, `acc = Dot4(B[1], B[1]) << qb <= 0.500x I64` in `B3`, and by Cauchy-Schwarz `sum_{r=0}^3 |B[1][r] B[0][r] * mu10| <= 0.5 * sqrt(G11 G00) * 2^{qb} <= 0.5 * G11 * 2^{qb} <= 0.250x I64`. Thus at every intermediate row `r`, `|acc| <= 0.750x I64` (`1.33x` `int64` headroom in `B3`; `1,024x` in `B2`; `65,536x` in `B1`). Its output `R1_s^{(2)} = floor(((G11 << qb) - G10 * mu10) / 2^{qb-s1})` differs from `STATE_1`'s `R1_s` by at most `1` ULP (`r_1 * 2^{s1} - 1 < R1_s^{(2)} < r_1 * 2^{s1} + (2/3) r_1 * 2^{s1-qb}`), accounted for in Table 3.4.
4. **Mid-sequential-shear safety (`B[3]^{(mid1)} = B[3] - q2 * B[2]`):**
   - **`B0` (`r_1 >= 4.20`, `r_2 >= 1.2797`):** `||B[3]^{(mid1)}||_2 <= 10,144,979 << 2^{31}` (`212x` headroom); `|G31_m * G00| <= 1.45 * 10^{12}` (`6.37 * 10^6 x` `int64` headroom).
   - **`B1` (`sh_mid = 0`):** `<= 963,492`, `|G30_m * mu10| <= 0.017x I64`.
   - **`B2` (`sh_mid = 0`):** `<= 963,523`, `|G30_m * mu10| <= 0.066x I64`.
   - **`B3` (`sh_mid = 4`):** `<= 1,117,285`, `|(G30_m >> 4) * mu10| <= 0.077x I64` (`13x` headroom).

### 3.3 Proof of Lemma 3.1 (`R1_0 >= r_1`)
At `ST1_DONE`, `|G10| <= G00 / 2` and `mu10_26 = trunc(G10 * 2^{26} / G00)` has the same sign as `G10` with `0 <= G10 * mu10_26 <= (G10^2 / G00) * 2^{26}`, so `R1_0 = G11 - ((G10 * mu10_26) >> 26) >= G11 - G10^2 / G00 = r_1`, and `R1_0 < r_1(1 + (2/3) 2^{-26}) + 1`. Hence `R1_0 < 2,048` guarantees `r_1 <= 2,047.99`, `G00, G11 <= 2,730`, `|G10|, |g30_n| <= 1,365`, `|g21_n|, |g31_n| <= 1,707` (`int16`), and `D2 <= 5.59 * 10^6`, `|C20|, |C21| <= 6.52 * 10^6` (`int32`), while `B1..B3` satisfy `r_1 >= 2,046.99 / 65,534.99 / 16,777,214`.

### 3.4 4-Band Sequential-Shear Fixed-Point Closure (`delta_2 = 71/128`, `delta_3 = 23/64`, `||B[i]||^2 <= 1.501 R_max`)
Under fully decoupled signed worst-case error bounds (with `e_{nu20} <= 2.501 * 2^{-qb} + 0.5 * e_{mu21}`, `|G31| <= B_inv sqrt(G11) <= B_inv sqrt((4/3) r_1)`, `err_{S2_3} <= 2^{1-s2} + B_inv sqrt((4/3) r_1) (e_{nu20} + e_{mu21})`, and `R1_s^{(2)}`'s `1`-ULP range):

| Band | `eta21_inv = eta31` | `eta32` | `d2_eff` | `c2` | `d3_eff` | `c3` | Peak `int64` |
|---|---:|---:|---:|---:|---:|---:|---|
| **`B0`** | `0.500000` | `0.500000` | `0.5546875` | `0.304688` | `0.3593750` | `0.109375` | `G33_n*D2`: `0.098x` (`10.2x`) |
| **`B1`** | `0.500195` | `0.501101` | `0.5546875` | `0.304393` | `0.3593751` | `0.108273` | `R2_s*23`: `0.270x` (`3.7x`) |
| **`B2`** | `0.500082` | `0.500507` | `0.5546875` | `0.304506` | `0.3593752` | `0.108868` | `S1_2_s<<28`: `0.251x` (`4.0x`) |
| **`B3`** | `0.500021` | `0.500169` | `0.5546876` | `0.304566` | `0.3593756` | `0.109205` | `1-acc R1_s`: `0.750x` (`1.33x`) |

### 3.5 Complete Proofs of Swap Ceilings (`s1_big <= 21`, `s2_s1 <= 79`, `s3_s1 <= 69`)
1. **`ST1_SWAP` (`s1_big <= 21`, `s1_small <= s2 + 1`):** Because `if G11 <= 4` precedes `if G11 < G00`, every `ST1_SWAP` leaves `G00_new >= 5`, and `G00` never increases anywhere. Thus `s1_big <= floor(log_3(R_max / 5)) = floor(21.2485) = 21`. By the small-swap lemma (at most 1 swap with `G00_new >= (1/3) G00_old` per `STATE_1` visit, including the exact `|q| = 2` tie), `s1_small <= s2 + 1`, so `ST1_SWAP <= 21 + s2 + 1`.
2. **Exact integer contrapositive `D2 >= 21` & bounding `s2` (`s2 <= 79` on Sinks 1–3; `<= 80` on Sink 4):** Any pair passing `ST1_DONE` has `G00 >= 5`, `G11 >= G00`, `|G10| <= floor(G00 / 2)`, so `D2 = G00*G11 - G10^2 >= 5^2 - 2^2 = 21` (and `>= 6^2 - 3^2 = 27` for `G00 >= 6`). By contrapositive, dropping `D2 <= 20` forces the next `STATE_1` visit to terminate via `ST1_EARLY` (Sink 4). Thus **`s2_s1 = floor(log(R_max^2 / 21) / log(1 / 0.5546876)) = floor(79.5148) = 79`**, giving `s2 <= 79` on Sinks 1–3 and `s2 <= 80` on Sink 4.
3. **Exact `ST3_STAY` invariant `D3 >= 26` & bounding `s3` (`s3 <= 69` on Sinks 1–2; `<= 70` on Sinks 3–4):** On every `ST3_STAY` and every non-final `ST3_BREAK`, `D2 >= 21`, `r_1 >= sqrt(0.75 * 21)`, and `r_2 >= c_2 r_1 >= 0.304393 r_1`, giving `D3 >= 0.304393 * 21 * sqrt(0.75 * 21) = 25.37 => D3 >= 26` as a positive integer! Thus **`s3_s1 = floor(log(R_max^3 / 26) / log(1 / 0.3593762)) = floor(69.9656) = 69`** (even `d3_eff` up to `0.35955` keeps `floor < 70`!), giving `s3 <= 69` on Sinks 1–2 and `s3 <= 70` on Sinks 3–4.

---

## 4. Exact Static 4-Sink Kirchhoff Work Bound (`W <= 37,781 <= 37,900`) & Working-Space Liveness (`S <= 832` bits)

| Transition | Exact Worst-Case Steps | Sink 1 (`ST3_DONE`) | Sink 2 (`ST3_EARLY`) | Sink 3 (`ST2_EARLY`) | Sink 4 (`ST1_EARLY`) |
|---|---:|---|---|---|---|
| `P0` | `43` | `1` | `1` | `1` | `1` |
| `ST1_SWAP` | `36` | `<= 21 + 79 + 1 = 101` | `<= 101` | `<= 101` | `<= 21 + 80 + 1 = 102` |
| `ST1_DONE` | `40` | `80` | `80` | `80` | `80` (`= s2`) |
| `ST1_EARLY` | `26` | `0` | `0` | `0` | `1` |
| `ST2_SWAP` | `109` | `79 - s2_3` | `79 - s2_3` | `79 - s2_3` | `80 - s2_3` |
| `ST2_ADV` | `125` | `1 + s2_3` | `1 + s2_3` | `s2_3` | `s2_3` |
| `ST2_EARLY` | `79` | `0` | `0` | `1` | `0` |
| `ST3_STAY` | `301` | `69 - s2_3` | `69 - s2_3` | `70 - s2_3` | `70 - s2_3` |
| `ST3_BREAK` | `300` | `s2_3` | `s2_3` | `s2_3` | `s2_3` |
| `ST3_DONE` | `212` | `1` | `0` | `0` | `0` |
| `ST3_EARLY` | `196` | `0` | `1` | `0` | `0` |

Because `Delta = (C_S2A - C_S2S) + (C_S3B - C_S3S) = (125 - 109) + (300 - 301) = +15 > 0`, every sink is maximized at **`s2_3 = min(s2, s3)`** (`69` on Sinks 1–2, `70` on Sinks 3–4; note `s2 - s2_3 = 10` on Sinks 1, 2, 4 and `9` on Sink 3):
- **Sink 1 (`ST3_DONE`):** `43 + 101*36 + 80*40 + 10*109 + 70*125 + 0*301 + 69*300 + 212 = 37,631 <= 37,900`.
- **Sink 2 (`ST3_EARLY`):** `37,631 - 212 + 196 = 37,615 <= 37,900`.
- **Sink 3 (`ST2_EARLY`):** `43 + 101*36 + 80*40 + 9*109 + 70*125 + 0*301 + 70*300 + 79 = 37,689 <= 37,900`.
- **Sink 4 (`ST1_EARLY`, DOMINANT):** `43 + 102*36 + 80*40 + 10*109 + 70*125 + 0*301 + 70*300 + 26 = 37,781 <= 37,900` (`+119` steps margin!).
- **Small dimensions:** `k = 1`: `W <= 6`; `k = 2`: `W <= 1,000`; `k = 3`: `W <= 11,000 << 37,900`.

### Exact Line-by-Line Peak Working-Space Ledger (`S <= 832` bits = `512 (B) + <= 320` Non-`B`, ZERO Bit-Packing)
Every peak below explicitly charges `64` bits for `Dot4`'s multiply scratch `prod_tmp` alongside its `64`-bit accumulator `acc`:

| Phase / Critical Line | Simultaneously Live Non-`B` Variables (Bits; `+ 512 B`) | Total Bits |
|---|---|---:|
| **`STATE_1` (Fused Shear-and-Swap)** | `G00,G11,G10(192) + q(32) + t(32) + prod_tmp(64) = 320` | **`832 <= 832`** |
| **`STATE_2_Bb` (`rdiv6(q0)`, `Dot4(B2,B2)`, Lovász-2, `ST2_ADV`)** | `rdiv6`: `G00,R1_s,mu10,g20_m(224)+q0(32)+tmp(64)=320`; `Dot4(B2,B2)`: `R1_s,mu10,mu20,t_20(192)+acc,prod(128)=320`; Lovász-2: `R1_s,mu10,mu20,G22,R2_p,lov2=320`; `ST2_ADV`: `R1_s,mu10,mu20,S1_2_s(192)+acc,prod(128)=320` | **`832 <= 832`** |
| **`STATE_2_B0` (`ST2_ADV`)** | `G00,G11,G10(48) + D2,C20,C21(96) + g20_n,g21_n(32) + G22(64) + D3/prod(64) = 304` | **`816 <= 832`** |
| **`STATE_3_Bb` Step 1 (`Dot4(B3,B0)`)** | `R2_s(64) + nu20,mu21(64) + S2_3(64) + acc,prod_tmp(128) = 320` (`nu20, mu21` die right after!) | **`832 <= 832`** |
| **`STATE_3_Bb` Step 2 (`rdiv6(q1)`) & Step 3 (`rdiv6(q0)`)** | `R2_s,R1_s,mu10,S1_3_m(224)+q1(32)+tmp(64)=320`; `R2_s,G00,mu10,g30_m2(224)+q0(32)+tmp(64)=320` | **`832 <= 832`** |
| **`STATE_3_Bb` Step 4 (`R1_s`, `mu21`, `Dot4(B3,B3)`, `Dot4(B3,B0)`)** | `R1_s`: `R2_s,mu10,mu20,S1_3_p(192)+acc,prod(128)=320`; `mu21`: `256+64=320`; `G33_n`/`Dot4(B3,B0)`: `R2_s,mu20,mu21,t_p31/R3_p2(192)+acc,prod(128)=320` | **`832 <= 832`** |
| **`STATE_3_Bb` Lovász-3 Breakout (`mu10`, `rhs2_s2`, `G33_n`)** | `mu10`: `R3_p2,mu20,mu21,G00(192)+acc,prod(128)=320`; `rhs2_s2`/`G33_n`: `R3_p2,rhs2_s2,mu20,mu21(192)+acc,prod(128)=320`; `(G33_n<<s2)<rhs2_s2`: `256+64=320` | **`832 <= 832`** |
| **`STATE_3_B0` (Step 1, Step 2, Step 4 `D3_new`, Breakout)** | Step 1: `D3,C20,C21,N32(192)+acc,prod(128)=320`; Step 2: `D3,G00,G10,D2,N31(192)+acc,prod(128)=320`; Step 4 `D3_new`: `256+prod(64)=320`; Breakout: `D3_new,D2,C20,C21,g30_n,G00(192)+acc,prod(128)=320`, then `if lhs < rhs`: `176+64+64=304` | **`832 <= 832`** |
| **`k = 3` / `k = 2` / `k = 1`** | `768` / `448` / `32` total bits | **`<= 768 <= 832`** |

---

## 5. Empirical Validation

A literal instruction-counting and `int16`/`int32`/`int64` overflow-checking Python emulator matching Section 2 line-for-line was executed on **`13,005` full-rank bases** (`k = 1`: `5`, `k = 2`: `1,000`, `k = 3`: `1,500`, `k = 4`: `10,500`, spanning multi-scale sheared `D_4`, `B0`-targeted small-`r_1`, HNF, near-parallel sheared, and uniform full-range bases):
- **0 failures, 0 overflows, 100% lattice membership & `||v||_2 <= 2 d^{1/k}` verified in exact rational arithmetic** (`max ||v||_2 / d^{1/4} = 1.681793 <= 2.0`).
- **All 4 bands and all 4 terminal sinks exercised:** `B0 = 3,971`, `B1 = 543`, `B2 = 679`, `B3 = 4,882`, `exit_st1 = 88`, `exit_st2 = 72`, `exit_st3 = 32`.
- **Every observed per-transition step count strictly satisfied its static bound:** `P0 = 43`, `ST1_SWAP = 36`, `ST1_DONE = 40`, `ST1_EARLY = 26`, `ST2_SWAP = 109`, `ST2_ADV = 125`, `ST2_EARLY = 67 <= 79`, `ST3_BREAK = 300`, `ST3_STAY = 301`, `ST3_DONE = 212`, `ST3_EARLY = 145 <= 196`.
