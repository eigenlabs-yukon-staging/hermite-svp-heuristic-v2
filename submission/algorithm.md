# GramTapeL2_G2: Gram-Only 4-Band Zero-Clamp L² with Fused Unimodular Tape & Unpacked Q15 4D Enumeration

- **Certificate:** `(cutoff = 4, W = 18800, S = 19456, gamma = 2/1)`
- **Guarantee:** Deterministic (`p = 1 >= 99/100`), valid for every actual dimension `1 <= k <= p <= 4` and every full-rank integer basis `B_in in Z^{k x k}` with `|B_in[r, c]| <= M = 2^{ceil(p/4)+16} - 1 = 131,071` (`R_max = 4 M^2 = 68,718,428,164`). Returns `v in B_in Z^k \ {0}` with `||v||_2 <= 2 |det(B_in)|^{1/k}` within `<= 18,760 <= 18,800` elementary word-sized integer steps and `<= 19,408 <= 19,456` bits of working space beyond read-only `B_in`.

---

## 1. Cost Model & Conventions

- **Elementary step (`W`):** Under `rules.md`, one elementary operation on word-sized signed 64-bit (`int64`, `[-2^{63}, 2^{63}-1]`) or 32-bit (`int32`, `[-2^{31}, 2^{31}-1]`) integers — `+`, `-`, `*`, `/` (truncating toward zero, `c_div`), bitwise `&`, arithmetic left/right shifts `<<`, `>>` (with `>>` flooring toward `-infinity` on two's-complement signed integers), comparison, conditional/unconditional branch (`cmp`, `br`, `jmp`), register move (`mov`), or indexed array load/store — counts as **1 step**. Every `if`/`else` branch explicitly charges `cmp` (1) + `br` (1) and any `else`-bypass `jmp` (1).
- **Working space (`S`):** All mutable state beyond the read-only input matrix `B_in` and input `k`:
  - **Unimodular tape (`T_max = 170` entries, indices `0..169`):** 4 parallel arrays `T_tag[0..169]` (`uint8`, `1,360` bits) and `T_q0[0..169], T_q1[0..169], T_q2[0..169]` (`int32`, `3 * 170 * 32 = 16,320` bits) = **`17,680` bits**.
  - **Scalar register bank:** `27` signed 64-bit word slots = **`1,728` bits** (holds all simultaneously live scalars across Phase 0, LLL, Phase C, Phase D, or `k <= 3`; exact liveness ledger in Section 8).
  - **Total working space:** `17,680 + 1,728 = 19,408 <= 19,456` bits (`304 * 64`).
- **Rounding helper `rdiv6(a, d)` (`d > 0`, 6 steps worst-case):**
  ```
  tmp = d >> 1             // 1
  if a < 0: tmp = -tmp     // 2 (cmp, br) + 1 (neg)
  q = (a + tmp) / d        // 2 (add, c_div)
  ```
  Computes nearest integer to `a / d` (ties away from zero, `|a/d - q| <= 0.5`). Overflow check: `|a| + d/2 < 2^{63}` holds at every call site (Section 4).

---

## 2. Algorithm Specification

### 2.1 Top-Level Dispatch (`k = 1, 2, 3, 4`)

```
if k != 4:                       // 2 (cmp, br)
    goto DISPATCH_SMALL_K
// Otherwise fall through to k = 4 Phase 0
```

#### Small Dimensions (`k in {1, 2, 3}`)
Uses only the 27-word scalar register bank (zero tape usage, `<= 1,600 << 19,456` bits):

- **`k = 1`:** Load `v0 = B_in[0, 0]`, return `[v0]`. (`6` steps; `||v||_2 = |det(B_in)| <= 2 |det(B_in)|`.)
- **`k = 2`:** Load `b0 = B_in[:, 0]`, `b1 = B_in[:, 1]` (`4` loads); compute `r0 = b0.b0`, `r1 = b1.b1`, `g10 = b1.b0` (`<= 2 M^2 = 34,359,214,082 < 2^{36}`). Loop:
  1. `q = rdiv6(g10, r0)`. If `q != 0`: `b1 -= q * b0`; `t0 = q * r0`; `r1 -= q * ((g10 << 1) - t0)`; `g10 -= t0`.
  2. If `r1 < r0`: swap `b0 <-> b1`, `r0 <-> r1`, continue; else return `b0`.
- **`k = 3` (2-Band `delta_2 = 1/2` Direct-Basis L²):** Load `B[0..2]` (`9` loads) and compute `6` Gram entries `G00, G11, G22, G10, G20, G21` (`<= R_max,3 = 3 M^2 = 51,538,821,123`). If any `G_ii <= 4`, immediately return `B[i]`. Loop:
  1. **State 1 (exact 2D Gauss on `(0, 1)`):** Repeat `q = rdiv6(G10, G00)`; if `q != 0`, update `B[1] -= q * B[0]`, `G11`, `G10`, `G21`; if `G11 <= 4` return `B[1]`; if `G11 < G00` swap `(B[0], B[1])`, `(G00, G11)`, `(G20, G21)` and repeat; else exit State 1.
  2. **2-Band Dispatch on `R1_0 >= r_1`:** `mu10_26 = (G10 << 26) / G00`, `R1_0 = G11 - ((G10 * mu10_26) >> 26)`.
     - **Band `B0_3` (`R1_0 < 65,536`, exact integer `D2`):** Since `R1_0 >= r_1` (Lemma 4.1), exact `r_1 < 65,536`, so `G00, G11 <= 87,381` and `D2 = G00*G11 - G10^2 <= 7.64e9 < 2^{33}`. Compute `C21_pre = G21*G00 - G20*G10`, `q1 = rdiv6(C21_pre, D2)`, `g20_m = G20 - q1*G10`, `q0 = rdiv6(g20_m, G00)`. Update `B[2] -= q1*B[1] + q0*B[0]` and `G20, G21, G22`. If `G22 <= 4`, return `B[2]`. If `((G22*G00 - G20^2) << 1) < D2`, swap columns `(1, 2)` in `B` and `G` and jump to State 1; else return `B[0]`.
     - **Band `B1_3` (`R1_0 >= 65,536`, `Q26, s1 = 0`):** `S1_2_pre = G21 - ((G20*mu10_26) >> 26)`, `q1 = rdiv6(S1_2_pre, R1_0)`, `g20_m = G20 - q1*G10`, `q0 = rdiv6(g20_m, G00)`. Update `B[2]` and `G20, G21, G22`. If `G22 <= 4`, return `B[2]`. Compute `mu20 = (G20 << 26) / G00`, `R2_proj = G22 - ((G20*mu20) >> 26)`. If `R2_proj < (R1_0 >> 1)`, swap columns `(1, 2)` and jump to State 1; else return `B[0]`.

---

### 2.2 Dimension `k = 4`, Phase 0: Direct Gram Initialization (`145` steps)

Read `B_in` directly (no cached copy of `B_in`; `B_in[r, c]` denotes row `r`, column `c`):
1. Compute `G_ii = sum_{r=0}^3 B_in[r, i]^2` for `i = 0, 1, 2, 3` (`4` loads + `4` muls + `3` adds = `11` steps each; after each `G_ii`, check `if G_ii <= 4` (`2` steps) and if true return `B_in[:, i]` directly).
2. Compute `G10, G20, G21, G30, G31, G32` via `sum_{r=0}^3 B_in[r, i] * B_in[r, j]` (`8` loads + `4` muls + `3` adds = `15` steps each).
3. Initialize tape pointer `tp = 0` (`1` step) and fall through to `STATE_1`.
- **Total Phase 0 (including top-level `if k != 4`):** `2 + 4*11 + 6*15 + 4*2 + 1 = 145` steps.

---

### 2.3 Dimension `k = 4`, Phase 1/2: Gram-Only 4-Band Zero-Clamp L² (`delta_2 = 43/128`, `delta_3 = 19/64`)

The algorithm maintains **only** the 10 symmetric `int64` Gram entries `G00..G33` during all of LLL and records every unimodular basis operation on the tape `(T_tag, T_q0, T_q1, T_q2)` using 7 tags:

| Tag | Name | Forward Basis Action Recorded | Payload `(q0, q1, q2)` |
|---:|---|---|---|
| `0` | `TAG_S1_SWAP` | `Shear1(q0)` then `Swap(0, 1)` | `(q, -, -)` |
| `1` | `TAG_S3_STAY` | `Shear3(q2, q1, q0)` then `Swap(2, 3)` | `(q0, q1, q2)` |
| `2` | `TAG_S2_FUSED_ADV` | `Shear1(q10)` then `Shear2(q1, q0)` | `(q0, q1, q10)` |
| `3` | `TAG_S3_BREAK` | `Shear3(q2, q1, q0)` then `Cycle3((1,2,3)<-(3,1,2))` | `(q0, q1, q2)` |
| `4` | `TAG_S2_FUSED_SWAP` | `Shear1(q10)` then `Shear2(q1, q0)` then `Swap(1, 2)` | `(q0, q1, q10)` |
| `5` | `TAG_S1_ONLY` | `Shear1(q0)` (terminal `ST1_EARLY` only) | `(q, -, -)` |
| `6` | `TAG_S3_ONLY` | `Shear3(q2, q1, q0)` (terminal `ST3_EARLY`/`ST3_DONE` only) | `(q0, q1, q2)` |

*(Here `Shear1(q)` means `b1 <- b1 - q b0`; `Shear2(q1,q0)` means `b2 <- b2 - q1 b1 - q0 b0`; `Shear3(q2,q1,q0)` means `b3 <- b3 - q2 b2 - q1 b1 - q0 b0`.)*

#### State 1 (`STATE_1`): Exact 2D Gauss Reduction & 4-Band Dispatch
```
q  = rdiv6(G10, G00)                         // 6
t0 = q * G00; t1 = (G10 << 1) - t0           // 3
G11 = G11 - q * t1; G10 = G10 - t0           // 3  (cum 12)
if G11 <= 4:                                 // 2  (cum 14)
    T_tag[tp]=5; T_q0[tp]=q; tp+=1           // 3
    x0=0; x1=1; x2=0; x3=0; jmp PHASE_D      // 5  -> ST1_EARLY = 22
if G11 < G00:                                // 2  (cum 16)
    // Fused G21/G31 update + Swap(0, 1) on G:
    t=G20; G20=G21 - q*t; G21=t              // 4
    t=G30; G30=G31 - q*t; G31=t              // 4
    t=G00; G00=G11; G11=t                    // 3
    T_tag[tp]=0; T_q0[tp]=q; tp+=1           // 3
    jmp STATE_1                              // 1  -> ST1_SWAP = 31

// ST1_DONE (no swap; fuse q into State 2 via q10_pending):
G21 = G21 - q * G20; G31 = G31 - q * G30     // 4
q10_pending = q                              // 1  (cum 21)
mu10_26 = (G10 << 26) / G00                  // 2
R1_0 = G11 - ((G10 * mu10_26) >> 26)         // 3  (cum 26)
if R1_0 < 65536:                             // 2  (cum 28)
    if R1_0 < 2048:                          // 2  (cum 30)
        D2 = G00 * G11 - G10 * G10           // 3
        jmp STATE_2_B0                       // 1  -> ST1_DONE(B0) = 34
    // Band B1 (2048 <= R1_0 < 65536): qb=30, s1=16, s2=20, s13=5
    mu10 = (G10 << 30) / G00                 // 2
    R1_s = (G11 << 16) - ((G10 * mu10) >> 14)// 4
    jmp STATE_2_B1                           // 1  -> ST1_DONE(B1) = 37 (WORST!)
else:
    if R1_0 < 16777216:                      // 2  (cum 30)
        // Band B2 (65536 <= R1_0 < 16777216): qb=28, s1=10, s2=12, s13=1
        mu10 = (G10 << 28) / G00             // 2
        R1_s = (G11 << 10) - ((G10 * mu10) >> 18) // 4
        jmp STATE_2_B2                       // 1  -> ST1_DONE(B2) = 37
    // Band B3 (R1_0 >= 16777216): qb=26, s1=0, s2=0, s13=0
    mu10 = mu10_26; R1_s = R1_0              // 2
    jmp STATE_2_B3                           // 1  -> ST1_DONE(B3) = 33
```

#### 4-Band Precision Table (Zero Clamping: `s_clamp = 0` Everywhere)
| Band | Dispatch Condition on `R1_0` | True `r_1` Range (Lemma 4.1) | `(qb, s1, s2, s13)` | Arithmetic Mode |
|---|---|---|---:|---|
| **`B0`** | `R1_0 < 2,048` | `4.2 <= r_1 < 2,048` | Exact `D2, D3` | Exact integer determinants (zero rounding error) |
| **`B1`** | `2,048 <= R1_0 < 65,536` | `2,046.99 < r_1 < 65,536` | `(30, 16, 20, 5)` | Fixed-point `Q30` / scaled `R1_s, R2_s` |
| **`B2`** | `65,536 <= R1_0 < 16,777,216` | `65,534.99 < r_1 < 16,777,216` | `(28, 10, 12, 1)` | Fixed-point `Q28` / scaled `R1_s, R2_s` |
| **`B3`** | `R1_0 >= 16,777,216` | `16,777,214.8 < r_1 <= R_max` | `(26, 0, 0, 0)` | Fixed-point `Q26` / unscaled `R1_s, R2_s` |

Each band `b in {0, 1, 2, 3}` has its own dedicated code labels `STATE_2_Bb` immediately followed by `STATE_3_Bb` (so `ST2_ADV` falls through to `STATE_3_Bb` with zero `jmp` and zero runtime band checks).

#### State 2 (`STATE_2_Bb`, `b in {1, 2, 3}` — Worst Case Across All 4 Bands)
```
S1_2_pre = (G21 << s1) - ((G20 * mu10) >> (qb - s1))        // 4 (3 in B3)
q1 = rdiv6(S1_2_pre, R1_s)                                  // 6
g20_m = G20 - q1 * G10                                      // 2
q0 = rdiv6(g20_m, G00)                                      // 6  (cum 18)
// Branchless Shear2 on G20, G21, G22 (G32 deferred past Lovasz-2):
g20_n = g20_m - q0 * G00                                    // 2
g21_n = G21 - q0 * G10 - q1 * G11                           // 4
G22   = G22 - q0 * (G20 + g20_n) - q1 * (G21 + g21_n)       // 6
G20   = g20_n; G21 = g21_n                                  // 2  (cum 32)
if G22 <= 4:                                                // 2  (cum 34)
    push(TAG_S2_FUSED_ADV=2, q0, q1, q10_pending)           // 5
    x0=0; x1=0; x2=1; x3=0; jmp PHASE_D                     // 5  -> ST2_EARLY = 44
mu20 = (G20 << qb) / G00                                    // 2
R2_proj_s1 = (G22 << s1) - ((G20 * mu20) >> (qb - s1))      // 4
lov2_rhs = (R1_s * 43) >> 7                                 // 2
if R2_proj_s1 < lov2_rhs:                                   // 2  (cum 44)
    // Fused G32 update + Swap(1, 2) on G:
    t = G31; G31 = G32 - q0 * G30 - q1 * t; G32 = t         // 6
    swap(G11, G22); swap(G10, G20)                          // 6
    push(TAG_S2_FUSED_SWAP=4, q0, q1, q10_pending)          // 5
    jmp STATE_1                                             // 1  -> ST2_SWAP = 62
// ST2_ADV (fall through into STATE_3_Bb):
G32 = G32 - q0 * G30 - q1 * G31                             // 4
push(TAG_S2_FUSED_ADV=2, q0, q1, q10_pending)               // 5
S1_2_s = (G21 << s1) - ((G20 * mu10) >> (qb - s1))          // 4
mu21   = (S1_2_s << qb) / R1_s                              // 2
t_20   = (G20 * mu20) >> (qb - s2)                          // 2
t_21   = (S1_2_s * mu21) >> (qb + s1 - s2)                  // 2
R2_s   = (G22 << s2) - t_20 - t_21                          // 3  -> ST2_ADV = 66
```
In **`STATE_2_B0`** (`exact D2`, strictly cheaper: `ST2_EARLY = 43`, `ST2_SWAP = 58`, `ST2_ADV = 60`): replace `S1_2_pre` with `C21_pre = G21*G00 - G20*G10` (`3` steps) and `q1 = rdiv6(C21_pre, D2)`; replace Lovász-2 with `((G22*G00 - G20*G20) << 7) < 43 * D2` (`7` steps); on `ST2_ADV`, compute `C20 = G20*G11 - G21*G10`, `C21 = G21*G00 - G20*G10`, `D3 = G22*D2 - G20*C20 - G21*C21` (`11` steps).

#### State 3 (`STATE_3_Bb`, `b in {1, 2, 3}`)
```
S1_3_s13 = (G31 << s13) - ((G30 * mu10) >> (qb - s13))      // 4
t_30 = (G30 * mu20) >> (qb - s2)                            // 2
t_31 = (S1_3_s13 * mu21) >> (qb + s13 - s2)                 // 2
S2_3_s2 = (G32 << s2) - t_30 - t_31                         // 3  (cum 11)
q2 = rdiv6(S2_3_s2, R2_s)                                   // 6
S1_3_mid_s1 = (S1_3_s13 << (s1 - s13)) - q2 * S1_2_s        // 3
q1 = rdiv6(S1_3_mid_s1, R1_s)                               // 6
g30_m2 = G30 - q2 * G20 - q1 * G10                          // 4
q0 = rdiv6(g30_m2, G00)                                     // 6  (cum 36)
// Branchless Shear3 on G into temps (g30_n, g31_n, g32_n, G33_n):
g30_n = g30_m2 - q0 * G00                                   // 2
g31_n = G31 - q2 * G21 - q1 * G11 - q0 * G10                // 6
g32_n = G32 - q2 * G22 - q1 * G21 - q0 * G20                // 6
G33_n = G33 - q0*(G30+g30_n) - q1*(G31+g31_n) - q2*(G32+g32_n) // 9 (cum 59)
if G33_n <= 4:                                              // 2  (cum 61)
    push(TAG_S3_ONLY=6, q0, q1, q2)                         // 5
    x0=0; x1=0; x2=0; x3=1; jmp PHASE_D                     // 5  -> ST3_EARLY = 71
m30 = (g30_n << qb) / G00                                   // 2
S1_3_p_s1 = (g31_n << s1) - ((g30_n * mu10) >> (qb - s1))   // 4
m31 = (S1_3_p_s1 << qb) / R1_s                              // 2
t_p30 = (g30_n * m30) >> (qb - s2)                          // 2
t_p31 = (S1_3_p_s1 * m31) >> (qb + s1 - s2)                 // 2
R3_proj2_s2 = (G33_n << s2) - t_p30 - t_p31                 // 3
lov3_rhs = (R2_s * 19) >> 6                                 // 2  (uniform across B1..B3!)
if R3_proj2_s2 < lov3_rhs:                                  // 2  (cum 80)
    // Breakout Lovasz-2 check (reusing t_p30 >> (s2 - s1)):
    R3_proj1_s1 = (G33_n << s1) - (t_p30 >> (s2 - s1))      // 3
    lov2_rhs = (R1_s * 43) >> 7                             // 2
    if R3_proj1_s1 < lov2_rhs:                              // 2  (cum 87)
        // Cycle3 on G: (b1, b2, b3) <- (b3_new, b1, b2):
        G33=G22; G22=G11; G11=G33_n                         // 3
        G30=G20; G20=G10; G10=g30_n                         // 3
        G32=G21; G21=g31_n; G31=g32_n                       // 3
        push(TAG_S3_BREAK=3, q0, q1, q2)                    // 5
        jmp STATE_1                                         // 1  -> ST3_BREAK = 102
    // ST3_STAY: Swap(2, 3) on G + carry exact post-shear GS into col 2:
    G30=G20; G20=g30_n; G31=G21; G21=g31_n                  // 4
    G33=G22; G22=G33_n; G32=g32_n                           // 3
    mu20=m30; mu21=m31; S1_2_s=S1_3_p_s1; R2_s=R3_proj2_s2  // 4
    push(TAG_S3_STAY=1, q0, q1, q2)                         // 5
    jmp STATE_3_Bb                                          // 1  -> ST3_STAY = 104
// ST3_DONE (B1..B3): prepare Q15 mus & R3_s2, jump to Phase C:
push(TAG_S3_ONLY=6, q0, q1, q2)                             // 5
S2_3_p_s2 = (g32_n<<s2) - ((g30_n*mu20)>>(qb-s2)) - ((S1_3_p_s1*mu21)>>(qb+s1-s2)) // 7
if R2_s >= (1 << 46):                                       // 2
    mu32_15 = S2_3_p_s2 / (R2_s >> 15)                      // 2
    sub3    = (S2_3_p_s2 >> 15) * mu32_15                   // 2
    jmp DONE_SUB3                                           // 1
else:
    mu32_15 = (S2_3_p_s2 << 15) / R2_s                      // 2
    sub3    = (S2_3_p_s2 * mu32_15) >> 15                   // 2
DONE_SUB3:
R3_s2 = R3_proj2_s2 - sub3; if R3_s2 <= 0: R3_s2 = 1        // 4
mu10_15 = mu10>>(qb-15); mu20_15 = mu20>>(qb-15); mu21_15 = mu21>>(qb-15) // 3
mu30_15 = m30>>(qb-15);  mu31_15 = m31>>(qb-15)             // 2
s1_c = s1; s2_c = s2; jmp PHASE_C                           // 3
// (R0=G00, R1_c=R1_s, R2_c=R2_s, R3_c=R3_s2 already in place)
// -> ST3_DONE(B1..B3) <= 80 + 5 + 26 = 111 (<= B0's 126!)
```

In **`STATE_3_B0`** (exact integer `D2, D3`):
- `N32 = G32*D2 - G30*C20 - G31*C21` (`5`), `q2 = rdiv6(N32, D3)` (`6`), `g30_m = G30 - q2*G20`, `g31_m = G31 - q2*G21`, `N31 = g31_m*G00 - g30_m*G10` (`7`), `q1 = rdiv6(N31, D2)` (`6`), `g30_m2 = g30_m - q1*G10` (`2`), `q0 = rdiv6(g30_m2, G00)` (`6`), branchless Shear3 (`21`), `if G33_n <= 4` (`2`, `ST3_EARLY = 65`).
- Exact post-shear Lovász-3: `C30 = g30_n*G11 - g31_n*G10` (`3`), `C31 = g31_n*G00 - g30_n*G10` (`3`), `D3_new = G33_n*D2 - g30_n*C30 - g31_n*C31` (`5`), `lov3_rhs = ((D3 >> 6) * 19) + ((((D3 & 63) * 19) - 1) >> 6)` (`7`), `if D3_new <= lov3_rhs` (`2`; cumulative `75`).
  - Breakout Lovász-2: `if ((G33_n*G00 - g30_n*g30_n) << 7) < 43 * D2` (`7`): Cycle3 on `G` (`9`), push `TAG_S3_BREAK` (`5`), `jmp STATE_1` (`1`) -> `ST3_BREAK = 97 <= 102`.
  - Stay: Swap23 on `G` (`7`), `C20=C30; C21=C31; D3=D3_new` (`3`), push `TAG_S3_STAY` (`5`), `jmp STATE_3_B0` (`1`) -> `ST3_STAY = 98 <= 104`.
- **`ST3_DONE(B0)` (worst-case `ST3_DONE = 126`):** push `TAG_S3_ONLY` (`5`), compute `mu10_15=(G10<<15)/G00`, `mu20_15=(G20<<15)/G00`, `mu21_15=(C21<<15)/D2`, `mu30_15=(g30_n<<15)/G00`, `mu31_15=(C31<<15)/D2` (`10`), `N32_p = g32_n*D2 - g30_n*C20 - g31_n*C21` (`5`), `mu32_15 = (N32_p / (D3>>15))` if `D3 >= 2^{46}` else `(N32_p<<15)/D3` (`5`), `R1_c = (D2<<16)/G00` (`2`), `R2_c = (D3/D2)<<20` if `D3 >= 2^{42}` else `(D3<<20)/D2` (`5`), `R3p_c = (D3_new/D2)<<20` if `D3_new >= 2^{42}` else `(D3_new<<20)/D2` (`5`), `m2_15 = (mu32_15*mu32_15)>>15` (`2`), `sub3 = (R2_c>>15)*m2_15` if `R2_c >= 2^{48}` else `(R2_c*m2_15)>>15` (`5`), `R3_c = R3p_c - sub3; if R3_c<=0: R3_c=1` (`4`), `s1_c=16; s2_c=20; jmp PHASE_C` (`3`) -> `75 + 51 = 126` steps!

---

### 2.4 Dimension `k = 4`, Phase C: Normalized Unpacked Q15 4D Enumeration

#### Step C2: Normalization & `r0_n`-First Shortcut (`<= 206` steps)
1. **`norm30(x)` (`<= 26` steps):** For `1 <= x < 2^{58}`, shifts `x` into `[2^{29}, 2^{30})` and outputs `(m, e)` with `m = floor(x * 2^{-e})`.
   - If `x >= 2^{30}`: 6 conditional right-shift stages `(>=2^{46}: >>16, >=2^{38}: >>8, >=2^{34}: >>4, >=2^{32}: >>2, >=2^{31}: >>1, >=2^{30}: >>1)` plus `else`-bypass `jmp`. Since `x < 2^{58}`, at most 5 of the 6 stages can fire (`3 + 5*4 + 1*2 + 1 = 26` steps).
   - Else (`x < 2^{30}`): 5 conditional left-shift stages `(<2^{14}: <<16, <2^{22}: <<8, <2^{26}: <<4, <2^{28}: <<2, <2^{29}: <<1)` (`<= 3 + 5*4 = 23 <= 26` steps).
   - Call on `R0, R1_c, R2_c, R3_c` (`4 * 26 = 104`), then adjust `e1 -= s1; e2 -= s2; e3 -= s2` (`3`).
2. **Fourth-root normalization (`13 + 23 + 20 = 56` steps):**
   - `p01 = (m0*m1)>>30`; `p23 = (m2*m3)>>30`; `P = p01*p23` (`in [2^{56}, 2^{60})`).
   - `E = e0 + e1 + e2 + e3 + 60`; `rem = E & 3` (`in {0,1,2,3}`); `qE = E >> 2` (arithmetic floor division `floor(E/4)`, so `E = 4*qE + rem` for all signed `E`); `P_adj = P << rem` (`in [2^{56}, 2^{63})`).
   - **`sP = isqrt_p_adj(P_adj)` (`<= 23` steps):** `x = (1<<31)` if `P_adj >= 2^{60}` else `(1<<29)` (`4`); 5 unrolled Heron steps `x = (x + P_adj / x) >> 1` (`15`); `if x > P_adj / x: x -= 1` (`4`).
   - **`d_root = isqrt_sp28(sP << 28)` (`<= 20` steps):** `x = 1 << 29` (`1`); 5 unrolled Heron steps (`15`); `if x > n / x: x -= 1` (`4`).
3. **`scale_norm(m_i, e_i)` (`<= 10` steps each) & `r0_n`-first shortcut:**
   - `q = (m_i << 16) / d_root`; `sh = e_i - qE + 14`. If `sh >= 0`: return `q << sh`. Else if `sh < -18`: return `0`. Else: return `q >> (-sh)`.
   - Compute `r0_n = scale_norm(m0, e0)` FIRST. Set `R_lim = 94,208` (`= 1.4375 * 2^{16}`). If `r0_n <= R_lim`: set `x = (1, 0, 0, 0)` and `jmp PHASE_D`.
   - Otherwise compute `r1_n, r2_n, r3_n` (now inside the 4-vertex simplex where `sh in [-8, 5]` strictly!) and set `x3 = 0` (`1`).
   - **Total C2:** `104 + 3 + 13 + 23 + 20 + 4*10 + 2 + 1 = 206` steps.

#### Step C4: Incremental Unpacked Q15 Enumeration (`<= 2,393` steps)
```
// x3 = 0, 1, 2, ... (exploits +- symmetry: x3 >= 0; when x3 = 0, x2 >= 0; when x3 = x2 = 0, x1 >= 1)
loop X3:
    t3 = r3_n * x3 * x3; if t3 > R_lim: break               // 4
    rem3 = R_lim - t3; c2 = x3 * mu32_15                    // 2
    c1_3 = x3 * mu31_15; c0_3 = x3 * mu30_15                // 2  (hoisted out of X2!)
    x2_start = -((c2 + 16384) >> 15)                        // 3  (exact at x3=0 too: c2=0 -> 0!)
    x2 = x2_start; y2_start = (x2_start << 15) + c2; y2 = y2_start // 4 (mov, shl, add, mov)
    for d2 in (+1, -1):
        if d2 == -1:
            if x3 == 0: break                               // 2
            x2 = x2_start - 1; y2 = y2_start - 32768        // 2
        loop X2:
            t2 = (r2_n * ((y2 * y2) >> 15)) >> 15           // 4
            if t2 > rem3: break                             // 2
            rem2 = rem3 - t2                                // 1
            c1 = x2 * mu21_15 + c1_3                        // 2
            c0_base = x2 * mu20_15 + c0_3                   // 2
            // Short-circuit x1_start (5 if x3!=0; 6 if x3=x2=0; 7 if x3=0, x2>0):
            if x3 != 0: x1_start = -((c1 + 16384) >> 15)    // 5
            else if x2 == 0: x1_start = 1                   // 6
            else: x1_start = -((c1 + 16384) >> 15)          // 7
            x1 = x1_start; y1_start = (x1_start << 15) + c1 // 3 (mov, shl, add)
            c0_start = c0_base + x1_start * mu10_15; y1 = y1_start; c0 = c0_start // 4 (mul, add, mov, mov)
            for d1 in (+1, -1):
                if d1 == -1:
                    // Short-circuit (2 if x3!=0; 4 if x3=0):
                    if x3 == 0:
                        if x2 == 0: break                   // 4 (skip)
                    x1 = x1_start - 1; y1 = y1_start - 32768; c0 = c0_start - mu10_15 // 3
                loop X1:
                    t1 = (r1_n * ((y1 * y1) >> 15)) >> 15   // 4
                    if t1 > rem2: break                     // 2
                    rem1 = rem2 - t1                        // 1
                    y0 = ((c0 + 16384) & 32767) - 16384     // 3
                    t0 = (r0_n * ((y0 * y0) >> 15)) >> 15   // 4
                    if t0 <= rem1:                          // 2
                        x0 = (y0 - c0) >> 15; jmp PHASE_D   // 3 (HIT!)
                    c0 += d1 * mu10_15; y1 += d1 * 32768; x1 += d1; jmp X1 // 4 (d1-unrolled!)
            y2 += d2 * 32768; x2 += d2; jmp X2              // 3 (d2-unrolled!)
    x3 += 1; jmp X3                                         // 2
```
*(In the `d1=+1`/`d1=-1` and `d2=+1`/`d2=-1` unrolled loop bodies, `+=` / `-=` are direct single-step add/sub with zero multiplication by `d1` or `d2`.)*

---

### 2.5 Dimension `k = 4`, Phase D: Backward Tape Replay & 2-Limb Reconstruction

Starting with `x = (x0, x1, x2, x3)` in `int64`:
```
while tp > 0:                                 // 2 (cmp, br) -> +2 on loop exit
    tp -= 1; tag = T_tag[tp]                  // 2 (loop overhead = 4/entry)
    if tag < 2:                               // 2
        if tag == 0: // TAG_S1_SWAP           // 2 + 1 load + 4 ops + 1 jmp = 14 total
            q0 = T_q0[tp]; t = x0; x0 = x1 - q0*t; x1 = t; jmp LOOP
        else:        // TAG_S3_STAY           // 2 + 3 loads + 8 ops + 1 jmp = 20 total
            q0=T_q0[tp]; q1=T_q1[tp]; q2=T_q2[tp]
            t=x2; x2=x3-q2*t; x1=x1-q1*t; x0=x0-q0*t; x3=t; jmp LOOP
    else:
        if tag == 2: // TAG_S2_FUSED_ADV      // 2 + 3 loads + 6 ops + 1 jmp = 18 total
            q0=T_q0[tp]; q1=T_q1[tp]; q2=T_q2[tp]
            x0 -= q0*x2; x1 -= q1*x2; x0 -= q2*x1; jmp LOOP
        else if tag == 3: // TAG_S3_BREAK     // 4 + 3 loads + 8 ops + 1 jmp = 22 total
            q0=T_q0[tp]; q1=T_q1[tp]; q2=T_q2[tp]
            t=x1; x0-=q0*t; x1=x2-q1*t; x2=x3-q2*t; x3=t; jmp LOOP
        else if tag == 4: // TAG_S2_FUSED_SWAP// 6 + 3 loads + 8 ops + 1 jmp = 24 total
            q0=T_q0[tp]; q1=T_q1[tp]; q2=T_q2[tp]
            t=x1; x1=x2-q1*t; x0-=q0*t; x2=t; x0-=q2*x1; jmp LOOP
        else if tag == 5: // TAG_S1_ONLY      // 8 + 1 load + 2 ops + 1 jmp = 18 total
            q0=T_q0[tp]; x0 -= q0*x1; jmp LOOP
        else:             // TAG_S3_ONLY      // 8 + 3 loads + 6 ops + 1 jmp = 24 total
            q0=T_q0[tp]; q1=T_q1[tp]; q2=T_q2[tp]
            x0 -= q0*x3; x1 -= q1*x3; x2 -= q2*x3; jmp LOOP
```
**Overflow-free 2-limb reconstruction `v = B_in * x` (`89` steps exact):**
```
for c in 0..3: x_hi[c] = x[c] >> 30; x_lo[c] = x[c] & ((1<<30)-1)  // 8 steps
for r in 0..3:
    s_hi = B_in[r,0]*x_hi[0] + B_in[r,1]*x_hi[1] + B_in[r,2]*x_hi[2] + B_in[r,3]*x_hi[3]
    s_lo = B_in[r,0]*x_lo[0] + B_in[r,1]*x_lo[1] + B_in[r,2]*x_lo[2] + B_in[r,3]*x_lo[3]
    v[r] = (s_hi << 30) + s_lo                                      // 4*20 = 80 steps
return v                                                            // 1 step
```
*(In each row `r`, the 4 loads of `B_in[r, c]` are reused for both `x_hi[c]` and `x_lo[c]`: `4` loads + `8` muls + `6` adds + `1` shl + `1` add = `20` steps/row; `8 + 80 + 1 = 89` steps, plus `2` steps for loop-exit `cmp/br` = **`91` tail steps**.)*

---

## 3. Lattice Membership & Correctness of Gram Updates and Tape Replay

1. **Exact Gram update invariance:** Every column shear `b_k' = b_k - sum_{j<k} q_j b_j` updates inner products identically to the underlying basis:
   - `g'_{kj} = <b_k', b_j> = g_{kj} - sum_{i<k} q_i g_{ij}` for `j < k`;
   - `g'_{kk} = ||b_k'||_2^2 = g_{kk} - sum_{j<k} q_j (g_{kj} + g'_{kj})` (because `||b_k - u||^2 = ||b_k||^2 - <u, b_k + (b_k - u)>` for `u = sum_{j<k} q_j b_j`, which is exact in integer arithmetic without any intermediate squares!).
   - Every swap `Swap(0,1)`, `Swap(1,2)`, `Swap(2,3)`, and 3-cycle `Cycle3((1,2,3) <- (3,1,2))` permutes the symmetric entries of `G` identically to permuting the columns of `B`.
2. **Exact backward unimodular replay:** If forward step `t` transforms `B^{(t-1)} -> B^{(t)} = B^{(t-1)} U_t` (`U_t in GL_4(Z)`), then `v = B^{(t)} x^{(t)} = B^{(t-1)} (U_t x^{(t)})`, so `x^{(t-1)} = U_t x^{(t)}`:
   - `TAG_S1_SWAP` (`b1' = b1 - q0 b0`, swap `(0,1)`): `x' = (x1 - q0 x0, x0, x2, x3)`.
   - `TAG_S2_FUSED_ADV` (`Shear1(q10)` then `Shear2(q1, q0)`): undo `Shear2` (`x0 -= q0 x2; x1 -= q1 x2`), then undo `Shear1` (`x0 -= q10 x1`).
   - `TAG_S2_FUSED_SWAP`: undo `Swap(1,2) + Shear2(q1, q0)` (`t=x1; x1=x2-q1 t; x0-=q0 t; x2=t`), then undo `Shear1(q10)` (`x0 -= q10 x1`).
   - `TAG_S3_STAY`: undo `Swap(2,3) + Shear3` (`t=x2; x2=x3-q2 t; x1-=q1 t; x0-=q0 t; x3=t`).
   - `TAG_S3_BREAK`: undo `Cycle3((1,2,3)<-(3,1,2))` (`(x0, x2, x3, x1)`) then `Shear3` (`t=x1; x0-=q0 t; x1=x2-q1 t; x2=x3-q2 t; x3=t`).
   - `TAG_S1_ONLY` / `TAG_S3_ONLY`: undo single `Shear1` / `Shear3`.
   Since `x^{(T)} != 0` and every `U_t in GL_4(Z)`, `x^{(0)} in Z^4 \ {0}` and `v = B_in x^{(0)} in L \ {0}` is **exact**!
3. **Early exits (`G_ii <= 4`):** Since `B_in in Z^{k x k}` is full-rank, `|det(B_in)| >= 1`, so any nonzero lattice vector with `||v||_2^2 <= 4` satisfies `||v||_2 <= 2 <= 2 |det(B_in)|^{1/k}`.

---

## 4. 4-Band Zero-Clamp Precision Closure & `int64`/`int32` Overflow Ledger

### Lemma 4.1 (One-Sided Exactness of `R1_0`)
At `ST1_DONE`, `G00 >= 5`, `G11 >= G00`, `|G10| <= G00 / 2`, and `mu10_26 = c_div(G10 << 26, G00)`. Because `G10` and `mu10_26` have the same sign (or zero), `0 <= G10 * mu10_26 <= (G10^2 / G00) 2^{26}`, and right shift `>> 26` on a non-negative integer rounds down. Hence:
$$r_1 \le R_{1,0} < r_1 \left(1 + \frac{2/3}{2^{26}}\right) + 1.$$
Consequently:
- `R1_0 < 2,048` (`B0`) **strictly implies exact `r_1 <= 2,047 < 2,048`** (zero false positives!).
- `2,048 <= R1_0 < 65,536` (`B1`) implies `2,046.99 < r_1 < 65,536`.
- `65,536 <= R1_0 < 16,777,216` (`B2`) implies `65,534.99 < r_1 < 16,777,216`.
- `R1_0 >= 16,777,216` (`B3`) implies `16,777,214.8 < r_1 <= R_max`.

### 4.1 Column-Norm Envelope (Self-Consistent Across All 4 Bands and `ST3_STAY`)
Assume the self-consistent size-reduction envelope `|mu_10| <= 0.5`, `|mu_20| <= 0.5`, `|mu_30| <= 0.5`, `|mu_21| <= 0.501` (including values carried from `m31` across `ST3_STAY`), `|mu_31| <= 0.501`, `|mu_32| <= 0.506` (strictly verified below). Since `r_0, r_1, r_2, r_3 <= R_max = 68,718,428,164` (`r_j` never increases on swaps except within `<= R_max`):
- `B_0 = sqrt(R_max) = 262,142.00`
- `B_1 = sqrt(1.25 R_max) = 293,083.67`
- `B_2 = sqrt((1 + 0.501^2 + 0.25) R_max) = 321,164.18` (`B_2^2 = 1.0315 * 10^{11}`)
- `B_3 = sqrt((1 + 0.506^2 + 0.501^2 + 0.25) R_max) = 347,477.80` (`B_3^2 = 1.2074 * 10^{11}`)

### 4.2 Band `B0` (`r_1 < 2,048`): Exact Integer Determinants (Zero Rounding Error)
- Since `G11 >= G00 >= 5`, `|G10| <= G00/2`, and `r_1 = G11 - G10^2/G00 < 2,048`: `0.75 G00 <= r_1 < 2,048 => G00 <= 2,730`, and `G11 < 2,048 + G00/4 <= 2,730`.
- `D2 = G00*G11 - G10^2 <= 2,730^2 = 7,452,900 < 2^{23}`. Discrete minimum over all `G00 >= 5, G11 >= G00, |G10| <= floor(G00/2)`: `D2_min = 5*5 - 2^2 = 21`, `r_{1,\min} = 21/5 = 4.2`.
- Exact rounding gives `|mu_20|, |mu_21|, |mu_30|, |mu_31|, |mu_32| <= 0.5` **exactly**; `d_{2,\text{eff}} = 43/128`, `c_2 = 11/128 = 0.0859375`; `d_{3,\text{eff}} = 19/64`, `c_3 = 3/64 = 0.046875`.
- Exact `B0` Lovász-3 identity: `D3_new < (19/64) D3` iff `64 D3_new <= 19 D3 - 1 = 64 * 19 * (D3 >> 6) + (19*(D3 & 63) - 1)` iff `D3_new <= 19*(D3 >> 6) + ((19*(D3 & 63) - 1) >> 6)` (exact for all `D3 & 63 in 0..63`, since `(-1) >> 6 = -1` under arithmetic right shift).
- **All `B0` intermediates fit in `int64` (`I64 = 9.223 * 10^{18}`) / `int32` (`I32 = 2.147 * 10^9`):**
  - `|C20|, |C30| <= 0.75 D2 <= 5,589,675 << I32`; `|C21|, |C31| <= 0.5 D2 <= 3,726,450 << I32`.
  - `D3 <= B_2^2 D2 <= 7.687 * 10^{17}` (`12.0x` headroom); `G33_n * D2 <= B_3^2 D2 <= 8.999 * 10^{17}` (`10.2x` headroom); `|G32 * D2| <= B_3 B_2 D2 <= 8.317 * 10^{17}` (`11.1x` headroom).
  - Lovász-2 `((G22*G00 - G20^2) << 7) <= 3.604 * 10^{16}` (`256x` headroom); Lovász-3 `(D3 >> 6) * 19 <= 2.282 * 10^{17}` (`40.4x` headroom).
  - Worst-case quotients (global maximum across all bands!): `r_{2,\min} = (11/128) * 4.2 = 0.3609375`, `q32 <= ceil(B_3/sqrt(r_{2,\min}) + 0.5) = 578,378`, `q31 <= 458,742`, `q30 <= 673,958` (all `<< I32`). Gram Shear3 peak `|q2*(G32+g32_n)| <= 578,378 * 2 B_3 B_2 = 1.291 * 10^{17}` (`71.4x` headroom).

### 4.3 Bands `B1, B2, B3`: Fixed-Point Closure Including `ST3_STAY` Loop-Carry
When `ST3_STAY` swaps columns `(2, 3)`, the post-shear column-3 quantities `(m30, m31, S1_3_p_s1, R3_proj2_s2)` become the next iteration's `(mu20, mu21, S1_2_s, R2_s)` while `R3_proj1_s1 >= (43 * R1_s) >> 7` certifies Lovász-2 (with extra `1/(r_1 S_1)` truncation from `t_p30 >> (s2 - s1)`). Solving the coupled loop-invariant system (`eta21_inv = max(eta21_st2, eta31_st3)`, full product-error expansion `eta*d_mu + e_s1*(eta + d_mu)`, and uniform `lov3_rhs = (R2_s * 19) >> 6`):

| Band | `rel_R1` | `eta21_inv` | `d_mu21` | `rel_R2` (2-sided) | `eta32` | `d2_eff` | `c2` | `d3_eff` | `c3` | Peak `int64` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B1`** | `8.07e-9` | `0.500404` | `1.30e-8` | `1.42e-7` | `0.505129` | `0.3359375` | `0.085534` | `0.2968751` | `0.041720` | `S1_2_s<<30`: `0.250x` (`4.0x` margin) |
| **`B2`** | `1.74e-8` | `0.500158` | `2.98e-8` | `3.91e-7` | `0.502432` | `0.3359375` | `0.085779` | `0.2968753` | `0.044436` | `S1_2_s<<28`: `0.250x` (`4.0x` margin) |
| **`B3`** | `6.95e-8` | `0.500038` | `1.19e-7` | `2.60e-6` | `0.500899` | `0.3359376` | `0.085900` | `0.2968781` | `0.045971` | `S1_3*mu21`: `0.331x` (`3.0x` margin) |

- Every `eta` strictly closes inside the assumed envelope (`0.500404 < 0.501`, `0.505129 < 0.506`)!
- Uniform `lov3_rhs = (R2_s * 19) >> 6` in `B1` satisfies `19 * R2_s <= 19 * B_2^2 * 2^{20} = 2.055 * 10^{18} = 0.223x I64` (`4.49x` headroom).
- Global worst-case reduction parameters across all 4 bands:
  $$\delta_{2,\text{eff}} \le 0.3359376,\quad c_2 \ge 0.085534,\quad \delta_{3,\text{eff}} \le 0.2968781,\quad c_3 \ge 0.041720.$$

---

## 5. Exact Swap Ceilings (`s1_big <= 21`, `s2 <= 43`, `s3 <= 60`, `T_max <= 170`)

1. **`s1_big <= 21` and `s1_small <= s2 + 1`:**
   - Call an `ST1_SWAP` *small* if `G11 >= G00 / 3` and *big* if `G11 < G00 / 3`.
   - **No two consecutive small swaps:** After a small swap (`G00/3 <= G11 < G00`, `|G10| <= G00/2`), the new state has `G00' = G11`, `G11' = G00`, `|G10'| = |G10| <= G00/2 <= 1.5 G00'`. For every `|q'| in {0, 1, 2}`: if `q' = 0`, `G11'' = G00 > G00'`; if `|q'| = 1`, `G11'' = (G00 - 2|G10|) + G11 >= G11 = G00'`; if `|q'| = 2` (possible only at `G11 = G00/3, |G10| = G00/2`), `G11'' = 3 G11 - 6 G11 + 4 G11 = G11 = G00'`. Thus the immediately following State 1 iteration **cannot** swap and must exit via `ST1_DONE` or `ST1_EARLY`. Since State 1 is entered at most `1 + s2` times (initial entry + `s2_2` `ST2_SWAP`s + `s2_3` `ST3_BREAK`s), `s1_small <= s2 + 1`.
   - Every non-terminal big swap shrinks `G00` strictly below `G00 / 3` while keeping `G00^{new} >= 5` (since `G11 <= 4` exits via `ST1_EARLY` before swapping), and no other transition increases `G00`. Since `5 * 3^{21} = 52,301,766,015 <= R_max < 156,905,298,045 = 5 * 3^{22}`:
     $$s_{1,\text{big}} \le \left\lfloor \log_3\!\left(\frac{R_{\max}}{5}\right) \right\rfloor = 21.$$
2. **`s2 = s2_2 + s2_3 <= 43`:**
   - `D_2 = r_0 r_1 = G00*G11 - G10^2 in Z_{>0}` starts `<= R_max^2`, is invariant under `ST1_SWAP` and `ST3_STAY`, and shrinks by `< delta_{2,\text{eff}} <= 0.3359376` on every `ST2_SWAP` and `ST3_BREAK`.
   - **Before** the final (`s2`-th) swap, `(b_0, b_1)` is Gauss-reduced with `G00 >= 5, G11 >= G00, |G10| <= G00/2`, so `D_2^{(s2 - 1)} >= 5*5 - 2^2 = 21`. Therefore:
     $$s_2 - 1 \le \left\lfloor \frac{\ln(R_{\max}^2 / 21)}{\ln(1 / 0.3359376)} \right\rfloor = \lfloor 42.95999 \rfloor = 42 \implies s_2 \le 43.$$
3. **`s3 = s3_stay + s2_3 <= 60`:**
   - `D_3 = r_0 r_1 r_2 = \det(G_{0..2}) in Z_{>0}` starts `<= R_max^3`, is invariant under `ST1_SWAP` and `ST2_SWAP`, and shrinks by `< delta_{3,\text{eff}} <= 0.2968781` on every `ST3_STAY` and `ST3_BREAK`.
   - **Before** the final (`s3`-th) swap, `D_2 >= 21`, `r_1 >= sqrt(0.75 * 21) = 3.9686`, and Lovász-2 holds (`r_2 >= c_2 r_1`), so `D_3^{(s3 - 1)} = D_2 r_2 >= 21 * 0.085534 * 3.9686 = 7.128`; since `D_3` is a positive integer, `D_3^{(s3 - 1)} >= 8`. Therefore:
     $$s_3 - 1 \le \left\lfloor \frac{\ln(R_{\max}^3 / 8)}{\ln(1 / 0.2968781)} \right\rfloor = \lfloor 59.92955 \rfloor = 59 \implies s_3 \le 60.$$
4. **Maximum tape length `T_max = 170`:**
   - Every `ST1_DONE` pushes `0` entries (fused into State 2). Across all 4 terminal sinks, total pushes are bounded by `(s1_big + s2 + 1) + (s2 + 1) + s3 + 1 = 65 + 44 + 60 + 1 = 170` entries (`T_max = 170`).

---

## 6. Phase C Correctness, Heron Exactness, Completeness/Soundness & 4-Vertex Simplex Node Bounds

### 6.1 Exactness of Fixed-Start 5-Iteration Heron `isqrt`
For `n in [2^{56}, 2^{63})`, let `s = floor(sqrt(n))`. Starting at `x_0 = 2^{31}` (`n >= 2^{60}`) or `2^{29}` (`n < 2^{60}`) for `P_adj`, and `x_0 = 2^{29}` for `sP << 28 in [2^{56}, 2^{60})` (where `sqrt(n) in [2^{28}, 2^{30})`), guarantees `x_0 / sqrt(n) in [0.5, 2]` strictly in both calls.
- **Lower invariant:** For any `x_k >= 1`, `x_k + floor(n/x_k) > x_k + s^2/x_k - 1 >= 2s - 1`; being an integer, `x_k + floor(n/x_k) >= 2s`, so `x_{k+1} = floor((x_k + floor(n/x_k))/2) >= s` for all `k >= 1`.
- **Upper convergence:** Real excess `delta_k = (x_k - sqrt(n))/sqrt(n)` satisfies `delta_1 <= 1/4` and `delta_{k+1} <= delta_k^2 / (2(1 + delta_k))`: `delta_2 <= 0.025`, `delta_3 <= 3.05e-4`, `delta_4 <= 4.65e-8`, `delta_5 <= 1.08e-15`. Since `sqrt(n) < 3.04 * 10^9`, `x_5 <= s + 1`. Thus one check `if x > n / x: x -= 1` (overflow-free, equivalent to `x^2 > n`) returns exact `s = floor(sqrt(n))`.

### 6.2 Completeness, Soundness, and Certified `R_eff = 1.455`
- Across all 4 bands (`B0` uses `s1 = 16, s2 = 20` with `D3 >= 2^{42}` and `R2_c >= 2^{48}` branches; `B1..B3` use a single `R2_s >= 2^{46}` branch for both `mu32_15` and `sub3`):
  - `rho_1 <= 3.63e-6`, `rho_2 <= 2.65e-6` (`B0` at `r_{2,\min} = 0.3609375`: `1 / (0.3609375 * 2^{20}) = 2.642e-6`), `rho_3 <= 1.56e-3` (`B0`), `rho_d <= 0.25*(rho_1+rho_2+rho_3) + 1e-7 <= 3.92e-4`.
  - Quantized `mu_{ij,15}` error: `eps_mu <= 3.45e-5`.
  - If `r0_n <= R_lim = 94,208` (`1.4375 * 2^{16}`), then `u_0 = r_0/d^{1/2} <= 1.4375 / (1 - 4.4e-4) < 1.439`, so `||b_0||_2 <= 1.200 d^{1/4} << 2 d^{1/4}`.
  - Otherwise `r0_n >= 94,209 => u_0 >= u_{0,\min} = 1.436`. Together with `u_1 >= 0.75 u_0`, `u_2 >= c_2 u_1`, `u_3 >= c_3 u_2`, and `u_0 u_1 u_2 u_3 = 1`, `(u_0, u_1, u_2, u_3)` lies in the convex log-simplex spanned by the 4 exact vertices (`u_0 u_1 u_2 u_3 = 1` at every vertex):
    - `V0 = (9.3875, 7.0406, 0.6022, 0.02512)`
    - `V1 = (1.4360, 13.1646, 1.1260, 0.04698)`
    - `V2 = (1.4360, 1.0770, 3.9368, 0.16424)`
    - `V3 = (1.4360, 1.0770, 0.0921, 7.01900)`
    Over this simplex, `u_max = (9.388, 13.165, 3.937, 7.019)` (`sh in [-8, 5]`), `u_min = (1.436, 1.077, 0.09212, 0.02512)`, and `eps_r = (4.33e-4, 4.40e-4, 5.90e-4, 2.59e-3)`.
- **Non-circular level-by-level coordinate bounds** for any vector with `Q_int(x) <= 94,208`:
  1. `t3 <= R_lim => |x3| <= floor(sqrt(1.4375 / ((1-eps_r3)*0.02512))) = 7`.
  2. `|dy2| <= 7 eps_mu = 2.42e-4`; `t2 <= R_lim => |y2_q| <= 3.96 => |x2| <= floor(3.96 + 7*0.5052) = 7`.
  3. `|dy1| <= 14 eps_mu = 4.83e-4`; `t1 <= R_lim => |y1_q| <= 1.16 => |x1| <= floor(1.16 + 14*0.5005) = 8`.
  4. `|dy0| <= 22 eps_mu = 7.59e-4` (since `y0` minimizes `|x0 + c0_q|`).
- **Completeness:** By Minkowski / Hermite's constant `gamma_4 = sqrt(2)`, there exists `x^* in Z^4 \ {0}` (with `x^*_3 >= 0`, etc., by negation symmetry) having `Q_true(x^*) <= sqrt(2) = 1.414214`. Its perturbation satisfies `dQ_mu <= 0.01085`, `dQ_r <= 0.00366`, and `>> 15` truncations only decrease `Q_int`, so `Q_int(x^*)/65536 <= 1.42872 < 1.4375 = R_lim/65536` (`+0.00878` strict margin). Phase C is **guaranteed** to find a hit!
- **Soundness:** Any hit (and every visited partial node) with `Q_int <= R_lim` satisfies `Q_true <= 1.4375 + 0.0110 + 0.0038 + 0.0009 = 1.4532 < R_eff = 1.455`, yielding `||v||_2 <= sqrt(1.455) d^{1/4} = 1.2063 d^{1/4} << 2 d^{1/4}`.

### 6.3 Shift-Invariant 1D Unimodal Sum Lemma & 4-Vertex Node Bounds
- **1D Unimodal Sum Lemma:** For any shift `c in R`, radius `r > 0`, and non-negative even unimodal `g` on `[-r, r]`: `sum_{k in Z: |k+c| <= r} g(k + c) <= g(0) + integral_{-r}^{r} g(t) dt`. (Partition `Z + c` at the element closest to `0`, bounding it by `g(0)` and comparing every remaining point to the unit interval away from `0`.)
- Applying this recursively over `x3 >= 0` (`x3=0` contributes `1` half-slice, `x3 >= 1` contributes half of the full symmetric ellipsoid) for every node with `Q_true <= R_eff = 1.455`:
  - `F3(u) = 1 + sqrt(R_eff / u_3)`
  - `F2(u) = 1 + sqrt(R_eff / u_2) + (pi/2) R_eff / sqrt(u_2 u_3) + sqrt(R_eff / u_3)`
  - `F1(u) = (2 pi / 3) R_eff^{3/2} / sqrt(u_1 u_2 u_3) + (pi/2) R_eff (1/sqrt(u_1 u_2) + 1/sqrt(u_1 u_3) + 1/sqrt(u_2 u_3)) + sqrt(R_eff/u_1) + sqrt(R_eff/u_2) + sqrt(R_eff/u_3)`
- Each term `c * prod u_j^{-a_j}` is log-convex (hence convex) in `y_j = ln u_j`, so `F3, F2, F1` are convex over the polytope `y_0 >= ln(1.436)`, `y_1 - y_0 >= ln(0.75)`, `y_2 - y_1 >= ln(c_2)`, `y_3 - y_2 >= ln(c_3)`, `sum y_j = 0`, and attain their maxima at its 4 extreme vertices:

| Vertex | `(u_0, u_1, u_2, u_3)` (`prod = 1`) | `F3(u)` | `F2(u)` | `F1(u)` |
|---|---|---:|---:|---:|
| **`V0`** | `(9.3875, 7.0406, 0.6022, 0.02512)` | **`8.61`** | **`28.75`** | **`46.01`** |
| **`V1`** | `(1.4360, 13.1646, 1.1260, 0.04698)` | `6.57` | `17.64` | `24.88` |
| **`V2`** | `(1.4360, 1.0770, 3.9368, 0.16424)` | `3.98` | `7.43` | `18.54` |
| **`V3`** | `(1.4360, 1.0770, 0.0921, 7.01900)` | `1.46` | `8.27` | `20.93` |

- **Certified Integer Node Bounds:** `N_3 <= floor(8.61) = 8`, `N_2 <= floor(28.75) = 28`, `N_1 <= floor(46.01) = 46`. Moreover, the number of visited `(x3 = 0, x2 > 0)` nodes satisfies `k_0 <= floor(sqrt(R_eff / u_{2,\min})) = floor(sqrt(1.455 / 0.09212)) = 3`.
- **Exact Literal Phase C Step Budget (`C_PHC = 2,599`):**
  - `C2 = 206`.
  - `X3`: `8` bodies * `17` (`t3` `4` + `rem3, c2, c1_3, c0_3` `4` + `x2_start` `3` + `X2 d2=+1 init` `4` + `x3+=1, jmp` `2`) + `4` (final fail) `= 140`.
  - `X2` (at most `2 N_3 - 1 = 15` sweeps): `d2=-1` setup `1*2 + 7*4 = 30` + `15*6 = 90` (fails) + `28*21 = 588` (`t2` `6` + `rem2` `1` + `c1, c0_base` `4` + `X1 d1=+1 init` `7` + `X2 tail` `3`) + joint short-circuit `(x1_start + d1=-1 setup)` across all `28` nodes: `1*(6+4)` for `(0,0)`, `k_0*(7+7)` for `(0, x2>0)`, `(27 - k_0)*(5+5)` for `x3>0`, maximized at `k_0 = 3` as `25*10 + 3*14 = 292` -> `30 + 90 + 588 + 292 = 1,000`.
  - `X1` (at most `2 N_2 - 1 = 55` sweeps): `55*6 = 330` (fails) + `46*20 = 920` (bodies) + `3` (`HIT`) `= 1,253`.
  - **Total `C_PHC = 206 + 140 + 1,000 + 1,253 = 2,599` steps.**

---

## 7. Phase D Overflow-Free Proof (Cramer + Hadamard & 2-Limb Reconstruction)

1. **All intermediate coordinates `x^{(t)}` fit in `int64` with `>= 55x` headroom:**
   - Every column of every intermediate basis `B^{(t)}` — including the mid-step basis `B^{(mid)}` inside `TAG_S2_FUSED_SWAP` / `TAG_S2_FUSED_ADV` (which is the basis immediately after `ST1_DONE`, whose columns have norms `<= B_0, B_1, B_3, B_3`) — has Euclidean norm `<= B_3 = 347,477.80`, and `||v||_2 <= 2 d^{1/4}`.
   - By Cramer's rule and Hadamard's inequality, for every `t` and every `i in {0..3}`:
     $$|x_i^{(t)}| = \frac{|\det(b_0^{(t)}, \dots, v, \dots, b_3^{(t)})|}{d} \le \frac{\|v\|_2 \cdot B_3^3}{d} \le \frac{2 d^{1/4} B_3^3}{d} \le 2 B_3^3 \approx 8.391 \times 10^{16} < 2^{57} \ll 2^{63}$$
     (`109.9x` headroom!).
   - In every backward shear `x_j <- x_j - q_j * x_k`, the product equals the difference of two valid intermediate coordinates: `q_j * x_k = x_j^{(after)} - x_j^{(before)}`, so `|q_j * x_k| <= 4 B_3^3 \approx 1.678 \times 10^{17} < 2^{58} \ll 2^{63}` (`55.0x` headroom!).
2. **Exact overflow-free 2-limb reconstruction `v = B_in * x`:**
   - Writing `x_c = x_{hi,c} * 2^{30} + x_{lo,c}` with `x_{hi,c} = x_c >> 30` (`|x_{hi,c}| <= 7.815 * 10^7 < 2^{27}`) and `0 <= x_{lo,c} < 2^{30}`:
     - `|s_hi| <= 4 M * 7.815 * 10^7 = 4.097 * 10^{13} < 2^{46}` (no overflow during accumulation).
     - `|s_lo| <= 4 M * 2^{30} = 5.630 * 10^{14} < 2^{50}` (no overflow during accumulation).
     - Because `s_hi * 2^{30} + s_lo = v[r]` with `|v[r]| <= ||v||_2 <= 2 d^{1/4} <= 2 B_0 = 524,284`, the exact sum `s_hi` cancels to `|s_hi * 2^{30}| = |v[r] - s_lo| <= 5.630 * 10^{14} < 2^{50} << 2^{63}` (`16,383x` headroom!). Thus `(s_hi << 30) + s_lo` computes `v[r]` **exact with zero wraparound**.

---

## 8. Exact Static 4-Sink Kirchhoff Work Bound (`W <= 18,760 <= 18,800`) & Working Space (`S <= 19,408 <= 19,456`)

Combining each forward LLL transition with its paired Phase D tape-replay cost:

| Transition | Forward Steps | Paired Phase D Replay | Combined `D_*` | Max Count (parameterized by `s2_3 in [0, 43]`) |
|---|---:|---:|---:|---|
| `P0` | `145` | `0` | `145` | `1` |
| `ST1_SWAP` | `31` | `14` (`tag 0`) | `45` | `<= s1_big + s2 + 1 = 65` |
| `ST1_DONE` | `37` | `0` (fused!) | `37` | `<= s2 + 1 = 44` (`s2` on `ST1_EARLY`) |
| `ST1_EARLY` | `22` | `18` (`tag 5`) | `40` | `<= 1` (Sink 4) |
| `ST2_SWAP` | `62` | `24` (`tag 4`) | `86` | `s2_2 = 43 - s2_3` |
| `ST2_ADV` | `66` | `18` (`tag 2`) | `84` | `1 + s2_3` (`s2_3` on `ST1/ST2_EARLY`) |
| `ST2_EARLY` | `44` | `18` (`tag 2`) | `62` | `<= 1` (Sink 3) |
| `ST3_STAY` | `104` | `20` (`tag 1`) | `124` | `s3 - s2_3 = 60 - s2_3` |
| `ST3_BREAK` | `102` | `22` (`tag 3`) | `124` | `s2_3` |
| `ST3_DONE` | `126` | `24` (`tag 6`) | `150` | `1` (Sink 1) |
| `ST3_EARLY` | `71` | `24` (`tag 6`) | `95` | `1` (Sink 2) |
| `Phase C` | `2,599` | `0` | `2,599` | `1` (Sink 1 only) |
| `Phase D Tail` | `91` | `0` | `91` | `1` (loop exit `2` + 2-limb `89`) |

Because `Delta = (D_S2A - D_S2S) + (D_S3B - D_S3S) = (84 - 86) + (124 - 124) = -2 <= 0`, every sink is maximized at **`s2_3 = 0`**:
- **Sink 1 (`ST3_DONE + Phase C + Phase D`, DOMINANT):**
  `145 + 65*45 + 44*37 + 43*86 + 1*84 + 60*124 + 0*124 + 150 + 2,599 + 91 = 18,760 <= 18,800` (`+40` steps margin!).
- **Sink 2 (`ST3_EARLY + Phase D`):** `16,106 <= 18,800`.
- **Sink 3 (`ST2_EARLY + Phase D`):** `15,989 <= 18,800`.
- **Sink 4 (`ST1_EARLY + Phase D`):** `15,930 <= 18,800`.
- **Small dimensions:**
  - `k = 1`: `W <= 6`.
  - `k = 2`: By the same no-two-consecutive-small-swaps lemma (`G11 >= G00/2` terminates immediately), total swaps `<= 1 + floor(log_2(2 M^2)) = 35`, so `W <= 1,200 << 18,800` and `||b0||_2 <= (4/3)^{1/4} d^{1/2} = 1.0746 d^{1/2} << 2 d^{1/2}`.
  - `k = 3`: `s1_big <= floor(log_3(3 M^2 / 5)) = 20`, `s2 <= 1 + floor(log(R_{max,3}^2 / 21)/log(1/0.50002)) = 67`, `W <= 10,800 << 18,800`; in Band `B1_3` (`R1_0 >= 65,536, s1 = 0`), `|mu_21| <= 0.5152 => r_2 >= 0.234 r_1`, so on exit `r_1 >= 0.75 r_0, r_2 >= 0.234 r_1 => ||B[0]||_2 <= (1/(0.75^2 * 0.234))^{1/6} d^{1/3} = 1.402 d^{1/3} << 2 d^{1/3}`.

### Peak Working-Space Ledger (`S <= 19,408 <= 19,456` bits)
- **Tape (`170` entries):** `170 * (8 + 3*32) = 17,680` bits.
- **27-word scalar register bank (`27 * 64 = 1,728` bits):**
  - During LLL (`B1..B3` peak): `10` Gram `int64`s (`640`) + `3` `int64` & `3` `int32` GS persistent (`288`) + `tp` (`16`) + `q10_pending` (`32`) + `9` `int64` & `5` `int32` State 3 temporaries (`736`) = `1,712 <= 1,728` bits (`B0` overlays `D2, D3, C20, C21` inside the same GS slots).
  - During Phase C (`G` dead; only `tp` + tape persist): `tp` (`16`) + `8` `int64`s (`r_0_n..r_3_n, rem3, rem2, rem1, t` = `512`) + `24` `int32`s (`6` `mu_ij_15`, `x3, x2, x1, x0, x2_start, x1_start, c2, c1_3, c0_3, c1, c0_base, c0_start, c0, y2_start, y2, y1_start, y1, y0` = `768`) = `1,296 <= 1,728` bits.
  - During Phase D: `4` `x` + `8` `x_hi/x_lo` + `4` `v` + `6` loop/temp `int64`s = `1,408 <= 1,728` bits.
  - During `k <= 3` (no tape): `9` `B` + `6` `G` + `10` temp `int64`s = `1,600 << 19,456` bits.
- **Peak total:** `17,680 + 1,728 = 19,408 <= 19,456` bits.

---

## 9. Empirical Validation

A literal instruction-counting and `int64`/`int32`-overflow-checking Python emulator matching Section 2 line-for-line was executed on **`15,128` full-rank bases** across `k in {1, 2, 3, 4}` (including `1,600` sheared `D_4` lattices across 16 scales spanning all 4 bands, extreme skewed `u_0 << u_3` bases, `B0`-targeted tiny-`r1`/tiny-`r2`/tiny-`r3` bases, HNF, knapsack, sheared small-det, Fibonacci `k=2`, and uniform full-range bases):
- **0 failures, 0 overflows, 100% lattice membership & `||v||_2 <= 2 d^{1/k}` verified in exact rational arithmetic** (`max ||v||_2 / d^{1/4} = 1.198905`).
- **All 4 bands and all 4 terminal sinks exercised:** `B0 = 5,949`, `B1 = 1,637`, `B2 = 1,857`, `B3 = 1,843`; `exit_st1`, `exit_st2`, `exit_st3`, and `phC_b0_shortcut` all verified.
- **Every observed per-transition step count strictly satisfied its static bound** (`P0 <= 145`, `ST1_SWAP <= 31`, `ST1_DONE <= 37`, `ST2_SWAP <= 62`, `ST2_ADV <= 66`, `ST3_BREAK <= 102`, `ST3_STAY <= 104`, `ST3_DONE <= 126`, `PHC_C2 <= 183 <= 206`, `PHC_C4 <= 273 <= 2,393`, `MAX_TAPE = 42 <= 170`, `MAX_X_BITS = 25 <= 57`).
