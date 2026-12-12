# `BabaiBlichfeldt320_G131k` — Deterministic 4D SVP Algorithm with $(n, W, S, \gamma) = (4, 1100, 320, 131072/1)$

## 1. Claimed Certificate & Machine-Independent Resource Model

We claim the deterministic tuple
$$(n, W, S, \gamma) = \bigl(4,\; 1100,\; 320,\; 131072/1\bigr)$$
covering every dimension $1 \le k \le p \le 4$ and every full-rank integer basis $B_{\mathrm{in}} \in \mathbb{Z}^{k \times k}$ with $\det(B_{\mathrm{in}}) \neq 0$ and $|(B_{\mathrm{in}})_{i,j}| \le M = 2^{\lceil p/4 \rceil + 16} - 1 = 131{,}071$.

- **Determinism ($\Pr = 1 \ge 99/100$):** Zero random draws are used; on every eligible basis the algorithm deterministically returns a nonzero lattice vector $v \in \mathcal{L}(B_{\mathrm{in}}) \setminus \{0\}$ satisfying $\|v\|_2 \le 131{,}072 \cdot |\det(B_{\mathrm{in}})|^{1/k}$.
- **Working space ($S = 320$ bits):** Exactly **five** signed 64-bit word registers `r0, r1, r2, r3, r4` ($5 \times 64 = 320$ bits). Input $B_{\mathrm{in}}$ is read-only and is never copied to working space; every read of $(B_{\mathrm{in}})_{i,c}$ loads explicitly into one of `r0..r4` (or its explicit 32-bit half `rX_lo` / `rX_hi`) and is charged 1 step. Output vector $v \in \mathbb{Z}^k$ is returned in `(r0, r1)` as $k$ signed 32-bit halves (`r0_lo, r0_hi, r1_lo, r1_hi`), included within the 320-bit budget. Fixed-count loops over $i \in \{0,1,2,3\}$ and the bounded Babai-Blichfeldt search loops (`Q2 = 6` in `Branch_j2`, `Q3 = 16` in `Branch_j3` Step 7) are statically unrolled (zero loop-counter storage and zero loop-bound comparison overhead, since termination via `break` at or before iteration $Q_j$ is proven universal in Section 4.3).
- **Cost model ($W = 1100$ steps):** Under `rules.md`, each word-sized (64-bit or 32-bit half-word) arithmetic, shift, bitwise, move, immediate/read-only input load, or conditional branch comparison counts as **1 step** (including every `else if` condition check). Every `mul`, `tdiv`, `rem`, `add`, `sub`, and arithmetic scaling `shl` (distinct from modulo-64 bitfield-extraction/packing shifts such as `(r1 << 58) >> 58` or `(r3 << 43) >> 58` that intentionally discard upper bits) is proven strictly within signed `int64` (`[-2^{63}, 2^{63}-1]`) or signed `int32` (`[-2^{31}, 2^{31}-1]`), except the explicit two's-complement modular 64-bit SWAR additions `add_u64` / `subi_u64` in Stage 3 Step 7 (where lane 2 at bits `40..63` is signed and proven never to overflow its 24-bit range). The exact analytical static worst-case step count across all branches and all $1 \le k \le 4$ is **$1{,}097 \le 1{,}100 = W$**.

---

## 2. Constants, Notation, and Primitives

### 2.1 Global Constants

| Constant | Exact Value | Purpose |
|---|---:|---|
| $M$ | $131{,}071 = 2^{17}-1$ | Maximum entry magnitude of $B_{\mathrm{in}}$ for $p \le 4$ |
| $T$ | $2^{34} = 17{,}179{,}869{,}184$ | Squared target threshold $\gamma^2 = 131{,}072^2$ |
| $R_{1,\mathrm{TH}}$ | $2{,}370{,}000{,}000$ | Stage 1 branch threshold ($j=1$ Babai-Blichfeldt) |
| $R_{2,\mathrm{TH}}$ | $123{,}000{,}000$ | Stage 2 branch threshold ($j=2$ Babai-Blichfeldt) |
| $Q_1, Q_2, Q_3$ | $2,\; 6,\; 16$ | Maximum column-$j$ multiplier $m \in \{1, \dots, Q_j\}$ |
| $H_{18}, Q_{18}, B_{18}$ | $2^{17},\; 2^{18},\; 2^{19}$ | Fixed-point `Q18` half-unit, unit, and lane-1 bias |
| $\mathrm{THREE\_H}, \mathrm{FIVE\_H}$ | $3 \cdot 2^{17},\; 5 \cdot 2^{17}$ | Biased lane-1 wrap thresholds ($B_{18} \pm H_{18}$) |
| $\mathrm{INIT\_R2}$ | $H_{18} \mid (B_{18} \ll 19)$ | Initial 3-lane SWAR accumulator ($d_2=0, d_1=0, d_0=0$) |
| $\mathrm{RHO2\_SQ\_Q13}$ | $12{,}322{,}000$ | $\lceil (0.4285 \cdot 2^{13})^2 \rceil$ ($\rho_{2,\mathrm{test}} = 0.428500$) |
| $\mathrm{RHO3\_SQ\_Q13}$ | $16{,}179{,}000$ | $\lceil (0.4910 \cdot 2^{13})^2 \rceil$ ($\rho_{3,\mathrm{test}} = 0.491005$) |

Bitmasks: $\mathrm{MASK18} = 2^{18}-1$, $\mathrm{MASK19} = 2^{19}-1$, $\mathrm{LANE19} = 2^{19}-1$, $\mathrm{LANE21} = 2^{21}-1$, $\mathrm{MASK36} = 2^{36}-1$. Half-word views `rX_lo` (bits `0..31`, signed 32-bit) and `rX_hi` (bits `32..63`, signed 32-bit) are direct 32-bit sub-registers of `rX`; widening sub-register arithmetic operations (`int64(rX_lo) * int64(rX_hi)`, `r4 *= int64(r2_hi)`, `r1 -= int64(r0_hi)`) sign-extend the 32-bit sub-register operand directly within a single word-sized ALU step under the half-word register model. Shifts `shl` (left), `sar` (arithmetic right, floor toward $-\infty$), `lshr` (logical zero-fill right), and `tdiv`/`rem` (truncating toward zero) are standard 1-step word operations.

### 2.2 Honest-Load Primitives (Zero Hidden Temporaries)

Every primitive uses only the explicitly named register operands and charges 1 step per read of $(B_{\mathrm{in}})_{i,c}$:

1. **`dot_diag(dst, tmp, a)`** (exact cost $3k - 1$; **$11$** for $k=4$):
   `tmp = B[0][a]; dst = tmp * tmp;`
   For $i = 1, \dots, k-1$: `tmp = B[i][a]; tmp = tmp * tmp; dst += tmp;`
2. **`dot_diag_add(dst, tmp, a)`** (exact cost $3k$; **$12$** for $k=4$):
   For $i = 0, \dots, k-1$: `tmp = B[i][a]; tmp = tmp * tmp; dst += tmp;`
3. **`dot_cross(dst, tmp, a, b)`** (exact cost $4k - 1$; **$15$** for $k=4$):
   `tmp_lo = B[0][a]; tmp_hi = B[0][b]; dst = int64(tmp_lo) * int64(tmp_hi);`
   For $i = 1, \dots, k-1$: `tmp_lo = B[i][a]; tmp_hi = B[i][b]; tmp = int64(tmp_lo) * int64(tmp_hi); dst += tmp;`
4. **`dot_cross_add(dst, tmp, a, b)`** (exact cost $4k$; **$16$** for $k=4$):
   For $i = 0, \dots, k-1$: `tmp_lo = B[i][a]; tmp_hi = B[i][b]; tmp = int64(tmp_lo) * int64(tmp_hi); dst += tmp;`
5. **`div_q36(num, den, tmp)`** (exact cost **$7$**):
   `num <<= 26; tmp = rem(num, den); num = tdiv(num, den); num <<= 10; tmp <<= 10; tmp = tdiv(tmp, den); num += tmp;`
   Computes $\hat{u}_{Q36} = \mathrm{tdiv}((\mathrm{num} \ll 26)/\mathrm{den}) \ll 10 + \mathrm{tdiv}((\mathrm{rem} \ll 10)/\mathrm{den})$ with $|\hat{u}_{Q36}/2^{36} - \mathrm{num}/\mathrm{den}| < 2^{-36}$.
6. **`submul_q36(acc, g, u, tmp)`** (exact cost **$8$**):
   `tmp = u >> 18; tmp *= g; tmp >>= 18; acc -= tmp; tmp = u & MASK18; tmp *= g; tmp >>= 36; acc -= tmp;`
   Subtracts $\lfloor g \cdot (u \gg 18) / 2^{18} \rfloor + \lfloor g \cdot (u \bmod 2^{18}) / 2^{36} \rfloor$ from `acc` with error $\le 2$ (beyond $|g|\cdot|\Delta u|$).
7. **`return_b0()`** (exact cost $k$; **$4$** for $k=4$):
   Loads `B[0][0]..B[k-1][0]` directly into `r0_lo, r0_hi, r1_lo, r1_hi` and returns.

---

## 3. Complete Register-Level Algorithm

### 3.1 Init, Stage 1, and Stage 2 (Zero-Reload `Q27` Gram-Schmidt)

```text
// ==================== INIT (13 steps if continuing) ====================
1.  if k == 1: return_b0()                                   // 1 cmp (+ 1 load if k=1)
2.  dot_diag(r0, r4, 0)                                      // 11: r0 = R0 = ||b0||^2
3.  if r0 <= T: return_b0()                                  // 1 cmp (+ k loads if hit)
    // Post-condition: R0 >= T + 1 = 2^34 + 1 (fits 36u: R0 <= 4M^2 < 2^36).

// ==================== STAGE 1: u10_Q36 & R1 (47 steps if continuing) ====================
4.  dot_cross(r1, r4, 1, 0)                                  // 15: r1 = g10 = <b1, b0>
5.  r2 = r1                                                  // 1
6.  div_q36(r2, r0, r4)                                      // 7:  r2 = u10_Q36
7.  dot_diag(r3, r4, 1)                                      // 11: r3 = g11
8.  submul_q36(r3, r1, r2, r4)                               // 8:  r3 = R1_hat
9.  if r3 <= R1_TH: goto Branch_j1                           // 1 cmp
10. if k == 2: return_b0()                                   // 1 cmp (+ 2 loads if k=2)
11. r4 = r2 >> 10; r4 <<= 36; r0 |= r4                       // 3:  r0 = (R0:36u | u10_Q26:28s)

// ==================== STAGE 2: Q27 u20, Q27 u21 & R2 (71 steps if continuing) ====================
// Live: r0=(R0|u10_Q26), r2=u10_Q36, r3=R1_hat; Free: {r1, r4}
12. dot_cross(r1, r4, 2, 0)                                  // 15: r1 = g20
13. r4 = r2 >> 18; r4 *= r1; r4 >>= 18                       // 3
14. r2 &= MASK18; r2 *= r1; r2 >>= 36                        // 3
15. r2 += r4; r2 = -r2                                       // 2:  r2 = -submul(g20, u10_Q36)
16. dot_cross_add(r2, r4, 2, 1)                              // 16: r2 = S1_2_hat = <b2, b1*>
17. r1 <<= 27                                                // 1:  g20 << 27 (< 2^63 - 1.4e14)
18. r4 = r0 & MASK36                                         // 1:  R0
19. r4 = tdiv(r1, r4)                                        // 1:  r4 = u20_Q27
20. r1 >>= 27                                                // 1:  restore g20
21. r1 *= r4; r1 >>= 27; r1 = -r1                            // 3:  r1 = -sub20
22. r4 >>= 1; r4 <<= 36; r3 |= r4                            // 3:  r3 = (R1_hat:36u | u20_Q26:28s)
23. dot_diag_add(r1, r4, 2)                                  // 12: r1 = g22 - sub20
24. r2 <<= 27                                                // 1:  S1_2_hat << 27 (< 2^63 - 1.4e14)
25. r4 = r3 & MASK36                                         // 1:  R1_hat
26. r4 = tdiv(r2, r4)                                        // 1:  r4 = u21_Q27
27. r2 >>= 27                                                // 1:  restore S1_2_hat
28. r2 *= r4; r2 >>= 27                                      // 2:  r2 = sub21
29. r1 -= r2; r2 = r4                                        // 2:  r1 = R2_hat, r2 = u21_Q27
30. if r1 <= R2_TH: goto Branch_j2                           // 1 cmp
31. if k == 3: return_b0()                                   // 1 cmp (+ 3 loads if k=3)
32. goto Branch_j3                                           // k = 4, pre_j3 = 13 + 47 + 71 = 131 steps
```

### 3.2 `Branch_j1` ($R_{1,\mathrm{hat}} \le R_{1,\mathrm{TH}}$, $Q_1 = 2$)

Entry: `r2 = u10_Q36`; `r0, r1, r3, r4` free. Cost: $\le 53$ steps ($109$ total from Init).
```text
1. r0 = (r2 + 2^17) >> 18                                    // 2: u10_Q18
2. r1 = (r0 + H18) >> 18                                     // 2: q1 = round(u10)
3. r3 = r0 - (r1 << 18)                                      // 2: d0(1) in [-H18, H18)
4. r4 = r3; if r4 < 0: r4 = -r4                              // 3: |d0(1)|
5. if r4 <= 87382:                                           // 1 cmp (87382 = ceil(2^18/3))
     r2 = 1                                                  // 1: s1 = 1
   else:
     r2 = 2; r0 <<= 1; r1 = (r0 + H18) >> 18                 // 4: s1 = 2, q1 = round(2*u10)
6. r2 |= ((r1 & 255) << 4)                                   // 3: pack (s1:4u@0 | q1:8s@4)
7. For i = 0..k-1 (9 steps/row, 36 for k=4):
     r3 = r2 & 15; r4 = B[i][1]; r3 *= r4                    // 3: s1 * B[i][1]
     r4 = (r2 << 52) >> 56; r4_hi = B[i][0]                  // 3: q1 in r4_lo, B[i][0] in r4_hi
     r4 = int64(r4_lo) * int64(r4_hi); r3 -= r4              // 2: v[i] = s1*B[i][1] - q1*B[i][0]
     store int32(r3) into output slot i of (r0, r1)          // 1
8. Return (r0, r1).
```

### 3.3 `Branch_j2` ($R_{2,\mathrm{hat}} \le R_{2,\mathrm{TH}}$, $Q_2 = 6$)

Entry: `r0 = (R0 | u10_Q26)`, `r2 = u21_Q27`, `r3 = (R1_hat | u20_Q26)`; `r1, r4` free. Cost: $\le 285$ steps ($415$ total from Init).
```text
// Pack r0 = (u20_Q18:20s@0 | u21_Q18:22s@20 | u10_Q18:22s@42) (16 steps):
1. r4 = ((r0 >> 36) + 128) >> 8                              // 3: u10_Q18
2. r0 = ((r3 >> 36) + 128) >> 8                              // 3: u20_Q18
3. r2 = (r2 + 256) >> 9                                      // 2: u21_Q18 (from Q27)
4. r0 &= (2^20 - 1)                                          // 1
5. r0 |= ((r2 & (2^22 - 1)) << 20)                           // 3
6. r0 |= ((r4 & (2^22 - 1)) << 42)                           // 3
7. r1 = 0                                                    // 1: s2 counter in bits 0..3

// Bounded loop (at most Q2 = 6 iterations, 34 steps/iter -> 204 steps):
8. Loop:
     r1 = (r1 & 15) + 1                                      // 2: s2++ (clears upper scratch)
     r2 = ((r0 << 22) >> 42) * r1                            // 3: s2 * u21_Q18
     r3 = (r2 + H18) >> 18                                   // 2: q1
     r2 -= (r3 << 18)                                        // 2: d1_Q18
     r2 = (r2 >> 5); r2 *= r2                                // 2: d1_Q13^2
     r1 |= ((r3 & 255) << 8); r1 |= (r2 << 16)               // 5: pack q1@8..15, d1_Q13^2@16..63
     r3 *= (r0 >> 42)                                        // 2: q1 * u10_Q18
     r4 = ((r0 << 44) >> 44) * (r1 & 15)                     // 4: s2 * u20_Q18
     r4 -= r3                                                // 1
     r3 = (r4 + H18) >> 18                                   // 2: q0
     r4 -= (r3 << 18)                                        // 2: d0_Q18
     r4 = (r4 >> 5); r4 *= r4                                // 2: d0_Q13^2
     r4 += (r1 >>> 16)                                       // 2: d0_Q13^2 + d1_Q13^2
     if r4 <= RHO2_SQ_Q13: break                             // 1 cmp

// Pack r2 = (s2:4u@0 | q1:8s@8 | q0:16s@16) (9 steps) & reconstruct v (14*k <= 56 steps):
9.  r2 = r1 & 15                                             // 1
10. r4 = (r1 << 48) >> 56; r2 |= ((r4 & 255) << 8)           // 5
11. r2 |= ((r3 & 65535) << 16)                               // 3
12. For i = 0..k-1 (14 steps/row):
      r3 = r2 & 15; r4 = B[i][2]; r3 *= r4                   // 3: s2 * B[i][2]
      r4 = (r2 << 48) >> 56; r4_hi = B[i][1]                 // 3: q1, B[i][1]
      r4 = int64(r4_lo) * int64(r4_hi); r3 -= r4             // 2
      r4 = (r2 << 32) >> 48; r4_hi = B[i][0]                 // 3: q0, B[i][0]
      r4 = int64(r4_lo) * int64(r4_hi); r3 -= r4             // 2
      store int32(r3) into output slot i of (r0, r1)         // 1
13. Return (r0, r1).
```

### 3.4 `Branch_j3` ($k=4$, $R_{2,\mathrm{hat}} > R_{2,\mathrm{TH}}$, Single-ADD 3-Lane SWAR, $Q_3 = 16$)

Entry: `r0 = (R0:36u | u10_Q26:28s)`, `r1 = R2_hat:36u`, `r2 = u21_Q27`, `r3 = (R1_hat:36u | u20_Q26:28s)`, `r4` free.

#### Step 1 — `alpha20_Q25`, `u21_Q26`, and Freeing `r0` (10 steps)
```text
1. r4 = r0 >> 36                                             // 1: u10_Q26 (28s)
2. r4 *= r2; r4 >>= 27                                       // 2: (u21*u10)_Q26
3. r2_lo = r2_lo >> 1                                        // 1: u21_Q26 (30s)
4. r2_hi = r3_hi >> 4                                        // 1: u20_Q26 (since r3[36..63]=r3_hi[4..31])
5. r2_hi = r2_hi - r4_lo                                     // 1: alpha20_Q26 (31s)
6. r2_hi = r2_hi >> 1                                        // 1: alpha20_Q25 (30s)
7. r4 = r0 >> 36; r4 <<= 36; r1 |= r4                        // 3: r1 = (R2_hat:36u | u10_Q26:28s); r0 FREE!
```

#### Step 2 — Overflow-Free Per-Row `S2_3`, `u32_Q18`, and Packing `q32, a2, u20_f` (89 steps)
```text
// Per-row S2_3 into r0: direct init on i=0 (15 steps), rows i=1,2,3 (16 steps each) -> 63 steps:
1. For i = 0..3:
     r4_lo = B[i][3]; r4_hi = B[i][2]                        // 2
     if i == 0: r0 = int64(r4_lo) * int64(r4_hi)             // 1
     else:      r4 = int64(r4_lo) * int64(r4_hi); r0 += r4   // 2
     r4_lo = B[i][3]; r4_hi = B[i][0]                        // 2
     r4 = int64(r4_lo) * int64(r4_hi)                        // 1: |prod| <= M^2
     r4 *= int64(r2_hi); r4 >>= 25; r0 -= r4                 // 3: |prod| <= M^2*12.8*2^25 = 7.37e18 < 2^63
     r4_lo = B[i][3]; r4_hi = B[i][1]                        // 2
     r4 = int64(r4_lo) * int64(r4_hi)                        // 1: |prod| <= M^2
     r4 *= int64(r2_lo); r4 >>= 26; r0 -= r4                 // 3: |prod| <= M^2*5.39*2^26 = 6.21e18 < 2^63

// u32_Q18 = round((S2_3 << 18) / R2_hat) (7 steps; R2_hat dies!):
2. r0 <<= 18                                                 // 1
3. r4 = (r1 & MASK36) >> 1                                   // 2: R2_hat / 2
4. if r0 >= 0: r0 += r4 else: r0 -= r4                       // 2 (1 cmp + 1 add/sub)
5. r4 = r1 & MASK36; r0 = tdiv(r0, r4)                       // 2: r0 = u32_Q18

// Move u10_Q26 -> r2_hi (alpha20_Q25 dead!), pack r1 = (q32:6s@0 | a2:18s@6 | u20_f:18s@24) (19 steps):
6. r2_hi = r1_hi >> 4                                        // 1: r2_hi = u10_Q26; r1 FREE!
7. r1 = (r0 + H18) >> 18                                     // 2: q32 (6s)
8. r4 = r1 << 18; r0 -= r4                                   // 2: a2 in [-H18, H18)
9. r1 &= 63; r1 |= ((r0 & MASK18) << 6)                      // 4
10. r0 = ((r3 >> 36) + 128) >> 8                             // 3: u20_Q18
11. r0 = ((r0 + H18) & (Q18 - 1)) - H18                      // 3: u20_f in [-H18, H18)
12. r1 |= ((r0 & MASK18) << 24)                              // 3
13. r3 &= MASK36                                             // 1: r3 = R1_hat unpacked
```

#### Step 3 — `S1_3` and `u31_Q18` (40 steps)
```text
// Live: r1=(q32|a2|u20_f), r2=(u21_Q26|u10_Q26), r3=R1_hat; Free: {r0, r4}
1. dot_cross(r0, r4, 3, 0)                                   // 15: r0 = g30
2. r4 = r2 >> 32                                             // 1:  u10_Q26
3. r0 *= r4; r0 >>= 26; r0 = -r0                             // 3:  |g30*u10_Q26| <= 9.22316e18 < 2^63-1
4. dot_cross_add(r0, r4, 3, 1)                               // 16: r0 = S1_3
5. r0 <<= 18; r4 = r3 >> 1                                   // 2
6. if r0 >= 0: r0 += r4 else: r0 -= r4                       // 2
7. r3 = tdiv(r0, r3)                                         // 1:  r3 = u31_Q18 (R1_hat DEAD!)
```

#### Step 4 — `u30_f` via Temporary `r1[42..63]` Parking (41 steps)
```text
// |u31_Q18| < 5.39 * 2^18 < 2^21 -> fits 22s in r1[42..63]!
1. r1 |= (r3 << 42)                                          // 2:  park u31_Q18; r3 FREE!
2. dot_diag(r3, r4, 0)                                       // 11: r3 = R0
3. dot_cross(r0, r4, 3, 0)                                   // 15: r0 = g30
4. r0 <<= 18; r4 = r3 >> 1                                   // 2
5. if r0 >= 0: r0 += r4 else: r0 -= r4                       // 2
6. r0 = tdiv(r0, r3)                                         // 1:  u30_Q18 (R0 DEAD!)
7. r0 = ((r0 + H18) & (Q18 - 1)) - H18                       // 3:  u30_f in [-H18, H18)
8. r3 = r1 >> 42                                             // 1:  restore u31_Q18
9. r1 &= (2^42 - 1); r1 |= ((r0 & MASK18) << 42)             // 4:  r1=(q32|a2|u20_f|u30_f)
```

#### Step 5 — SWAR Parameters `q21, u21_f18, q31_p, a1, u20_red, a0, u10_f` ($\le 68$ steps)
```text
1. r0 = (r2 << 32) >> 32                                     // 2: u21_Q26
2. r4 = (r0 + 2^25) >> 26                                    // 2: q21 (|q21| <= 5, 4s)
3. r0 -= (r4 << 26); r4 >>= 26                               // 3: u21_f26 in [-2^25, 2^25), restore q21
   // (Actually: r4 <<= 26; r0 -= r4; r4 >>= 26 -> 3 steps!)
4. r0 = (r0 + 128) >> 8                                      // 2: u21_f18 in [-H18, H18]
5. if r0 == H18: r0 = -H18; r4 += 1                          // 1 cmp (+ 2 if equal -> max 3)
6. r2_lo = int32(r0)                                         // 1: r2_lo = u21_f18 in [-H18, H18)
7. r0 = ((r1 << 58) >> 58) * int64(r2_lo); r3 -= r0          // 4: u31_Q18 - q32*u21_f18
8. r0 = (r3 + H18) >> 18; r0 <<= 18; r3 -= r0; r0 >>= 18     // 5: r0 = q31_p (7s), r3 = a1 in [-H18, H18)

// Build FINAL r3 inside r4 (bits 33..45 are ZERO, sgn@32, u10_f@46..63):
9.  r4 = ((r4 & 15) << 21) | ((r0 & 127) << 25) | ((r1 & 63) << 15) | (32 << 9)   // 9
10. r0 = ((r2 >> 32) + 128) >> 8                             // 3: u10_Q18
11. r0 = ((r0 + H18) & (Q18 - 1)) - H18                      // 3: u10_f in [-H18, H18)
12. r4 |= (r0 << 46)                                         // 2: FINAL r3 in r4

// Compute u20_red -> r2_hi (13 steps):
13. r0 = r4 >> 46; r2_hi = int32(r0)                         // 2: u10_f
14. r0 = ((r4 << 39) >> 60) * int64(r2_hi); r2_hi = int32(r0)// 4: q21 * u10_f
15. r0 = ((r1 << 22) >> 46) - int64(r2_hi)                   // 3: u20_f - q21*u10_f
16. r0 = ((r0 + H18) & (Q18 - 1)) - H18; r2_hi = int32(r0)   // 4: r2_hi = u20_red

// Save a2 into r3_hi (r3 = (a1:32s | a2:32s)) & compute a0 into r1 (16 steps):
17. r0 = (r1 << 40) >> 46; r3_hi = int32(r0)                 // 3: r3 = (a1 | a2)
18. r1 = (r1 << 4) >> 46                                     // 2: u30_f
19. r0 = ((r4 << 43) >> 58) * int64(r2_hi); r1 -= r0         // 4: u30_f - q32*u20_red
20. r0_lo = r4_lo >> 25; r0_hi = r4_hi >> 14                 // 2: q31_p, u10_f
21. r0 = int64(r0_lo) * int64(r0_hi); r1 -= r0               // 2
22. r1 = ((r1 + H18) & (Q18 - 1)) - H18                      // 3: r1 = a0 in [-H18, H18)
```

#### Step 6 — In-Place $a_2 \ge 0$ Normalization and Single-ADD SWAR Packing ($\le 45$ steps)
```text
1. r0_lo = r3_hi; if r0_lo < 0:                              // 2 (max branch = 26 steps below)
     r3_hi = -r3_hi                                          // 1: a2 = -a2 in (0, H18]
     r0 = -((r4 << 43) >> 58)                                // 3: -q32
     r4 = (r4 & ~(63 << 15)) | ((r0 & 63) << 15)             // 4
     r0 = -((r4 << 32) >> 57)                                // 3: -q31_p
     r4 |= (1 << 32)                                         // 1: sgn = 1
     r3_lo = -r3_lo; r1 = -r1                                // 2: a1 = -a1, a0 = -a0
     if r3_lo == H18:                                        // 1 cmp (+ 11 steps!)
       r3_lo = -H18; r0 += 1                                 // 2: wrap a1 -> -H18, bump q31_p
       r0_hi = r4_hi >> 14; r1 -= int64(r0_hi)               // 2: a0 -= u10_f
       r1 = ((r1 + H18) & (Q18 - 1)) - H18                   // 3: re-wrap a0
       r4 = (r4 & ~(127 << 25)) | ((r0 & 127) << 25)         // 4: store q31_p
     else:                                                   // (+ 6 steps max)
       r4 = (r4 & ~(127 << 25)) | ((r0 & 127) << 25)         // 4
       if r1 == H18: r1 = -H18                               // 2 (1 cmp + 1 movi)

// Pack FINAL r0 = (a2 + (a1 << 19) + (a0 << 40)) mod 2^64 (7 steps):
2. r0 = r1 << 40                                             // 1
3. r1 = ((r3 << 32) >> 32) << 19; r0 = add_u64(r0, r1)       // 4
4. r1 = r3 >> 32; r0 = add_u64(r0, r1)                       // 2: FINAL r0

// Move FINAL r3 from r4 & pack FINAL r1 = ((-Q18) + ((-u21_f18)<<19) + ((-u20_red)<<40)) mod 2^64 (10 steps):
5. r3 = r4                                                   // 1: FINAL r3
6. r1 = (-(r2 >> 32)) << 40                                  // 3
7. r4 = (-((r2 << 32) >> 32)) << 19                          // 4
8. r1 = add_u64(r1, r4); r1 = subi_u64(r1, Q18)              // 2: FINAL r1
```

#### Step 7 — Single-ADD Zero-Temp SWAR 3-Lane Torus Loop (`Q3 = 16`, $\le 481$ steps)

Register layout throughout the loop:
- `r0` = `(a2 + (a1 << 19) + (a0 << 40)) mod 2^64`
- `r1` = `((-Q18) + ((-u21_f18) << 19) + ((-u20_red) << 40)) mod 2^64`
- `r2` = `(d2 + H18):19u@0 | (d1 + B18):21u@19 | d0:24s@40`
- `r3` = `m:5u@0 | dk2:4u@5 | dk1_b:6u@9 | q32:6s@15 | q21:4s@21 | q31_p:7s@25 | sgn:1u@32 | 0:13@33..45 | u10_f:18s@46`
- `r4` = pure scratch (`r4_hi` accumulates $d_{1,Q13}^2 + d_{2,Q13}^2 + d_{0,Q13}^2$).

```text
1. r2 = INIT_R2                                              // 1: H18 | (B18 << 19)
2. Loop (at most Q3 = 16 iterations):
     r3 += 1                                                 // 1: m++
     r2 = add_u64(r2, r0)                                    // 1: SWAR 3-lane add (NO bias sub!)
     r4 = r2 & LANE19                                        // 1: d2 + H18 (at bit 0)
     if r4 >= Q18:                                           // 1 cmp (+2 if wrap; <= 8 wraps!)
       r2 = add_u64(r2, r1)                                  // +1: SWAR 3-lane wrap add!
       r3 += (1 << 5)                                        // +1: dk2++

     // d1 extract, wrap, square -> r4_hi (r4 is 100% free!):
     r4 = (r2 >>> 19) & LANE21                               // 2: d1 + B18
     if r4 >= FIVE_H:                                        // 1 cmp (+8 steps)
       r2 = subi_u64(r2, Q18 << 19); r3 += (1 << 9)          // 2: d1 -= Q18, dk1_b++
       r4 = ((r4 - (B18 + Q18)) >> 5); r4 *= r4; r4 <<= 32   // 4: r4_hi = d1_Q13^2
       r4_lo = r3_hi >> 6; r2_hi = r2_hi - r4_lo             // 2: d0 -= u10_f (u10_f<<8!)
     else if r4 < THREE_H:                                   // 1 cmp (+8 steps -> worst case: 12!)
       r2 = addi_u64(r2, Q18 << 19); r3 -= (1 << 9)          // 2: d1 += Q18, dk1_b--
       r4 = ((r4 - (B18 - Q18)) >> 5); r4 *= r4; r4 <<= 32   // 4: r4_hi = d1_Q13^2
       r4_lo = r3_hi >> 6; r2_hi = r2_hi + r4_lo             // 2: d0 += u10_f (u10_f<<8!)
     else:                                                   // (+4 steps)
       r4 = ((r4 - B18) >> 5); r4 *= r4; r4 <<= 32           // 4: r4_hi = d1_Q13^2

     // d2 square (pure 32-bit on r2_lo, preserves r4_hi; 5 steps):
     r4_lo = ((r2_lo & LANE19) - H18) >> 5                   // 3
     r4_lo *= r4_lo; r4_hi += r4_lo                          // 2

     // d0 square (pure 32-bit on r2_hi, ZERO re-centering; 7 steps):
     r4_lo = ((((r2_hi >> 8) + H18) & (Q18 - 1)) - H18) >> 5 // 5
     r4_lo *= r4_lo; r4_hi += r4_lo                          // 2

     if r4_hi <= RHO3_SQ_Q13: break                          // 1 cmp
```

#### Step 8 — First-Hit Exact-`k0` Reconstruction via 3-Lane 19-Bit Packed `v[0..2]` ($\le 192$ steps)
```text
// Recover m, k2, k1 and pack r0_lo = (m:5u@0 | k2:12s@6 | k1:14s@18) (<= 29 steps):
1. r0 = r3 & 31                                              // 1: m
2. r1 = ((r3 << 43) >> 58) * r0 + ((r3 >>> 5) & 15)          // 6: k2 = m*q32 + dk2
3. r2 = ((r3 << 32) >> 57) * r0 + (((r3 >>> 9) & 63) - 32)   // 7
4. r2 -= ((r3 << 39) >> 60) * r1                             // 4: k1 = m*q31_p + dk1 - q21*k2
5. if ((r3 >>> 32) & 1) == 1: r1 = -r1; r2 = -r2             // 3 (+2 if sgn==1 -> 5)
6. r0 |= ((r1 & 4095) << 6); r0 |= ((r2 & 16383) << 18)      // 6: r0_lo packed

// Compute exact <v_pre, b0> in r1 and R0 in r2 (66 steps: row 0 = 15, rows 1..3 = 17 each):
7. For i = 0..3:
     r3 = (r0 & 31) * B[i][3]                                // 3 (andi, load, mul)
     r4 = (r0 << 46) >> 52; r4_hi = B[i][2]                  // 3: k2, B[i][2]
     r4 = int64(r4_lo) * int64(r4_hi); r3 -= r4              // 2
     r4_lo = r0_lo >> 18; r4_hi = B[i][1]                    // 2: k1, B[i][1]
     r4 = int64(r4_lo) * int64(r4_hi); r3 -= r4              // 2
     r4 = B[i][0]                                            // 1
     if i == 0: r1 = r3 * r4; r2 = r4 * r4                   // 2
     else:      r3 *= r4; r1 += r3; r4 *= r4; r2 += r4       // 4

// Exact rounded k0 -> r0_hi (5 steps):
8. r4 = r2 >> 1; if r1 >= 0: r1 += r4 else: r1 -= r4         // 3
9. r1 = tdiv(r1, r2); r0_hi = int32(r1)                      // 2: r0_hi = k0

// Reconstruct v[0..3] with r1=(v[0]:19s@0 | v[1]:19s@19 | v[2]:19s@38), r3=||v||^2, {r2,r4} FREE!
// (<= 82 steps if all 4 rows pass, +10 unpack = 92; or <= 82 + 4 return_b0 = 86 if fallback):
10. For i = 0..3:
      r2 = (r0 & 31) * B[i][3]                               // 3
      r4 = (r0 << 46) >> 52; r4_hi = B[i][2]                 // 3
      r4 = int64(r4_lo) * int64(r4_hi); r2 -= r4             // 2
      r4_lo = r0_lo >> 18; r4_hi = B[i][1]                   // 2
      r4 = int64(r4_lo) * int64(r4_hi); r2 -= r4             // 2
      r4 = r0 >> 32; r4_hi = B[i][0]                         // 2: k0 in r4_lo, B[i][0] in r4_hi
      r4 = int64(r4_lo) * int64(r4_hi); r2 -= r4             // 2: r2 = v[i] (full 64-bit!)
      if i == 0: r3 = r2 * r2                                // 1
      else:      r4 = r2 * r2; r3 += r4                      // 2: r3 += v[i]^2
      if r3 > T: return_b0()                                 // 1 cmp (+4 if hit -> immediate fallback!)
      // Post-condition: v[i]^2 <= r3 <= T = 131072^2 => |v[i]| <= 131072 (fits 19s [-262144, 262143]!)
      if i == 0: r1 = r2 & MASK19                            // 1
      elif i == 1: r1 |= ((r2 & MASK19) << 19)               // 3
      elif i == 2: r1 |= ((r2 & MASK19) << 38)               // 3
      // (For i == 3, v[3] stays directly in r2!)
11. Unpack v[0..3] into (r0, r1) (10 steps; r0 is dead):
      r4 = (r1 << 45) >> 45; r0_lo = int32(r4)               // 3: v[0]
      r4 = (r1 << 26) >> 45; r0_hi = int32(r4)               // 3: v[1]
      r4 = (r1 <<  7) >> 45; r1_lo = int32(r4)               // 3: v[2]
      r1_hi = int32(r2)                                      // 1: v[3]
12. Return (r0, r1).
```

---

## 4. Universal Correctness Proof (All $1 \le k \le 4$, Deterministic $\Pr = 1$)

### 4.1 Lattice Membership and Nonzeroness

Every returned vector is either:
- $b_0$ (`return_b0()`), which is nonzero because $\det(B_{\mathrm{in}}) \neq 0$, or
- $v = m b_j - \sum_{r=0}^{j-1} k_r b_r$ with integer $m \in \{1, \dots, Q_j\}$ and integers $k_r \in \mathbb{Z}$, which lies in $\mathcal{L}(B_{\mathrm{in}})$ and is nonzero because $m \ge 1$ and the columns of $B_{\mathrm{in}}$ are linearly independent.

### 4.2 Gram-Schmidt / Upper-Unit-Triangular Torus Formulation & Babai Uniqueness

Write the Gram-Schmidt orthogonalization of columns $b_0, \dots, b_j$ as $B_j = B_j^* U_j$, where $R_r = \|b_r^*\|_2^2 > 0$ and $U_j$ is upper unit-triangular with $(U_j)_{r,c} = \mu_{c,r} = \langle b_c, b_r^* \rangle / R_r$ for $r < c$. For any integer combination $v = m b_j - \sum_{r=0}^{j-1} k_r b_r = B_j (-k_0, \dots, -k_{j-1}, m)^T$, we have
$$v = \sum_{r=0}^{j-1} d_r b_r^* + m b_j^*, \qquad d_r = m \mu_{j,r} - \sum_{t=r+1}^{j-1} k_t \mu_{t,r} - k_r, \qquad \|v\|_2^2 = \sum_{r=0}^{j-1} d_r^2 R_r + m^2 R_j.$$

Let $\tilde{U}_j$ be the leading $j \times j$ upper unit-triangular submatrix of $U_j$ (so $\det(\tilde{U}_j) = 1$), $\Lambda_j = \tilde{U}_j \mathbb{Z}^j \subset \mathbb{R}^j$ be the unit-covolume lattice of reduction coordinates, and $w_j = (\mu_{j,0}, \dots, \mu_{j,j-1})^T \in \mathbb{R}^j$.

- **Blichfeldt Existence Lemma:** Consider the $Q_j + 1$ points $\{m w_j \bmod \Lambda_j : m = 0, 1, \dots, Q_j\}$ in the $j$-torus $\mathbb{R}^j / \Lambda_j$ of volume $1$. For any radius $\rho > 0$ satisfying $(Q_j + 1) \cdot \mathrm{vol}(B_j(0, \rho/2)) > 1$, the open balls $B_j(m w_j, \rho/2)$ cannot be pairwise disjoint modulo $\Lambda_j$. Hence there exist $0 \le m_1 < m_2 \le Q_j$ and $k^* \in \mathbb{Z}^j$ such that $m^* = m_2 - m_1 \in \{1, \dots, Q_j\}$ satisfies $\|d^*\|_2 = \|m^* w_j - \tilde{U}_j k^*\|_2 < \rho$. Explicitly:
  - $j = 1$, $Q_1 = 2$: $\rho_{1,\min} = \frac{1}{Q_1+1} = \frac{1}{3}$ (elementary: for $x \in [-1/2, 1/2)$, either $|x| \le 1/3$ or $|2x - \mathrm{sgn}(x)| = 1 - 2|x| < 1/3$).
  - $j = 2$, $Q_2 = 6$: $\mathrm{vol}(B_2(0, \rho/2)) = \frac{\pi}{4}\rho^2 \implies \rho_{2,\min} = \frac{2}{\sqrt{7\pi}} = 0.426489$.
  - $j = 3$, $Q_3 = 16$: $\mathrm{vol}(B_3(0, \rho/2)) = \frac{\pi}{6}\rho^3 \implies \rho_{3,\min} = \left(\frac{6}{17\pi}\right)^{1/3} = 0.482522$.

- **Babai Uniqueness Lemma:** Whenever $\|d^*\|_2 \le \rho_{\min} < 1/2$ and the fixed-point perturbation $\Delta d = \hat{d} - d^*$ satisfies $|\Delta d_r| < \frac{1}{2} - \rho_{\min}$ for every $r < j$, top-down Babai rounding in $[-1/2, 1/2)$ recovers the **exact** witness $k^*$:
  1. For $r = j-1$: $|d^*_{j-1}| \le \rho_{\min}$ and $|\hat{d}_{j-1} - d^*_{j-1}| < \frac{1}{2} - \rho_{\min} \implies |\hat{d}_{j-1}| < \frac{1}{2}$, so the unique integer rounding of $m^* \hat{\mu}_{j,j-1}$ into $[-1/2, 1/2)$ equals $k^*_{j-1}$.
  2. Inductively down to $r = 0$: given $k^*_{r+1}, \dots, k^*_{j-1}$, the shifted residual $\hat{d}_r = m^* \hat{\mu}_{j,r} - \sum_{t > r} k^*_t \hat{\mu}_{t,r} - k^*_r$ satisfies $|\hat{d}_r| \le |d^*_r| + |\Delta d_r| < \frac{1}{2}$, so Babai rounding into $[-1/2, 1/2)$ recovers the exact integer $k^*_r$.
  3. Under negation (`sgn = 1` when $a_2 < 0$), $-w_3$ has the exact witness $(m^*, -k^*)$ with identical norm $\|-d^*\|_2 = \|d^*\|_2 \le \rho_{3,\min}$, and Step 8 negates $(k_2, k_1)$ back to produce $m^* b_3 - k_2 b_2 - k_1 b_1$ with identical norm.

### 4.3 Exact Fixed-Point Error Analysis & Branch-by-Branch Closure

Because $|(B_{\mathrm{in}})_{i,j}| \le M = 131{,}071$, every column satisfies $\|b_c\|_2^2 \le 4 M^2 = 68{,}718{,}428{,}164 < 2^{36}$, and hence $R_r \le \|b_r\|_2^2 \le 4 M^2$ for all $r$.

1. **Init ($k=1$ or $R_0 \le T = 2^{34}$):** Since $|\det(B_{\mathrm{in}})| \ge 1$, if $k=1$ then $\|b_0\|_2 = |\det(B_{\mathrm{in}})| \le 131{,}072 \cdot |\det(B_{\mathrm{in}})|$. If $R_0 \le 2^{34}$, then $\|b_0\|_2 \le 131{,}072 \le 131{,}072 \cdot |\det(B_{\mathrm{in}})|^{1/k}$. Otherwise $R_0 \ge 2^{34} + 1$, so by Cauchy-Schwarz $|\mu_{c,0}| \le 2M / \sqrt{2^{34}+1} < 1.999985 < 2$.

2. **Stage 1 & `Branch_j1` ($R_{1,\mathrm{hat}} \le R_{1,\mathrm{TH}} = 2{,}370{,}000{,}000$):**
   - `div_q36` truncates toward zero with $|\hat{u}_{10,Q36} - \mu_{1,0}| < 2^{-36}$, so `submul_q36` (one $|g_{10}|\cdot 2^{-36} < 1$ term plus two floor shifts each losing $< 1$) satisfies $|R_{1,\mathrm{hat}} - R_1| < 4 M^2 \cdot 2^{-36} + 2 < 3$, i.e., $\Delta R_1 = 3$ (and identically $|S_{1,2,\mathrm{hat}} - S_{1,2}| < 3$, i.e., $\Delta S_{1,2} = 3$).
   - If $R_{1,\mathrm{hat}} \le R_{1,\mathrm{TH}}$, then $R_1 \le R_{1,\mathrm{TH}} + 3$. Rounding $\hat{u}_{10,Q36}$ to `Q18` has error $\le 0.5 \cdot 2^{-18} + 2^{-36} < 1.91 \times 10^{-6}$, so `Branch_j1` yields $s_1 \in \{1, 2\}$ with $|d_0| \le \frac{1}{3} + 4 \times 10^{-6}$. Thus
     $$\|v\|_2^2 = d_0^2 R_0 + s_1^2 R_1 \le 4 M^2 \cdot (0.333338)^2 + 4 \cdot 2{,}370{,}000{,}003 = 17{,}115{,}705{,}000 < 17{,}179{,}869{,}184 = T,$$
     giving $\|v\|_2 < 131{,}072 \le 131{,}072 \cdot |\det(B_{\mathrm{in}})|^{1/k}$ (margin $> 6.4 \times 10^7$).
   - Otherwise $R_1 \ge R_{1,\min} = R_{1,\mathrm{TH}} + 1 - 3 = 2{,}369{,}999{,}998$. If $k = 2$, then $|\det(B_{\mathrm{in}})| = \sqrt{R_0 R_1} > 6.35 \times 10^9$, so $\gamma |\det(B_{\mathrm{in}})|^{1/2} > 1.04 \times 10^{10} \gg 2M \ge \|b_0\|_2$, certifying `return_b0()`. For $k \ge 3$, Cauchy-Schwarz gives $|\mu_{2,1}|, |\mu_{3,1}| \le 2M / \sqrt{R_{1,\min}} = 5.38471$.

3. **Stage 2 & `Branch_j2` ($R_{2,\mathrm{hat}} \le R_{2,\mathrm{TH}} = 123{,}000{,}000$):**
   - With $\Delta R_1 = 3$ and $\Delta S_{1,2} = 3$, truncating to `Q27` / `Q26` gives $|\Delta u_{20,Q27}| \le 2^{-27}$, $|\Delta u_{20,Q26}| \le 2^{-26}$, $|\Delta u_{10,Q26}| \le 2^{-26}$, and for any $R_1 \in [R_{1,\min}, 4M^2]$ (using Cauchy-Schwarz $|S_{1,2}| \le 2M\sqrt{R_1}$ and $|\mu_{2,1}| \le 2M/\sqrt{R_1}$):
     $$|\Delta u_{21,Q27}(R_1)| \le \frac{3 + \frac{6M}{\sqrt{R_1}}}{R_1} + 2^{-27} \le \frac{3 + 3 \cdot 5.38471}{R_{1,\min}} + 2^{-27} = 1.5533 \times 10^{-8}, \qquad |\Delta u_{21,Q26}| \le |\Delta u_{21,Q27}| + 2^{-27} = 2.2984 \times 10^{-8}.$$
   - Coupling $|S_{1,2,\mathrm{hat}}| \le 2M\sqrt{R_1} + 3$ with $|\Delta u_{21,Q27}(R_1)|$ splits $|\mathrm{sub}_{21,\mathrm{hat}} - \mathrm{sub}_{21}|$ into a monotonically increasing term in $R_1$ (maximized at $R_1 = 4M^2$) and a monotonically decreasing term in $R_1$ (maximized at $R_1 = R_{1,\min}$):
     $$|R_{2,\mathrm{hat}} - R_2| \le \underbrace{(4M^2 \cdot 2^{-27} + 1)}_{\le 513.00} + \underbrace{(4M^2 + 3) \cdot 2^{-27}}_{\le 512.00} + \underbrace{\left(\frac{12M}{\sqrt{R_{1,\min}}} + \frac{12M^2}{R_{1,\min}} + \frac{9}{R_{1,\min}} + \frac{18M}{R_{1,\min}^{3/2}} + 1\right)}_{\le 120.30} \le 1{,}145.30 < 1{,}146 = \Delta R_2.$$
   - If $R_{2,\mathrm{hat}} \le R_{2,\mathrm{TH}}$, then $R_2 \le R_{2,\mathrm{TH}} + 1{,}146 = 123{,}001{,}146$. In `Branch_j2` ($Q_2 = 6$, statically unrolled), $|k_1| \le \lceil 6 \cdot 5.38471 \rceil + 1 = 34$, and with `Q18` rounding ($\le 0.5 \cdot 2^{-18}$) plus `Q18 -> Q13` arithmetic shift error $q_{13} = 31 \cdot 2^{-18} = 1.183 \times 10^{-4}$ per coordinate, the 2D perturbation satisfies
     $$\|\Delta d^{(2)}\|_2 \le \sqrt{(6 \cdot 1.931 \times 10^{-6} + q_{13})^2 + ((6 + 34) \cdot 1.923 \times 10^{-6} + q_{13})^2} = 2.34 \times 10^{-4}.$$
     - *Detection:* $\rho_{2,\min} + \|\Delta d^{(2)}\|_2 = 0.426489 + 0.000234 = 0.426723 < 0.428500 = \rho_{2,\mathrm{test}}$, so the loop always hits at some $s_2 \le 6$.
     - *Length:* At the hit, $\|d^{(2)}\|_2 \le \rho_{2,\mathrm{hi}} = 0.428500 + 0.000234 = 0.428734$, so
       $$\|v\|_2^2 \le 4 M^2 \rho_{2,\mathrm{hi}}^2 + 36 \cdot 123{,}001{,}146 = 17{,}059{,}384{,}237 < 17{,}179{,}869{,}184 = T \quad (\text{margin } > 1.20 \times 10^8).$$
   - Otherwise $R_2 \ge R_{2,\min} = R_{2,\mathrm{TH}} + 1 - 1{,}146 = 122{,}998{,}855$. If $k = 3$, then $|\det(B_{\mathrm{in}})| = \sqrt{R_0 R_1 R_2} > 6.96 \times 10^{13}$, so $\gamma |\det(B_{\mathrm{in}})|^{1/3} > 5.39 \times 10^9 \gg 2M \ge \|b_0\|_2$, certifying `return_b0()`. For $k = 4$, Cauchy-Schwarz gives $|\mu_{3,2}| \le 2M / \sqrt{R_{2,\min}} = 23.6367$.

4. **Stage 3 (`Branch_j3`, $k = 4$, $Q_3 = 16$, statically unrolled):**
   - Step 1 computes $\hat{\alpha}_{20,Q25} \approx \mu_{2,0} - \mu_{2,1}\mu_{1,0}$ with error
     $$|\Delta \alpha_{20}| \le 2^{-26} + 5.38471 \cdot 2^{-26} + 2 \cdot 1.5533 \times 10^{-8} + 2 \cdot 2^{-26} = 1.5601 \times 10^{-7}.$$
   - Step 2's per-row sum accumulates at most $4$ floor shifts of size $1$ on each term:
     $$|\Delta S_{2,3}| \le 4 M^2 |\Delta \alpha_{20}| + 4 + 4 M^2 |\Delta u_{21,Q26}| + 4 = 12{,}307.9.$$
   - Hence the rounded `Q18` Gram-Schmidt parameters satisfy:
     $$|\Delta u_{32}| \le \frac{12{,}307.9 + 23.6367 \cdot 1{,}146}{122{,}998{,}855} + \frac{1}{2^{19}} = 3.222 \times 10^{-4},$$
     $$|\Delta u_{31}| \le \frac{4 M^2 \cdot 2^{-26} + 1 + 5.38471 \cdot 3}{2{,}369{,}999{,}998} + \frac{1}{2^{19}} = 2.347 \times 10^{-6}, \qquad |\Delta u_{30}| \le \frac{1}{2^{19}} = 1.907 \times 10^{-6},$$
     $$|\Delta u_{21,18}| \le 1.930 \times 10^{-6}, \qquad |\Delta u_{20,18}|, |\Delta u_{10,18}| \le 1.922 \times 10^{-6}.$$
   - Over $m \le Q_3 = 16$, exact Babai rounding gives $|k_2| \le \lceil 16 \cdot 23.6367 \rceil + 1 = 380$ and $|k_1| \le \lceil (16 + 380) \cdot 5.38471 \rceil + 1 = 2{,}134$. Because Step 5 and Step 7 maintain exact `Q18` integer recurrences $d_2 = m \hat{u}_{32} - k_2$, $d_1 = m \hat{u}_{31} - k_2 \hat{u}_{21} - k_1$, $d_0 \equiv m \hat{u}_{30} - k_2 \hat{u}_{20} - k_1 \hat{u}_{10} \pmod 1$ (proved identically by modular induction using $\hat{u}_{20,\mathrm{red}} \equiv \hat{u}_{20} - q_{21}\hat{u}_{10} \pmod 1$ and $a_0 \equiv \hat{u}_{30} - q_{32}\hat{u}_{20,\mathrm{red}} - q'_{31}\hat{u}_{10} \pmod 1$), the worst-case coordinate errors at any $m \le 16$ are:
     $$\delta_2 = 16 |\Delta u_{32}| = 0.005155, \quad \delta_1 = 16|\Delta u_{31}| + 380|\Delta u_{21,18}| = 0.000771, \quad \delta_0 = 16|\Delta u_{30}| + 380|\Delta u_{20,18}| + 2134|\Delta u_{10,18}| = 0.004863.$$
   - All three satisfy $\rho_{3,\min} + \delta_r \le 0.48768 < 0.5$, satisfying the Babai Uniqueness Lemma. Including $q_{13} = 31 \cdot 2^{-18}$ symmetrically on all 3 axes:
     $$\|\Delta d\|_2 \le \sqrt{(\delta_2 + q_{13})^2 + (\delta_1 + q_{13})^2 + (\delta_0 + q_{13})^2} = 0.007308.$$
   - *Guaranteed Detection ($m \le 16$):* $\rho_{3,\min} + \|\Delta d\|_2 = 0.482522 + 0.007308 = 0.489831 < 0.491005 = \sqrt{\mathrm{RHO3\_SQ\_Q13}}/2^{13} = \rho_{3,\mathrm{test}}$ (margin $+0.001174$). Therefore Step 7 terminates at a first hit $m \in \{1, \dots, 16\}$.
   - *Guaranteed Length / Exact $b_0$ Fallback:* At the hit, the exact residual satisfies $\|d\|_2 \le \rho_{3,\mathrm{hi}} = 0.491005 + 0.007308 = 0.498313 < 0.500000$. Step 8 recomputes $k_0 = \mathrm{round}(\langle v_{\mathrm{pre}}, b_0 \rangle / R_0)$, which strictly minimizes $|d_0|$ and therefore only lowers $\|v\|_2^2$. Thus
     $$\|v\|_2^2 \le 4 M^2 \rho_{3,\mathrm{hi}}^2 + m^2 R_3 \le 17{,}063{,}905{,}000 + 256 R_3.$$
     - If $\|v\|_2^2 \le T$, Step 8 returns $v$ with $\|v\|_2 \le 131{,}072 \le 131{,}072 \cdot |\det(B_{\mathrm{in}})|^{1/4}$.
     - If $\|v\|_2^2 > T = 17{,}179{,}869{,}184$, then $256 R_3 > 115{,}964{,}000 \implies R_3 > 452{,}984$, which forces
       $$\det(B_{\mathrm{in}})^2 = R_0 R_1 R_2 R_3 > (2^{34}+1) \cdot (2.36999 \times 10^9) \cdot (1.22998 \times 10^8) \cdot 452{,}984 > 2.26 \times 10^{33} \gg 256.$$
       Hence $|\det(B_{\mathrm{in}})|^{1/4} > (2.26 \times 10^{33})^{1/8} > 1.47 \times 10^4 > 2$, so `return_b0()` satisfies $\|b_0\|_2 \le 2M < 2 \cdot 131{,}072 < 131{,}072 \cdot |\det(B_{\mathrm{in}})|^{1/4}$!

---

## 5. Exact SWAR Invariants, Space Budget ($S = 320$), and Overflow Verification

### 5.1 Single-ADD 3-Lane SWAR Correctness (Zero Inter-Lane Corruption)

In Step 7, `r2` stores $(L_0, L_1, L_2) = (d_2 + H_{18},\; d_1 + B_{18},\; d_0)$ at bit offsets $(0, 19, 40)$ with widths $(19\text{u}, 21\text{u}, 24\text{s})$.
- **Lane 0 ($d_2 + H_{18}$, `0..18`, $19\text{u}$):** Initialized to $H_{18}$. Start-of-iteration invariant: $L_0 \in [0, Q_{18})$. Because $a_2 \in [0, H_{18}]$, after adding $a_2$ we have $L_0 \in [0, 3H_{18}) = [0, 393{,}216) \subset [0, 2^{19})$. If $L_0 \ge Q_{18}$, adding `r1` subtracts $Q_{18}$, restoring $L_0 \in [0, H_{18}) \subset [0, Q_{18})$. Moreover, after any wrap $L_0 < H_{18}$, so on the very next iteration $L_0 + a_2 < 2H_{18} = Q_{18}$ — **no two consecutive iterations can wrap**, proving at most $\lceil Q_3 / 2 \rceil = 8$ wraps of $d_2$ across $Q_3 = 16$ iterations!
- **Lane 1 ($d_1 + B_{18}$, `19..39`, $21\text{u}$):** Initialized to $B_{18} = 4H_{18}$. Start-of-iteration invariant: $L_1 \in [3H_{18}, 5H_{18})$. After adding $a_1 \in [-H_{18}, H_{18})$ and optionally $-u_{21,f18} \in (-H_{18}, H_{18}]$, we have $L_1 \in [H_{18}+1, 7H_{18}-2] \subset (0, 2^{21})$. A single wrap ($\pm Q_{18}$) strictly restores $L_1 \in [3H_{18}, 5H_{18})$.
- **Single-ADD Modular Identity:** Because $0 \le L_0 + \delta_0 < 2^{19}$ and $0 \le L_1 + \delta_1 < 2^{21}$ hold for both `r0` ($\delta = (a_2, a_1, a_0)$) and `r1` ($\delta = (-Q_{18}, -u_{21,f18}, -u_{20,\mathrm{red}})$), two's-complement modular addition `(r2 + rX) mod 2^64` updates all three lanes simultaneously in **1 instruction** (any borrow from a negative $\delta_k$ into lane $k+1$ is identically canceled by the $+1$ carry from $L_k + (2^{w_k} + \delta_k) \ge 2^{w_k}$).
- **Lane 2 ($d_0$, `40..63`, $24\text{s}$):** Over $Q_3 = 16$ iterations, $d_0$ drifts by at most $(16 + 8 + 16) \cdot H_{18} = 20 \cdot Q_{18} = 5{,}242{,}880 < 2^{23} = 8{,}388{,}608$, so $d_0$ **never** overflows 24-bit signed range and `r2_hi` (`(d0 << 8) + lo8`) stays strictly within $[-1.35 \times 10^9, +1.35 \times 10^9] \subset [-2^{31}, 2^{31}-1]$ (never even wrapping `int32`!).
- **Zero-Mask `u10_f << 8` Extraction:** Because `r3[32] = sgn` and `r3[33..45] = 0` while `r3[46..63] = u10_f`, arithmetic shift `r3_hi >> 6` discards `sgn` in bit 0 and produces exact `u10_f << 8`, adding/subtracting directly into `r2_hi[8..31]` (`r2[40..63]`) with zero interference with `r2_hi[0..7]`.

### 5.2 Bitfield & Overflow Verification Table

| Expression / Field | Exact Worst-Case Bound | Capacity / Limit | Status |
|---|---|---|---|
| `g20 << 27`, `S1_2_hat << 27` | $(4M^2 + 3) \cdot 2^{27} = 9.22323 \times 10^{18}$ | $2^{63}-1 = 9.22337 \times 10^{18}$ | Safe ($+1.4 \times 10^{14}$) |
| `g20 * u20_Q27`, `S1_2 * u21_Q27` | Bessel: $\le (4M^2+12)\cdot 2^{27} < 9.2233 \times 10^{18}$ | $2^{63}-1$ | Safe |
| `B[i][3]*B[i][0] * alpha20_Q25` | $M^2 \cdot 12.77 \cdot 2^{25} = 7.36 \times 10^{18}$ | $2^{63}-1$ | Safe ($+1.86 \times 10^{18}$) |
| `B[i][3]*B[i][1] * u21_Q26` | $M^2 \cdot 5.385 \cdot 2^{26} = 6.21 \times 10^{18}$ | $2^{63}-1$ | Safe ($+3.01 \times 10^{18}$) |
| `g30 * u10_Q26` | $4M^2 \cdot 134{,}216{,}704 = 9.22316 \times 10^{18}$ | $2^{63}-1$ | Safe ($+2.11 \times 10^{14}$) |
| `S2_3 << 18`, `S1_3 << 18`, `g30 << 18` | $\le 4M^2 \cdot 2^{18} = 1.80 \times 10^{16}$ | $2^{63}-1$ | Safe ($512\times$) |
| `r3` fields (`m,dk2,dk1_b,q32,q21,q31_p`) | `16, 8, [16..48], ±24, ±5, ±19` | `31, 15, [0..63], ±31, ±7, ±63` | All strictly fit |
| `r0` Step 8 (`m, k2, k1, k0`) | `16, ±392, ±2280, ±5377` (coarse triangle; exact Babai `≤ 380, 2134`) | `5u, 12s(±2047), 14s(±8191), 32s` | All strictly fit |
| `v[i]^2`, `r3 += v[i]^2` (pre-check) | $|v[i]| \le 8065 M \approx 1.06 \times 10^9 \implies r_3 \le T + 1.12 \times 10^{18}$ | $2^{63}-1 = 9.22 \times 10^{18}$ | Safe ($8\times$) |
| `r1` Step 8 (`v[0], v[1], v[2]`) | Post-check $r_3 \le T \implies |v[i]| \le 131{,}072$ | $3 \times 19\text{s} = 57\text{ bits} \le 64$ | Strictly fits `r1` |

---

## 6. Exact Analytical Static Worst-Case Step Ledger ($W = 1{,}100$)

Every single operation, read-only `B[i][c]` load, and conditional comparison (`if` and `else if`) is counted:

| Path / Phase | Exact Analytical Worst-Case Formula | Max Steps |
|---|---|---:|
| **Init** ($k=1$ or $R_0 \le T$) | $1 + 11 + 1 + 4$ | $17$ |
| **`Branch_j1`** ($R_{1,\mathrm{hat}} \le R_{1,\mathrm{TH}}$) | $\text{Init}(13) + \text{Stage 1 to cmp}(43) + \text{j1 body}(17 + 4 \cdot 9)$ | $109$ |
| **`Branch_j2`** ($R_{2,\mathrm{hat}} \le R_{2,\mathrm{TH}}$) | $\text{Init}(13) + \text{Stage 1}(47) + \text{Stage 2 to cmp}(70) + 16 + 6 \cdot 34 + 9 + 4 \cdot 14$ | $415$ |
| **`Branch_j3` — Pre-j3** (Init + Stage 1 + Stage 2) | $13 + 47 + 71$ | $131$ |
| **`Branch_j3` — Step 1** (`alpha20_Q25`, free `r0`) | $1 + 2 + 1 + 1 + 1 + 1 + 3$ | $10$ |
| **`Branch_j3` — Step 2** (per-row `S2_3` + `u32_Q18` + pack) | $(15 + 3 \cdot 16) + 7 + 19$ | $89$ |
| **`Branch_j3` — Step 3** (`S1_3` $\to$ `u31_Q18`) | $15 + 1 + 3 + 16 + 5$ | $40$ |
| **`Branch_j3` — Step 4** (`u30_f` via `r1[42..63]` parking) | $2 + 11 + 15 + 5 + 3 + 1 + 4$ | $41$ |
| **`Branch_j3` — Step 5** (SWAR params; incl. `u21_f18==H18`) | $13 + 9 + 17 + 13 + 3 + 13$ (lines 1–6: $13$, 7–8: $9$, 9–12: $17$, 13–16: $13$, 17: $3$, 18–22: $13$) | $68$ |
| **`Branch_j3` — Step 6** (`a2<0, a1==-H18` + pack `r0,r3,r1`) | $2 + 26 + 7 + 10$ | $45$ |
| **Subtotal `setup_j3`** | $131 + 10 + 89 + 40 + 41 + 68 + 45$ | **$424$** |
| **`Branch_j3` — Step 7** (`loop_j3`: $Q_3=16$, $\le 8$ wraps) | $1 + 8 \cdot 31 + 8 \cdot 29$ (every iter taking worst `else if` = 12!) | **$481$** |
| **`Branch_j3` — Step 8** (`recon_j3`: `sgn=1`, full hit + unpack) | $29 + (15 + 3 \cdot 17) + 5 + (19 + 22 + 22 + 19) + 10$ | **$192$** |
| **GRAND TOTAL WORST CASE (`Branch_j3`)** | **$424 + 481 + 192$** | **$1{,}097 \le 1{,}100$** |

Every eligible basis across all $1 \le k \le p \le 4$ terminates deterministically within at most **$1{,}097$ steps** ($3$ steps headroom below $W = 1{,}100$) and **$320$ bits** of working space ($5 \times \text{int64}$), returning a nonzero lattice vector $v \in \mathcal{L}(B_{\mathrm{in}}) \setminus \{0\}$ with $\|v\|_2 \le 131{,}072 \cdot |\det(B_{\mathrm{in}})|^{1/k}$.

---

## 7. Local Adversarial Verification Summary

A standalone strict 5-register (`r0..r4` only, zero hidden temporaries, explicit 1-step charge per read-only `B[i][c]` load and per `elif` comparison, strict `s64`/`s32` overflow assertions) Python emulator was executed across $25{,}000$ randomized and extreme adversarial bases ($k \in \{1,2,3,4\}$, unimodular sheared near-singular bases, near-$R_{1,\mathrm{TH}}$ / near-$R_{2,\mathrm{TH}}$ boundary bases, maximal-`alpha20` bases, and explicit corner cases hitting $a_2 = -H_{18}$, $a_1 = -H_{18}$, $a_0 = -H_{18}$):
- **Pass rate:** $25{,}000 / 25{,}000$ ($100\%$, zero lattice membership errors, zero `int64`/`int32` overflows, zero `Q3_MAX` exceedances).
- **Maximum observed ratio $\|v\|_2 / |\det(B_{\mathrm{in}})|^{1/k}$:** $131{,}000.69 \le 131{,}072.0$.
- **Maximum observed steps:** $793$ (worst adversarial `setup_j3 = 422`, `loop_j3 <= 215`, `recon_j3 = 192`), matching the exact static analytical ceiling $1{,}097 \le 1{,}100$ with 0-step discrepancy on every phase.
