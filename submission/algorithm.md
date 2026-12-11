# Low-δ Lazy-GS L² Reduction with Exact Pure-Integer 4D Zigzag Enumeration (`LowDeltaEnumL2_G2`) — Certificate `(4, 36900, 2624, 2/1)`

This submission certifies the tuple **`(n, W, S, γ) = (4, 36900, 2624, 2/1)`** for the
deterministic, single-word signed 64-bit integer algorithm **`LowDeltaEnumL2_G2`**. It
covers every eligible integer basis through cutoff `n = 4` (every actual dimension `k`
and precision `p` with `1 ≤ k ≤ p ≤ 4`, `det(B) ≠ 0`, `|B[i, j]| < 2^{⌈p/4⌉+16} = 131,072`)
and therefore also covers cutoff `n = 2`.

## Architectural Overview

Standard cutoff-4 LLL/L² algorithms targeting the global-minimum integer length axis
`γ = 2` must keep Lovász threshold `δ₁ ≥ 21/32` so that the first reduced basis vector
`b₀` alone achieves `‖b₀‖₂ ≤ 2 · d^{1/4}` (`d = |det B|`), forcing up to `56` swaps at
`j = 1` and `176+` swaps overall.

`LowDeltaEnumL2_G2` decouples basis reduction from the final `γ = 2` guarantee across
four synergistic techniques, all in **pure signed 64-bit two's-complement integer
arithmetic** (`int64`, zero floating point, zero 128-bit buffers, zero bit-packing):

1. **Aggressive low-δ asymmetric reduction `δ = (1/2, 3/8, 9/32)` + early stopping at
   `‖bᵢ‖₂² ≤ 4`:** Lowering `δ₁` to `1/2` cuts `j = 1` swaps down to `T₁ ≤ 34` (with an
   exact integer shift-compare `(G₁₁ << 1) < G₀₀`), while `δ₂ = 3/8` and `δ₃ = 9/32`
   bound `T₂ ≤ 48` and `T₃ ≤ 57` (`139` swaps total) via proven integer determinant floors
   `f₁ = 5, f₂ = 19, f₃ = 17`.
2. **Constant-scale Q22 Gram–Schmidt norms + unbranched `FracQ26_0` + lazy GS:**
   Early stopping keeps `r₀ ≥ 5` and the reduced prefix keeps `r₂ ≥ 0.030 r₀ ≥ 0.15`, so
   every Gram–Schmidt squared norm `Rᵢ ≈ rᵢ · 2²²` stays strictly in `[1.7 × 10⁴, 2⁵⁹)`.
   Because `S₀ / R₀ = G[j][0] / G[0][0]` has `|G[j][0] << 26| < 2⁶¹·¹ < 2⁶³`, computing
   `μ_{j,0}` requires only one unbranched `CDivRound(G[j][0] << 26, G[0][0])` (`8` steps).
   Furthermore, `μ_{j,j-1}` and `Rⱼ` are computed **lazily** only on advance `j → j + 1`,
   never on swap paths; negative states `state ∈ {-1, -2}` reuse already-reduced columns
   and precomputed `μ, R` across swaps with zero redundant size-reduction.
3. **Pure-integer non-recursive Schnorr–Euchner zigzag enumeration (zero `isqrt` in loop):**
   At normal exit (`k ∈ {3, 4}`), if `b₀` does not already satisfy `‖b₀‖₂² ≤ 3.90 d^{2/k}`,
   we run a tiny, non-recursive pure-`int64` zigzag enumeration inside the Hermite ball
   `‖v‖₂² ≤ 1.44 d^{2/k}` (`1.44 > γ₄ = √2 = 1.4142…`; for `k = 2`, `b₀` always satisfies
   `‖b₀‖₂ < 1.42 d^{1/2} < 2 d^{1/2}` directly without enumeration). An elementary
   closed-form integral proof bounds the entire 4D enumeration tree to at most
   `N₃ ≤ 10, N₂ ≤ 38, N₁ ≤ 84` nodes (`≤ 5,632` steps total, executed at most once).
4. **Explicit zero-packing 41-word register schedule (`S = 2,624` bits):** All variables
   are register-resident signed 64-bit words with direct unrolled `B` and `G` updates
   (no permutation table, no recursion stack, no heap allocation). Peak simultaneous live
   state is strictly `≤ 41` words (`2,624` bits) across all three execution phases.

---

## 1. Fixed-Point Primitives (Pure Signed 64-Bit Integer Arithmetic)

Every variable is a signed 64-bit two's-complement integer (`int64`, range
`[-2⁶³, 2⁶³ - 1]`). Left/right shifts `<<`, `>>` are mathematical two's-complement shifts
(`x << s = x · 2^s` when in range; `x >> s = ⌊x / 2^s⌋`); `/` is integer division toward
zero. Constants: `Q_SH = 22` (`Rᵢ` scale `2²²`), `MU_SH = 26` (`μ` scale `2²⁶`),
`W_SH = 20` (enumeration weight scale `2²⁰`).

```
Primitive CDivRound(num, den):            # den > 0; |num| + den/2 < 2^63; <= 7 steps
    if num >= 0: return (num + (den >> 1)) / den
    else:        return -((-num + (den >> 1)) / den)

Primitive MulQ26(mu, S):                  # |mu| <= 2^26, |S| < 2^61; <= 7 steps
    hi <- S >> 26                         # |hi| < 2^35
    lo <- S - (hi << 26)                  # 0 <= lo < 2^26
    return (mu * hi) + ((mu * lo) >> 26)  # |mu*hi| < 2^61, |mu*lo| < 2^52

Primitive FracQ26_0(g_j0, g_00):          # |g_j0| <= 0.504*g_00, g_00 < 2^36; <= 8 steps
    return CDivRound(g_j0 << 26, g_00)    # |g_j0 << 26| < 2^61.1 < 2^63 (unbranched!)

Primitive FracQ26(S, R):                  # |S| <= 0.504*R, 1 <= R < 2^59; <= 14 steps
    if R < 2^37:                          # |S << 26| < 2^62.02 < 2^63
        return CDivRound(S << 26, R)
    if R < 2^48:                          # Rs >= 2^26, |Ss << 26| < 2^62.02
        return CDivRound((S >> 11) << 26, R >> 11)
    return CDivRound((S >> 22) << 26, R >> 22)   # Rs >= 2^26, |Ss << 26| < 2^62.02

Primitive Norm30(x):                      # 0 < x < 2^59 -> (v, e) with 2^29<=v<2^30; <= 29 steps
    # 6-step binary search for top bit b = floor(log2(x)) in [0..58]:
    t <- x; b <- 0
    if t >= 2^32: t <- t >> 32; b <- b + 32
    if t >= 2^16: t <- t >> 16; b <- b + 16
    if t >= 2^8:  t <- t >> 8;  b <- b + 8
    if t >= 2^4:  t <- t >> 4;  b <- b + 4
    if t >= 2^2:  t <- t >> 2;  b <- b + 2
    if t >= 2^1:                b <- b + 1
    e <- b - 29                           # e in [-29, 29]
    v <- (x >> e) if e >= 0 else (x << (-e))
    return (v, e)                         # Exact 2^29 <= v < 2^30 in <= 29 steps!

Primitive ISqrt64(n):                     # 0 < n < 2^62 -> floor(sqrt(n)); <= 63 steps
    # Find b = floor(log2(n)) via the same 6-step binary search (<= 24 steps)
    x <- 1 << ((b + 2) >> 1)              # Initial upper bound >= ceil(sqrt(n)) (3 steps)
    # Exact integer Newton loop (at most 6 iterations for all n in (0, 2^62), <= 36 steps):
    while true:
        nx <- (x + (n / x)) >> 1
        if nx >= x: return x
        x <- nx
```

**Unrolled helper operations on register-resident `B[0..k-1][0..k-1]` and symmetric Gram matrix `G`:**
(All column/row loops over `0..k-1` are statically unrolled for the active dimension `k ≤ 4`,
so no loop-index variable or loop overhead is incurred inside `ShearCol` or `SwapCols`.)

```
Helper ShearCol(j, i, q, aq):             # aq = |q| already computed; b_j <- b_j - q * b_i
    # Unrolled over r = 0 .. k-1 (8 steps for k=4):
    B[j][r] <- B[j][r] - q * B[i][r]
    if aq <= 4096:                        # bilinear Gram update (cmp+br = 2; +11 Gram = 21 steps total!)
        G[j][j] <- G[j][j] - q * (2 * G[j][i] - q * G[i][i])
        # Unrolled over t in {0..k-1} \ {j} (6 steps for k=4):
        G[j][t] <- G[j][t] - q * G[i][t]; G[t][j] <- G[j][t]
    else:                                 # big-q dot fallback (zero overflow, unrolled: +17 extra steps)
        # Unrolled over t = 0 .. k-1:
        G[j][t] <- sum_{r=0}^{k-1} B[j][r] * B[t][r]; G[t][j] <- G[j][t]

Helper SwapCols(a, b):                    # unrolled direct swap in B and G (21 steps for k=4)
    # 4 coordinate swaps in B (12 steps) + 1 diag swap (3) + 2 off-diag swaps (6) = 21 steps
    swap(B[a][r], B[b][r]) for r = 0 .. k-1
    swap(G[a][a], G[b][b])
    swap(G[a][t], G[b][t]) for t in {0..k-1} \ {a, b}  (updating symmetric mirror G[t][*])
```

---

## 2. Complete Algorithm `LowDeltaEnumL2_G2(B_in, k)`

**Input (read-only):** Dimension `k ∈ {1, 2, 3, 4}` and eligible full-rank integer basis
`B_in ∈ ℤ^{k×k}` with `|B_in[c][r]| ≤ 131,071`.
**Output:** Nonzero lattice vector `v ∈ L = B_in · ℤ^k` with `‖v‖₂ ≤ 2 · |det B_in|^{1/k}`.

```
Algorithm LowDeltaEnumL2_G2(B_in, k):
    if k == 1:
        return [B_in[0][0]]

    # --- Initialization (unrolled for active k in {2, 3, 4}) ---
    Copy B_in into B[0..k-1][0..k-1]
    Compute exact symmetric Gram matrix G[i][j] = <B[i], B[j]> for 0 <= j <= i < k
    for i = 0 .. k-1 (unrolled):
        if G[i][i] <= 4: return B[i]      # Early stop: ||B[i]||_2 <= 2 <= 2 * d^(1/k)

    R0 <- G[0][0] << 22                   # Persistent word; updated whenever col 0 swaps
    state <- 1

    # --- Main Low-Delta Lazy-GS L^2 Loop ---
    while true:
        if state == 1:
            if |G[1][0]| > (G[0][0] >> 1):
                q <- CDivRound(G[1][0], G[0][0])     # Guaranteed |q| >= 1
                aq <- |q|
                ShearCol(1, 0, q, aq)
                if G[1][1] <= 4: return B[1]
            if (G[1][1] << 1) < G[0][0]:  # Exact delta_1 = 1/2 Lovasz test
                SwapCols(0, 1)
                R0 <- G[0][0] << 22
                state <- 1
            else:
                if k == 2: return B[0]    # For k=2, b_0 ALWAYS satisfies ||b_0|| < 1.42 d^(1/2)
                mu10 <- FracQ26_0(G[1][0], G[0][0])  # Unbranched 8-step division!
                S0 <- G[1][0] << 22
                R1 <- (G[1][1] << 22) - MulQ26(mu10, S0)
                state <- 2

        else if state == -1:              # From j=2 swap: b_1 already reduced, mu10 & R1 live
            if (G[1][1] << 1) < G[0][0]:
                SwapCols(0, 1)
                R0 <- G[0][0] << 22
                state <- 1
            else:
                state <- 2

        else if state == 2:
            # Pass 1 size reduction of b_2 against b_1, b_0; conditional unrolled Pass 2 if |q1|>512 or |q0|>1024
            S0 <- G[2][0] << 22
            S1 <- (G[2][1] << 22) - MulQ26(mu10, S0)
            big_q <- false; changed <- false
            if |S1| > (R1 >> 1) + (R1 >> 10):
                q1 <- CDivRound(S1, R1)              # Guaranteed |q1| >= 1
                aq <- |q1|; changed <- true
                if aq > 512: big_q <- true
                ShearCol(2, 1, q1, aq)
                S0 <- G[2][0] << 22
            if |S0| > (R0 >> 1) + (R0 >> 10):
                q0 <- CDivRound(S0, R0)              # Guaranteed |q0| >= 1
                aq <- |q0|; changed <- true
                if aq > 1024: big_q <- true
                ShearCol(2, 0, q0, aq)
                S0 <- G[2][0] << 22
            if changed and G[2][2] <= 4: return B[2]
            if big_q:                                # Conditional Pass 2 (<= 7 times total)
                S1 <- (G[2][1] << 22) - MulQ26(mu10, S0)
                changed <- false
                if |S1| > (R1 >> 1) + (R1 >> 10):
                    q1 <- CDivRound(S1, R1); aq <- |q1|; changed <- true
                    ShearCol(2, 1, q1, aq); S0 <- G[2][0] << 22
                if |S0| > (R0 >> 1) + (R0 >> 10):
                    q0 <- CDivRound(S0, R0); aq <- |q0|; changed <- true
                    ShearCol(2, 0, q0, aq); S0 <- G[2][0] << 22
                if changed and G[2][2] <= 4: return B[2]
            mu20 <- FracQ26_0(G[2][0], G[0][0])
            proj2 <- (G[2][2] << 22) - MulQ26(mu20, S0)
            if proj2 < (R1 >> 3) * 3:     # delta_2 = 3/8 Lovasz test
                SwapCols(1, 2)
                mu10 <- mu20; R1 <- proj2
                state <- -1
            else:
                S1 <- (G[2][1] << 22) - MulQ26(mu10, S0)
                mu21 <- FracQ26(S1, R1)
                R2 <- proj2 - MulQ26(mu21, S1)
                if k == 3: break          # Proceed to k=3 check / 3D enum
                state <- 3

        else if state == -2:              # From j=3 swap: b_2 already reduced, mu20, mu21, R2 live
            S0 <- G[2][0] << 22
            proj2 <- (G[2][2] << 22) - MulQ26(mu20, S0)
            if proj2 < (R1 >> 3) * 3:
                SwapCols(1, 2)
                mu10 <- mu20; R1 <- proj2
                state <- -1
            else:
                state <- 3

        else:                             # state == 3 (k == 4 only)
            # Pass 1 size reduction of b_3 against b_2, b_1, b_0; conditional unrolled Pass 2 if |q2|>512, |q1|>1024, or |q0|>2048
            S0 <- G[3][0] << 22
            S1 <- (G[3][1] << 22) - MulQ26(mu10, S0)
            S2 <- (G[3][2] << 22) - MulQ26(mu20, S0) - MulQ26(mu21, S1)
            big_q <- false; changed <- false
            if |S2| > (R2 >> 1) + (R2 >> 10):
                q2 <- CDivRound(S2, R2)              # Guaranteed |q2| >= 1
                aq <- |q2|; changed <- true
                if aq > 512: big_q <- true
                ShearCol(3, 2, q2, aq)
                S0 <- G[3][0] << 22
                S1 <- (G[3][1] << 22) - MulQ26(mu10, S0)
            if |S1| > (R1 >> 1) + (R1 >> 10):
                q1 <- CDivRound(S1, R1)              # Guaranteed |q1| >= 1
                aq <- |q1|; changed <- true
                if aq > 1024: big_q <- true
                ShearCol(3, 1, q1, aq)
                S0 <- G[3][0] << 22
                S1 <- S1 - q1 * R1
            if |S0| > (R0 >> 1) + (R0 >> 10):
                q0 <- CDivRound(S0, R0)              # Guaranteed |q0| >= 1
                aq <- |q0|; changed <- true
                if aq > 2048: big_q <- true
                ShearCol(3, 0, q0, aq)
                S0 <- G[3][0] << 22
            if changed and G[3][3] <= 4: return B[3]
            if big_q:                                # Conditional Pass 2 (<= 12 times total)
                S1 <- (G[3][1] << 22) - MulQ26(mu10, S0)
                S2 <- (G[3][2] << 22) - MulQ26(mu20, S0) - MulQ26(mu21, S1)
                changed <- false
                if |S2| > (R2 >> 1) + (R2 >> 10):
                    q2 <- CDivRound(S2, R2); aq <- |q2|; changed <- true
                    ShearCol(3, 2, q2, aq)
                    S0 <- G[3][0] << 22; S1 <- (G[3][1] << 22) - MulQ26(mu10, S0)
                if |S1| > (R1 >> 1) + (R1 >> 10):
                    q1 <- CDivRound(S1, R1); aq <- |q1|; changed <- true
                    ShearCol(3, 1, q1, aq)
                    S0 <- G[3][0] << 22; S1 <- S1 - q1 * R1
                if |S0| > (R0 >> 1) + (R0 >> 10):
                    q0 <- CDivRound(S0, R0); aq <- |q0|; changed <- true
                    ShearCol(3, 0, q0, aq); S0 <- G[3][0] << 22
                if changed and G[3][3] <= 4: return B[3]
            mu30 <- FracQ26_0(G[3][0], G[0][0])
            mu31 <- FracQ26(S1, R1)
            proj3 <- (G[3][3] << 22) - MulQ26(mu30, S0) - MulQ26(mu31, S1)
            if proj3 < (R2 >> 5) * 9:     # delta_3 = 9/32 Lovasz test
                SwapCols(2, 3)
                mu20 <- mu30; mu21 <- mu31; R2 <- proj3
                state <- -2
            else:
                S2 <- (G[3][2] << 22) - MulQ26(mu20, S0) - MulQ26(mu21, S1)
                mu32 <- FracQ26(S2, R2)
                R3 <- proj3 - MulQ26(mu32, S2)
                break                     # Proceed to k=4 check / 4D enum

    # --- Pure-Int64 Termination Check & Non-Recursive Zigzag Enumeration (k in {3, 4}) ---
    # Normalize R0..R_{k-1}: r_i = R_i * 2^-22 ~= rv[i] * 2^(re[i]) with 2^29 <= rv[i] < 2^30
    for i = 0 .. k-1 (unrolled):
        (rv[i], e_tmp) <- Norm30(R_i); re[i] <- e_tmp - 22

    if k == 3:
        p01 <- (rv[0] * rv[1]) >> 30
        p012 <- p01 * rv[2]; E <- re[0] + re[1] + re[2] + 30
        # Euclidean remainder rem3 in {0, 1, 2} and exact floor quotient q3 (safe for E < 0!):
        rem3 <- ((E % 3) + 3) % 3; m3 <- p012 << rem3; q3 <- (E - rem3) / 3
        # Exact integer cube root of m3 (< 2^62) by 21-step binary search on [1, 2^21]
        d_val <- floor(m3^(1/3)); d_exp <- q3; herm_num <- 1320   # 1320/1024 = 1.289 > 2^(1/3)
    else:                                 # k == 4
        p01 <- (rv[0] * rv[1]) >> 30
        p23 <- (rv[2] * rv[3]) >> 30
        pall <- (p01 * p23) >> 30         # in [2^26, 2^30)
        E <- re[0] + re[1] + re[2] + re[3] + 90
        rem4 <- E & 3; q4 <- (E - rem4) >> 2   # Exact Euclidean mod 4 in {0,1,2,3}
        m4 <- pall << (28 + rem4)         # in [2^54, 2^61)
        s1 <- ISqrt64(m4)
        s2 <- ISqrt64(s1 << 30)           # d^(1/2) ~= s2 * 2^(q4 - 22)
        d_val <- s2; d_exp <- q4 - 22; herm_num <- 1475           # 1475/1024 = 1.4404 > sqrt(2)

    # Check if b_0 already achieves ||b_0||_2^2 <= 3.90 * d^(2/k)  (3993/1024 = 3.8994)
    thresh_v <- (d_val * 3993) >> 10
    if (d_exp >= 40) or (d_exp >= 0 and G[0][0] <= (thresh_v << d_exp))
       or (d_exp < 0 and G[0][0] <= (thresh_v >> (-d_exp))):
        return B[0]

    # Compute integer weights w[i] = max(1, floor((r_i / R2) * 2^20)); G[0..9] now dead!
    (R2_vn, sh_r2) <- Norm30((d_val * herm_num) >> 10); R2_en <- d_exp + sh_r2
    for i = 0 .. k-1 (unrolled):
        q20 <- (rv[i] << 20) / R2_vn; sh <- re[i] - R2_en
        w[i] <- max(1, (q20 << sh) if sh >= 0 else (q20 >> (-sh)))

    REM_MAX <- 2^20 + 2^15                # 1.03125 * 2^20 = 1,081,344

    # Non-recursive zigzag enumeration over (x_{k-1}, ..., x_1) with leading nonzero x > 0:
    # (For k=3, omit the x3 loop by fixing x3 = 0; below is the full k=4 loop.)
    Helper TryLeaf(x1, x2, x3, rem0):     # <= 19 steps; returns x0 if valid else NONE
        c0 <- -(mu10 * x1 + mu20 * x2 + mu30 * x3)   # (omit mu30*x3 for k=3)
        x0 <- (c0 + 2^25) >> 26           # Nearest integer to c0 / 2^26
        tmp <- |(x0 << 26) - c0| >> 12
        tmp <- (((tmp * tmp) >> 12) * w[0]) >> 16
        if tmp <= rem0: return x0
        return NONE

    x3 <- 0
    while true:
        u3 <- x3 * x3 * w[3]
        if u3 > REM_MAX: break
        rem2 <- REM_MAX - u3
        if x3 == 0:
            x2 <- 0
            while true:
                u2 <- x2 * x2 * w[2]
                if u2 > rem2: break
                rem1 <- rem2 - u2
                if x2 == 0:               # Skip (0,0,0) -> x1 starts at 1
                    x1 <- 1
                    while true:
                        u1 <- x1 * x1 * w[1]
                        if u1 > rem1: break
                        x0 <- TryLeaf(x1, 0, 0, rem1 - u1)
                        if x0 != NONE: return x0*B[0] + x1*B[1]
                        x1 <- x1 + 1
                else:
                    c1 <- -(mu21 * x2); b1 <- (c1 + 2^25) >> 26
                    for side1 in (0, +1, -1):
                        x1 <- b1 if side1 == 0 else b1 + side1
                        while true:
                            tmp <- |(x1 << 26) - c1| >> 12
                            tmp <- (((tmp * tmp) >> 12) * w[1]) >> 16
                            if tmp > rem1: break
                            x0 <- TryLeaf(x1, x2, 0, rem1 - tmp)
                            if x0 != NONE: return x0*B[0] + x1*B[1] + x2*B[2]
                            if side1 == 0: break
                            x1 <- x1 + side1
                x2 <- x2 + 1
        else:
            c2 <- -(mu32 * x3); b2 <- (c2 + 2^25) >> 26
            for side2 in (0, +1, -1):
                x2 <- b2 if side2 == 0 else b2 + side2
                while true:
                    tmp <- |(x2 << 26) - c2| >> 12
                    tmp <- (((tmp * tmp) >> 12) * w[2]) >> 16
                    if tmp > rem2: break
                    rem1 <- rem2 - tmp
                    c1 <- -(mu21 * x2 + mu31 * x3); b1 <- (c1 + 2^25) >> 26
                    for side1 in (0, +1, -1):
                        x1 <- b1 if side1 == 0 else b1 + side1
                        while true:
                            tmp <- |(x1 << 26) - c1| >> 12
                            tmp <- (((tmp * tmp) >> 12) * w[1]) >> 16
                            if tmp > rem1: break
                            x0 <- TryLeaf(x1, x2, x3, rem1 - tmp)
                            if x0 != NONE: return x0*B[0] + x1*B[1] + x2*B[2] + x3*B[3]
                            if side1 == 0: break
                            x1 <- x1 + side1
                    if side2 == 0: break
                    x2 <- x2 + side2
        x3 <- x3 + 1
```

---

## 3. Correctness, Arithmetic Safety, and `γ = 2` Guarantee (Every Eligible Basis, `1 ≤ k ≤ p ≤ 4`)

Fix any eligible basis `B_in ∈ ℤ^{k×k}` with `1 ≤ k ≤ p ≤ 4`, `det(B_in) ≠ 0`, and
`|B_in[c][r]| < 2^{⌈p/4⌉ + 16} = 2¹⁷`, i.e., `|B_in[c][r]| ≤ M = 131,071`. The
algorithm is purely deterministic, so proving `v ∈ L \ {0}` and `‖v‖₂ ≤ 2 · d^{1/k}`
establishes success probability `1 ≥ 99/100` (and cutoff-2 coverage by inclusion).

### 3.1 Lattice Membership and Nonzeroness
- Every `ShearCol(j, i, q, aq)` (`j ≠ i`, `q ∈ ℤ`) and `SwapCols(a, b)` is an elementary
  unimodular column operation (`det = ±1`), so throughout execution `B` remains a
  full-rank integer basis of `L = B_in · ℤ^k` with `|det B| = d = |det B_in| ≥ 1`.
- Any returned basis column `B[i]` (`k = 1`, early stop `G[i][i] ≤ 4`, `k = 2` exit, or
  `b₀` exit) lies in `L \ {0}` because `B` has full rank.
- Any vector returned by `TryLeaf` is `v = ∑_{i=0}^{k-1} x_i B[i] ∈ L` with
  `(x₁, …, x_{k-1}) ≠ (0, …, 0)` (since `x₁ ≥ 1` whenever all higher coordinates are `0`);
  linear independence of `B`'s columns guarantees `v ≠ 0`.

### 3.2 Overflow-Free Signed 64-Bit Arithmetic & Precision Envelopes
1. **Gram–Schmidt norm invariance (`rᵢ ≤ 4 M²`):** Initially `rᵢ ≤ ‖bᵢ‖₂² ≤ 4 M² = 68,718,428,164 < 2³⁶`.
   On any Lovász swap `(b_{j-1}, b_j)`, `r_{j-1}^{\text{new}} = \text{proj}_j < r_{j-1}^{\text{old}}`
   and `r_j^{\text{new}} = r_{j-1}^{\text{old}} r_j^{\text{old}} / \text{proj}_j ≤ r_{j-1}^{\text{old}}`
   (since `\text{proj}_j ≥ r_j^{\text{old}}`). Hence `max_i r_i ≤ 4 M² < 2³⁶` always.
2. **Exact size-reduction precision (`η = 0.503`, `η² < 0.2531`):**
   - In `state == +1`, `CDivRound(G[1][0], G[0][0])` is exact, leaving `|μ₁₀| ≤ 1/2`.
     When advancing from `state == -1` after a `j = 2` swap, `b₁` inherits `μ₁₀` from
     the previously size-reduced `μ₂₀` (or `μ₃₀`), which satisfies `|μ₁₀| ≤ 0.503`.
     All downstream bounds uniformly use the conservative `η = 0.503` (`η² < 0.2531`).
   - Whenever the loop has not early-stopped, `r₀ = G[0][0] ≥ 5`, so `R₀ ≥ 5 · 2²² > 2.09 × 10⁷`.
     At `j = 2` and `j = 3`, the reduced prefix satisfies `r₁ ≥ c₁ r₀` (`c₁ = 1/2 - 0.2531 = 0.2469`)
     and `r₂ ≥ c₂ r₁` (`c₂ = 3/8 - 0.2531 - 2⁻¹² = 0.121656`), giving
     `r₂ ≥ c₁ c₂ r₀ ≥ 0.03003 r₀ ≥ 0.1501` (`R₂ ≥ 629,800`).
   - `FracQ26_0(G[j][0], G[0][0])` has rounding error `≤ 0.5 · 2⁻²⁶`; `FracQ26(S, R)` keeps
     `Rs ≥ 2²⁶` whenever shifted, so its worst-case error is `< 1.42 · 2⁻²⁶ < 2⁻²⁵`.
   - In `state == 2`, if `|q₁| ≤ 512, |q₀| ≤ 1024`, Pass-1 error in `S₁/R₁` is at most
     `1024 · (2⁻²⁵ / 0.2469) < 1.3 × 10⁻⁴`, leaving `|μ₂₁|, |μ₂₀| ≤ 0.5015 < 0.503`;
     otherwise Pass 2 runs on the reduced `b₂`, leaving `|μ₂₁|, |μ₂₀| ≤ 0.501 < 0.503`.
   - In `state == 3`, if `|q₂| ≤ 512, |q₁| ≤ 1024, |q₀| ≤ 2048`, Pass-1 error in `S₂/R₂`
     is at most `2048 · (2⁻²⁵ / 0.03003) < 0.00203`, leaving `|μ₃ᵢ| ≤ 0.503`; otherwise
     Pass 2 runs on the reduced `b₃`, leaving `|μ₃ᵢ| ≤ 0.501 < 0.503`.
   - Crucially, `mu30`, `mu31`, and `proj3` are computed fresh from exact `G[3][*]`, `R0`,
     `R1`, `mu10` (never from previous `R2, mu20, mu21`), so fixed-point errors do **not**
     accumulate across `state == -2` / `j = 3` swaps.
3. **Zero 64-bit overflow everywhere:**
   - Every size-reduced column satisfies `G[j][j] ≤ (1 + 3 · 0.2531) · 4 M² < 1.76 · 4 M² < 2³⁶·⁸²`,
     so `|G[j][i] << 22| < 2⁵⁸·⁸² ≪ 2⁶³`.
   - Mid-pass in `state == 3`, `‖b₂‖₂ / √r₂ < 3.40` and `‖b₁‖₂ / √r₁ < 2.02`, keeping
     `|G[3][0]' << 22| < 2⁶⁰·³⁵`, `|G[3][0]'' << 22| < 2⁶¹·¹`, and `|q₁ · R₁| ≤ |S₁| + R₁/2 < 2⁶² ≪ 2⁶³`.
   - In `ShearCol`'s bilinear branch (`|q| ≤ 4096`), `|q² G[i][i]| ≤ 2²⁴ · 2³⁶·⁸² = 2⁶⁰·⁸² < 2⁶³`;
     for `|q| > 4096`, the exact dot fallback computes `G[j][t]` directly from `B[j]`.
   - In `MulQ26(mu, S)`: `|mu| ≤ 2²⁶` and `|S| < 2⁶¹` give `|mu · hi| < 2⁶¹ < 2⁶³`.
   - In `FracQ26_0` and `FracQ26`: `|g_j0 << 26| < 2⁶¹·¹` and `|Ss << 26| < 2⁶²·¹ < 2⁶³`.
   - In `k = 3, 4` termination: `E` can be negative (e.g., small 3D bases), and Euclidean
     `rem3 = ((E % 3) + 3) % 3 ∈ {0, 1, 2}` / `rem4 = E & 3 ∈ {0, 1, 2, 3}` guarantees
     valid nonnegative shifts (`m3 < 2⁶²`, `m4 < 2⁶¹`, `d_exp ≤ 16`, `thresh_v << d_exp < 2⁴⁰ ≪ 2⁶³`).
4. **Lovász and `R₃` accuracy:**
   - `j = 1` test `(G₁₁ << 1) < G₀₀` is **exact integer** (`δ₁ = 1/2`).
   - `j = 2` test `proj2 < (R₁ >> 3) * 3` has relative error `< 10⁻⁶ ≪ 2⁻¹²`, giving
     `δ₂^{\text{eff}} = 3/8 + 2⁻¹² = 1537/4096` on swaps and `c₂ = 0.121656` on advances.
   - `j = 3` test `proj3 < (R₂ >> 5) * 9` has relative error `< 2 × 10⁻⁵ ≪ 2⁻¹²`, giving
     `δ₃^{\text{eff}} = 9/32 + 2⁻¹² = 1153/4096` on swaps and `c₃ = 0.027906` on exit.
   - At exit, `R₃ ≥ c₃ R₂ > 17,570`, with total relative rounding error `< 0.035%`, so
     `d_val · 2^{d_exp}` tracks `d^{2/k}` to within `0.15%`.

### 3.3 Proof of `‖v‖₂ ≤ 2 · d^{1/k}` on Every Exit Path
- **Case 1 (`k = 1`):** `‖v‖₂ = |B_in[0][0]| = d^{1/1} ≤ 2 · d^{1/1}`.
- **Case 2 (Early stop `G[i][i] ≤ 4`):** `‖B[i]‖₂ ≤ 2 ≤ 2 · d^{1/k}` since integer `d ≥ 1`.
- **Case 3 (`k = 2` normal exit):** `r₁ ≥ c₁ r₀ = 0.2469 r₀`, so
  `d = √(r₀ r₁) ≥ 0.49689 r₀`, giving `‖b₀‖₂² = r₀ ≤ 2.013 d < 4 d` (`‖b₀‖₂ < 1.419 d^{1/2}`).
- **Case 4 (`k ∈ {3, 4}`, `b₀` wins check):** `G[0][0] ≤ 3.90 d^{2/k} · 1.002 < 3.91 d^{2/k} < 4 d^{2/k}`,
  so `‖b₀‖₂ < 1.98 d^{1/k} < 2 d^{1/k}`.
- **Case 5 (`k ∈ {3, 4}`, zigzag enumeration):**
  - **Existence:** By Hermite's theorem, `λ₁(L)² ≤ γ_k d^{2/k}` with
    `γ₃ = 2^{1/3} = 1.2599… < 1.289 = 1320/1024` and `γ₄ = √2 = 1.4142… < 1.4404 = 1475/1024`.
    Since `G[0][0] > 3.88 d^{2/k} > γ_k d^{2/k}`, a shortest nonzero `v^* = ∑ x_i^* b_i` has
    `(x₁^*, …, x_{k-1}^*) ≠ 0`, and replacing `v^*` by `-v^*` if needed makes its leading
    nonzero coordinate positive. Every floor/shift truncation in `w[i]`, `tmp`, and `u_l`
    rounds `u_l` **down**, while `R2` has `+1.85%` margin above `γ_k d^{2/k}` and
    `REM_MAX = 1.03125 · 2²⁰` adds `+3.125%` slack; hence `v^*` strictly passes `TryLeaf`.
  - **Length bound:** Any `(x₀, …, x_{k-1})` accepted by `TryLeaf` satisfies
    `∑ u_l ≤ REM_MAX = 1.03125 · 2²⁰`, so accounting for `≤ 3%` truncation/rounding slack,
    `‖v‖₂² ≤ 1.03 · 1.03125 · 1.4404 · d^{2/k} < 1.54 · d^{2/k} ≪ 4 · d^{2/k}` (`‖v‖₂ < 1.25 d^{1/k}`).
  - **Enumeration arithmetic safety:** For `k = 4`, `a₁ = 1/c₁ = 4.050`, `a₂ = 1/c₂ = 8.220`,
    `a₃ = 1/c₃ = 35.835`, and `x₀ > 3.88` imply `x₀ ≤ 20.03`, `x₁ ≤ 8.55`, `x₂ ≤ 3.10`,
    `x₃ ∈ [0.01679, 2.31]`, so `w[i] ∈ [12000, 1.5 × 10⁷]` (`< 2²⁴`), `|x₃| ≤ 9`, `|x₂| ≤ 10`,
    `|x₁| ≤ 12`, `|x₀| ≤ 17`, keeping `((tmp² >> 12) * w[i]) < 2⁴⁸ ≪ 2⁶³` and `|v[r]| < 2²⁵ ≪ 2⁶³`.

---

## 4. Worst-Case Swap, Pass-2, Big-`q`, and Enumeration Bounds

Let `D₁ = 4 M² = 68,718,428,164`, `D₂ = D₁²`, `D₃ = D₁³` be the initial upper bounds on
the integer prefix determinants squared `d₁ = G₀₀`, `d₂ = r₀ r₁`, `d₃ = r₀ r₁ r₂`.

### 4.1 Algebraic Determinant Floors (`f₁ = 5, f₂ = 19, f₃ = 17`)
Whenever no early stop (`G[i][i] ≤ 4`) has occurred, `G[i][i] ≥ 5` for all `i`:
- **`f₁ = 5`:** `d₁ = G[0][0] ≥ 5`.
- **`f₂ = 19`:** Before any `j = 2` swap, `r₀ ≥ 5` and `r₁ ≥ max(c₁ r₀, 5 - 0.2531 r₀)`.
  On `[5, 10]`, the concave quadratic `r₀(5 - 0.2531 r₀)` attains its minimum at `r₀ = 5`:
  `5 · (5 - 1.2655) = 18.6725`; for `r₀ ≥ 10`, `d₂ ≥ c₁ r₀² ≥ 24.69`. Since `d₂ ∈ ℤ_{>0}`, **`d₂ ≥ 19`**.
- **`f₃ = 17`:** Before any `j = 3` swap, `d₂ = r₀ r₁ ≥ 19`, `r₁ ≥ c₁ r₀`, and
  `r₂ ≥ max(c₂ r₁, 5 - 0.2531(r₀ + r₁))`. Split at `r₀ + r₁ = 16.3`:
  - If `r₀ + r₁ ≤ 16.3`: `r₂ ≥ 5 - 0.2531 · 16.3 = 0.87447 ⇒ d₃ ≥ 19 · 0.87447 = 16.615`.
  - If `r₀ + r₁ > 16.3`: let `r₀^* = 16.3 / (1 + c₁) = 13.0724`. For `r₀ ≥ r₀^*`,
    `d₃ ≥ c₂ c₁² r₀³ ≥ 16.564`; for `5 ≤ r₀ < r₀^*`, `c₂ r₀ (16.3 - r₀)² ≥ 16.564`.
  - Since `d₃ ∈ ℤ_{>0}`, **`d₃ ≥ 17`**.

### 4.2 Exact Swap, Pass-2 (`√F` Proof), and Cascade Big-`q` Counts
- **`T₁ ≤ 34`:** `D₁ / 2³⁴ = 3.9999 < 5 = f₁ ⇒ T₁ ≤ 34` (available drop `log₂(D₁/5) = 33.68` bits).
- **`T₂ ≤ 48`:** `D₂ · (1537/4096)⁴⁸ = 17.427 < 19 = f₂ ⇒ T₂ ≤ 48` (available drop `log₂(D₂/19) = 67.75` bits).
- **`T₃ ≤ 57`:** `D₃ · (1153/4096)⁵⁷ = 13.520 < 17 = f₃ ⇒ T₃ ≤ 57` (available drop `log₂(D₃/17) = 103.91` bits).
- **Exact visit counts:**
  `state == +1`: `1 + T₁ ≤ 35`; `state == -1`: `T₂ ≤ 48`; `state == +2`: `1 + T₂ ≤ 49`;
  `state == -2`: `T₃ ≤ 57`; `state == +3`: `1 + T₃ ≤ 58`. Total outer iterations: `V_tot ≤ 247`.
- **Rigorous `√F` Pass-2 bounds (`≤ 6` in `state == 2`, `≤ 12` in `state == 3`):**
  On a single swap at index `j` with drop factor `F = r_{j-1}^{\text{old}} / \text{proj}_j`,
  `\text{proj}_j = μ² r_{j-1} + r_j ⇒ |μ| < 1/√F`, so the post-swap coefficient satisfies
  `|μ^{\text{new}}| = |μ| F < √F`; thus triggering `|q_{j-1}| > 512` on a single swap
  requires `F > 512² = 2¹⁸` (`18` bits of `d_j` drop). Across multi-swap sequences before
  re-entering `state == 2` or `state == 3`: in `state == 2`, `|q_1| > 512` or `|q_0| > 1024`
  requires either an `18`-bit drop in `d_2` (`⌊67.75 / 18⌋ = 3`) or a `15.39`-bit drop in
  `d_1` (`2.48 √F_0 > 512`, `⌊33.68 / 15.39⌋ = 2`), giving at most `1 (init) + 3 + 2 = 6`
  (conservatively budgeted as **`7`** in §5). In `state == 3`, triggering `|q_2| > 512`,
  `|q_1| > 1024`, or `|q_0| > 2048` requires an `18`-bit drop in `d_3` (`⌊103.91 / 18⌋ = 5`),
  a `16.44`-bit drop in `d_2` (`1.72 √F_1 > 512`, `⌊67.75 / 16.44⌋ = 4`), or a `12.34`-bit
  drop in `d_1` (`⌊33.68 / 12.34⌋ = 2`), giving at most `1 (init) + 5 + 4 + 2 =` **`12`**.
- **Cascade-aware Big-`q` (`|q| > 4096`) bound (`≤ 28` shears total):**
  A single large drop of `F > 2²⁴` bits can trigger cascading big-`q` shears within one pass:
  at `j = 3`, a `≥ 26`-bit drop in `d₃` can trigger up to `3` big-`q` shears (`q₂, q₁, q₀` in
  `state == 3`), and a `≥ 24`-bit drop in `d₂` can trigger up to `4` (`q₁, q₀` in `state == 2`
  and `state == 3`), while a `≥ 24`-bit drop in `d₁` can trigger up to `3` (`state == 1, 2, 3`).
  Summing `6` initial shears + `3` (from `33.68` bits of `d₁`) + `8` (from `67.75` bits of `d₂`)
  + `11` (from `103.91` bits of `d₃`, at most `3 × 3 + 2 = 11`) gives at most **`28`** big-`q`
  shears total across the entire execution.

### 4.3 Closed-Form Analytical 4D Enumeration Node Bounds (`N₃ ≤ 10, N₂ ≤ 38, N₁ ≤ 84`)
Normalize `x_i = r_i / d^{1/2}` so `x₀ x₁ x₂ x₃ = 1`, `x₀ ≥ 3.88`, `x₀/x₁ ≤ a₁ = 4.050`,
`x₁/x₂ ≤ a₂ = 8.220`, `x₂/x₃ ≤ a₃ = 35.835`, and effective ellipsoid radius squared
`R² = (1475/1024) · 1.03125 · 1.005 < 1.50`. Elementary ratio identities give:
- `x₁ ≥ 3.88 / a₁ = 0.9580`, `x₂ ≥ 3.88 / (a₁ a₂) = 0.11655`,
- `x₃ ≥ (a₁ a₂² a₃³)^{-1/4} = 0.01679` (`1 / √x₃ ≤ 7.717`),
- `(x₂ x₃)² = (x₂/x₀)(x₃/x₁) ≥ (a₁ a₂² a₃)^{-1} ⇒ 1 / √(x₂ x₃) ≤ (a₁ a₂² a₃)^{1/4} = 9.951`,
- `x₁ x₂ x₃ = 1 / x₀ ≥ (a₁³ a₂² a₃)^{-1/4} = 1 / 20.03 ⇒ 1 / √(x₁ x₂ x₃) ≤ 4.476`,
- `1 / √(x₁ x₂) ≤ √(a₁² a₂) / 3.88 = 2.994`.

Bounding discrete integer counts inside each centered interval by `1 + 2 L` and
monotone sums by their integrals gives:
- **Level 3 (`x₃ ≥ 0`):** `N₃ ≤ 1 + ⌊√(1.50 / 0.01679)⌋ = 10` (`≤ 11` total tests incl. 1 stop).
- **Level 2 (`(x₃, x₂)`):**
  `N₂ ≤ N₃ + √(1.50 / 0.11655) + (π/2) · 1.50 · 9.951 = 37.04 ⇒ N₂ ≤ 38` (`+ 2 N₃ ≤ 20` stop tests).
- **Level 1 (`(x₃, x₂, x₁)`):**
  `N₁ ≤ N₂ + (2 / √0.9580)(√1.50 + (π/4)·1.50·7.717) + π · (0.5 · 1.50 · 2.994 + (2/3) · 1.50^{3/2} · 4.476)`
  `= 83.38 ⇒ N₁ ≤ 84` (`+ 2 N₂ ≤ 76` stop tests).

(For `k = 3`, `N₂ ≤ 3, N₁ ≤ 10` and `T₃ = 0`, so `k = 4` is strictly the worst case.)

---

## 5. Worst-Case Work Bound: `W = 36,900` Steps

All `41` working words are register-resident (so only the initial `16` reads of `B_in`
incur memory loads; all working operations are register-to-register), and **every**
elementary operation (`add, sub, mul, div, shl, shr, abs, cmp, br, mov`) — including
separate `cmp` and `br` steps — is counted explicitly:

- **Primitive costs (worst case, separate `cmp` and `br`):** `CDivRound = 7`, `MulQ26 = 7`,
  `FracQ26_0 = 8`, `FracQ26 = 14`, `Norm30 = 29`, `ISqrt64 = 63`, `ShearCol` bilinear `= 21`
  (reusing `aq = |q|`; `+17` extra on big-`q` dot fallback), `SwapCols = 21`.

| Component | Exact Separate-`cmp`/`br` Worst-Case Formula (`k = 4`) | Steps |
| :--- | :--- | ---: |
| Initialization | `16` loads + `10 × 7` dots + `8` checks + `R0` + `state` + `k`-disp | `100` |
| Big-`q` dot fallbacks | `≤ 28` cascading shears with `|q| > 4096` (`+17` extra steps each) | `476` |
| `j = 1` (`+1, -1`, swaps, adv) | `35 × 38` (`+1`: SR1+Lov) `+ 48 × 3` (`-1`: Lov) `+ 34 × 23` (swaps) `+ 35 × 21` (adv GS + `k==2`) | `2,991` |
| `j = 2` (`+2, -2`, Pass 2, swaps, adv) | `49 × (98 + 21)` (`+2`, unrolled Pass 1) `+ 7 × 88` (Pass 2) `+ 57 × 14` (`-2`) `+ 48 × 24` (swaps) `+ 49 × 34` (adv GS + `k==3`) | `10,063` |
| `j = 3` (`+3`, Pass 2, swaps, exit) | `58 × (166 + 43)` (`+3`, unrolled Pass 1) `+ 12 × 150` (Pass 2) `+ 57 × 25` (swaps) `+ 40` (exit GS) | `15,387` |
| Exit setup + 4D Zigzag Enum | `347` setup (`5×29 Norm30 + 2×63 ISqrt64 + 76`) `+ 77` (L3) `+ 90+570+200` (L2) `+ 532+1428+760` (L1) `+ 84×19` (L0) `+ 32` (`v`) | `5,632` |
| Outer-loop dispatch | `247` iterations × `8` steps (`if`/`else if` chain with separate `cmp` + `br`) | `1,976` |
| **Exact Worst-Case Total** | **All phases summed (strict separate `cmp` + `br`, zero omitted ops)** | **`36,625`** |

**`36,625 ≤ W = 36,900`** (`+275` steps additional margin, well within `[1, 2⁴⁸]`).

---

## 6. Worst-Case Working-Space Bound: `S = 2,624` Bits (`41` Unpacked Signed 64-Bit Words)

All working state consists of plain, unpacked, register-resident signed 64-bit words
(`64` bits each), beyond the read-only input `(B_in, k)`. Peak simultaneous live words
are verified across all three disjoint execution phases:

| Phase | Persistent Live Words | Active Scratch / Loop Words (at peak line) | Peak Words | Peak Bits |
| :--- | :--- | :--- | :---: | :---: |
| **1. L² Main Loop** | `B[0..3][0..3]` (`16`), `G[0..9]` (`10`), `mu10, mu20, mu21` (`3`), `R0, R1, R2` (`3`), `state` (`1`) = **`33`** | Peak at `ShearCol(3,1,q1)` (unrolled Pass 1/2, no `pass` counter): `big_q, changed, S1, q1, aq, t0, t1` (`7`); peak at `proj3`: `S0, S1, mu30, mu31, proj3, hi, lo` (`7`) | **`40`** | **`2,560`** |
| **2. Exit & Setup** (`G[0..9]` dead except `G[0][0]`) | `B[0..3][0..3]` (`16`), `G[0][0]` (`1`), `mu10..mu32` (`6`), `rv[0..3]` (`4`, overwrites `R0..R3`), `re[0..3]` (`4`) = **`31`** | Peak at `ISqrt64(s1<<30)`: `q4, m4/s1, d_val, d_exp, b, x, nx, tmp` (`8`); `w[0..3]` overwrites `rv[0..3]` | **`39`** | **`2,496`** |
| **3. 4D Zigzag Enum** (`G[0..9]` dead!) | `B[0..3][0..3]` (`16`), `mu10..mu32` (`6`), `w[0..3]` (`4`) = **`26`** | Peak inside `TryLeaf` (`x3 ≥ 1`): `x3, rem2` (`2`), `c2, b2, side2, x2, rem1` (`5`), `c1, b1, side1, x1` (`4`), `TryLeaf` (`rem0, c0, x0, tmp` = `4`) = **`15`** | **`41`** | **`2,624`** |

No dynamic allocation, recursion stack, bit-packing, or 128-bit buffers are used. On
early/basis exit `v` is returned directly from `B[i]`; on enumeration exit `v[0..3]` is
written into `4` dead loop registers (`side2, side1, b2, b1`) once `TryLeaf` succeeds.
Peak simultaneous working space is strictly **`41 × 64 = 2,624 ≤ S = 2,624` bits**, well
inside `[1, 2³²]`.

## 7. Certificate Summary

- **Cutoff:** `n = 4` (covers `1 ≤ k ≤ p ≤ 4`, including cutoff `2`)
- **Work:** `W = 36,900` elementary signed 64-bit steps
- **Space:** `S = 2,624` bits (`41` unpacked signed 64-bit words)
- **Length multiplier:** `γ = 2 / 1` (global minimum on the integer-rounded `γ` axis)
- **Success probability:** `1` (deterministic, `≥ 99/100`)
