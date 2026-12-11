# Low-δ Lazy-GS L² with Exact-Prefix Q1 & Pure-Int64 4D Hermite-Ball Zigzag Enumeration (`LowDeltaEnumL2_G2`) — Certificate `(4, 36500, 2432, 2/1)`

This submission certifies the tuple **`(n, W, S, γ) = (4, 36500, 2432, 2/1)`** for the
deterministic, pure signed 64-bit integer algorithm **`LowDeltaEnumL2_G2`**. It covers
every eligible integer basis through cutoff `n = 4` (every actual dimension `k` and
precision `p` with `1 ≤ k ≤ p ≤ 4`, `det(B) ≠ 0`, `|B[i, j]| < 2^{⌈p/4⌉+16} = 131,072`)
and therefore also covers cutoff `n = 2`, achieving the **global mathematical minimum
integer length multiplier `γ = 2`** (since `√γ₄ = 2^{1/4} ≈ 1.1892 > 1`).

## Architectural Overview

`LowDeltaEnumL2_G2` runs in **pure signed 64-bit two's-complement integer arithmetic**
(`int64`, zero floating point, zero 128-bit buffers) inside **`38` words (`2,432` bits)**
and **`35,956 ≤ W = 36,500` elementary steps**, combining six tightly proved mechanisms:

1. **Aggressive low-δ lazy-GS L² with negative-state reuse (`δ = (1/2, 3/8, 9/32)`):**
   Early stopping whenever `G[i][i] ≤ 4` (`‖bᵢ‖₂ ≤ 2 ≤ 2 · d^{1/k}`) maintains `G[i][i] ≥ 5`
   on every surviving column, giving exact floors `r₀ ≥ 5`, `r₁ ≥ 2.479`, `r₂ ≥ 0.4407`,
   `r₃ ≥ 0.01274`, and proven determinant floors `f = (5, 19, 13)` that bound swaps to
   **`T₁ ≤ 33, T₂ ≤ 48, T₃ ≤ 58` (`139` swaps total)**.
2. **Constant-scale `Q23`/`Q28` fixed-point engine with 2-regime `FracQ28_Raw` (`11` steps)
   and 4-regime `FracQ28_Scaled` (`15` steps):** Gram–Schmidt squared norms `R₁, R₂` are
   stored at constant shift `Q_SH = 23` (`Rᵢ = rᵢ · 2²³ < 2⁵⁹`) and coefficients `μᵢⱼ` at
   `MU_SH = 28` (`SplitMulQ28`, `7` steps, truncation error `≤ 1`), with shift-only Lovász
   tests `proj2 < (R1 >> 2) + (R1 >> 3)` and `proj3 < (R2 >> 2) + (R2 >> 5)` (zero
   left-shift overflow on `proj2, proj3`, and an explicit negative-`proj` backward-swap
   cascade guaranteeing `den > 0` on every division).
3. **Fresh post-reduction `S1` in `state == 3`:** Immediately after `ShearCol(3, 0, q)`,
   `S1` is recomputed **fresh** from exact post-reduction `G[3][0], G[3][1]`, so `mu30`,
   `mu31`, and `proj3` never depend on prior `mu20, mu21, R2` — completely eliminating
   fixed-point error accumulation across `state == -2` swaps.
4. **Zero `big_q` fallback via exact `√rᵢ` cancellation:** Because `‖bᵢ‖₂ ≤ Cᵢ √rᵢ`
   (`C₀ = 1, C₁ = 1.421, C₂ = 3.369`), the `√rᵢ` factors cancel identically in every shear:
   `|qᵢ| · ‖bᵢ‖₂ ≤ 4.43 × 10⁶ ⇒ q² G[i][i] < 2⁴⁴·³ ≪ 2⁶³` unconditionally! Thus `ShearCol`
   is an unbranched 19-step pure bilinear update with **zero `big_q` fallback**.
5. **Zero `q₁` Pass-2 (via exact-integer `G[1][1] < 2²²` branch) + 2-line deterministic
   log-potential bound `≤ 8` on norm-ratio Pass-2 (`(G[3][3] << 5) > R2`):** Whenever
   `G[1][1] < 2²²`, `G[0][0] < 2²³` and
   `q₁ = CDivRound(G[j][1]·G[0][0] - G[1][0]·G[j][0], G[1][1]·G[0][0] - G[1][0]²)` is
   **exact integer** (`< 2⁵⁵ ≪ 2⁶³`, zero Pass-2); whenever `G[1][1] ≥ 2²²`, `r₁ ≥ 2.08 × 10⁶`
   makes single-pass `Q23`/`Q28` accurate to `< 10⁻⁵` (zero Pass-2). In `state == 3`,
   setting `big_q2 <- ((G[3][3] << 5) > R2)` (i.e., `‖b₃‖₂ / √r₂ > 512`) BEFORE reducing
   `b₃` simultaneously bounds `|s₂|/r₂`, `|s₁|/r₂`, and `|G[3][0]|/r₂` whenever
   `big_q2 == false` (guaranteeing single-pass `|μ₃₂| ≤ 0.50166 < 0.5020` even when
   `q₂ = 0` and `S1` is unreduced!), while any non-initial `big_q2 == true` forces `d₃` to
   drop by `≤ (C₂ / 511.999)² = 4.328 × 10⁻⁵` (`> 14.496` bits) — proving **deterministically**
   that Pass-2 executes at most **`1 + ⌊108 / 14.496⌋ = 8` times** across the entire run
   (zero heuristic multi-swap assumption!).
6. **Pure-`int64` two-side zigzag Hermite-ball enumeration (`N₃ ≤ 10, N₂ ≤ 35, N₁ ≤ 62`):**
   If `‖b₀‖₂² ≤ 3.98 d^{1/2}` (or `3.98 d^{2/3}` for `k = 3`), `B[0]` is returned immediately.
   Otherwise, `G[0..9]` and `state` die (`11` words freed!) and a statically unrolled
   two-side zigzag enumeration (zero `ISqrt64` calls inside the loops!) searches the
   Hermite ball `R_lim = 1.43 d^{1/2} > √2 d^{1/2}` inside coupled 4-vertex log-polytope
   convexity node bounds `N₃ ≤ 10, N₂ ≤ 35, N₁ ≤ 62`.

---

## 1. Fixed-Point Primitives and Unrolled Helpers (`int64`)

Every variable is a signed 64-bit two's-complement integer (`[-2⁶³, 2⁶³ - 1]`), except the
4-entry best-coordinate tuple `best_x[0..3]` (`4 × int16 = 64` bits = `1` word) in
enumeration. Shifts `<<`, `>>` are mathematical two's-complement shifts; `/` is integer
division toward zero. Constants: `Q_SH = 23`, `MU_SH = 28`, `MASK30 = (1 << 30) - 1`,
`C4_Q14 = [23430, 27863, 33134, 39403]` (`⌈1.43 · 2^{r/4} · 2¹⁴⌉`),
`C3_Q14 = [24576, 30964, 39012]` (`⌈1.50 · 2^{r/3} · 2¹⁴⌉`).

```
Primitive CDivRound(num, den):            # den > 0; |num| + den/2 < 2^63; <= 7 steps
    if num >= 0: return (num + (den >> 1)) / den
    else:        return -((-num + (den >> 1)) / den)

Primitive SplitMulQ28(mu, S):             # |mu| <= 0.503*2^28, |S| < 2^62; trunc err <= 1; 7 steps
    S_hi <- S >> 30; S_lo <- S & MASK30   # Exact identity: S == (S_hi << 30) + S_lo
    return ((mu * S_hi) << 2) + ((mu * S_lo) >> 28)

Primitive FracQ28_Raw(S, R):              # R = G[0][0] in [5, D1] (< 2^36), |S| <= 0.503*R; <= 11 steps
    if R < (1 << 35): return CDivRound(S << 28, R)
    else:             return CDivRound(S << 27, R >> 1)

Primitive FracQ28_Scaled(S, R):           # R = R_i in [10^5, D1<<23] (< 2^59), |S| <= 0.503*R; <= 15 steps
    if R < (1 << 35):      return CDivRound(S << 28, R)
    else if R < (1 << 43): return CDivRound(S << 20, R >> 8)
    else if R < (1 << 51): return CDivRound(S << 12, R >> 16)
    else:                  return CDivRound(S << 4,  R >> 24)

Primitive Norm16(R):                      # R >= 2^15; returns (m, e) with m = R>>e in [2^15, 2^16); 26 steps
    e <- 0; t <- R
    if t >= (1 << 47): t <- t >> 32; e <- e + 32
    if t >= (1 << 31): t <- t >> 16; e <- e + 16
    if t >= (1 << 23): t <- t >> 8;  e <- e + 8
    if t >= (1 << 19): t <- t >> 4;  e <- e + 4
    if t >= (1 << 17): t <- t >> 2;  e <- e + 2
    if t >= (1 << 16): t <- t >> 1;  e <- e + 1
    return (t, e)

Primitive EnumScaleShift(R_lim):          # R_lim >= 2^23; returns es >= 0 with R_lim>>es in [2^23, 2^24); 26 steps
    e <- 0; t <- R_lim
    if t >= (1 << 55): t <- t >> 32; e <- e + 32
    if t >= (1 << 39): t <- t >> 16; e <- e + 16
    if t >= (1 << 31): t <- t >> 8;  e <- e + 8
    if t >= (1 << 27): t <- t >> 4;  e <- e + 4
    if t >= (1 << 25): t <- t >> 2;  e <- e + 2
    if t >= (1 << 24): t <- t >> 1;  e <- e + 1
    return e

Primitive ISqrt64(n):                     # Exact floor(sqrt(n)) for 0 <= n < 2^62; <= 71 steps
    if n == 0: return 0
    b <- bit_length_6step(n); x <- 1 << ((b >> 1) + 1)
    repeat 6 times: nx <- (x + n / x) >> 1; if nx >= x: break; x <- nx
    if x * x > n: x <- x - 1
    return x

Primitive ICbrt64(n):                     # Exact floor(cbrt(n)) for 0 <= n < 2^62 (k=3 only); <= 75 steps
    if n == 0: return 0
    b <- bit_length_6step(n); x <- 1 << ((b + 2) / 3)
    repeat 8 times: nx <- (2 * x + n / (x * x)) / 3; if nx >= x: break; x <- nx
    if x * x * x > n: x <- x - 1
    return x
```

All inner loops over `0..k-1` are statically unrolled. Because `G` is stored solely as its
`10`-word symmetric lower triangle `G[0..9]`, mirror writes `G[t][j] <- G[j][t]` are
zero-cost aliases:

```
Helper ShearCol(j, i, q):                 # Unrolled pure bilinear (ZERO big_q branch!); 19 steps (k=4)
    B[j][r] <- B[j][r] - q * B[i][r]      for r = 0 .. k-1               # 8 steps
    G[j][j] <- G[j][j] - q * (2 * G[j][i] - q * G[i][i])                 # 5 steps
    G[j][t] <- G[j][t] - q * G[i][t]      for t in {0..k-1} \ {j}        # 6 steps (lower triangle alias)

Helper SwapCols(a, b):                    # Unrolled direct swap in B and G; 21 steps (k=4)
    swap(B[a][r], B[b][r])                for r = 0 .. k-1               # 12 steps
    swap(G[a][a], G[b][b])                                               # 3 steps
    swap(G[a][t], G[b][t])                for t in {0..k-1} \ {a, b}     # 6 steps

Helper ReduceQ1(j):                       # Exact integer q1 if G[1][1] < 2^22, else Q23/Q28; <= 44 steps
    if G[1][1] < (1 << 22):
        D10 <- G[1][1] * G[0][0] - G[1][0] * G[1][0]    # < 2^45 << 2^63 (exact!)
        N1  <- G[j][1] * G[0][0] - G[1][0] * G[j][0]    # < 2^55 << 2^63 (exact!)
        if |N1| > (D10 >> 1):
            q <- CDivRound(N1, D10); ShearCol(j, 1, q); return true
        return false
    else:
        S1 <- (G[j][1] << 23) - SplitMulQ28(mu10, G[j][0] << 23)
        if |S1| > (R1 >> 1) + (R1 >> 10):
            q <- CDivRound(S1, R1); ShearCol(j, 1, q); return true
        return false
```

---

## 2. Complete Algorithm `LowDeltaEnumL2_G2(B_in, k)`

**Input (read-only):** Dimension `k ∈ {1, 2, 3, 4}` and eligible full-rank integer basis
`B_in ∈ ℤ^{k×k}` with `|B_in[c][r]| ≤ 131,071`.
**Output:** Nonzero lattice vector `v ∈ L = B_in · ℤ^k` with `‖v‖₂ ≤ 2 · |det B_in|^{1/k}`.

```
Algorithm LowDeltaEnumL2_G2(B_in, k):
    if k == 1: return [B_in[0][0]]        # ||v||_2 = d <= 2 * d

    # --- Phase 1: Initialization (unrolled for active k in {2, 3, 4}) ---
    Copy B_in into B[0..k-1][0..k-1]
    Compute symmetric lower-triangle Gram matrix G[i][j] = <B[i], B[j]> for 0 <= j <= i < k
    for i = 0 .. k-1 (unrolled):
        if G[i][i] <= 4: return B[i]      # Early stop: ||B[i]||_2 <= 2 <= 2 * d^(1/k)
    state <- 1

    # --- Phase 2: Low-delta Lazy-GS L^2 Loop (delta = (1/2, 3/8, 9/32)) ---
    while true:
        if state == 1:
            if |G[1][0]| > (G[0][0] >> 1):
                q <- CDivRound(G[1][0], G[0][0]); ShearCol(1, 0, q)
                if G[1][1] <= 4: return B[1]
            if (G[1][1] << 1) < G[0][0]:                # Exact delta_1 = 1/2 Lovasz test
                SwapCols(0, 1); state <- 1
            else:
                if k == 2: return B[0]                  # ||B[0]||_2 <= c1^(-1/4) d^(1/2) = 1.42 d^(1/2) < 2 d^(1/2)
                mu10 <- FracQ28_Raw(G[1][0], G[0][0])
                R1 <- (G[1][1] << 23) - SplitMulQ28(mu10, G[1][0] << 23)
                state <- 2

        else if state == -1:                            # From j=2 swap: b_1 reduced, mu10 & R1 live
            if (G[1][1] << 1) < G[0][0]:
                SwapCols(0, 1); state <- 1
            else:
                state <- 2

        else if state == 2:
            changed <- ReduceQ1(2)
            if |G[2][0]| > (G[0][0] >> 1):
                q <- CDivRound(G[2][0], G[0][0]); changed <- true; ShearCol(2, 0, q)
            if changed and G[2][2] <= 4: return B[2]
            mu20 <- FracQ28_Raw(G[2][0], G[0][0])
            proj2 <- (G[2][2] << 23) - SplitMulQ28(mu20, G[2][0] << 23)
            if proj2 < (R1 >> 2) + (R1 >> 3):           # delta_2 = 3/8 Lovasz test (zero shift overflow!)
                SwapCols(1, 2); mu10 <- mu20; R1 <- proj2; state <- -1
            else:
                S1 <- (G[2][1] << 23) - SplitMulQ28(mu10, G[2][0] << 23)
                mu21 <- FracQ28_Scaled(S1, R1)
                R2 <- proj2 - SplitMulQ28(mu21, S1)
                if k == 3: break                        # Advance to Phase 3 (k=3 quick exit or 3D enum)
                state <- 3

        else if state == -2:                            # From j=3 swap: b_2 reduced, mu20, mu21, R2 live
            proj2 <- (G[2][2] << 23) - SplitMulQ28(mu20, G[2][0] << 23)
            if proj2 < (R1 >> 2) + (R1 >> 3):
                SwapCols(1, 2); mu10 <- mu20; R1 <- proj2; state <- -1
            else:
                state <- 3

        else:                                           # state == 3 (k == 4 only)
            big_q2 <- ((G[3][3] << 5) > R2)             # ||b_3||_2 / sqrt(r_2) > 512 => <= 8 times globally!
            S1 <- (G[3][1] << 23) - SplitMulQ28(mu10, G[3][0] << 23)
            S2 <- (G[3][2] << 23) - SplitMulQ28(mu20, G[3][0] << 23) - SplitMulQ28(mu21, S1)
            changed <- false
            if |S2| > (R2 >> 1) + (R2 >> 10):
                q <- CDivRound(S2, R2); changed <- true
                ShearCol(3, 2, q)
            if ReduceQ1(3): changed <- true
            if |G[3][0]| > (G[0][0] >> 1):
                q <- CDivRound(G[3][0], G[0][0]); changed <- true; ShearCol(3, 0, q)
            if changed and G[3][3] <= 4: return B[3]
            if big_q2:                                  # Single cleanup pass (guaranteed |q2_p2| <= 2)
                S1 <- (G[3][1] << 23) - SplitMulQ28(mu10, G[3][0] << 23)
                S2 <- (G[3][2] << 23) - SplitMulQ28(mu20, G[3][0] << 23) - SplitMulQ28(mu21, S1)
                if |S2| > (R2 >> 1) + (R2 >> 10):
                    q <- CDivRound(S2, R2); ShearCol(3, 2, q)
                    ReduceQ1(3)
                    if |G[3][0]| > (G[0][0] >> 1):
                        q <- CDivRound(G[3][0], G[0][0]); ShearCol(3, 0, q)
                    if G[3][3] <= 4: return B[3]
            # Fresh S1 from exact post-reduction G[3][0], G[3][1] (zero stale-S1 drift!):
            S1 <- (G[3][1] << 23) - SplitMulQ28(mu10, G[3][0] << 23)
            mu30 <- FracQ28_Raw(G[3][0], G[0][0])
            mu31 <- FracQ28_Scaled(S1, R1)
            proj3 <- (G[3][3] << 23) - SplitMulQ28(mu30, G[3][0] << 23) - SplitMulQ28(mu31, S1)
            if proj3 < (R2 >> 2) + (R2 >> 5):           # delta_3 = 9/32 Lovasz test (zero shift overflow!)
                SwapCols(2, 3); mu20 <- mu30; mu21 <- mu31; R2 <- proj3; state <- -2
            else:
                break                                   # Advance to Phase 3 (k=4 quick exit or 4D enum)

    # --- Phase 3: Pure-Int64 Two-Side Zigzag Hermite-Ball Enumeration (G[0..9], state now DEAD!) ---
    R0 <- G[0][0] << 23; best_n <- G[0][0]
    if k == 3:
        (m0, e0) <- Norm16(R0); (m1, e1) <- Norm16(R1); (m2, e2) <- Norm16(R2)
        E <- e0 + e1 + e2; qE <- E / 3; remE <- E - 3 * qE      # E >= 0 always!
        g3 <- ICbrt64(((m0 * m1) * m2) << 12)
        R_lim <- ((g3 * C3_Q14[remE]) >> 18) << qE              # 1.50 * d^(2/3) * 2^23
        if (R0 >> 8) * 150 <= (R_lim >> 8) * 398: return B[0]   # ||B[0]||_2^2 <= 3.98 d^(2/3)
        es <- EnumScaleShift(R_lim)
        RL <- R_lim >> es; r1e <- R1 >> es; r2e <- R2 >> es
        m10 <- mu10 >> 14; m20 <- mu20 >> 14; m21 <- mu21 >> 14 # Q14
        best_x[0..2] <- (1, 0, 0)
        x2 <- 0
        while (rem2 <- RL - r2e * x2 * x2) >= 0:
            c1 <- x2 * m21
            # Positive x1 side: x1 = -((c1 + 8192) >> 14), +1, +2, ...; then negative side: x1_0 - 1, -2, ...
            Unrolled two-side x1 zigzag while rem2 - ((r1e * ((x1<<14)+c1)^2) >> 28) >= 0:
                if x2 != 0 or x1 != 0:
                    x0 <- -((x2 * m20 + x1 * m10 + 8192) >> 14)
                    nv <- sum_{r=0..2} (x0*B[0][r] + x1*B[1][r] + x2*B[2][r])^2
                    if 0 < nv < best_n: best_n <- nv; best_x[0..2] <- (x0, x1, x2)
            x2 <- x2 + 1
        return [best_x[0]*B[0][r] + best_x[1]*B[1][r] + best_x[2]*B[2][r] for r = 0..2]

    # k == 4: finish mu32, R3 from still-live G[3][*], S1, proj3, then G[0..9] & state die!
    S2 <- (G[3][2] << 23) - SplitMulQ28(mu20, G[3][0] << 23) - SplitMulQ28(mu21, S1)
    mu32 <- FracQ28_Scaled(S2, R2)
    R3 <- proj3 - SplitMulQ28(mu32, S2)
    (m0, e0) <- Norm16(R0); (m1, e1) <- Norm16(R1); (m2, e2) <- Norm16(R2); (m3, e3) <- Norm16(R3)
    E <- e0 + e1 + e2 + e3; qE <- E >> 2; remE <- E & 3         # E >= 0 always!
    s01 <- ISqrt64((m0 * m1) << 28); s23 <- ISqrt64((m2 * m3) << 28)
    g4 <- ISqrt64(s01 * s23)
    R_lim <- ((g4 * C4_Q14[remE]) >> 28) << qE                  # 1.43 * d^(1/2) * 2^23 > sqrt(2)*d^(1/2)*2^23
    if (R0 >> 8) * 143 <= (R_lim >> 8) * 398: return B[0]       # ||B[0]||_2^2 <= 3.98 d^(1/2) < 4 d^(1/2)

    es <- EnumScaleShift(R_lim)
    RL <- R_lim >> es; r1e <- R1 >> es; r2e <- R2 >> es; r3e <- R3 >> es
    m10 <- mu10 >> 14; m20 <- mu20 >> 14; m21 <- mu21 >> 14
    m30 <- mu30 >> 14; m31 <- mu31 >> 14; m32 <- mu32 >> 14     # All 6 in Q14
    best_x[0..3] <- (1, 0, 0, 0)                                # 4 x int16 (1 word)
    x3 <- 0
    while (rem3 <- RL - r3e * x3 * x3) >= 0:                    # N3 <= 10 (half-symmetry x3 >= 0)
        # Unrolled two-side x2 zigzag (side +: x2_0, +1, ...; side -: x2_0 - 1, -2, ...; zero side flag!):
        for each of the 2 unrolled x2 directions (x2_0 <- -((x3*m32 + 8192) >> 14); +1 then -1):
            while (rem2 <- rem3 - ((r2e * ((x2 << 14) + x3 * m32)^2) >> 28)) >= 0:   # N2 <= 35 total
                c1 <- x3 * m31 + x2 * m21
                # Unrolled two-side x1 zigzag (+1 then -1; zero ISqrt64 inside loops!):
                for each of the 2 unrolled x1 directions (x1_0 <- -((c1 + 8192) >> 14); +1 then -1):
                    while rem2 - ((r1e * ((x1 << 14) + c1)^2) >> 28) >= 0:           # N1 <= 62 total
                        if x3 != 0 or x2 != 0 or x1 != 0:
                            x0 <- -((x3 * m30 + x2 * m20 + x1 * m10 + 8192) >> 14)
                            nv <- sum_{r=0..3} (x0*B[0][r] + x1*B[1][r] + x2*B[2][r] + x3*B[3][r])^2
                            if 0 < nv < best_n: best_n <- nv; best_x[0..3] <- (x0, x1, x2, x3)
        x3 <- x3 + 1
    return [best_x[0]*B[0][r] + best_x[1]*B[1][r] + best_x[2]*B[2][r] + best_x[3]*B[3][r] for r = 0..3]
```

---

## 3. Correctness, Precision, Overflow Safety, Pass-2 Bound, and `γ = 2` Guarantee

Fix any eligible basis `B_in ∈ ℤ^{k×k}` with `1 ≤ k ≤ p ≤ 4`, `det(B_in) ≠ 0`, and
`|B_in[c][r]| ≤ M = 131,071`. Let `d = |det B_in| ≥ 1`, `D₁ = 4 M² = 68,718,428,164 < 2³⁶`.
The algorithm is purely deterministic (success probability `1 ≥ 99/100`) and covers cutoff `2`.

### 3.1 Lattice Membership and Nonzeroness
Every `ShearCol` and `SwapCols` is unimodular (`det = ±1`), keeping `B` a full-rank integer
basis of `L = B_in · ℤ^k`. Every early/normal L² exit returns a basis column `B[i] ≠ 0`. In
Phase 3, `best_x` is initialized to `(1, 0, ..., 0)` (returning `B[0] ≠ 0`) and updated only
when `nv > 0`, guaranteeing a nonzero integer combination `v ∈ L`.

### 3.2 Precision (`η = 0.5020`), Negative-`proj` Cascade, Zero Overflow, and Deterministic Pass-2 Bound (`≤ 8`)
While no early stop has occurred, every column satisfies `G[i][i] ≥ 5`. With `η = 0.5020`
(`η² = 0.252004 < 0.2521`), `δ = (1/2, 3/8, 9/32)`, and Lovász margin `2⁻¹²`:
- `c₁ = 1/2 - 0.2521 = 0.2479`, `c₂ = 3/8 - 0.2521 - 2⁻¹² = 0.122655859375`,
  `c₃ = 9/32 - 0.2521 - 2⁻¹² = 0.028905859375`.
- **True floors from `G[i][i] ≥ 5`:**
  - `r₀ ≥ 5`, `r₁ ≥ (c₁ / 0.5) · 5 = 2.479` (`R₁ ≥ 2.079 × 10⁷ > 2²⁴·³`),
  - `r₂ ≥ (c₂ / (c₂ + η² + η² / c₁)) · 5 = 0.4407` (`R₂ ≥ 3.696 × 10⁶ > 2²¹·⁸`),
  - `r₃ ≥ c₃ r₂ ≥ 0.01274` (`R₃ ≥ 106,854 > 2¹⁶·⁷ > 2¹⁵` — strictly valid for `Norm16`!).
- **Norm & ratio bounds:** `B_max = √(1 + 3 η²) · 2 M = 347,405`, `C₁ = √(1 + η²/c₁) = 1.4202`,
  `C₂ = √(1 + η²(1/c₂ + 1/(c₁ c₂))) = 3.3684`, `‖b₃'‖₂ ≤ (1 + η + C₂) B_max = 1.692 × 10⁶`,
  `‖b₃''‖₂ ≤ (1 + C₁) ‖b₃'‖₂ + η B_max = 4.270 × 10⁶`.
- **Primitive errors & fresh `S1` non-accumulation:**
  - `FracQ28_Raw`: `|err| ≤ e_raw = 0.5 · 2⁻²⁸ + 0.503 · 2⁻³⁵ = 1.877 × 10⁻⁹`.
  - `FracQ28_Scaled`: because `s ∈ {0, 8, 16, 24}`, numerator `S << (28 - s)` has zero
    truncation error and denominator `R >> s ≥ 2²⁷` has rel. error `< 2⁻²⁷`, giving
    `|err| ≤ e_sc = 0.5 · 2⁻²⁸ + 0.503 · 2⁻²⁷ = 5.610 × 10⁻⁹`.
  - Because `S1` is recomputed **fresh** from exact post-reduction `G[3][0], G[3][1]` before
    `mu30, mu31, proj3`, errors never accumulate across `state == -2` swaps:
    - `|R1 - r₁| / r₁ ≤ 5.19 × 10⁻⁸`, `|mu21/2²⁸ - μ₂₁| ≤ 8.36 × 10⁻⁸`,
    - `|R2 - r₂| / r₂ ≤ 1.07 × 10⁻⁶` (and identically for `|proj3 - proj3_ex| / r₂`),
    - At Phase 3 `k = 4` entry (`|μ₃₀|, |μ₃₁|, |μ₃₂| ≤ 0.5020`, `r₃ ≥ c₃ r₂`),
      `|mu32/2²⁸ - μ₃₂| ≤ 1.61 × 10⁻⁶` and `|R3 - r₃| / r₃ ≤ 9.26 × 10⁻⁵` (contributing
      only `2.32 × 10⁻⁵` to `R_lim`, leaving `R_lim ≥ 1.429 d^{1/2} · 2²³ > √2 d^{1/2} · 2²³`).
  - Lovász boundary errors (including `≤ 2 / R_min` truncation in `(R>>2)+(R>>3)` and
    `(R>>2)+(R>>5)`): `j = 2`: `1.68 × 10⁻⁷ ≪ 2⁻¹²`; `j = 3`: `1.92 × 10⁻⁶ ≪ 2⁻¹²`.
- **Positive-denominator negative-`proj` cascade:** If tiny `det(B)` makes `proj3 ≤ 0`,
  then `proj3_exact ≤ 1.68 × 10⁻⁷ r₁` (since `proj3` subtracts only `r₀, r₁` terms), so
  `proj3 < (R2 >> 2) + (R2 >> 5)` immediately swaps `(2, 3)` → `state == -2`, where
  `proj2_exact = proj3_exact + μ₃₁² r₁ ≤ 0.252101 r₁ < (3/8 - 2⁻¹²) r₁` forces swap
  `(1, 2)` → `state == -1` (discarding non-positive `R2`). Likewise `proj2 ≤ 0` implies
  `proj2_exact ≤ 2.48 × 10⁻⁸ r₀`, so `G[1][1] ≤ 0.252101 r₀ < 0.5 r₀` forces swap
  `(0, 1)` → `state == 1` (discarding non-positive `R1`). Thus every `CDivRound`/`FracQ28`
  call strictly receives `den > 0`.
- **Zero `big_q` fallback & zero `int64` overflow everywhere:**
  - **Exact `√rᵢ` cancellation in `ShearCol`:** `|q₂| · ‖b₂‖₂ ≤ (C₂ + η) B_max = 1.345 × 10⁶ ⇒ q₂² G[2][2] < 2⁴⁰·⁸`,
    `|q₁| · ‖b₁‖₂ ≤ C₁ ‖b₃'‖₂ + η B_max = 2.578 × 10⁶ ⇒ q₁² G[1][1] < 2⁴²·⁶`,
    `|q₀| · ‖b₀‖₂ ≤ ‖b₃''‖₂ + η · 2 M = 4.402 × 10⁶ ⇒ q₀² G[0][0] < 2⁴⁴·² ≪ 2⁶³`,
    and `|2 q₀ G[3][0]''| < 2⁴⁵·² ≪ 2⁶³`! **Zero `big_q` fallback is ever needed.**
  - **`G[j][t] << 23` & `SplitMulQ28`:** Peak `|G[3][0]'| ≤ 1.692 × 10⁶ · 262,142 = 4.436 × 10¹¹ < 2³⁸·⁷ ⇒ |G[3][0]' << 23| < 2⁶¹·⁷ < 2⁶³`;
    `|mu · S_hi| << 2` `< 2⁶⁰·⁷ ≪ 2⁶³`, `|mu · S_lo| < 2⁵⁷·¹ ≪ 2⁶³`.
  - **`ReduceQ1` exact branch (`G[1][1] < 2²²`):** Since `G[0][0] ≤ 2 G[1][1] < 2²³`,
    `D₁₀ < 2⁴⁵` and `|N₁| ≤ 1.692 × 10⁶ · 2¹¹ · 2²³ + 2²²·⁰¹ · 1.692 × 10⁶ · 2¹¹·⁵ < 2⁵⁵·⁶ ≪ 2⁶³`.
- **Deterministic Pass-2 bound (`≤ 8` globally — zero heuristic constant!):**
  - **`q₀` is exact integer** (`|μ_{j,0}| ≤ 0.5`).
  - **`q₁` needs ZERO Pass-2:** If `G[1][1] < 2²²`, `ReduceQ1` computes exact integer `q₁`
    (`|μ_{j,1}| ≤ 0.5`); if `G[1][1] ≥ 2²²`, then `r₁ ≥ 0.4958 · 2²² = 2.080 × 10⁶`,
    `|R1 - r₁|/r₁ ≤ 3.86 × 10⁻⁹`, and `|q₁| ≤ 1,173`, so single-pass `|S₁'/R₁ - μ₃₁| ≤ 9.0 × 10⁻⁶`
    (`|μ₃₁| ≤ 0.50099 < 0.5020`).
  - **Norm-ratio Pass-2 (`(G[3][3] << 5) > R2`) occurs at most `8` times globally:**
    - Because `R2 = r₂ · 2²³` (`|R2 - r₂·2²³| / (r₂·2²³) ≤ 1.07 × 10⁻⁶`), `(G[3][3] << 5) ≤ R2`
      implies `‖b₃‖₂ / √r₂ ≤ U = 512.001`. This **simultaneously** bounds all three
      unreduced projections entering `S2`: `|s₂|/r₂ ≤ U`, `|s₁|/r₂ ≤ U / √c₂`, and
      `|G[3][0]|/r₂ ≤ U / √(c₁ c₂)`, giving total error
      `|S₂/R₂ - μ₃₂| ≤ 1.311 × 10⁻⁴ + 5.454 × 10⁻⁴ = 6.765 × 10⁻⁴` even when `q₂ = 0` and
      `S1` is unreduced! Hence whenever `big_q2 == false`, single-pass achieves
      `|μ₃₂| ≤ 0.5 + 2⁻¹⁰ + 6.765 × 10⁻⁴ = 0.50166 < 0.5020` unconditionally.
    - Conversely, on any **non-initial** `state == 3` visit, `b₃` is the column `b₂_old`
      placed at index `3` by the previous `j = 3` swap (`‖b₃‖₂ ≤ C₂ √r₂_old`), never
      modified during intervening `j ∈ {1, 2}` steps. Meanwhile `r₂` starts at
      `r₂_new = proj₃ = (d₃_after / d₃_before) r₂_old` and can only **increase** on `j = 2`
      swaps (since `d₃` is invariant and `d₂` shrinks) and stays unchanged on `j = 1` swaps.
      Thus at `state == 3` entry, `‖b₃‖₂ / √r₂ ≤ C₂ √(d₃_before / d₃_after)`. Hence
      `(G[3][3] << 5) > R2` (`‖b₃‖₂ / √r₂ > 511.999`) **deterministically forces**
      `d₃_after / d₃_before ≤ (C₂ / 511.999)² = 4.328 × 10⁻⁵` (`> 14.496` bits drop in `d₃`).
      Because `1 ≤ d₃ ≤ D₁³ < 2¹⁰⁸`, at most `⌊108 / 14.496⌋ = 7` non-initial visits
      (`+ 1` initial = **`≤ 8` total**) can ever set `big_q2 = true`!
    - On each such visit, Pass-1 reduces `|μ₃₂'| ≤ 0.5 + 523,335 · (6.765 × 10⁻⁴ / 512) + 0.001 = 1.20`
      and reduces `|μ₃₁'| ≤ 0.501`, `|μ₃₀'| ≤ 0.500` (`|S1'| ≤ 0.502 R1`, `|G[3][0]'| ≤ 0.502 r₀`),
      so the single Pass-2 cleanup has `|S₂'/R₂ - μ₃₂'| ≤ 2.35 × 10⁻⁶` (`|q₂_p2| ≤ 2`) and
      unconditionally yields `|μ₃₂| ≤ 0.5 + 2⁻¹⁰ + 2.35 × 10⁻⁶ = 0.50098 < 0.5020`.

### 3.3 Proof of `‖v‖₂ ≤ 2 · d^{1/k}` on Every Exit Path & Coupled 4-Vertex Enum Bounds (`N₃ ≤ 10, N₂ ≤ 35, N₁ ≤ 62`)
- **`k = 1`, early stops (`G[i][i] ≤ 4`), `k = 2` (`c₁^{-1/4} = 1.42 < 2`), and Phase 3 quick exits (`‖b₀‖₂² ≤ 3.98 d^{2/k}`):** all strictly satisfy `‖v‖₂ ≤ 2 · d^{1/k}`.
- **Phase 3 enumeration (`k = 4`, entering only when `r₀ > 3.98 d^{1/2}`):**
  By Hermite's constant `γ₄ = √2`, `L` contains a nonzero vector `v*` with
  `‖v*‖₂² ≤ √2 d^{1/2} < 1.4143 d^{1/2}`. Since `R_lim ≥ 1.429 d^{1/2} · 2²³` and
  `r₀ > 3.98 d^{1/2} > 2.78 R_lim`, `v*` must have `(x₁*, x₂*, x₃*) ≠ (0, 0, 0)` (by
  symmetry `x₃* ≥ 0`), and its `(x₁*, x₂*, x₃*)` is visited by the two-side zigzag loops.
  For fixed `(x₁*, x₂*, x₃*) ≠ (0, 0, 0)`, `x₀ = round(-c₀)` minimizes `‖v‖₂²` over
  `x₀ ∈ ℤ`. Because `|x₃| + |x₂| + |x₁| ≤ 27`, Q14 rounding error is
  `ε₀ ≤ 27 · 2⁻¹⁴ = 1.65 × 10⁻³`, and `r₀ ≤ 19.71 d^{1/2}` gives worst-case shift
  `2 ε₀ r₀ ≤ 0.065 d^{1/2}`, guaranteeing `best_n ≤ 1.48 d^{1/2} ≪ 4 d^{1/2} ⇒ ‖v‖₂ < 1.22 d^{1/4} < 2 d^{1/4}`!
  (Identically for `k = 3` with `γ₃ = 2^{1/3} ≈ 1.26 < 1.50`.)
- **Coupled 4-vertex log-polytope convexity proof (`k = 4`, `α = 1.43`, `uᵢ = rᵢ / R_lim`):**
  On entry, `xᵢ = log uᵢ` lies in the compact 3D simplex polytope `P` defined by
  `u₀ ≥ u₀_min = 3.98 / α = 2.7832`, `u₁ ≥ c₁ u₀`, `u₂ ≥ c₂ u₁`, `u₃ ≥ c₃ u₂`, and
  `u₀ u₁ u₂ u₃ = α⁻⁴`. By monotone/concave integral comparison on the half-ellipsoid
  `x₃ ≥ 0`, the node counts satisfy:
  - `N₃(u) ≤ 1 + u₃^{-1/2}`,
  - `N₂(u) ≤ N₃(u) + 2 u₂^{-1/2} + (π/2)(u₂ u₃)^{-1/2}`,
  - `N₁(u) ≤ N₂(u) + π(u₁ u₂)^{-1/2} + (2π/3)(u₁ u₂ u₃)^{-1/2} + 2 u₁^{-1/2} + (π/2)(u₁ u₃)^{-1/2}`.
  Every term is a positive multiple of `exp(-∑ aᵢ xᵢ)`, which is **convex** in
  `(x₀, x₁, x₂, x₃)`. Hence each bound attains its global maximum over `P` at one of the
  `4` extreme vertices (setting 3 of the 4 inequalities tight):
  - **V0** (`u = (13.784, 3.417, 0.4191, 0.01211)`): `N₃ ≤ 10.09, N₂ ≤ 35.22, N₁ ≤ 62.55`,
  - **V1** (`u = (2.783, 5.824, 0.7144, 0.02065)`): `N₃ ≤ 7.96, N₂ ≤ 23.26, N₁ ≤ 37.30`,
  - **V2** (`u = (2.783, 0.690, 2.0756, 0.06000)`): `N₃ ≤ 5.08, N₂ ≤ 10.92, N₁ ≤ 30.82`,
  - **V3** (`u = (2.783, 0.690, 0.0846, 1.47154)`): `N₃ ≤ 1.82, N₂ ≤ 13.15, N₁ ≤ 37.26`.
  Taking integer floors across all 4 vertices yields **`N₃ ≤ 10, N₂ ≤ 35, N₁ ≤ 62`**
  (and vertex maxima prove `u₁ ≤ 5.83, u₂ ≤ 2.08, u₃ ≤ 1.48`, keeping `rᵢ_e · dᵢ² < 2⁵⁸·⁶ ≪ 2⁶³`
  even on the first failing zigzag boundary step!).

---

## 4. Worst-Case Swap Bounds (`T₁ ≤ 33, T₂ ≤ 48, T₃ ≤ 58`)

With `D₁ = 4 M²`, `D₂ = D₁²`, `D₃ = D₁³`, and `G[i][i] ≥ 5`:
1. **`f₁ = 5`:** Holds both before and after every `j = 1` swap (`δ₁ = 1/2`):
   `D₁ · (1/2)³⁴ = 4.00 < 5 = f₁ ⇒` **`T₁ ≤ 33`**.
2. **`f₂ = ⌈0.7479 · 25⌉ = 19`:** Holds before every `j = 2` swap (`δ₂^{\text{eff}} = 1537/4096`):
   `D₂ · (1537/4096)⁴⁸ = 17.43 < 19 = f₂ ⇒` **`T₂ ≤ 48`**.
3. **`f₃ = ⌈0.0974 · 125⌉ = 13`:** Set `uᵢ = rᵢ / 5`. Before any `j = 3` swap, `u₀ ≥ 1`,
   `u₀ u₁ ≥ 0.7479`, `u₁ ≥ c₁ u₀`, and `u₂ ≥ max(c₂ u₁, 1 - 0.2521(u₀ + u₁))`. Split at
   `u₀ + u₁ = 3.45`:
   - If `u₀ + u₁ ≤ 3.45`: `u₂ ≥ 1 - 0.2521 · 3.45 = 0.13025 ⇒ u₀ u₁ u₂ ≥ 0.7479 · 0.13025 = 0.09741`.
   - If `u₀ + u₁ > 3.45`: with `u₀^* = 3.45 / (1 + c₁) = 2.7646`, for `u₀ ≥ u₀^*`,
     `u₀ u₁ u₂ ≥ c₂ c₁² (u₀^*)³ = 0.1593`; for `1 ≤ u₀ < u₀^*`, `c₂ u₀ (3.45 - u₀)²`
     is minimized on `[1, 2.7646]` at `u₀ = 2.7646` (`0.1593`, vs. `0.736` at `u₀ = 1`).
   Thus `d₃ ≥ ⌈0.09741 · 125⌉ = 13` holds before every `j = 3` swap. Contraction `1153/4096`:
   `D₃ · (1153/4096)⁵⁸ = 3.81 < 13 = f₃ ⇒` **`T₃ ≤ 58`** (`139` swaps total, `V_tot ≤ 248`).

*(Exact state visits with `T₁ ≤ 33, T₂ ≤ 48, T₃ ≤ 58`: `+1 ≤ 34`, `-1 ≤ 48`, `+2 ≤ 49`, `-2 ≤ 58`, `+3 ≤ 59`; `V_tot ≤ 248`, `139` swaps.)*

---

## 5. Worst-Case Work Bound: `W = 36,500` Steps

Every elementary word-sized operation (`add, sub, mul, div, shl, shr, and, abs, cmp, br, mov`)
— including separate `cmp` and `br` steps, loop back-edges, skip-else branches, all `≤ 8`
Pass-2 cleanups, `ISqrt64 = 71`, full `63`-step `x₁` leaf evaluation + `11`-step `best_x`
update budgeted conservatively on **every** passing `x₁` leaf, all failing zigzag boundary
checks, and `40`-step output build & return — is counted explicitly (`k = 4`, strictly
worst case over `k ∈ {1, 2, 3, 4}`):

| Component | Exact Separate-`cmp`/`br` Worst-Case Formula (`k = 4`, `T = (33, 48, 58)`) | Steps |
| :--- | :--- | ---: |
| Initialization | `16` loads + `10 × 7` dots + `8` early checks + `state` + `k`-disp | `101` |
| `j = 1` (`+1, -1`, swaps, adv) | `34 × 35` (`+1`) `+ 48 × 4` (`-1`) `+ 33 × 22` (swaps) `+ 34 × 24` (adv GS) | `2,924` |
| `j = 2` (`+2, -2`, swaps, adv) | `49 × 106` (`+2`) `+ 58 × 16` (`-2`) `+ 48 × 24` (swaps) `+ 49 × 36` (adv GS) | `9,038` |
| `j = 3` (`+3`, swaps, Pass-2) | `59 × 207` (`+3`, incl. `big_q2`) `+ 58 × 25` (swaps) `+ 8 × 138` (`≤ 8` Pass-2 cleanups) | `14,767` |
| L² dispatch, back-edges, exit | `248 × 8` (`if`/`else if`) `+ 248` (back-edge) `+ 139` (skip-else) `+ 1` (`break`) | `2,372` |
| Phase 3 4D zigzag enum (`10, 35, 62`) | Setup `421` (`mu32, R3, 4×Norm16, 3×ISqrt64(71), R_lim, es, Q14`) `+ x₃` (`10×19+5 = 195`) `+ x₂` (`35×22+20×9 = 950`) `+ x₁` (`62×74 + 70×8 = 5,148`, incl. `best_x` pack on all `62` leaves!) `+ build & return` (`40`) | `6,754` |
| **Exact Worst-Case Total** | **All phases summed (zero heuristic counts, zero omitted branches)** | **`35,956`** |

**`35,956 ≤ W = 36,500`** (`+544` steps cushion, well within `[1, 2⁴⁸]`).

---

## 6. Worst-Case Working-Space Bound: `S = 2,432` Bits (`38` Words)

Beyond the read-only input `(B_in, k)`, live working state never exceeds **`38 × 64 = 2,432` bits**:

| Phase | Simultaneously Live Variables | Words | Bits |
| :--- | :--- | :---: | :---: |
| Phase 2 (L² peak in `state == 3`) | `B[0..3][0..3]` (`16`) `+ G[0..9]` (`10`) `+ mu10, mu20, mu21, R1, R2, state` (`6`) `+` scratch (`6`: `changed, big_q2, D10, N1, t0, t1` in `ReduceQ1`; or `S1/proj3, mu30, mu31, t0, t1, t2` in `proj3` after `changed, big_q2` die) | **`38`** | **`2,432`** |
| Phase 3 setup (`Norm16`/`ISqrt64`) | `B` (`16`) `+ G00` (`1`) `+ R1, R2, R3` (`3`) `+ mu10..mu32` (`6`) `+` setup scratch (`8`; `G[1..9]` & `state` dead) | `34` | `2,176` |
| Phase 3 4D zigzag enum (`k = 4`) | `B` (`16`) `+ m10..m32` (`6`) `+ RL, r1e, r2e, r3e` (`4`) `+ best_n` (`1`) `+ best_x[0..3]` (`4 × int16 = 1`) `+ x3, rem3, x2, rem2, x1, c1` (`6`) `+ t0, t1, t2, t3` (`4`) (statically unrolled two-side zigzag — zero `side` flag, zero `x1_0`/`x2_0` registers!) | **`38`** | **`2,432`** |
| **Global Peak Working Space** | **Maximum across all phases (`k = 3` enum uses `≤ 25` words)** | **`38`** | **`2,432`** |

Peak working space is strictly **`2,432 ≤ S = 2,432` bits**, well within `[1, 2³²]`.

## 7. Certificate Summary

- **Cutoff:** `n = 4` (implies cutoff `2`)
- **Work:** `W = 36,500` elementary word-sized steps (`35,956` exact worst-case)
- **Space:** `S = 2,432` bits (`38 × 64`-bit words peak)
- **Length multiplier:** `γ = 2 / 1` (`2`, global mathematical minimum)
- **Success probability:** `1.0` (`100% ≥ 99%`, deterministic)
