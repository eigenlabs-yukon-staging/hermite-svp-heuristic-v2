# Early-Stopping Potential-Truncated Full-Gram L² Reduction for γ = 4,096 (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 18000, 2880, 4096/1)** for `EarlyStopGramPermL2_4k`, a deterministic, pure single-word signed 64-bit integer lattice reduction algorithm combining **early-stopping potential truncation at `Γ = 4,096 = 2¹²` (`THRESH_SQ = 2²⁴`)** with full-Gram column-permuted Nguyen–Stehlé `L²` reduction under thresholds `δ = (19/32, 3/8, 5/16)`. Whenever any basis column satisfies `‖b_i‖₂² ≤ 2²⁴`, the algorithm terminates immediately and returns `b_i` (guaranteeing `‖b_i‖₂ ≤ 4,096 ≤ 4,096 · |det B|^{1/k}` since `|det B| ≥ 1`); if the loop runs to completion without early exit, `L²` reduction guarantees `‖v‖₂ ≤ 3 · |det B|^{1/k} ≪ 4,096 · |det B|^{1/k}`. Maintaining `‖b_i‖₂² ≥ 2²⁴ + 1` throughout the loop raises the integer prefix-determinant floors to `d₁ ≥ 2²⁴ + 1`, `d₂ ≥ (11/32)(2²⁴ + 1)²`, and `d₃ ≥ (11/32)²(117/1000)(2²⁴ + 1)³`, bounding worst-case swap counts at **`T₁ ≤ 15, T₂ ≤ 19, T₃ ≤ 26`** (`108` outer iterations total) and total worst-case work at **`W = 18,000` steps** within **`S = 2,880` bits (`45` signed 64-bit words, zero bit-packing)**. It uses **zero** 128-bit integers, **zero** floating-point operations, **zero** widening multiplies, and **zero** hardware `CLZ` instructions, covering cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4`, full-rank `B ∈ ℤ^{k×k}`, `|B_ij| < 2¹⁷`) and therefore also cutoff 2.

---

## 1. Key Algorithmic Ideas

1. **Early-stopping potential truncation at `Γ = 2¹² = 4,096` (`THRESH_SQ = 2²⁴ = 16,777,216`):**
   - Checking `G_{ii} ≤ 2²⁴` immediately after computing each diagonal norm at Setup and after every `j = 1, 2, 3` column shear guarantees:
     1. **Immediate correctness on early exit:** `‖b_i‖₂ ≤ 2¹² = 4,096 ≤ 4,096 · |det B|^{1/k}` (since `|det B| ≥ 1`).
     2. **Raised prefix-determinant floors during the loop:** Every column satisfies `G_{ii} ≥ G₂⁺ := 2²⁴ + 1 = 16,777,217` throughout the `while` loop, yielding exact truncated swap counts **`T₁ ≤ 15, T₂ ≤ 19, T₃ ≤ 26`** (`108` outer iterations total) and **`≤ 16` total `L₀` decrements**!
   - Furthermore, `G00 ≥ 2²⁴ + 1` forces `r₀* > 2²⁴`, `r₁* > 2²²`, and `r₂* > 2¹⁹ ≫ 2¹²` throughout the loop, keeping all quotient rounding errors `< 10⁻³` and all quotients `< 512 = 2⁹`, while `2²⁴` is a compile-time immediate constant adding **0 working-space words**.
2. **Full 10-entry exact symmetric Gram matrix `G = B^T B` + 4-word `perm[0..3]`:**
   - Eliminates **100%** of `Dot` and `SelfDot` calls inside the entire reduction loop and final argmin via exact algebraic updates (`G10, G11, G21, G31` on `j = 1`; in-place `G20, G21`, direct `G22`, and `G32` on `j = 2`; in-place `G30, G31`, exact `G32`, and direct `G33` on `j = 3`).
   - Reduces every column swap to a 3-step swap of `perm[i], perm[j]` while keeping peak working space strictly at **`40` persistent + `5` scratch = `45` signed 64-bit words (`2,880` bits)**.

---

## 2. Exact Signed 64-Bit Subroutines

All operations use plain two's-complement **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (`>>` on signed operands is arithmetic right shift; either floor or truncating shift has error `< 1`, preserving all §4.2 bounds). Let `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`, `THRESH_SQ = 2²⁴ = 16,777,216`. Setup, vector kernels, and output copies are unrolled/guarded on `k` (zero loop-counter words):

```
Subroutine BitLen64(x) -> s64:                 # Exact bit length of 1 <= x < 2^36 (<=5 taken branches); <= 17 steps (Setup only)
    n <- 1
    if x >= 2^32: x <- x >> 32; n <- n + 32
    if x >= 2^16: x <- x >> 16; n <- n + 16
    if x >= 2^8:  x <- x >> 8;  n <- n + 8
    if x >= 2^4:  x <- x >> 4;  n <- n + 4
    if x >= 2^2:  x <- x >> 2;  n <- n + 2
    if x >= 2:    n <- n + 1
    return n

Subroutine CoarseBitLen4(x) -> s64:            # L_hi in [BitLen(x), BitLen(x)+3] for 1 <= x < 2^57 (<=3 taken); 11 steps
    n <- 4
    if x >= 2^32: x <- x >> 32; n <- n + 32
    if x >= 2^16: x <- x >> 16; n <- n + 16
    if x >= 2^8:  x <- x >> 8;  n <- n + 8
    if x >= 2^4:  x <- x >> 4;  n <- n + 4
    return n

Subroutine CoarseBitLen5(x) -> s64:            # L_hi in [BitLen(x), BitLen(x)+1] for 1 <= x < 2^57 (<=4 taken); 14 steps
    n <- 2
    if x >= 2^32: x <- x >> 32; n <- n + 32
    if x >= 2^16: x <- x >> 16; n <- n + 16
    if x >= 2^8:  x <- x >> 8;  n <- n + 8
    if x >= 2^4:  x <- x >> 4;  n <- n + 4
    if x >= 2^2:  x <- x >> 2;  n <- n + 2
    return n

Subroutine CoarseSh56(g) -> s64:               # Find sh in [17,53] with g<<sh in [2^53, 2^57) for 1 <= g < 2^37; 12 steps
    x <- g; sh <- 53
    if x >= 2^32: x <- x >> 32; sh <- sh - 32
    if x >= 2^16: x <- x >> 16; sh <- sh - 16
    if x >= 2^8:  x <- x >> 8;  sh <- sh - 8
    if x >= 2^4:  x <- x >> 4;  sh <- sh - 4
    return sh

Subroutine NormFP32FromLen(val, e, L) -> (M, e_new): # Normalize 1 <= val < 2^62 given exact L = BitLen(val); 10 steps
    if L > 32:
        sh <- L - 32; M <- (val + (1 << (sh - 1))) >> sh; e_new <- e + sh
        if M == 2^32: M <- M >> 1; e_new <- e_new + 1
    elif L < 32:
        sh <- 32 - L; M <- val << sh; e_new <- e - sh
    else:
        M <- val; e_new <- e
    return (M, e_new)

Subroutine NormFP32Hi8(val, e) -> (M, e_new):  # Normalize 2^49 <= val < 2^57 (L in {50..57}): 3 cmps + 1 + 5 + 3 = 12 steps
    if val >= 2^53:
        if val >= 2^55: sh <- 25 if val >= 2^56 else 24
        else:           sh <- 23 if val >= 2^54 else 22
    else:
        if val >= 2^51: sh <- 21 if val >= 2^52 else 20
        else:           sh <- 19 if val >= 2^50 else 18
    M <- (val + (1 << (sh - 1))) >> sh; e_new <- e + sh
    if M == 2^32: M <- M >> 1; e_new <- e_new + 1
    return (M, e_new)

Subroutine MulQ30(mu_fp, x) -> s64:            # Exact round(mu_fp * x / 2^30), |p|+2^29 <= 2^62+2^29 < 2^63; 6 steps
    p <- mu_fp * x
    return ((p + Q_HALF) >> 30) if p >= 0 else -((-p + Q_HALF) >> 30)

Subroutine FPMulQ30Sq(M, er, mu_fp) -> (v, e): # Compute r * mu^2 with Q31 mu2 ((mu^2+2^28)>>29 < 2^29.2); 7 steps
    mu2 <- (mu_fp * mu_fp + Q29_HALF) >> 29
    return (M * mu2, er - 31)

Subroutine SubTermAligned(acc, sh, vt, et) -> s64: # acc - vt * 2^(et + sh) (may overwrite vt in place); 7 steps
    if vt == 0: return acc
    shift <- et + sh
    if shift >= 0: return acc - (vt << shift)
    s <- -shift
    return acc if s >= 62 else (acc - (vt >> s))

Subroutine DivInt(aval, ne, M, er) -> s64:     # Single-divide round(aval*2^ne / (M*2^er)), |aval|<2^34, sh<=24; 13 steps
    if aval == 0: return 0
    sh <- ne - er
    if sh <= -4: return 0
    neg <- (aval < 0); if neg: aval <- -aval
    if sh >= 0: aval <- ((aval << sh) + (M >> 1)) // M
    else:       den <- M << (-sh); aval <- (aval + (den >> 1)) // den
    return (-aval if neg else aval)

Subroutine Mu0FromLam(lam, M0, er0) -> s64:    # Branchless 1-divide Q30 round(lam / r0) for |lam|<=G00/2; 10 steps
    if lam == 0: return 0
    a <- (-lam if lam < 0 else lam)
    a <- ((a << (30 - er0)) + (M0 >> 1)) // M0
    return (-a if lam < 0 else a)

Subroutine Mu1Clean(lam_j0, lam_j1, mu10, M1, er1) -> s64: # Zero-BitLen64 Q30 mu_{j,1} (er1 >= -31); 20 steps
    if er1 <= 0: s <- -er1; s0c <- lam_j0 << s; g1cs <- lam_j1 << s
    else:        s0c <- lam_j0 >> er1; g1cs <- lam_j1 >> er1
    s1c <- g1cs - MulQ30(mu10, s0c)
    if s1c == 0: return 0
    neg <- (s1c < 0); a <- (-s1c if neg else s1c)
    res <- ((a << 30) + (M1 >> 1)) // M1
    return (-res if neg else res)

Subroutine RDivS64(num, den) -> s64:           # Exact round(num/den), 2*|num| + den < 2^63; 10 steps
    anum <- |num|
    if (anum << 1) <= den: return 0
    q <- ((anum << 1) + den) // (den << 1)
    return (-q if num < 0 else q)

Subroutine LovaszCmpFast(rnew_val, rnew_e, M_prev, e_prev, d_num) -> bool: # Exact 32*rnew < d_num*r_prev; 11 steps
    if rnew_val <= 0: return True
    k_sh <- e_prev - rnew_e - 5
    if k_sh >= 23:  return True
    if k_sh <= -36: return False
    rhs <- d_num * M_prev
    if k_sh >= 0:   return rnew_val < (rhs << k_sh)
    else:           return rnew_val <= ((rhs - 1) >> (-k_sh))
```

---

## 3. Main Algorithm

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷`. Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`.

```
Algorithm EarlyStopGramPermL2_4k(B_in, k):
    if k == 1:
        v[0] <- B_in[0][0]; return v

    for c = 0 .. k-1:
        perm[c] <- c
        for r = 0 .. k-1: B[c][r] <- B_in[c][r]

    # Exact symmetric Gram matrix G[i][j] = <B[perm[i]], B[perm[j]]> with immediate early-exit checks (THRESH_SQ = 2^24):
    G00 <- sum_{r=0..k-1} B[0][r]^2
    if G00 <= THRESH_SQ:
        for r = 0 .. k-1: v[r] <- B[0][r]; return v
    G11 <- sum_{r=0..k-1} B[1][r]^2
    if G11 <= THRESH_SQ:
        for r = 0 .. k-1: v[r] <- B[1][r]; return v
    G10 <- sum_{r=0..k-1} B[1][r]*B[0][r]
    G22 <- 0; G20 <- 0; G21 <- 0; G33 <- 0; G30 <- 0; G31 <- 0; G32 <- 0
    if k > 2:
        G22 <- sum_{r=0..k-1} B[2][r]^2
        if G22 <= THRESH_SQ:
            for r = 0 .. k-1: v[r] <- B[2][r]; return v
        G20 <- sum_{r=0..k-1} B[2][r]*B[0][r]; G21 <- sum_{r=0..k-1} B[2][r]*B[1][r]
    if k > 3:
        G33 <- sum_{r=0..3} B[3][r]^2
        if G33 <= THRESH_SQ:
            for r = 0 .. 3: v[r] <- B[3][r]; return v
        G30 <- sum_{r=0..3} B[3][r]*B[0][r]; G31 <- sum_{r=0..3} B[3][r]*B[1][r]; G32 <- sum_{r=0..3} B[3][r]*B[2][r]

    x <- G00; L <- BitLen64(x); (M0, e0) <- NormFP32FromLen(G00, 0, L)
    M1 <- 0; e1 <- 0; M2 <- 0; e2 <- 0; mu10 <- 0; mu20 <- 0; mu21 <- 0; state <- 1

    while state < k:                                        # Loop invariant: all k columns satisfy G_{ii} >= 2^24 + 1
        if state == 1 or state == -1:
            if state == 1:
                q <- RDivS64(G10, G00)
                if q != 0:
                    c1 <- perm[1]; c0 <- perm[0]
                    for r = 0 .. k-1: B[c1][r] <- B[c1][r] - q * B[c0][r]
                    old_G10 <- G10
                    G10 <- G10 - q * G00
                    G11 <- G11 - q * (old_G10 + G10)
                    if G11 <= THRESH_SQ:
                        for r = 0 .. k-1: v[r] <- B[c1][r]; return v
                    if k > 2: G21 <- G21 - q * G20
                    if k > 3: G31 <- G31 - q * G30
            if (G11 << 5) < 19 * G00:                       # Exact Lovasz j=1: delta_1 = 19/32
                swap(perm[0], perm[1]); swap(G00, G11)
                if k > 2: swap(G20, G21)
                if k > 3: swap(G30, G31)
                L <- e0 + 32                                # Amortized monotonic L0 (<= 16 decrements total!)
                while (G00 >> (L - 1)) == 0: L <- L - 1
                (M0, e0) <- NormFP32FromLen(G00, 0, L)
                state <- 1
            else:
                if k > 2:
                    mu10 <- Mu0FromLam(G10, M0, e0)
                    sh <- CoarseSh56(G11)
                    (t0v, t0e) <- FPMulQ30Sq(M0, e0, mu10)
                    r1_val <- SubTermAligned(G11 << sh, sh, t0v, t0e)
                    (M1, e1) <- NormFP32Hi8(r1_val, -sh)
                state <- 2

        elif state == 2 or state == -2:
            if state == 2:
                m1 <- |G20| | |G21|; ne1 <- (CoarseBitLen4(m1) - 33) if m1 > 0 else 0
                if ne1 <= 0: s <- -ne1; s0 <- G20 << s; g1s <- G21 << s
                else:        s0 <- G20 >> ne1; g1s <- G21 >> ne1
                s1 <- g1s - MulQ30(mu10, s0)
                q1 <- DivInt(s1, ne1, M1, e1)
                G20 <- G20 - q1 * G10; G21 <- G21 - q1 * G11
                q0 <- RDivS64(G20, G00)
                G20 <- G20 - q0 * G00; G21 <- G21 - q0 * G10
                G22 <- 0
                for r = 0 .. k-1:
                    x <- B[perm[2]][r] - q1 * B[perm[1]][r] - q0 * B[perm[0]][r]
                    B[perm[2]][r] <- x; G22 <- G22 + x * x
                if G22 <= THRESH_SQ:
                    for r = 0 .. k-1: v[r] <- B[perm[2]][r]; return v
                if k > 3: G32 <- G32 - q1 * G31 - q0 * G30
                mu20 <- Mu0FromLam(G20, M0, e0)
                mu21 <- Mu1Clean(G20, G21, mu10, M1, e1)
                sh <- CoarseSh56(G22)
                (t0v, t0e) <- FPMulQ30Sq(M0, e0, mu20)
                rnew_val <- SubTermAligned(G22 << sh, sh, t0v, t0e)
            # For both state == 2 and state == -2: (rnew_val, sh) in scratch, (G22, G20, G21, mu20, mu21) exact
            if LovaszCmpFast(rnew_val, -sh, M1, e1, 12):    # delta_2 = 12/32 = 3/8
                swap(perm[1], perm[2]); swap(G11, G22); swap(G10, G20)
                if k > 3: swap(G31, G32)
                state <- -1
            else:
                if k == 4:
                    (t1v, t1e) <- FPMulQ30Sq(M1, e1, mu21)
                    r2_val <- SubTermAligned(rnew_val, sh, t1v, t1e)
                    (M2, e2) <- NormFP32Hi8(r2_val, -sh)
                state <- 3

        else:                                               # state == 3 (k == 4)
            # Phase 1: q2 using persistent G30, G31, G32; updates G30, G31 in place
            m2 <- |G30| | |G31| | |G32|; ne2 <- (CoarseBitLen5(m2) - 32) if m2 > 0 else 0
            if ne2 <= 0: s <- -ne2; s0 <- G30 << s; g1s <- G31 << s; g2s <- G32 << s
            else:        s0 <- G30 >> ne2; g1s <- G31 >> ne2; g2s <- G32 >> ne2
            s1 <- g1s - MulQ30(mu10, s0)
            s2 <- g2s - MulQ30(mu20, s0) - MulQ30(mu21, s1)
            q2 <- DivInt(s2, ne2, M2, e2)
            G30 <- G30 - q2 * G20; G31 <- G31 - q2 * G21

            # Phase 2: q1 (uses CoarseBitLen5); updates G30, G31 in place
            m1 <- |G30| | |G31|; ne1 <- (CoarseBitLen5(m1) - 33) if m1 > 0 else 0
            if ne1 <= 0: s <- -ne1; s0 <- G30 << s; g1s <- G31 << s
            else:        s0 <- G30 >> ne1; g1s <- G31 >> ne1
            s1 <- g1s - MulQ30(mu10, s0)
            q1 <- DivInt(s1, ne1, M1, e1)
            G30 <- G30 - q1 * G10; G31 <- G31 - q1 * G11

            # Phase 3: exact q0, exact G30, G31, G32 updates, fused VecSubMul3Norm -> G33
            q0 <- RDivS64(G30, G00)
            G30 <- G30 - q0 * G00; G31 <- G31 - q0 * G10
            G32 <- G32 - q2 * G22 - q1 * G21 - q0 * G20
            G33 <- 0
            for r = 0 .. 3:
                x <- B[perm[3]][r] - q2 * B[perm[2]][r] - q1 * B[perm[1]][r] - q0 * B[perm[0]][r]
                B[perm[3]][r] <- x; G33 <- G33 + x * x
            if G33 <= THRESH_SQ:
                for r = 0 .. 3: v[r] <- B[perm[3]][r]; return v

            # Phase 4: clean mu30, mu31 into mu20, mu21; r2c_val, rnew_val, Lovasz j=3
            mu20 <- Mu0FromLam(G30, M0, e0)
            mu21 <- Mu1Clean(G30, G31, mu10, M1, e1)
            sh <- CoarseSh56(G33)
            (t0v, t0e) <- FPMulQ30Sq(M0, e0, mu20)
            r2c_val <- SubTermAligned(G33 << sh, sh, t0v, t0e)
            (t1v, t1e) <- FPMulQ30Sq(M1, e1, mu21)
            rnew_val <- SubTermAligned(r2c_val, sh, t1v, t1e)
            if LovaszCmpFast(rnew_val, -sh, M2, e2, 10):    # delta_3 = 10/32 = 5/16
                swap(perm[2], perm[3]); swap(G22, G33); swap(G20, G30); swap(G21, G31)
                # (r2c_val, sh) remain in scratch as (rnew_val, sh) for state == -2!
                state <- -2
            else:
                state <- 4

    # Normal exit (all diagonal norms already known; zero SelfDot calls):
    best_i <- 0; best_n2 <- G00
    if G11 < best_n2: best_n2 <- G11; best_i <- 1
    if k > 2 and G22 < best_n2: best_n2 <- G22; best_i <- 2
    if k > 3 and G33 < best_n2: best_n2 <- G33; best_i <- 3
    for r = 0 .. k-1: v[r] <- B[perm[best_i]][r]
    return v
```

---

## 4. Correctness, Potential Truncation, Error Analysis, Zero-Overflow, and Length Proof

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`). Every update to the logical basis `b_i := B[perm[i]]` is a unimodular integer column shear or swap preserving `L = B_in · ℤ^k` and `|det B| = d ≥ 1`, so any returned column `v` satisfies `v ∈ L \ {0}`.

### 4.1 Exact Gram invariant, early-stop invariant, and exact truncated swap counts `T₁ ≤ 15, T₂ ≤ 19, T₃ ≤ 26`
By induction across Setup and every shear/swap, `G_{ij} = ⟨b_i, b_j⟩` holds identically for all `0 ≤ j ≤ i < k`. Because Setup checks `G_{ii} ≤ 2²⁴` for all `i < k`, every shear immediately checks `G_{jj} ≤ 2²⁴`, and swaps only permute columns, **every column satisfies `G_{ii} ≥ G₂⁺ := 2²⁴ + 1 = 16,777,217` throughout the entire `while` loop**.

Let `M₂ := 4 · 131,071² = 68,718,428,164 < 2³⁶` and `d_i = det(B_i^T B_i) ∈ ℤ_{≥ 1}`. Exact integer prefix-determinant contraction gives:
1. **`T₁ ≤ 15` (`j = 1` swaps) and `≤ 16` total `L₀` decrements:** At each `j = 1` swap `t ∈ {1, …, T₁}`, post-swap `d₁^{(t)} = G11` satisfies BOTH `d₁^{(t)} ≥ G₂⁺` AND `d₁^{(t)} ≤ ⌊(19 d₁^{(t-1)} - 1) / 32⌋`. Iterating from `d₁^{(0)} ≤ M₂`:
   - `d₁^{(5)} ≤ 5,070,973,373 ≥ 2³²`, `d₁^{(6)} ≤ 3,010,890,440 < 2³²` (`≤ 5` post-swap rounding carries possible),
   - `d₁^{(15)} ≤ 27,613,887 ≥ G₂⁺`, **`d₁^{(16)} ≤ 16,395,745 < G₂⁺`** — contradiction! Hence **`T₁ ≤ 15`**.
   Because `G00 ≥ G₂⁺` has bit length `≥ 25`, `e₀^{(0)} + 32 ≤ 36`, and at most `5` post-swap rounding carries occur (for `t ≤ 5` where `d₁^{(t)} ≥ 2³²`), telescoping gives **`∑ dec_t ≤ (36 - 25) + 5 = 16` total `L₀` decrements**!
2. **`T₂ ≤ 19` (`j = 2` swaps):** Just before the final (`T₂`-th) `j = 2` swap, `(b₀, b₁)` passed `j = 1` with `G00 ≥ G₂⁺`, so `d₂^{(T₂ - 1)} ≥ f₂ := ⌈11 (G₂⁺)² / 32⌉ = 96,757,034,778,625`. Iterating `⌊((12·2048 + 1) d₂ - 1) / 65536⌋` from `M₂² = 4,722,222,369,330,828,410,896`:
   - `d₂^{(18)} ≤ 101,631,265,535,785 ≥ f₂`, **`d₂^{(19)} ≤ 38,113,275,345,962 < f₂`** — contradiction! Hence `T₂ - 1 ≤ 18 ⇒` **`T₂ ≤ 19`**.
3. **`T₃ ≤ 26` (`j = 3` swaps):** Just before the final (`T₃`-th) `j = 3` swap, `(b₀, b₁, b₂)` passed `j = 1, 2` with `G00 ≥ G₂⁺`, so `d₃^{(T₃ - 1)} ≥ f₃ := ⌈121 · 117 · (G₂⁺)³ / 1,024,000⌉ = 65,287,650,637,216,812,221`. Iterating `⌊((10·2048 + 1) d₃ - 1) / 65536⌋` from `M₂³ = 324,503,698,661,294,408,904,767,050,874,944`:
   - `d₃^{(25)} ≤ 76,383,635,501,361,151,135 ≥ f₃`, **`d₃^{(26)} ≤ 23,871,051,615,957,301,885 < f₃`** — contradiction! Hence `T₃ - 1 ≤ 25 ⇒` **`T₃ ≤ 26`**.

### 4.2 Exact numerical invariants, `NormFP32Hi8`, and zero-overflow proof
Throughout the loop `r₀* ≥ G₂⁺ > 2²⁴`, `r₁* ≥ (11/32) r₀* > 2²².⁴⁵` (`e₁ ≥ -10 > -31`), and `r₂* ≥ (117/1000) r₁* > 2¹⁹.³⁵ ≫ 2¹²`. Every numerical invariant of `δ = (19/32, 3/8, 5/16)` therefore holds with huge headroom:
- **`NormFP32Hi8` `[2⁴⁹, 2⁵⁷)`:** `1 → 2` has `r1_val ≥ 9.26·2⁴⁹`; `2 → 3` has `G22/r₂* ≤ 9.4201 ⇒ r2_val ≥ 1.69·2⁴⁹`, both `< 2⁵⁷`.
- **Level errors:** Conservatively (already holding for any `r₂* ≥ 2¹²`; under `r₂* > 2¹⁹`, actual `err(q₂), err(q₁) < 10⁻³`): `j = 1` exact (`|μ_{1,0}*| ≤ 1/2`, `eps_r1 ≤ 2.78 × 10⁻⁹`); `j = 2` gives `err(q₁) ≤ 0.00327 < 1/128 ⇒ |μ_{2,1}*| ≤ 65/128`, `|μ_{2,0}*| ≤ 1/2`, `r₂* > (117/1000) r₁*`, `d₂^{new} < (3/8 + 2⁻¹⁶) d₂`, `eps_r2 < 6.18 × 10⁻⁸`; `j = 3` (where `r₂* > 2¹⁹`, well above `2¹²`) gives `err(q₂) ≤ 0.00048 ≪ 47/1000 ⇒ |μ_{3,2}*| ≤ 547/1000`, post-`q₂` `err(q₁) ≤ 0.00512 < 1/128 ⇒ |μ_{3,1}*| ≤ 65/128`, exact `|μ_{3,0}*| ≤ 1/2`, `d₃^{new} < (5/16 + 2⁻¹⁶) d₃`, and `r₃* > (13/1000) r₂*`.
- **Zero signed 64-bit overflow:** Every norm satisfies `‖b_i‖₂² < 2³⁶.⁸⁶ < 2³⁷` (`|G_{ij}| < 2³⁷`). Under `r₀* > 2²⁴, r₁* > 2²².⁴⁵, r₂* > 2¹⁹.³⁵`, all quotients satisfy `|q₂|, |q₁|, |q₀| < 2⁹ = 512`, so every Gram update (`G21, G31, G32 < 2⁴⁸`), every shear coordinate (`|x| < 2²⁹`), and every scalar helper (`|MulQ30| + 2²⁹ < 2⁶³`, `FPMulQ30Sq < 2⁶¹.¹⁶`, `DivInt sh ≤ 15 ≤ 24`, `Mu0FromLam` `e₀ ∈ {-7..4} ⇒ 30 - e₀ ∈ {26..37}`, `Mu1Clean e₁ ≥ -10`, `SubTermAligned < 2⁵⁸.¹`, `LovaszCmpFast` exact on `k_sh ∈ [-35, 22]`) stays far below `2⁶³`.

### 4.3 Rigorous exact rational proof of `‖v‖₂ ≤ 4,096 · d^{1/k}` on EVERY exit
1. **`k = 1`:** `v = [B_in[0][0]]` has `‖v‖₂ = d ≤ 4,096 · d`.
2. **Any early exit (`G_{ii} ≤ 2²⁴` at Setup or after `j ∈ {1, 2, 3}` shear):** `‖v‖₂ = √G_{ii} ≤ 2¹² = 4,096 ≤ 4,096 · d^{1/k}` (since `d = |det B| ≥ 1`).
3. **Normal exit (`state == k`):** With `c₁ = 11/32, c₂ = 117/1000, c₃ = 13/1000, e₁ = 1/4, e₂ = 258/1000, e₃ = 300/1000`, and `M = min_i ‖b_i‖₂² = ‖v‖₂²`:
   - `k = 2`: `d² ≥ (11/32) M² > M² / 81 ⇒ ‖v‖₂ ≤ 3 d^{1/2} < 4,096 d^{1/2}`.
   - `k = 3`: `d² ≥ (11/32)²(117/1000) M³ > M³ / 729 ⇒ ‖v‖₂ ≤ 3 d^{1/3} < 4,096 d^{1/3}`.
   - `k = 4`: Normalizing `M = 1`, **(H1)** `x₀ x₁ ≥ 3/4` and **(H2)** `x₀ x₁² ≥ 9/16`. Cases: (1) `x₀ ≥ 11/5 ⇒ d² ≥ c₁³ c₂² c₃ (11/5)⁴ > 1/6,561`; (2) `x₀+x₁+x₂ ≤ 33/10 ⇒ x₃ ≥ 1/100 ⇒ d² ≥ (9/16)(117/1000)/100 > 1/6,561`; (3a) `x₁ ≥ 19/20 ⇒ d² ≥ c₂² c₃ (19/20)³ > 1/6,561`; (3b) `x₁ < 19/20, x₀ < 11/5, x₀+x₁+x₂ > 33/10 ⇒ x₂ > 3/20 ⇒ d² ≥ (3/4)(13/1000)(3/20)² > 1/6,561`. Hence `‖v‖₂ ≤ 3 · d^{1/4} ≪ 4,096 · d^{1/4}`.

---

## 5. Worst-Case Work Bound: `W = 18,000` Steps

The worst case is `k = 4` running to normal exit (any early exit copies `v[0..k-1]` in `≤ 12` steps, strictly less than the `23`-step normal Final exit, and skips the remainder of the loop). With `T₁ ≤ 15, T₂ ≤ 19, T₃ ≤ 26`, flow conservation yields `16` `j = 1` full, `19` `j = 1` fast, `20` `1 → 2` & `j = 2` full, `26` `j = 2` fast, `27` `2 → 3` & `j = 3` full (**`108` outer-loop iterations total**). Every `perm[i]` load (`12` in `VSM2N`, `20` in `VSM3N`) and every early-stop comparison (`G_{ii} ≤ THRESH_SQ`, `2` ops) is billed explicitly below. Actual outer-loop dispatch is ≤ `8` steps/iteration; we budget **12 steps/iteration** (`1,296` steps) including `+4` steps/iteration of residual spill cushion:

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (`226` base + `4 × 3` early-stop checks on `G00, G11, G22, G33`) | `238` | `1` | `238` |
| `j = 1` full (`50` base + `2` early-stop check on `G11`) | `52` | `16` | `832` |
| `j = 1` fast (`2` + `4`(Lovasz1)) | `6` | `19` | `114` |
| `j = 1` swap (`3`(`perm`) + `3`(`G00/11`) + `8`(`G20/21,G30/31`) + `1+3(while)+NormFromLen(10)+1`) | `29` | `15` | `435` |
| `j = 1` swap amortized `L` decrements (`4` ops per decrement) | `4` | `16` (total) | `64` |
| `1 → 2` transition (`k>2`(1) + `Mu0(10)` + `CoarseSh56(12)` + `1` + `FPMulSq(7)` + `SubTerm(7)` + `1` + `NormFP32Hi8(12)` + `1`) | `52` | `20` | `1,040` |
| `j = 2` full (`186` base incl. `12` `perm` loads + `2` early-stop check on `G22`) | `188` | `20` | `3,760` |
| `j = 2` fast (`1` + `1(-sh)` + `LovaszFast(11)` + `1`) | `14` | `26` | `364` |
| `j = 2` swap (`3`(`perm`) + `6`(`G11/22,G10/20`) + `4`(`G31/32`) + `1`) | `14` | `19` | `266` |
| `2 → 3` transition (`k==4`(1) + `FPMulSq(7)` + `SubTerm(7)` + `1(-sh)` + `NormFP32Hi8(12)` + `1`) | `29` | `27` | `783` |
| `j = 3` full (`290` base incl. `20` `perm` loads & `CBL5` + `2` early-stop check on `G33`) | `292` | `27` | `7,884` |
| `j = 3` swap (`3`(`perm`) + `9`(`G22/33,G20/30,G21/31`) + `2`(cache) + `1`) | `15` | `26` | `390` |
| Final exit & argmin (`1` + `2`(loop exit) + `8`(3 compares/moves on `G00..G33`) + `12`(4× `perm`+copy `v`)) | `23` | `1` | `23` |
| **Core arithmetic, Gram updates, swaps, checks & memory subtotal** | | | **`16,193`** |
| Outer loop dispatch (≤ 8/iter) + residual scalar load/spill cushion (+4/iter) (`108` iterations × `12` steps) | | | **`1,296`** |
| **Total worst-case work** | | | **`17,489 ≤ 18,000`** |

Thus **`W = 18,000`** holds with `511` steps of additional margin beyond the `1,296`-step overhead (`18,000 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 2,880` Bits (45 Words)

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words) and every live variable uses plain signed 64-bit words (**zero** bit-packing, **zero** 128-bit buffers), fitting strictly inside **45 signed 64-bit words = 2,880 bits** (`2,880 ≪ 2³²`): **40 persistent words** (`B[0..3][0..3]` = 16; `G00..G33` = 10; `perm[0..3]` = 4; `M0, e0, M1, e1, M2, e2` = 6; `mu10, mu20, mu21` = 3; `state` = 1) plus **5 scratch words** (`t0..t4`). The threshold `THRESH_SQ = 2²⁴` is a compile-time immediate constant (0 words), and on any early or normal exit all `10` GS/state words are dead so copying `v[0..3]` uses at most `36 ≪ 45` words:

| Execution Site | Live Persistent (`40` words) | Explicit Scratch Words (`t0..t4`, `≤ 5` words) | Total Words |
| :--- | :---: | :--- | :---: |
| Setup & `j = 1` (`RDivS64`, `NormFP32FromLen`, `1 → 2`) | `40` persistent | Setup: `x, L, sh, acc` (`4`); `j=1`: `q, old_G10, anum, den2, tmp` (`5`); `1→2`: `sh, t0v, t0e, r1_val, mu2/sh_hi` (`5`) | **`45`** |
| `j = 2` full (`ne1` shift, `s1`, `DivInt`, `VSM2N`, `Lovasz`) | `40` persistent | `ne1` shift/`s1`: `5`; `DivInt`: `4`; `VSM2N`: `t0=q1, t1=q0, t2=x, t3=tmp` (`4`, direct into dead `G22`); `Lovasz`: `4` | **`45`** |
| `j = 2` fast (`state == -2`) & `2 → 3` | `40` persistent | `Lovasz`: `t0=sh, t1=rnew_val` (carried from `j=3` swap) + `t2=k_sh, t3=rhs` (`4`); `2→3`: `5` | **`45`** |
| `j = 3` Phase 1 (`ne2` shift, `s1`, `s2`, `DivInt`) | `40` persistent | `ne2` shift: `ne2, s, s0, g1s, g2s` (`5`); `s1, s2`: `ne2, p, s0, s1, s2` (`5`); `DivInt`: `4` | **`45`** |
| `j = 3` Phase 2 (`ne1` shift, `s1`, `DivInt`) | `40` persistent | Shift/`s1`: `q2, ne1, s/p, s0, g1s/s1` (`5`); `DivInt`: `q2, sh, neg, den, aval/q1` (`5`) | **`45`** |
| `j = 3` Phase 3 (`RDivS64`, `G32`, `VecSubMul3Norm`) | `40` persistent | `RDivS64`: `q2, q1, anum, den2, q0` (`5`); `VSM3N`: `q2, q1, q0, x, tmp` (`5`, direct into dead `G33`, indexing `perm[0..3]`) | **`45`** |
| `j = 3` Phase 4 (`Mu1Clean`, `r2c_val`, `rnew_val`, `Lovasz`) | `40` persistent | `Mu1Clean`: `5`; `FPMulSq`/`SubTerm`: `5`; `Lovasz`: `sh, r2c_val, rnew_val, k_sh, rhs` (`5`; on swap, `sh, r2c_val` carry into `state == -2`) | **`45`** |
| Any early exit or normal exit (`10` GS/state words dead) | `B(16), G(10), perm(4)` (`30`) | `best_i, best_n2, v[0..3]` (`≤ 6`) | **`36`** |

Every single line of `EarlyStopGramPermL2_4k` stays strictly within **45 signed 64-bit words = 2,880 bits**.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `18,000` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `2,880` bits (`45 × 64-bit` words)
- **Length multiplier `γ`**: `4,096 / 1` (exact rational `4,096 = 2¹²`)
- **Success probability**: `1` (deterministic `≥ 99%`)
