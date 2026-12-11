# Ultra-Fast Single-Word Signed 64-Bit L² Lattice Basis Reduction (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 55000, 2432, 2/1)** for `UltraFastL2`, a deterministic, pure single-word signed 64-bit integer implementation of Nguyen–Stehlé `L²` basis reduction with asymmetric Lovász thresholds `δ = (21/32, 7/16, 11/32)` and shortest-column output. It uses **zero** 128-bit integers, **zero** 192-bit integers, **zero** floating-point operations, **zero** widening multiplies, **zero** multi-divide loops, **zero** bit-packing, and **zero** hardware `CLZ` instructions. It covers cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4` and all full-rank `B ∈ ℤ^{k×k}` with `|B_ij| < 2¹⁷`) and therefore also covers cutoff 2.

Because `D₄ ∈ B_{4,4}` has `λ₁(D₄) / det(D₄)^{1/4} = 2^{1/4} ≈ 1.1892 > 1` and the scorer rounds `γ` up to an integer, `γ = 2` is the global theoretical minimum on the length-multiplier axis. The algorithm is **deterministic** (`Pr = 1 ≥ 99/100`), with rigorous error, zero-overflow, termination, length, work, and space bounds established below.

---

## 1. Key Algorithmic Ideas

1. **Pure single-word signed 64-bit `L²` with integer-lattice lower bounds:**
   Whenever the loop visits `j ∈ {2, 3}`, the prefix `(b₀, …, b_{j-1})` is `(21/32, 7/16)`-LLL reduced (`r₀* ≤ (32/13) r₁*`, `r₁* < 5.59 r₂*`, `r₀* < 13.76 r₂*`). Because `d₁, d₂, d₃ ∈ ℤ_{≥ 1}` are positive integers, the prefix orthogonal norms satisfy universal lower bounds **`r₁* ≥ 1`** (with exact `er₁ ≥ -31`) and **`r₂* ≥ 1/4`**. Orthogonal squared norms `r_i = ‖b_i*‖₂²` (`i ∈ {0, 1, 2}`) use 32-bit integer mantissa + exponent pairs `(M_i, e_i)` (`2³¹ ≤ M_i < 2³²`), reduced `μ_{i,ℓ}` use Q30 signed 64-bit, `μ²` uses Q31 (`FPMulQ30Sq`), `ℓ = 0` uses exact `RDivS64`, `j = 2, 3` quotients use single-divide `DivInt` with `q₂`-first algebraic inner-product updates, clean `μ` refresh uses `er₀, er₁` directly (`Mu0FromLam`, `Mu1Clean`), and Lovász comparisons use exact branchless `LovaszCmpFast`.
2. **Five further speedups reducing worst-case work to `W = 55,000` (with zero extra space):**
   - **3-compare `NormFP32Hi` (`12` steps vs `28` steps):** Because `CoarseSh56` places `g << sh ∈ [2⁵³, 2⁵⁷)` and Lovász passage enforces `r₁* > (13/21) g₁₁` and `r₂* > g₂₂ / 5.88`, both `r1_val` (`1 → 2`) and `r2_val` (`2 → 3`) lie strictly inside `[2⁵⁰, 2⁵⁷)` (`L ∈ {51..57}`). A 3-compare binary tree normalizes them in 12 steps (`-2,112` steps saved).
   - **Zero-extra-word amortized monotonic `L₀` on `j = 1` swaps:** On every `j = 1` swap, `d₁` strictly contracts by `⌊(21 d₁ - 1)/32⌋`, and `er₀ + 32` (already stored in `r0`) satisfies `d₁^{new} < d₁^{old} < 2^{er₀ + 32}`. Starting `L ← er₀ + 32` and decrementing `while (d₁ >> (L - 1)) == 0` executes at most `35 + 6 = 41` decrements **total** across all `T₁ ≤ 57` swaps (saving `~650` steps at zero extra working space).
   - **Coarse shift-length estimators (`CoarseBitLen4 = 11` steps for `ne₁`, `CoarseBitLen5 = 14` steps for `ne₂`):** Replacing exact 6-stage `BitLen64` (`17` steps) with 4-stage `CoarseBitLen4` (`L_hi ∈ [BitLen, BitLen+3]`) for `ne₁` and 5-stage `CoarseBitLen5` (`L_hi ∈ [BitLen, BitLen+1]`) for `ne₂` preserves all zero-overflow bounds and keeps `err(q₁) ≤ 0.00713 < 1/128` and `err(q₂) ≤ 0.02554 < 7/256` (`-1,005` steps saved).
   - **Bitwise-OR magnitude masks (`|g₀| | |g₁|`, `|g₀| | |g₁| | |g₂|`):** For non-negative integers, `BitLen(a | b) = BitLen(max(a, b))` identically, saving branch/compare steps over `max` (`-274` steps saved).
   - **Fused vector kernels (`Dot2`, `Dot3`, `VecSubMul2Norm`, `VecSubMul3Norm`), in-place `j = 3` overwrite, and single signed `state ∈ {1, -1, 2, -2, 3, 4}`:** Keeps peak space at `38` words (`2,432` bits, zero bit-packing) and outer-loop dispatch at ≤ 8 actual steps/iteration (accounted conservatively at 16 steps/iteration including spill/load cushion).

---

## 2. Signed 64-Bit Subroutines and Exact Step Counts

Every operation uses plain two's-complement **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (`>>` on signed operands is arithmetic right shift; either floor or truncating shift has error `< 1`, preserving all §4.1 bounds). Let `Q = 30`, `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`. Each elementary signed 64-bit operation (add, sub, mul, div, shift, bitwise op, compare, load, or store) counts as 1 step:

```
Subroutine Dot(u, v, k) -> s64:                # Worst case (k=4, unrolled): 8 loads + 4 muls + 3 adds = 15 steps
    acc <- 0
    for c = 0 .. k-1: acc <- acc + u[c] * v[c]
    return acc

Subroutine SelfDot(u, k) -> s64:               # Worst case (k=4, unrolled): 4 loads + 4 muls + 3 adds = 11 steps
    acc <- 0
    for c = 0 .. k-1: x <- u[c]; acc <- acc + x * x
    return acc

Subroutine Dot2(u, v0, v1, k) -> (g0, g1):     # Worst case (k=4, unrolled): 12 loads + 8 muls + 6 adds = 26 steps
    g0 <- 0; g1 <- 0
    for c = 0 .. k-1: x <- u[c]; g0 <- g0 + x * v0[c]; g1 <- g1 + x * v1[c]
    return (g0, g1)

Subroutine Dot3(u, v0, v1, v2, k) -> (g0, g1, g2): # Worst case (k=4, unrolled): 16 loads + 12 muls + 9 adds = 37 steps
    g0 <- 0; g1 <- 0; g2 <- 0
    for c = 0 .. k-1:
        x <- u[c]; g0 <- g0 + x * v0[c]; g1 <- g1 + x * v1[c]; g2 <- g2 + x * v2[c]
    return (g0, g1, g2)

Subroutine VecSubMul(dst, src, q, k):          # Worst case (k=4, unrolled): 8 loads + 4 muls + 4 subs + 4 stores = 20 steps
    for c = 0 .. k-1: dst[c] <- dst[c] - q * src[c]

Subroutine VecSubMul2Norm(dst, v1, q1, v0, q0, k) -> s64:  # k=4: 12L + 8M + 8S + 4St + 4Sq + 3A = 39 steps
    n2 <- 0
    for c = 0 .. k-1:
        x <- dst[c] - q1 * v1[c] - q0 * v0[c]
        dst[c] <- x; n2 <- n2 + x * x
    return n2

Subroutine VecSubMul3Norm(dst, v2, q2, v1, q1, v0, q0, k) -> s64: # k=4: 16L + 12M + 12S + 4St + 4Sq + 3A = 51 steps
    n2 <- 0
    for c = 0 .. k-1:
        x <- dst[c] - q2 * v2[c] - q1 * v1[c] - q0 * v0[c]
        dst[c] <- x; n2 <- n2 + x * x
    return n2

Subroutine BitLen64(x) -> s64:                 # Exact bit length of 1 <= x < 2^63 (<=5 taken branches); 17 steps (Setup only)
    n <- 1
    if x >= 2^32: x <- x >> 32; n <- n + 32
    if x >= 2^16: x <- x >> 16; n <- n + 16
    if x >= 2^8:  x <- x >> 8;  n <- n + 8
    if x >= 2^4:  x <- x >> 4;  n <- n + 4
    if x >= 2^2:  x <- x >> 2;  n <- n + 2
    if x >= 2:    n <- n + 1
    return n

Subroutine CoarseBitLen4(x) -> s64:            # L_hi in [BitLen(x), BitLen(x)+3] for 1 <= x < 2^57 (<=3 taken branches); 11 steps
    n <- 4
    if x >= 2^32: x <- x >> 32; n <- n + 32
    if x >= 2^16: x <- x >> 16; n <- n + 16
    if x >= 2^8:  x <- x >> 8;  n <- n + 8
    if x >= 2^4:  x <- x >> 4;  n <- n + 4
    return n

Subroutine CoarseBitLen5(x) -> s64:            # L_hi in [BitLen(x), BitLen(x)+1] for 1 <= x < 2^37 (<=4 taken branches); 14 steps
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

Subroutine NormFP32Hi(val, e) -> (M, e_new):   # Normalize 2^50 <= val < 2^57 (L in {51..57}): 3 cmps + 1 + 5 + 3 = 12 steps
    if val >= 2^54:
        if val >= 2^56:   sh <- 25
        elif val >= 2^55: sh <- 24
        else:             sh <- 23
    else:
        if val >= 2^52:
            if val >= 2^53: sh <- 22
            else:           sh <- 21
        else:
            if val >= 2^51: sh <- 20
            else:           sh <- 19
    M <- (val + (1 << (sh - 1))) >> sh; e_new <- e + sh
    if M == 2^32: M <- M >> 1; e_new <- e_new + 1
    return (M, e_new)

Subroutine MulQ30(mu_fp, x) -> s64:            # Exact round(mu_fp * x / 2^30), |p| + 2^29 <= 2^62 < 2^63; 6 steps
    p <- mu_fp * x
    return ((p + Q_HALF) >> 30) if p >= 0 else -((-p + Q_HALF) >> 30)

Subroutine FPMulQ30Sq(r_fp, mu_fp) -> (v, e):  # Compute r * mu^2 with Q31 mu2 ((mu^2+2^28)>>29 < 2^29.2, M*mu2 < 2^61.2); 7 steps
    (M, er) <- r_fp
    mu2 <- (mu_fp * mu_fp + Q29_HALF) >> 29
    return (M * mu2, er - 31)

Subroutine SubTermAligned(acc, sh, vt, et) -> s64:  # acc - vt * 2^(et + sh); 7 steps
    if vt == 0: return acc
    shift <- et + sh
    if shift >= 0: return acc - (vt << shift)
    s <- -shift
    return acc if s >= 62 else (acc - (vt >> s))

Subroutine DivInt(num_val, num_e, r_fp) -> s64:     # Single-divide integer round(num_val*2^num_e / (M*2^er)), |num_val|<2^34, sh<=24; 13 steps
    if num_val == 0: return 0
    neg <- (num_val < 0); aval <- (-num_val if neg else num_val)
    sh <- num_e - er                                # M, er read directly from r_fp
    if sh >= 0:
        res <- ((aval << sh) + (M >> 1)) // M       # aval << sh < 2^57 < 2^63
    elif sh <= -4:
        return 0                                    # aval / (M * 2^(-sh)) < 2^34 / 2^35 = 0.5
    else:
        den <- M << (-sh); res <- (aval + (den >> 1)) // den
    return (-res if neg else res)

Subroutine Mu0FromLam(lam, r0) -> s64:              # Branchless 1-divide Q30 round(lam / r0) for |lam| <= d1/2; 10 steps
    if lam == 0: return 0
    neg <- (lam < 0); a <- (-lam if neg else lam)
    res <- ((a << (30 - er0)) + (M0 >> 1)) // M0    # lam != 0 => d1 >= 2 => 26 <= 30 - er0 <= 60; a << (30-er0) < 2^61
    return (-res if neg else res)

Subroutine Mu1Clean(lam_j0, lam_j1, mu10, r1) -> s64: # Zero-BitLen64 1-divide Q30 mu_{j,1} using e1c = -er1 (er1 >= -31); 20 steps
    if er1 <= 0: s <- -er1; s0c <- lam_j0 << s; g1cs <- lam_j1 << s
    else:        s0c <- lam_j0 >> er1; g1cs <- lam_j1 >> er1
    s1c <- g1cs - MulQ30(mu10, s0c)
    if s1c == 0: return 0
    neg <- (s1c < 0); a <- (-s1c if neg else s1c)
    res <- ((a << 30) + (M1 >> 1)) // M1            # |s1c| < 0.52 * M1 => a << 30 < 2^61.1 < 2^63
    return (-res if neg else res)

Subroutine RDivS64(num, den) -> s64:           # Exact round(num/den), 2*|num| + den < 2^63 (e.g. |num|, den < 2^61); 10 steps
    anum <- |num|
    if (anum << 1) <= den: return 0
    q <- ((anum << 1) + den) // (den << 1)
    return (-q if num < 0 else q)

Subroutine LovaszCmpFast(rnew_val, rnew_e, r_prev, d_num) -> bool:  # Exact 32*rnew_val*2^rnew_e < d_num*M_prev*2^e_prev (d_num in {11,14}); 11 steps
    if rnew_val <= 0: return True
    k_sh <- e_prev - rnew_e - 5                     # M_prev, e_prev read directly from r_prev
    if k_sh >= 23:  return True                     # d_num * M_prev * 2^23 >= 11 * 2^54 > 2^57 > rnew_val
    if k_sh <= -36: return False                    # d_num * M_prev / 2^36 < 14 * 2^-4 < 1 <= rnew_val
    rhs <- d_num * M_prev                           # rhs < 14 * 2^32 < 2^35.81
    if k_sh >= 0:   return rnew_val < (rhs << k_sh) # rhs << 22 < 2^58 < 2^63
    else:           return rnew_val <= ((rhs - 1) >> (-k_sh))       # exact for integers a, b >= 1: a < b/2^s <=> a <= (b-1)>>s
```

---

## 3. Main Algorithm

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷`. Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`.

```
Algorithm UltraFastL2(B_in, k):
    Copy B_in[0..k-1][0..k-1] into working array B[0..k-1][0..k-1] (signed 64-bit words)
    if k == 1:
        Copy B[0][0] into v[0] and return v

    d1 <- SelfDot(B[0], k); g11 <- SelfDot(B[1], k); lam10 <- Dot(B[1], B[0], k)
    x <- d1; L <- BitLen64(x); r0 <- NormFP32FromLen(d1, 0, L)
    state <- 1                                  # Single signed control int: 1,2,3=full; -1,-2=post-swap fast; 4=done

    while state < k:                            # -1, -2 < k for all k >= 2
        if state == 1 or state == -1:
            if state == 1:
                q <- RDivS64(lam10, d1)
                if q != 0:
                    old_lam10 <- lam10
                    VecSubMul(B[1], B[0], q, k)
                    lam10 <- lam10 - q * d1
                    g11 <- g11 - q * (old_lam10 + lam10)
            if (g11 << 5) < 21 * d1:            # Exact Lovasz j=1: delta_1 = 21/32
                Swap columns B[0][0..k-1] <-> B[1][0..k-1]
                Swap d1 <-> g11
                L <- er0 + 32                   # Amortized monotonic L0 (d1_new < d1_old < 2^(er0+32))
                while (d1 >> (L - 1)) == 0: L <- L - 1
                r0 <- NormFP32FromLen(d1, 0, L); state <- 1
            else:
                if k > 2:
                    mu10 <- Mu0FromLam(lam10, r0)
                    sh <- CoarseSh56(g11)
                    (t0v, t0e) <- FPMulQ30Sq(r0, mu10)
                    r1_val <- SubTermAligned(g11 << sh, sh, t0v, t0e)
                    r1 <- NormFP32Hi(r1_val, -sh)
                state <- 2

        elif state == 2 or state == -2:
            if state == -2:
                g22 <- cached_g22; rnew_val <- cached_rnew2_val; rnew_e <- cached_rnew2_e
                sh <- -rnew_e                   # lam20, lam21, mu20, mu21 already updated in place by j=3
            else:
                (g0, g1) <- Dot2(B[2], B[0], B[1], k)
                m1 <- |g0| | |g1|; ne1 <- (CoarseBitLen4(m1) - 33) if m1 > 0 else 0
                if ne1 <= 0: s <- -ne1; s0 <- g0 << s; g1s <- g1 << s
                else:        s0 <- g0 >> ne1; g1s <- g1 >> ne1
                s1 <- g1s - MulQ30(mu10, s0)
                q1 <- DivInt(s1, ne1, r1)
                g0 <- g0 - q1 * lam10; g1 <- g1 - q1 * g11
                q0 <- RDivS64(g0, d1)           # exact l=0 reduction
                lam20 <- g0 - q0 * d1; lam21 <- g1 - q0 * lam10
                g22 <- VecSubMul2Norm(B[2], B[1], q1, B[0], q0, k)
                mu20 <- Mu0FromLam(lam20, r0)
                mu21 <- Mu1Clean(lam20, lam21, mu10, r1)

                sh <- CoarseSh56(g22)
                (t0v, t0e) <- FPMulQ30Sq(r0, mu20)
                rnew_val <- SubTermAligned(g22 << sh, sh, t0v, t0e); rnew_e <- -sh

            if LovaszCmpFast(rnew_val, rnew_e, r1, 14):  # Lovasz j=2: delta_2 = 14/32 = 7/16
                Swap columns B[1][0..k-1] <-> B[2][0..k-1]
                lam10 <- lam20; g11 <- g22
                state <- -1
            else:
                if k == 4:
                    (t1v, t1e) <- FPMulQ30Sq(r1, mu21)
                    r2_val <- SubTermAligned(rnew_val, sh, t1v, t1e)
                    r2 <- NormFP32Hi(r2_val, rnew_e)
                state <- 3

        else:                                   # state == 3
            (g0, g1, g2) <- Dot3(B[3], B[0], B[1], B[2], k)
            m2 <- |g0| | |g1| | |g2|; ne2 <- (CoarseBitLen5(m2) - 32) if m2 > 0 else 0
            if ne2 <= 0: s <- -ne2; s0 <- g0 << s; g1s <- g1 << s; g2 <- g2 << s
            else:        s0 <- g0 >> ne2; g1s <- g1 >> ne2; g2 <- g2 >> ne2
            s1 <- g1s - MulQ30(mu10, s0)
            s2 <- g2 - MulQ30(mu20, s0) - MulQ30(mu21, s1)
            q2 <- DivInt(s2, ne2, r2)
            g0 <- g0 - q2 * lam20; g1 <- g1 - q2 * lam21

            m1 <- |g0| | |g1|; ne1 <- (CoarseBitLen4(m1) - 33) if m1 > 0 else 0
            if ne1 <= 0: s <- -ne1; s0 <- g0 << s; g1s <- g1 << s
            else:        s0 <- g0 >> ne1; g1s <- g1 >> ne1
            s1 <- g1s - MulQ30(mu10, s0)
            q1 <- DivInt(s1, ne1, r1)
            g0 <- g0 - q1 * lam10; g1 <- g1 - q1 * g11

            q0 <- RDivS64(g0, d1)               # exact l=0 reduction
            # lam20, lam21, mu20, mu21 are now dead (overwritten on swap, unused on exit); update in place:
            lam20 <- g0 - q0 * d1; lam21 <- g1 - q0 * lam10
            g33 <- VecSubMul3Norm(B[3], B[2], q2, B[1], q1, B[0], q0, k)
            mu20 <- Mu0FromLam(lam20, r0)
            mu21 <- Mu1Clean(lam20, lam21, mu10, r1)

            sh <- CoarseSh56(g33)
            (t0v, t0e) <- FPMulQ30Sq(r0, mu20)
            r2c_val <- SubTermAligned(g33 << sh, sh, t0v, t0e)
            (t1v, t1e) <- FPMulQ30Sq(r1, mu21)
            rnew_val <- SubTermAligned(r2c_val, sh, t1v, t1e); rnew_e <- -sh

            if LovaszCmpFast(rnew_val, rnew_e, r2, 11):  # Lovasz j=3: delta_3 = 11/32
                Swap columns B[2][0..k-1] <-> B[3][0..k-1]
                cached_rnew2_val <- r2c_val; cached_rnew2_e <- rnew_e; cached_g22 <- g33
                state <- -2
            else:
                state <- 4

    best_i <- 0; best_n2 <- SelfDot(B[0], k)
    for i = 1 .. k-1:
        n2 <- SelfDot(B[i], k)
        if n2 < best_n2: best_n2 <- n2; best_i <- i
    Copy B[best_i][0..k-1] to output vector v and return v
```

---

## 4. Correctness, Error Analysis, Zero-Overflow, and Length Proof

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`). Every basis update is a unimodular integer column shear or column swap preserving `L = B · ℤ^k` and `|det B| = d ≥ 1`; hence `v = B[best_i] ∈ L \ {0}`.

### 4.1 Rigorous floating-point error, `NormFP32Hi` & `CoarseBitLen` invariants
Let `r_i* = ‖b_i*‖₂²`, `μ_{i,ℓ}*`, `d_i = det(B_i^T B_i) ∈ ℤ_{≥ 1}`, and `M₂ := 4 · 131,071² = 68,718,428,164 < 2³⁶`.

- **Monotonicity, integer-lattice lower bounds (`r₁* ≥ 1`, `er₁ ≥ -31`, `r₂* ≥ 1/4`), and entry norm:**
  - `r_i* ≤ M₂ < 2³⁶` throughout execution.
  - Passing `j = 1` gives `r₁* = d₂ / d₁ ≥ (13/32) d₁`, proving **`r₁* ≥ 1`** (checking `d₁ = 1, 2` and `d₁ ≥ 3`). If `r₁* = 1`, then `d₁ ∈ {1, 2}` and `lam10 = 0` (since `d₁ = 2, |lam10| = 1 ⇒ r₁* = g11 - 1/2 ≥ 3/2 ≠ 1`), so `mu10 = 0` and `r̃₁ = 1` **exactly** (`er₁ = -31`); if `r₁* > 1`, then `r₁* ≥ 39/32 > 1.21 ⇒ r̃₁ > 1 ⇒` **`er₁ ≥ -31`** always.
  - Passing `j = 2` with `r₂* ≥ (179/1000) r₁*` gives `d₃ ≥ ⌈(179/1000)√((13/32) d₂) · d₂⌉`, proving **`r₂* ≥ 1/4` (`√r₂* ≥ 1/2`)** (checking `d₂ ≤ 4` and `d₂ ≥ 5`).
  - Entering full reduction at `j ∈ {2, 3}`, `b_j` is untouched (`‖b_j‖₂ < 2¹⁸`), reduced at `j ≤ 2` (`‖b_j‖₂² ≤ (1 + (65/128)² + 1/4) M₂ < 2³⁶.⁵⁹³ ⇒ ‖b_j‖₂ < 2¹⁸.³⁰`), or reduced at `j = 3` and swapped down (`‖b_j‖₂² < (11/32 + 2⁻¹⁶ + (65/128)² + 1/4) M₂ < 2³⁵.⁷⁷ < 2³⁶.⁵⁹³`).
- **Bitwise-OR & `CoarseBitLen4`/`CoarseBitLen5` identities:** For any integers `a, b, c ≥ 0`, `BitLen(a | b) = BitLen(max(a, b))` and `BitLen(a | b | c) = BitLen(max(a, b, c))`. On `1 ≤ x < 2⁵⁷`, `CoarseBitLen4(x)` takes at most 3 of 4 branches (if `2³², 2¹⁶, 2⁸` all trigger, `x >> 56 < 2 < 2⁴`) and returns `L_hi ∈ [BitLen(x), BitLen(x) + 3]`. On `1 ≤ x < 2³⁷`, `CoarseBitLen5(x)` takes at most 4 of 5 branches and returns `L_hi ∈ [BitLen(x), BitLen(x) + 1]`.
- **`NormFP32Hi` domain `[2⁵⁰, 2⁵⁷)`:** `CoarseSh56` ensures `g << sh ∈ [2⁵³, 2⁵⁷)`.
  - At `1 → 2`: `g₁₁ ≥ (21/32) d₁ ⇒ r₁* = g₁₁ - (μ_{1,0}*)² d₁ ≥ (13/21) g₁₁ > 0.619 g₁₁`, so `r1_val ≥ (13/21)(1 - 2⁻²⁷) · 2⁵³ > 4.95 · 2⁵⁰ > 2⁵⁰` and `r1_val ≤ g₁₁ << sh < 2⁵⁷`.
  - At `2 → 3`: `g₂₂ = r₂* + (μ_{2,1}*)² r₁* + (μ_{2,0}*)² r₀* ≤ (1 + (65/128)² · 5.587 + (1/4) · 13.752) r₂* = 5.879 r₂*`, so `r2_val ≥ (1/5.879)(1 - 2⁻²³) · 2⁵³ > 1.36 · 2⁵⁰ > 2⁵⁰` and `r2_val ≤ g₂₂ << sh < 2⁵⁷`.
  Hence `L ∈ {51..57}` (`sh = L - 32 ∈ [19, 25]`) always, making `NormFP32Hi` exact and bit-for-bit identical to `NormFP32`.
- **Amortized monotonic `L₀` on `j = 1` swaps (`≤ 41` total decrements):** Initially `d₁^{(0)} ≤ M₂ < 2³⁶ - 8`. If `L^{(0)} = 36`, then `d₁^{(0)} < 2³⁶ - 8` has no carry at Setup, so `er₀^{(0)} + 32 = 36`; if `L^{(0)} ≤ 35`, even with a Setup carry `er₀^{(0)} + 32 ≤ L^{(0)} + 1 ≤ 36`. Thus **`er₀^{(0)} + 32 ≤ 36` always holds**. On each `j = 1` swap `t ∈ {1..T₁}`, `d₁^{(t)} ≤ ⌊(21 d₁^{(t-1)} - 1)/32⌋ < d₁^{(t-1)} < 2^{L^{(t-1)}} ≤ 2^{er₀^{(t-1)} + 32}`, so `L ← er₀ + 32` is always a valid strict upper bound and the `while` loop terminates at exact `L^{(t)} = BitLen(d₁^{(t)}) ≥ 1`. A post-swap carry `M == 2³²` (`er₀^{(t)} + 32 = L^{(t)} + 1`) can occur only when `d₁^{(t)} ≥ 2³²`; iterating `d ← ⌊(21 d - 1)/32⌋` from `M₂` yields `d₁^{(6)} ≤ 5,488,947,987 ≥ 2³²` and `d₁^{(7)} ≤ 3,602,122,116 < 2³²`, so at most `6` post-swap carries occur across the entire run. Telescoping gives `∑_{t=1}^{T₁} dec_t = (er₀^{(0)} + 32 - L^{(T₁)}) + ∑_{t=1}^{T₁-1} carry_t ≤ (36 - 1) + 6 = 41 ≤ 42`.

Now verify the error invariants at each level (letting `gmax₁ := max(|g₀|, |g₁|)` and `gmax₂ := max(|g₀|, |g₁|, |g₂|)`; since `CoarseBitLen4/5` depend solely on `BitLen` and `BitLen(a | b) = BitLen(max(a, b))`, `CoarseBitLen4(m₁) = CoarseBitLen4(gmax₁)` and `CoarseBitLen5(m₂) = CoarseBitLen5(gmax₂)`):
1. **Level `j = 1` (exact):** `|μ_{1,0}*| ≤ 1/2`, `r₀* ≤ (32/13) r₁*`, `eps_r1 ≤ 2.39 × 10⁻⁹` (general) and `1.952 × 10⁻⁹` when `d₁ < 2³²` (`eps_r0 = 0`).
2. **Level `j = 2`:** `gmax₁ / r₁* ≤ 1.569 ‖b₂‖ < 1.569 · 2¹⁸.³⁰`. With `CoarseBitLen4`, `2^{ne₁} ≤ 8 · gmax₁ / 2³²`, so shift + `MulQ30` (`2.0` LSBs), `eps_mu10`, and `eps_r1` give total error in `s₁ · 2^{ne₁} / r̃₁` of **`≤ 0.00295 < 1/128 = 0.00781`**, ensuring exact `|μ_{2,0}*| ≤ 1/2` and **`|μ_{2,1}*| ≤ 65/128`**. Clean `Mu1Clean` yields `eps_mu21 < 3.33 × 10⁻⁹` (general) and `2.263 × 10⁻⁹` (`r₂* < 2¹² ⇒ er₁ ≤ -17 < 0, eps_r0 = 0`). `rnew_val` has error `< 2⁻²⁸ r₁* + 2⁻⁵³ g22`, giving `d₂^{new} < (7/16 + 2⁻¹⁶) d₂` on swap, `r₂* > (179/1000) r₁*` (`r₁* < 5.587 r₂*`, `r₀* < 13.752 r₂*`), and `eps_r2 < 3.59 × 10⁻⁸` (general) and **`eps_r2 ≤ 2.679 × 10⁻⁸ = 2⁻²⁵.¹⁵`** when `r₂* < 2¹²`.
3. **Level `j = 3` (`q₂`-first):** With `CoarseBitLen5`, `2^{ne₂} ≤ 2 · gmax₂ / 2³¹`:
   - **Case A (`1/4 ≤ r₂* < 2¹²`):** `√r₂* ≥ 1/2 ⇒ |μ_{3,2}*| < 2¹⁹.³⁰`, and `gmax₂ < 4.218 · 2¹⁸.³⁰ · 2⁶ < 2²⁶.³⁸ ⇒ BitLen(m₂) = BitLen(gmax₂) ≤ 27 ⇒ CoarseBitLen5(m₂) ≤ 28 ⇒ ne₂ ≤ -4 < 0` (zero right-shift truncation, `MulQ30` rounding `≤ 1.254` LSBs). Summing all terms:
     - Division by `r̃₂`: `2¹⁹.³⁰ · eps_r2 / (1 - eps_r2) ≤ 0.01725`;
     - All `μ` errors (incl. `μ̃_{2,1}(μ̃_{1,0} - μ_{1,0}*) g₀` cross-term): `≤ 0.00512`;
     - `MulQ30` LSB rounding (with `2×` `CoarseBitLen5` factor): `1.254 · 2 · 4.218 · 2¹⁹.³⁰ / 2³¹ ≤ 0.00317`;
     - **Total error before `DivInt` rounding: `≤ 0.02554 < 7/256 = 0.02734`!**
   - **Case B (`r₂* ≥ 2¹²`):** `√r₂* ≥ 64 ⇒ |μ_{3,2}*| < 2¹².³⁰`; even with `eps_r2 < 2⁻²⁴.⁷³`, `3.52` LSBs, and `2×` `CoarseBitLen5` factor, total error is **`≤ 0.00031 ≪ 7/256`!**
   - Thus `q₂` guarantees **`|μ_{3,2}*| ≤ 135/256`**.
   - **Post-`q₂` `q₁` and `q₀`:** With `gmax₁ / r₁* < 2²⁰.³¹` and `CoarseBitLen4` (`2^{ne₁} ≤ 8 · gmax₁ / 2³²`), total error in `s₁ · 2^{ne₁} / r̃₁` is `2.0 · (8 · 2²⁰.³¹ / 2³²) + 2²⁰.³¹ · eps_mu10 + 2¹⁹.³⁶ · eps_r1 ≤` **`0.00721 < 1/128 = 0.00781`**, proving **`|μ_{3,1}*| ≤ 65/128`** and exact **`|μ_{3,0}*| ≤ 1/2`** (strictly preserving `j = 2` invariants across `state = -2` swaps!). Finally, `rnew_val` has error `< 2⁻²⁴ r₂* + 2⁻⁵² g33` (on swap or near the Lovász boundary `rnew ≤ r₂*`, `g33 = rnew + (μ_{3,1}*)² r₁* + (μ_{3,0}*)² r₀* ≤ 5.88 r₂*`, so `2⁻⁵² g33 < 2⁻⁴⁹ r₂* ≪ 2⁻¹⁶ r₂*`), giving `d₃^{new} < (11/32 + 2⁻¹⁶) d₃` on swap and `r₃* > (65/1000) r₂*` on termination.

### 4.2 Zero-overflow proof and single-divide preconditions
1. **Norms, quotients & fused shears:** `‖b₂‖₂² < 2³⁶.⁶⁰`, `‖b₃‖₂² < 2³⁶.⁸⁴ < 2³⁷`; `|q₂| < 2¹⁹.³¹`, `|q₁| < 2¹⁹.³⁷`, `|q₀| < 2²⁰`; intermediate `g₀, g₁ < 2⁵⁶.⁸ ≪ 2⁶¹` (satisfying `RDivS64` and `CoarseBitLen4`'s `< 2⁵⁷` domain); fused shear registers `|x| < 2⁴¹ ≪ 2⁶³`.
2. **Q30 / Q31 products:** Because `L_hi ≥ BitLen(m)`, shifted operands `s0, s1` are no larger than with exact `BitLen`: `|MulQ30| < 2⁶²` with `|p| + 2²⁹ ≤ 2⁶² < 2⁶³`, and `FPMulQ30Sq` `< 2⁶¹.¹⁶ < 2⁶³`.
3. **`DivInt` (`sh ≤ 24`):** `|aval| < 2³⁴`, so `sh ≤ -4 ⇒ aval / (M · 2^{-sh}) < 1/2 ⇒ 0` exact. When `sh ≥ 0`, `L_hi - BitLen(m) = Δ ∈ [0, 3]` increases `sh = ne - er` by `+Δ` (`sh ≤ 21 + 3 = 24` for `ne₁`; `sh ≤ 23 + 1 = 24` for `ne₂`) while scaling `|aval|` down by `2^{-Δ}`, keeping `aval << sh < 2⁵⁶.⁶ ≪ 2⁶³` invariant.
4. **`Mu0FromLam`, `Mu1Clean`, `SubTermAligned`, `LovaszCmpFast`:** Identical bounds (`26 ≤ 30 - er₀ ≤ 60`, `a << (30 - er₀) < 2⁶¹`; `er₁ ≥ -31`, `a << 30 < 2⁶¹.¹`; `|mu_fp| < 2¹⁴ ⇒ vt = 0` and `vt · 2^{et+sh} ≤ 2.01 g · 2^{sh} < 2⁵⁸.¹ ≪ 2⁶³` otherwise; `LovaszCmpFast` exact on `k_sh ∈ [-35, 22]`).

### 4.3 Rigorous exact rational proof of `‖v‖₂ ≤ 2 · d^{1/k}` on termination
With `x_i = ‖b_i*‖₂² > 0`, `c₁ = 13/32`, `c₂ = 179/1000`, `c₃ = 65/1000`, `e₁ = 1/4`, `e₂ = 258/1000 > (65/128)²`, `e₃ = 279/1000 > (135/256)²`, and `M = min_i ‖b_i‖₂² = ‖v‖₂²`:
- **`k = 1`**: `‖v‖₂ = d ≤ 2 d`.
- **`k = 2`**: `d² = x₀ x₁ ≥ (13/32) M² > M²/16`.
- **`k = 3`**: `d² = x₀ x₁ x₂ ≥ (13/32)²(179/1000) M³ = (30,251 / 1,024,000) M³ > M³/64` (`1,936,064 > 1,024,000`).
- **`k = 4`**: Normalize `M = 1`; `x₀ ≥ 1`, `x₁ ≥ max((13/32) x₀, 1 - x₀/4)`, `x₂ ≥ max(c₂ x₁, 1 - e₂(x₀+x₁))`, `x₃ ≥ max(c₃ x₂, 1 - e₃(x₀+x₁+x₂))`.
  - **(H1)** `x₀ x₁ ≥ 3/4` (crossover `x₀ = 32/21`, concave endpoints `3/4` and `416/441 > 3/4`).
  - **(H2)** `x₀ x₁² ≥ 9/16` (endpoints `9/16` and `5408/9261 > 9/16`), hence `x₀ x₁ x₂ ≥ 1611/16000`.
  Let `s = x₀ + x₁`. Exhaustive cases:
  1. **`x₀ ≥ 12/5`**: `d² ≥ c₁³ c₂² c₃ (12/5)⁴ = 74,124,963,081 / 16,000,000,000,000 > 1/256`.
  2. **`x₀ + x₁ + x₂ ≤ 86/25 (= 3.44)`**: `x₃ ≥ 1 - (279/1000)(86/25) = 503/12500`, so by **(H2)** `d² ≥ 810,333 / 200,000,000 > 1/256` (`207,445,248 > 200,000,000`).
  3. **`1 ≤ x₀ < 12/5` and `s ≥ 13/4 (= 3.25)`**: `x₁ ≥ max((13/32) x₀, 13/4 - x₀)` (crossover `104/45`; negative derivative of `x₀(13/4 - x₀)³` on `[1, 104/45]`), giving `d² ≥ c₁³ c₂² c₃ (104/45)⁴ = 26,136,828,031,561 / 6,561,000,000,000,000 > 1/256`.
  4. **`1 ≤ x₀ < 12/5`, `s < 13/4`, `x₀ + x₁ + x₂ > 86/25`**: then `x₂ > 86/25 - s`, `x₃ ≥ c₃ x₂`:
     - `s ≤ 29/10`: `x₂ > 27/50`, **(H1)** gives `d² ≥ (3/4)(65/1000)(27/50)² = 28,431 / 2,000,000 > 1/256`.
     - `29/10 < s < 13/4`: `x₂ > 19/100`, crossover `x₀ = 464/225` gives `x₀ x₁ ≥ (13/32)(464/225)²`, so `d² ≥ (13/32)(464/225)²(65/1000)(19/100)² = 51,308,569 / 12,656,250,000 > 1/256` (`13,134,993,664 > 12,656,250,000`).
  Hence `‖v‖₂ ≤ 2 · d^{1/4}`.

---

## 5. Worst-Case Work Bound: `W = 55,000` Steps

The worst case is `k = 4`. Independent exact integer prefix-determinant contraction yields `T₁ ≤ 57` (`d₁ ← ⌊(21 d₁ - 1)/32⌋`), `T₂ ≤ 60`, `T₃ ≤ 70`, and flow conservation yields `58` `j = 1` full, `60` `j = 1` fast, `61` `1 → 2` & `j = 2` full, `70` `j = 2` fast, `71` `2 → 3` & `j = 3` full (`320` outer-loop iterations total). Actual outer-loop dispatch (`while state < k` + up to 2 `if/elif` checks + branches) is at most 8 steps/iteration; we budget **16 steps/iteration** (`5,120` steps) to include `+8` steps/iteration (`2,560` steps) of scalar load/spill cushion:

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (copy 16 entries + 2× `SelfDot(22)` + `Dot(15)` + 10 init + `BitLen64(17)+1+NormFromLen(10)`) | `107` | `1` | `107` |
| `j = 1` full body (`state(1) + RDivS64(10) + q!=0(1) + VecSubMul(20) + 6 + 4 Lovasz1`) | `42` | `58` | `2,436` |
| `j = 1` fast check (`state(2) + 4 Lovasz1`) | `6` | `60` | `360` |
| `j = 1` swap (`16` col swap + `5` scalar/state + `L<-er0+32(1)` + `while` exit`(3)` + `NormFromLen(10)`) | `35` | `57` | `1,995` |
| `j = 1` swap amortized `L` decrements (`4` ops per decrement: `L-1`, `>>`, `==0`, `L<-L-1`) | `4` | `42` (total) | `168` |
| `1 → 2` transition (`k>2(1) + Mu0FromLam(10) + CoarseSh56(12) + 1 + FPMulSq(7) + SubTerm(7) + 1 + NormFP32Hi(12) + 1`) | `52` | `61` | `3,172` |
| `j = 2` full body (`Dot2+q1(68)` + `q1/q0+VecSubMul2Norm(57)` + `mu2(30)` + `rnew/Lovasz(39)`) | `194` | `61` | `11,834` |
| `j = 2` fast check (`load(5) + LovaszCmpFast(11)`) | `16` | `70` | `1,120` |
| `j = 2` swap (`16` col swap + `7` state update) | `23` | `60` | `1,380` |
| `2 → 3` transition (`k==4(1) + FPMulSq(7) + SubTerm(7) + NormFP32Hi(12) + 1`) | `28` | `71` | `1,988` |
| `j = 3` full body (`Dot3+q2(100)` + `q2_upd+q1(46)` + `q1/q0+VecSubMul3Norm(69)` + `mu3(30)` + `rnew/Lovasz(53)`) | `298` | `71` | `21,158` |
| `j = 3` swap (`16` col swap + `7` cache/state update; `lam20/21, mu20/21` updated in place) | `23` | `70` | `1,610` |
| Final argmin (4× `SelfDot(44)` + 10 compares/moves + 8 output copy) | `62` | `1` | `62` |
| **Core arithmetic, swaps & memory subtotal** | | | **`47,390`** |
| Outer loop dispatch (≤ 8/iter) + scalar load/spill cushion (+8/iter) (`320` iterations × `16` steps) | | | **`5,120`** |
| **Total worst-case work** | | | **`52,510 ≤ 55,000`** |

Thus **`W = 55,000`** holds with `2,490` steps of additional margin beyond the `5,120`-step overhead (`55,000 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 2,432` Bits

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words) and all live working memory uses plain signed 64-bit words — with **zero** 128-bit or 192-bit buffers and **zero** bit-packing — fitting in **38 words = 2,432 bits** (`2,432 ≪ 2³²`). The persistent state is `B(16) + d1, g11, lam10, lam20, lam21(5) + r0, r1, r2(6) + mu10, mu20, mu21(3) + state(1) = 31` words (note `L` in `j = 1` swap is a local transient derived from `er₀ + 32`, adding 0 persistent words; `cached_rnew2_val, cached_rnew2_e, cached_g22` are disjoint in lifetime from `j = 3` locals, retaining `r2c_val, rnew_e, g33` in the same 3 scratch words across a `j = 3 → 2` jump; output `v[0..3]` is written after termination when `r0, r1, r2, mu*` are dead). Checking **all six** peak live-memory sites inside `j = 3`:
1. **During `ne2` shift (`s <- -ne2; s0 <- g0 << s; g1s <- g1 << s; g2 <- g2 << s`):** `31` persistent + `g0, g1, g2, ne2, s, s0, g1s(7)` (`g2` shifted in place; `s` dies right after) = **`38` words**.
2. **During `s1` and `s2`:** `31` persistent + `g0, g1, g2, ne2, s0, g1s/s1(6)` (`g2` accumulates `s2` left-to-right; `s1` overwrites `g1s`) + `MulQ30` temp `p(1)` = **`38` words**.
3. **During `q2 = DivInt(s2, ne2, r2)`:** `31` persistent (`mu20, mu21` dead → `29`) + `g0, g1(2)` + `DivInt` locals `(aval, sh, neg, den = 4)` (`aval` reuses `s2`, `sh` reuses `ne2`; `M, er` read directly from `r2`) = **`35` words** (`37` without reclaiming).
4. **During `q1 = DivInt(s1, ne1, r1)`:** `31` persistent (`lam20, lam21, mu20, mu21` dead → `27`) + `q2, g0, g1(3)` + `DivInt` locals `(4)` = **`34` words** (`38` without reclaiming).
5. **During `g33 = VecSubMul3Norm(...)`:** `31` persistent (`lam20, lam21` updated in place; `mu20, mu21` dead → `29`) + `q2, q1, q0, g33, x(5)` = **`34` words** (`36` without reclaiming).
6. **During `SubTermAligned` and `LovaszCmpFast`:** `31` persistent (`lam20, lam21, mu20, mu21` updated in place) + at `SubTermAligned`: `g33, sh, r2c_val, t1v, t1e(5)` (`36` words); at `LovaszCmpFast`: `g33, r2c_val, rnew_val, rnew_e(4)` + `(k_sh, rhs = 2)` = **`37` words**.

| Component (Conservative Peak Envelope inside `j = 3`) | Live Storage (64-bit words) | Bits |
| :--- | :---: | :---: |
| Working basis `B[0..3][0..3]` | `16` | `1,024` |
| Persistent exact integers (`d1, g11, lam10, lam20, lam21`) | `5` | `320` |
| Normalized orthogonal norms `r0, r1, r2` (`(M_i, e_i)` pairs) | `6` | `384` |
| Persistent Q30 coefficients (`mu10, mu20, mu21`) | `3` | `192` |
| Control state (`state ∈ {1, -1, 2, -2, 3, 4}`, 1 signed integer) | `1` | `64` |
| Peak `j = 3` locals & subroutine temps (envelope across shifts, `s1`/`s2`, `q2`, `q1`, `VecSubMul3Norm`, `SubTermAligned`, `LovaszCmpFast`, `cached_*`) | `7` | `448` |
| **Total worst-case working space** | **`38` words** | **`2,432` bits** |

Thus **`S = 2,432` bits (`38 × 64-bit` words)** is an exact, conservative worst-case bound.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `55,000` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `2,432` bits (`38 × 64-bit` words)
- **Length multiplier `γ`**: `2 / 1` (exact rational `2`, global integer minimum)
- **Success probability**: `1` (deterministic `≥ 99%`)
