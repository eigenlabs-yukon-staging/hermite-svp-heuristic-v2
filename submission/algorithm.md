# Sub-50k-Step Single-Word Signed 64-Bit L² Lattice Basis Reduction (Cutoff 4, γ = 3)

This submission certifies the tuple **(n, W, S, γ) = (4, 48000, 2432, 3/1)** for `UltraFastL2Gamma3`, a deterministic, pure single-word signed 64-bit integer implementation of Nguyen–Stehlé `L²` basis reduction with aggressive asymmetric Lovász thresholds `δ = (19/32, 3/8, 5/16)` and shortest-column output. By trading `γ = 2 → 3`, it breaks the 50,000-step barrier (`46,222 ≤ 48,000` worst-case steps, `T₁ ≤ 46, T₂ ≤ 50, T₃ ≤ 64`, `277` outer-loop iterations) while maintaining `S = 2,432` bits (`38` plain signed 64-bit words, **zero** bit-packing, **zero** 128-bit/192-bit integers, **zero** floating point, **zero** multi-divide loops, and **zero** hardware `CLZ`). It covers cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4` and all full-rank `B ∈ ℤ^{k×k}` with `|B_ij| < 2¹⁷`) and therefore also covers cutoff 2.

The algorithm is **deterministic** (`Pr = 1 ≥ 99/100`), with rigorous error, zero-overflow, termination, exact rational `γ = 3` length, work, and space bounds established below.

---

## 1. Key Algorithmic Ideas

1. **Aggressive asymmetric Lovász thresholds `δ = (19/32, 3/8, 5/16)` for sub-50k worst-case work:**
   Tightening the contraction ratios to `(19/32, 12/32, 10/32)` reduces worst-case integer prefix-determinant swaps to `T₁ ≤ 46, T₂ ≤ 50, T₃ ≤ 64` (`160` swaps and `277` outer-loop iterations total) while preserving universal integer-lattice lower bounds **`r₁* ≥ 1`** (with exact `er₁ ≥ -31`) and **`r₂* ≥ 1/5` (`√r₂* ≥ 1/√5`)**, bounded prefix condition numbers (`r₀* ≤ (32/11) r₁*`, `r₁* < 8.548 r₂*`, `r₀* < 24.865 r₂*`), and a clean 4-case exact rational proof of **`‖v‖₂ ≤ 3 · |det B|^{1/k}`**.
2. **Pure single-word signed 64-bit `L²` with five low-level speedups:**
   - **3-compare `NormFP32Hi8` (`12` steps):** Because `CoarseSh56` places `g << sh ∈ [2⁵³, 2⁵⁷)` and Lovász passage enforces `r₁* ≥ (11/19) g₁₁` and `r₂* ≥ g₂₂ / 9.4201`, both `r1_val` (`1 → 2`) and `r2_val` (`2 → 3`) lie strictly inside `[2⁴⁹, 2⁵⁷)` (`L ∈ {50..57}`, exactly `8 = 2³` values). A 3-compare binary tree normalizes them in 12 steps bit-for-bit identically to `NormFP32`.
   - **Zero-extra-word amortized monotonic `L₀` on `j = 1` swaps:** Starting `L ← er₀ + 32` (already stored in `r0`) and decrementing `while (d₁ >> (L - 1)) == 0` executes at most `35 + 5 = 40` decrements **total** across all `T₁ ≤ 46` swaps.
   - **Coarse shift-length estimators (`CoarseBitLen4 = 11` steps for `j = 2` `ne₁`; `CoarseBitLen5 = 14` steps for `j = 3` `ne₂` and post-`q₂` `ne₁`):** Keeps every `j = 2` and `j = 3` quotient strictly inside `|μ_{2,1}*|, |μ_{3,1}*| ≤ 65/128` and `|μ_{3,2}*| ≤ 547/1000`, with single-divide `DivInt` (`sh ≤ 23`) and bitwise-OR magnitude masks (`|g₀| | |g₁|`, `|g₀| | |g₁| | |g₂|`).
   - **Zero-`BitLen64` clean `μ` refresh (`Mu0FromLam`, `Mu1Clean`), exact branchless `LovaszCmpFast` (`11` steps, `d_num ∈ {10, 12}`), fused vector kernels (`Dot2`, `Dot3`, `VecSubMul2Norm`, `VecSubMul3Norm`), in-place `j = 3` overwrite, and single signed `state ∈ {1, -1, 2, -2, 3, 4}`:** Keeps peak space at `38` words (`2,432` bits, zero bit-packing).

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

Subroutine CoarseBitLen5(x) -> s64:            # L_hi in [BitLen(x), BitLen(x)+1] for 1 <= x < 2^57 (<=4 taken branches); 14 steps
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

Subroutine LovaszCmpFast(rnew_val, rnew_e, r_prev, d_num) -> bool:  # Exact 32*rnew_val*2^rnew_e < d_num*M_prev*2^e_prev (d_num in {10,12}); 11 steps
    if rnew_val <= 0: return True
    k_sh <- e_prev - rnew_e - 5                     # M_prev, e_prev read directly from r_prev
    if k_sh >= 23:  return True                     # d_num * M_prev * 2^23 >= 10 * 2^54 > 2^57 > rnew_val
    if k_sh <= -36: return False                    # d_num * M_prev / 2^36 < 12 * 2^-4 < 1 <= rnew_val
    rhs <- d_num * M_prev                           # rhs < 12 * 2^32 < 2^35.59
    if k_sh >= 0:   return rnew_val < (rhs << k_sh) # rhs << 22 < 2^58 < 2^63
    else:           return rnew_val <= ((rhs - 1) >> (-k_sh))       # exact for integers a, b >= 1: a < b/2^s <=> a <= (b-1)>>s
```

---

## 3. Main Algorithm

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷`. Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`.

```
Algorithm UltraFastL2Gamma3(B_in, k):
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
            if (g11 << 5) < 19 * d1:            # Exact Lovasz j=1: delta_1 = 19/32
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
                    r1 <- NormFP32Hi8(r1_val, -sh)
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

            if LovaszCmpFast(rnew_val, rnew_e, r1, 12):  # Lovasz j=2: delta_2 = 12/32 = 3/8
                Swap columns B[1][0..k-1] <-> B[2][0..k-1]
                lam10 <- lam20; g11 <- g22
                state <- -1
            else:
                if k == 4:
                    (t1v, t1e) <- FPMulQ30Sq(r1, mu21)
                    r2_val <- SubTermAligned(rnew_val, sh, t1v, t1e)
                    r2 <- NormFP32Hi8(r2_val, rnew_e)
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

            m1 <- |g0| | |g1|; ne1 <- (CoarseBitLen5(m1) - 33) if m1 > 0 else 0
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

            if LovaszCmpFast(rnew_val, rnew_e, r2, 10):  # Lovasz j=3: delta_3 = 10/32 = 5/16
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

### 4.1 Rigorous floating-point error, `NormFP32Hi8` & `CoarseBitLen` invariants
Let `r_i* = ‖b_i*‖₂²`, `μ_{i,ℓ}*`, `d_i = det(B_i^T B_i) ∈ ℤ_{≥ 1}`, `M₂ := 4 · 131,071² = 68,718,428,164 < 2³⁶`, `gmax₁ := max(|g₀|, |g₁|)`, and `gmax₂ := max(|g₀|, |g₁|, |g₂|)`.

- **Monotonicity, integer-lattice lower bounds (`r₁* ≥ 1`, `er₁ ≥ -31`, `r₂* ≥ 1/5`), and entry norm:**
  - `r_i* ≤ M₂ < 2³⁶` throughout execution.
  - Passing `j = 1` gives `r₁* = d₂ / d₁ ≥ (11/32) d₁`, proving **`r₁* ≥ 1`** (`d₁ = 1 ⇒ d₂ ≥ 1`; `d₁ = 2 ⇒ d₂ ≥ 2`; `d₁ ≥ 3 ⇒ (11/32) d₁ ≥ 33/32 > 1`). If `r₁* = 1`, then `d₁ ∈ {1, 2}` and `lam10 = 0` (since `d₁ = 2, |lam10| = 1 ⇒ r₁* = g₁₁ - 1/2 ≥ 3/2 ≠ 1`), so `mu10 = 0` and `r̃₁ = 1` **exactly** (`er₁ = -31`); if `r₁* > 1`, then `r₁* ≥ 33/32 > 1.031 ⇒ r̃₁ > 1 ⇒` **`er₁ ≥ -31`** always.
  - Passing `j = 2` with `r₂* ≥ (117/1000) r₁*` gives `d₃ ≥ ⌈(117/1000)√((11/32) d₂) · d₂⌉`. Checking `d₂ ∈ {1..5}` (`r₂* = d₃/d₂ ≥ 1/d₂ ≥ 1/5`), `d₂ = 6` (`d₃ ≥ ⌈1.008⌉ = 2 ⇒ r₂* ≥ 1/3`), `d₂ = 7` (`d₃ ≥ ⌈1.27⌉ = 2 ⇒ r₂* ≥ 2/7`), `d₂ = 8` (`d₃ ≥ ⌈1.55⌉ = 2 ⇒ r₂* ≥ 1/4`), and `d₂ ≥ 9` (`(117/1000)√(99/32) = 0.2058 > 1/5`) proves **`r₂* ≥ 1/5` (`√r₂* ≥ 1/√5`)** always.
  - Entering full reduction at `j ∈ {2, 3}`, `b_j` is untouched (`‖b_j‖₂ < 2¹⁸`), reduced at `j ≤ 2` (`‖b_j‖₂² ≤ (1 + (65/128)² + 1/4) M₂ < 2³⁶.⁵⁹³ ⇒ ‖b_j‖₂ < 2¹⁸.³⁰`), or reduced at `j = 3` and swapped down (`‖b_j‖₂² < (5/16 + 2⁻¹⁶ + (65/128)² + 1/4) M₂ < 2³⁵.⁷² < 2³⁶.⁵⁹³`).
- **Bitwise-OR & `CoarseBitLen4`/`CoarseBitLen5`:** On `1 ≤ x < 2⁵⁷`, `CoarseBitLen4` takes `≤ 3` branches (11 steps) and `CoarseBitLen5` takes `≤ 4` branches (14 steps; if `2³², 2¹⁶, 2⁸` all trigger, `x >> 56 < 2`, skipping both `2⁴` and `2²`). Since both depend solely on `BitLen` and `BitLen(a | b) = BitLen(max(a, b))`, `CoarseBitLen4(m₁) = CoarseBitLen4(gmax₁)` and `CoarseBitLen5(m₂) = CoarseBitLen5(gmax₂)`.
- **`NormFP32Hi8` domain `[2⁴⁹, 2⁵⁷)`:** `CoarseSh56` ensures `g << sh ∈ [2⁵³, 2⁵⁷)`.
  - At `1 → 2`: `g₁₁ ≥ (19/32) d₁ ⇒ r₁* ≥ (11/19) g₁₁`, so `r1_val ≥ (11/19)(1 - 2⁻²⁷) · 2⁵³ > 9.26 · 2⁴⁹ > 2⁴⁹` and `< 2⁵⁷`.
  - At `2 → 3`: `g₂₂ / r₂* ≤ 1 + (65/128)² · 8.547 + (1/4) · 24.864 = 9.4201`, so `r2_val ≥ (1/9.4201)(1 - 2⁻²²) · 2⁵³ > 1.69 · 2⁴⁹ > 2⁴⁹` and `< 2⁵⁷`.
  Hence `L ∈ {50..57}` (`sh ∈ [18, 25]`) always, making `NormFP32Hi8` exact and bit-for-bit identical to `NormFP32`.
- **Amortized monotonic `L₀` on `j = 1` swaps (`≤ 40` total decrements):** As `d₁^{(0)} ≤ M₂ < 2³⁶ - 8`, `er₀^{(0)} + 32 ≤ 36` always holds (for `L^{(0)} = 36`, no carry; for `L^{(0)} ≤ 35`, `≤ L^{(0)} + 1 ≤ 36`). On each `j = 1` swap, `d₁^{(t)} ≤ ⌊(19 d₁^{(t-1)} - 1)/32⌋ < d₁^{(t-1)} < 2^{er₀^{(t-1)} + 32}`. Iterating from `M₂` yields `d₁^{(5)} = 5,070,973,373 ≥ 2³²` and `d₁^{(6)} = 3,010,890,440 < 2³²`, so at most `5` post-swap carries occur. Telescoping gives `∑_{t=1}^{T₁} dec_t ≤ (36 - 1) + 5 = 40`.

Now verify the error invariants at each level:
1. **Level `j = 1` (exact):** `|μ_{1,0}*| ≤ 1/2`, `r₀* ≤ (32/11) r₁* ≈ 2.9091 r₁*`, `eps_r1 ≤ 2.78 × 10⁻⁹` (general) and `2.265 × 10⁻⁹` when `d₁ < 2³²` (`eps_r0 = 0`).
2. **Level `j = 2`:** `gmax₁ / r₁* ≤ √(32/11) ‖b₂‖ < 1.706 · 2¹⁸.³⁰`. With `CoarseBitLen4` (`2^{ne₁} ≤ 8 · gmax₁ / 2³²`), total error in `s₁ · 2^{ne₁} / r̃₁` is **`≤ 0.00327 < 1/128 = 0.00781`**, ensuring exact `|μ_{2,0}*| ≤ 1/2` and **`|μ_{2,1}*| ≤ 65/128`**. Clean `Mu1Clean` yields `eps_mu21 < 3.66 × 10⁻⁹` (general) and `2.526 × 10⁻⁹` (`r₂* < 2¹² ⇒ r₁* < 2¹⁵.¹ ≪ 2³², d₁ < 2¹⁶.⁷ ≪ 2³² ⇒ er₁ ≤ -16 < 0, eps_r0 = 0`). `rnew_val` has error `< 2⁻²⁷ r₁* + 2⁻⁵³ g22`, giving `d₂^{new} < (3/8 + 2⁻¹⁶) d₂` on swap, `r₂* ≥ (3/8 - (65/128)² - 2⁻¹⁶) r₁* > (117/1000) r₁*` (`r₁* < 8.548 r₂*`, `r₀* < 24.865 r₂*`), and `eps_r2 < 6.18 × 10⁻⁸ < 2⁻²³.⁹⁴` (general) and **`eps_r2 ≤ 4.651 × 10⁻⁸ = 2⁻²⁴.³⁶`** when `r₂* < 2¹²`.
3. **Level `j = 3` (`q₂`-first):** By Cauchy–Schwarz, `|g₀|/r₂* ≤ 4.987 |μ_{3,2}|_{\max}`, `|⟨b₃, b₁*⟩|/r₂* ≤ 2.924 |μ_{3,2}|_{\max}`, and `gmax₂ / r₂* ≤ 4.987 |μ_{3,2}|_{\max}`. With `CoarseBitLen5`, `2^{ne₂} ≤ 2 · gmax₂ / 2³¹`:
   - **Case A (`1/5 ≤ r₂* < 2¹²`):** `√r₂* ≥ 1/√5 ⇒ |μ_{3,2}*| < √5 · 2¹⁸.³⁰`, and `gmax₂ < 4.987 · 2¹⁸.³⁰ · 2⁶ < 2²⁶.⁶² ⇒ BitLen(m₂) ≤ 27 ⇒ CoarseBitLen5(m₂) ≤ 28 ⇒ ne₂ ≤ -4 < 0` (zero right-shift truncation, `MulQ30` rounding `≤ 1.254` LSBs). Summing all terms:
     - Division by `r̃₂`: `|μ_{3,2}|_{\max} · eps_r2 / (1 - eps_r2) ≤ 0.03349`;
     - All `μ` errors (incl. cross-term): `≤ 0.00785`;
     - `MulQ30` LSB rounding (`2×` `CoarseBitLen5`): `≤ 0.00420`;
     - **Total error before `DivInt` rounding: `≤ 0.04554 < 47/1000 = 0.04700`!**
   - **Case B (`r₂* ≥ 2¹²`):** `√r₂* ≥ 64 ⇒ |μ_{3,2}*| < 2¹².³⁰`; total error is **`≤ 0.00048 ≪ 47/1000`!**
   - Thus `q₂` guarantees **`|μ_{3,2}*| ≤ 1/2 + 47/1000 = 547/1000`**.
   - **Post-`q₂` `q₁` and `q₀`:** Since `|lam20|/r₁* ≤ 16/11` and `|lam21|/r₁* < 1.24`, we have `gmax₁ / r₁* < 2²⁰.⁶¹` and `|μ_{3,1}^{mid}| < 2¹⁹.⁴⁰`. With `CoarseBitLen5` (`2^{ne₁} ≤ 2 · gmax₁ / 2³²`), total error in `s₁ · 2^{ne₁} / r̃₁` is **`≤ 0.00435 < 1/128 = 0.00781`**, proving **`|μ_{3,1}*| ≤ 65/128`** and exact **`|μ_{3,0}*| ≤ 1/2`** (strictly preserving `j = 2` invariants across `state = -2` swaps!). Finally, `rnew_val` has error `< 2⁻²³ r₂* + 2⁻⁵² g33` (on swap or near threshold `rnew ≤ r₂*`, `g33 ≤ 9.43 r₂* ⇒ 2⁻⁵² g33 < 2⁻⁴⁸ r₂* ≪ 2⁻¹⁶ r₂*`), giving `d₃^{new} < (5/16 + 2⁻¹⁶) d₃` on swap and `r₃* ≥ (5/16 - (547/1000)² - 2⁻¹⁶) r₂* > (13/1000) r₂*` on termination.

### 4.2 Zero-overflow proof and single-divide preconditions
1. **Norms, quotients & fused shears:** `‖b₂‖₂² < 2³⁶.⁶⁰`, `‖b₃‖₂² ≤ (1 + (547/1000)² + (65/128)² + 1/4) M₂ < 2³⁶.⁸⁶ < 2³⁷`; `|q₂| < 2¹⁹.⁴⁶`, `|q₁| < 2¹⁹.⁴⁰`, `|q₀| < 2²⁰.²`; intermediate `g₀, g₁ < 2⁵⁶.⁹ < 2⁵⁷ ≪ 2⁶¹` (satisfying `RDivS64` and `CoarseBitLen5`'s `< 2⁵⁷` domain); fused shear registers `|x| < 2⁴¹ ≪ 2⁶³`.
2. **Q30 / Q31 products & `DivInt` (`sh ≤ 23`):** `|MulQ30| < 2⁶²` with `|p| + 2²⁹ ≤ 2⁶² < 2⁶³`; `FPMulQ30Sq` `< 2⁶¹.¹⁶ < 2⁶³`. In `DivInt`, `|aval| < 2³⁴`, `sh ≤ -4 ⇒ 0` exact, and when `sh ≥ 0`: `j = 2, ℓ = 1` (`sh ≤ 23`), `j = 3, ℓ = 2` (`sh < log₂(4.987 · √5 · 2¹⁸.³⁰) + 2 = 23.78 ⇒ sh ≤ 23`), `j = 3, ℓ = 1` (`sh < 20.61 + 1 ⇒ sh ≤ 21`); `aval << sh < 2⁵⁷ ≪ 2⁶³` always.
3. **`Mu0FromLam`, `Mu1Clean`, `SubTermAligned`, `LovaszCmpFast`:** `lam ≠ 0 ⇒ 26 ≤ 30 - er₀ ≤ 60`, `a << (30 - er₀) < 2⁶¹`; `er₁ ≥ -31`, `a << 30 < 2⁶¹.¹`; `|mu_fp| < 2¹⁴ ⇒ vt = 0` and `vt · 2^{et+sh} ≤ 2.01 g · 2^{sh} < 2⁵⁸.¹ ≪ 2⁶³` otherwise; `LovaszCmpFast` (`d_num ∈ {10, 12}`): `10 · 2⁵⁴ > 2⁵⁷ > rnew_val` (`k_sh ≥ 23`), `12 · 2³² / 2³⁶ < 1 ≤ rnew_val` (`k_sh ≤ -36`), and `rhs << 22 < 2⁵⁸ ≪ 2⁶³`.

### 4.3 Rigorous exact rational proof of `‖v‖₂ ≤ 3 · d^{1/k}` on termination
With `x_i = ‖b_i*‖₂² > 0`, `c₁ = 11/32`, `c₂ = 117/1000`, `c₃ = 13/1000`, `e₁ = 1/4`, `e₂ = 258/1000 > (65/128)²`, `e₃ = 300/1000 > (547/1000)²`, and `M = min_i ‖b_i‖₂² = ‖v‖₂²`, we prove `d² = ∏ x_i ≥ M^k / 9^k`:
- **`k = 1`**: `‖v‖₂ = d ≤ 3 d`.
- **`k = 2`**: `d² = x₀ x₁ ≥ (11/32) M² > M² / 81`.
- **`k = 3`**: `d² = x₀ x₁ x₂ ≥ (11/32)²(117/1000) M³ = (14,157 / 1,024,000) M³ > M³ / 729` (`14,157 · 729 = 10,320,453 > 1,024,000`).
- **`k = 4`**: Normalize `M = 1` (need `d² ≥ 1 / 9⁴ = 1 / 6,561`); `x₀ ≥ 1`, `x₁ ≥ max((11/32) x₀, 1 - x₀/4)`, `x₂ ≥ max(c₂ x₁, 1 - e₂(x₀+x₁))`, `x₃ ≥ max(c₃ x₂, 1 - e₃(x₀+x₁+x₂))`.
  - **(H1)** `x₀ x₁ ≥ 3/4` (crossover `x₀ = 32/19`, concave endpoints `3/4` and `352/361 > 3/4`).
  - **(H2)** `x₀ x₁² ≥ 9/16` (on `[1, 32/19]`, `g(x₀) = x₀(1 - x₀/4)²` is strictly concave since `g''(x₀) = -1 + 3x₀/8 ≤ -7/19 < 0`, with endpoints `9/16` and `3872/6859 > 9/16`), hence `x₀ x₁ x₂ ≥ (9/16)(117/1000)`.
  Exhaustive cases:
  1. **`x₀ ≥ 11/5 (= 2.2)`**: `d² ≥ c₁³ c₂² c₃ (11/5)⁴ = 3,467,878,489,647 / 20,480,000,000,000,000 > 1/6,561` (`22,752,750,770,573,967 > 20,480,000,000,000,000`).
  2. **`x₀ + x₁ + x₂ ≤ 33/10 (= 3.3)`**: `x₃ ≥ 1 - (3/10)(33/10) = 1/100`, so by **(H2)** `d² ≥ 1,053 / 1,600,000 > 1/6,561` (`6,908,733 > 1,600,000`).
  3. **`1 ≤ x₀ < 11/5` and `x₀ + x₁ + x₂ > 33/10`**:
     - `x₁ ≥ 19/20`: `x₀ x₁³ ≥ (19/20)³`, so `d² ≥ c₂² c₃ (19/20)³ = 1,220,607,063 / 8,000,000,000,000 > 1/6,561` (`8,008,402,940,343 > 8,000,000,000,000`).
     - `x₁ < 19/20`: `x₂ > 33/10 - 11/5 - 19/20 = 3/20`, so by **(H1)** `d² ≥ (3/4)(13/1000)(3/20)² = 351 / 1,600,000 > 1/6,561` (`2,302,911 > 1,600,000`).
  Hence `‖v‖₂ ≤ 3 · d^{1/4}`.

---

## 5. Worst-Case Work Bound: `W = 48,000` Steps

The worst case is `k = 4`. Independent exact integer prefix-determinant contraction yields `T₁ ≤ 46` (`d₁ ← ⌊(19 d₁ - 1)/32⌋`), `T₂ ≤ ⌊log(M₂²)/log(1/(3/8 + 2⁻¹⁶))⌋ = 50`, `T₃ ≤ ⌊log(M₂³)/log(1/(5/16 + 2⁻¹⁶))⌋ = 64`, and flow conservation yields `47` `j = 1` full, `50` `j = 1` fast, `51` `1 → 2` & `j = 2` full, `64` `j = 2` fast, `65` `2 → 3` & `j = 3` full (`277` outer-loop iterations total). Actual outer-loop dispatch is ≤ `8` steps/iteration; we budget **16 steps/iteration** (`4,432` steps) to include `+8` steps/iteration (`2,216` steps) of scalar load/spill cushion:

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (copy 16 entries + 2× `SelfDot(22)` + `Dot(15)` + 10 init + `BitLen64(17)+1+NormFromLen(10)`) | `107` | `1` | `107` |
| `j = 1` full body (`state(1) + RDivS64(10) + q!=0(1) + VecSubMul(20) + 6 + 4 Lovasz1`) | `42` | `47` | `1,974` |
| `j = 1` fast check (`state(2) + 4 Lovasz1`) | `6` | `50` | `300` |
| `j = 1` swap (`16` col swap + `5` scalar/state + `L<-er0+32(1)` + `while` exit`(3)` + `NormFromLen(10)`) | `35` | `46` | `1,610` |
| `j = 1` swap amortized `L` decrements (`4` ops per decrement: `L-1`, `>>`, `==0`, `L<-L-1`) | `4` | `40` (total) | `160` |
| `1 → 2` transition (`k>2(1) + Mu0FromLam(10) + CoarseSh56(12) + 1 + FPMulSq(7) + SubTerm(7) + 1 + NormFP32Hi8(12) + 1`) | `52` | `51` | `2,652` |
| `j = 2` full body (`Dot2+q1(68)` + `q1/q0+VecSubMul2Norm(57)` + `mu2(30)` + `rnew/Lovasz(39)`) | `194` | `51` | `9,894` |
| `j = 2` fast check (`load(5) + LovaszCmpFast(11)`) | `16` | `64` | `1,024` |
| `j = 2` swap (`16` col swap + `7` state update) | `23` | `50` | `1,150` |
| `2 → 3` transition (`k==4(1) + FPMulSq(7) + SubTerm(7) + NormFP32Hi8(12) + 1`) | `28` | `65` | `1,820` |
| `j = 3` full body (`Dot3+q2(100)` + `q2_upd+q1(49)` + `q1/q0+VecSubMul3Norm(69)` + `mu3(30)` + `rnew/Lovasz(53)`) | `301` | `65` | `19,565` |
| `j = 3` swap (`16` col swap + `7` cache/state update; `lam20/21, mu20/21` updated in place) | `23` | `64` | `1,472` |
| Final argmin (4× `SelfDot(44)` + 10 compares/moves + 8 output copy) | `62` | `1` | `62` |
| **Core arithmetic, swaps & memory subtotal** | | | **`41,790`** |
| Outer loop dispatch (≤ 8/iter) + scalar load/spill cushion (+8/iter) (`277` iterations × `16` steps) | | | **`4,432`** |
| **Total worst-case work** | | | **`46,222 ≤ 48,000`** |

Thus **`W = 48,000`** holds with `1,778` steps of additional margin beyond the `4,432`-step overhead (`48,000 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 2,432` Bits

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words) and all live working memory uses plain signed 64-bit words — with **zero** 128-bit or 192-bit buffers and **zero** bit-packing — fitting in **38 words = 2,432 bits** (`2,432 ≪ 2³²`). The persistent state is `B(16) + d1, g11, lam10, lam20, lam21(5) + r0, r1, r2(6) + mu10, mu20, mu21(3) + state(1) = 31` words (`L` in `j = 1` swap is transient; `cached_rnew2_val, cached_rnew2_e, cached_g22` are lifetime-disjoint from `j = 3` locals; output `v[0..3]` is written after termination when `r0, r1, r2, mu*` are dead). Across all six peak live-memory sites inside `j = 3`:
1. **`ne2` shift (`s <- -ne2; s0 <- g0 << s; g1s <- g1 << s; g2 <- g2 << s`):** `31 + 7 (g0, g1, g2, ne2, s, s0, g1s)` = **`38` words**.
2. **`s1` and `s2`:** `31 + 6 (g0, g1, g2, ne2, s0, g1s/s1) + 1 (MulQ30 p)` = **`38` words**.
3. **`q2 = DivInt(s2, ne2, r2)`:** `29` live persistent (`mu20, mu21` dead) + `2 (g0, g1) + 4 (DivInt)` = **`35` words** (`37` without reclaiming).
4. **`q1 = DivInt(s1, ne1, r1)`:** `27` live persistent + `3 (q2, g0, g1) + 4 (DivInt)` = **`34` words** (`38` without reclaiming).
5. **`VecSubMul3Norm`:** `29` live persistent + `5 (q2, q1, q0, g33, x)` = **`34` words** (`36` without reclaiming).
6. **`SubTermAligned` / `LovaszCmpFast`:** `31` persistent + `5` with dead `t1v/t1e` reuse (`36` words; `7` without reuse → `≤ 38` words) / `4 + 2` (`37` words).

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
- **Worst-case work `W`**: `48,000` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `2,432` bits (`38 × 64-bit` words)
- **Length multiplier `γ`**: `3 / 1` (exact rational `3`)
- **Success probability**: `1` (deterministic `≥ 99%`)
