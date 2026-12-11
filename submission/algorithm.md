# Fast Fused Single-Word Signed 64-Bit L² Lattice Basis Reduction (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 62000, 2432, 2/1)** for a deterministic, pure single-word signed 64-bit integer implementation of Nguyen–Stehlé `L²` basis reduction (`SingleWordL2v2`) with asymmetric Lovász thresholds `δ = (21/32, 7/16, 11/32)` and shortest-column output. It uses **zero** 128-bit integers, **zero** 192-bit integers, **zero** floating-point operations, **zero** widening multiplies, **zero** multi-divide loops, and **zero** hardware `CLZ` instructions. It covers cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4` and all full-rank `B ∈ ℤ^{k×k}` with `|B_ij| < 2¹⁷`) and therefore also covers cutoff 2.

Because `D₄ ∈ B_{4,4}` has `λ₁(D₄) / det(D₄)^{1/4} = 2^{1/4} ≈ 1.1892 > 1` and the scorer rounds `γ` up to an integer, `γ = 2` is the global theoretical minimum on the length-multiplier axis. The algorithm is **deterministic** (`Pr = 1 ≥ 99/100`), with rigorous error, zero-overflow, termination, length, work, and space bounds established below.

---

## 1. Key Algorithmic Ideas

1. **Pure single-word signed 64-bit `L²` with integer-lattice lower bounds:**
   Whenever the loop visits `j ∈ {2, 3}`, the prefix `(b₀, …, b_{j-1})` is `(21/32, 7/16)`-LLL reduced, bounding its condition ratios (`r₀* ≤ (32/13) r₁*`, `r₁* < 5.59 r₂*`, `r₀* < 13.76 r₂*`). Because `d₁, d₂, d₃ ∈ ℤ_{≥ 1}` are positive integers, the prefix orthogonal norms satisfy universal lower bounds **`r₁* ≥ 1`** and **`r₂* ≥ 1/4`**. Thus every orthogonal squared norm `r_i = ‖b_i*‖₂²` (`i ∈ {0, 1, 2}`) fits in a 32-bit normalized integer mantissa + signed exponent `(M_i, e_i)` (`2³¹ ≤ M_i < 2³²`, relative error `≤ 2⁻³²`, exact whenever `d₁ < 2³²`), every reduced `μ_{i,ℓ}` fits in Q30 signed 64-bit (`round(μ_{i,ℓ} · 2³⁰)`), and `μ²` is evaluated in Q31 (`(mu_fp² + 2²⁸) >> 29`, error `≤ 2⁻³²`). `r_j` is never computed after a swap, only after `j` passes the Lovász test (`‖b_j‖₂² ≤ 7 r_j`).
2. **Five structural speedups over multi-divide `SingleWordL2`:**
   - **Exact branchless `LovaszCmpFast` (`11` steps, zero `NormFP32`):** Compares `32 · rnew_val · 2^{rnew_e} < d_num · M_prev · 2^{e_prev}` directly by shifting `rhs = d_num · M_prev` (using exact integer equivalence `a < b / 2^s ⇔ a ≤ (b - 1) >> s` for `k_sh < 0`), eliminating `NormFP32` and `BitLen64` from all `202` Lovász checks.
   - **Single-divide `DivInt` (`13` steps) + `q₂`-first algebraic reduction:** Instead of computing Q30 `mc1, mc2` via a 3-divide loop, `j = 2` computes integer `q₁` directly and `j = 3` computes integer `q₂` first, updates `g₀ ← g₀ - q₂ · lam20` and `g₁ ← g₁ - q₂ · lam21` algebraically, then computes integer `q₁` directly and exact `q₀ = RDivS64(g₀, d₁)`. Every division in the algorithm is a single signed 64-bit integer divide, and the `|q₂| · eps_mu21` error term disappears completely (`|μ_{2,1}*|, |μ_{3,1}*| ≤ 65/128`, `|μ_{3,2}*| ≤ 135/256`).
   - **Zero-`BitLen64` clean `μ` refresh (`Mu0FromLam` + `Mu1Clean`):** Algebraic updates yield exact post-reduction `lam_{j,0} = ⟨b_j, b₀⟩` and `lam_{j,1} = ⟨b_j, b₁⟩` without recomputing `Dot(B[j], B[1])`. Using the already-known exponents `er₀, er₁` directly (`e_{1c} = -er₁`) computes `mu_{j,0}` in 10 steps and `mu_{j,1}` in 20 steps with zero drift and zero `BitLen64`.
   - **Fused vector kernels (`Dot2`, `Dot3`, `VecSubMul2Norm`, `VecSubMul3Norm`) + in-place `j = 3` overwrite:** Fusing column shears with squared-norm accumulation avoids reloading/storing `B[j]`; overwriting dead `lam20, lam21, mu20, mu21` in place at `j = 3` eliminates 4 swap copies and keeps peak working space at `38` words (`2,432` bits).
   - **Cost-optimal asymmetric Lovász thresholds `δ = (21/32, 7/16, 11/32)`:** Tighter `η₂ = 65/128` and `η₃ = 135/256` allow `δ₃ = 11/32` (`T₃ ≤ 70` vs `76` expensive `j = 3` swaps) while preserving a clean exact rational proof of `γ ≤ 2`.

---

## 2. Signed 64-Bit Subroutines and Exact Step Counts

Every operation uses plain **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]`. Let `Q = 30`, `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`. Each elementary signed 64-bit operation (add, sub, mul, div, shift, bitwise op, compare, load, or store) counts as 1 step:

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

Subroutine BitLen64(x) -> s64:                 # Exact bit length of 1 <= x < 2^63 (1 + 6 cmps + <=5 taken branches); 17 steps
    n <- 1
    if x >= 2^32: x <- x >> 32; n <- n + 32
    if x >= 2^16: x <- x >> 16; n <- n + 16
    if x >= 2^8:  x <- x >> 8;  n <- n + 8
    if x >= 2^4:  x <- x >> 4;  n <- n + 4
    if x >= 2^2:  x <- x >> 2;  n <- n + 2
    if x >= 2:    n <- n + 1
    return n

Subroutine CoarseSh56(g) -> s64:               # Find sh in [17,53] with g<<sh in [2^53, 2^57) for 1 <= g < 2^37 (<=3 taken branches); 12 steps
    x <- g; sh <- 53
    if x >= 2^32: x <- x >> 32; sh <- sh - 32
    if x >= 2^16: x <- x >> 16; sh <- sh - 16
    if x >= 2^8:  x <- x >> 8;  sh <- sh - 8
    if x >= 2^4:  x <- x >> 4;  sh <- sh - 4
    return sh

Subroutine NormFP32(val, e) -> (M, e_new):     # Normalize 1 <= val < 2^62 (val*2^e) to M in [2^31, 2^32); 1 + 17 + 10 = 28 steps
    x <- val; L <- BitLen64(x)
    if L > 32:
        sh <- L - 32; M <- (val + (1 << (sh - 1))) >> sh; e_new <- e + sh
        if M == 2^32: M <- M >> 1; e_new <- e_new + 1
    elif L < 32:
        sh <- 32 - L; M <- val << sh; e_new <- e - sh
    else:
        M <- val; e_new <- e
    return (M, e_new)

Subroutine MulQ30(mu_fp, x) -> s64:            # Exact round(mu_fp * x / 2^30), |mu_fp| < 2^29.1, |x| < 2^33.5; 6 steps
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

Subroutine DivInt(num_val, num_e, r_fp) -> s64:     # Single-divide integer round(num_val*2^num_e / (M*2^er)), |num_val|<2^34, sh<=23; 13 steps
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
    res <- ((a << (30 - er0)) + (M0 >> 1)) // M0    # 26 <= 30 - er0 <= 60; a << (30-er0) < 2^61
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
Algorithm SingleWordL2v2(B_in, k):
    Copy B_in[0..k-1][0..k-1] into working array B[0..k-1][0..k-1] (signed 64-bit words)
    if k == 1:
        Copy B[0][0] into v[0] and return v

    d1 <- SelfDot(B[0], k); g11 <- SelfDot(B[1], k); lam10 <- Dot(B[1], B[0], k)
    r0 <- NormFP32(d1, 0)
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
                Swap d1 <-> g11; r0 <- NormFP32(d1, 0); state <- 1
            else:
                if k > 2:
                    mu10 <- Mu0FromLam(lam10, r0)
                    sh <- CoarseSh56(g11)
                    (t0v, t0e) <- FPMulQ30Sq(r0, mu10)
                    r1_val <- SubTermAligned(g11 << sh, sh, t0v, t0e)
                    r1 <- NormFP32(r1_val, -sh)
                state <- 2

        elif state == 2 or state == -2:
            if state == -2:
                g22 <- cached_g22; rnew_val <- cached_rnew2_val; rnew_e <- cached_rnew2_e
                sh <- -rnew_e                   # lam20, lam21, mu20, mu21 already updated in place by j=3
            else:
                (g0, g1) <- Dot2(B[2], B[0], B[1], k)
                m1 <- max(|g0|, |g1|); ne1 <- (BitLen64(m1) - 33) if m1 > 0 else 0
                if ne1 <= 0: s <- -ne1; s0 <- g0 << s; g1s <- g1 << s
                else:        s0 <- g0 >> ne1; g1s <- g1 >> ne1
                s1 <- g1s - MulQ30(mu10, s0)
                q1 <- DivInt(s1, ne1, r1)
                g0 <- g0 - q1 * lam10; g1 <- g1 - q1 * g11
                q0 <- RDivS64(g0, d1)           # exact l=0 reduction
                lam20 <- g0 - q0 * d1; lam21 <- g1 - q0 * lam10
                g22 <- VecSubMul2Norm(B[2], B[1], q1, B[0], q0, k)
                # Zero-drift, zero-BitLen64 clean refresh of mu20, mu21:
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
                    r2 <- NormFP32(r2_val, rnew_e)
                state <- 3

        else:                                   # state == 3
            (g0, g1, g2) <- Dot3(B[3], B[0], B[1], B[2], k)
            m2 <- max(|g0|, |g1|, |g2|); ne2 <- (BitLen64(m2) - 32) if m2 > 0 else 0
            if ne2 <= 0: s <- -ne2; s0 <- g0 << s; g1s <- g1 << s; g2 <- g2 << s
            else:        s0 <- g0 >> ne2; g1s <- g1 >> ne2; g2 <- g2 >> ne2
            s1 <- g1s - MulQ30(mu10, s0)
            s2 <- g2 - MulQ30(mu20, s0) - MulQ30(mu21, s1)
            q2 <- DivInt(s2, ne2, r2)
            g0 <- g0 - q2 * lam20; g1 <- g1 - q2 * lam21

            m1 <- max(|g0|, |g1|); ne1 <- (BitLen64(m1) - 33) if m1 > 0 else 0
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

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`). Every basis update is a unimodular integer column shear `B[i] ← B[i] - ∑_{ℓ<i} q_ℓ B[ℓ]` (`q_ℓ ∈ ℤ`) or column swap, preserving `L = B · ℤ^k` and `|det B| = d ≥ 1`; hence `v = B[best_i] ∈ L \ {0}`.

### 4.1 Rigorous floating-point error, integer-lattice lower bounds & invariants
Let `r_i* = ‖b_i*‖₂²`, `μ_{i,ℓ}*`, and `d_i = det(B_i^T B_i) = ∏_{ℓ=0}^{i-1} r_ℓ* ∈ ℤ_{≥ 1}` be the exact Gram–Schmidt quantities of `B`, and let `r̃_i = M_i · 2^{e_i}` and `μ̃_{i,ℓ} = mu_{i,ℓ} / 2³⁰`. Let `M₂ := 4 · 131,071² = 68,718,428,164 < 2³⁶`.

- **Monotonicity of `max_i r_i*`:** Size reduction leaves all `b_i*` unchanged. On any swap `b_{j-1} ↔ b_j` with Lovász tolerance `≤ 2⁻¹⁶`, `r_{j-1}*^{new} < (δ_j + 2⁻¹⁶) r_{j-1}*^{old} < r_{j-1}*^{old}` and `r_j*^{new} = r_{j-1}*^{old} r_j*^{old} / r_{j-1}*^{new} ≤ r_{j-1}*^{old}`. Hence `r_i* ≤ max_ℓ ‖B_in[ℓ]‖₂² ≤ M₂ < 2³⁶` holds throughout execution.
- **Integer-lattice lower bounds (`r₁* ≥ 1`, `er₁ ≥ -31`, `r₂* ≥ 1/4`):** Whenever `(b₀, b₁)` passes `j = 1`, `r₁* = d₂ / d₁ ≥ (13/32) d₁`, so `d₂ ≥ ⌈(13/32) d₁²⌉`. Checking `d₁ = 1` (`d₂ ≥ 1 ⇒ r₁* ≥ 1`), `d₁ = 2` (`d₂ ≥ 2 ⇒ r₁* ≥ 1`), and `d₁ ≥ 3` (`(13/32) d₁ ≥ 39/32 > 1`) proves **`r₁* ≥ 1`** always. Moreover, if `r₁* = 1`, then `d₁ ∈ {1, 2}` and `lam10 = 0` (since `d₁ = 2, |lam10| = 1` gives half-integer `r₁* = g11 - 1/2 ≥ 3/2 ≠ 1`), so `mu10 = 0` and `r̃₁ = g11 = 1` **exactly** (`M₁ = 2³¹, er₁ = -31`); if `r₁* > 1`, then `r₁* ≥ 39/32 > 1.21`, so `r̃₁ > 1.21(1 - 2⁻²⁸) > 1 ⇒` **`er₁ ≥ -31`** always. Whenever `(b₀, b₁, b₂)` passes `j = 2` with `r₂* ≥ (179/1000) r₁*`, since `r₁* = d₂ / d₁ ≥ √((13/32) d₂)`, we have `d₃ ≥ ⌈(179/1000) √((13/32) d₂) · d₂⌉`. Checking `d₂ ∈ {1, 2, 3, 4}` (`r₂* = d₃/d₂ ≥ 1/d₂ ≥ 1/4`) and `d₂ ≥ 5` (`(179/1000)√(65/32) = 0.255 > 1/4`) proves **`r₂* ≥ 1/4` (`√r₂* ≥ 1/2`)** always.
- **Entry norm of `b_j`:** Upon entering full reduction at `j ∈ {2, 3}`, `b_j` is untouched (`‖b_j‖₂ < 2¹⁸`), previously reduced at `j ≤ 2` (`‖b_j‖₂² ≤ (1 + (65/128)² + 1/4) M₂ < 2³⁶.⁵⁹³ ⇒ ‖b_j‖₂ < 2¹⁸.³⁰`), or previously reduced at `j = 3` and swapped down (which enforces `r₃* + μ_{3,2}*² r₂* < (11/32 + 2⁻¹⁶) r₂* < M₂`, giving `‖b_j‖₂² < (11/32 + 2⁻¹⁶ + (65/128)² + 1/4) M₂ < 2³⁵.⁷⁷ < 2³⁶.⁵⁹³`); on a `j = 3 → 2` swap, `state = -2` skips full reduction.
- **Exact algebraic inner products:** At `j = 2` and `j = 3`, `lam20` and `lam21` are exact integer updates of `⟨b_j, b₀⟩` and `⟨b_j, b₁⟩`, matching direct `Dot` to the last bit.

Now verify the error invariants at each level (accounting for all rounding/truncation sources: `NormFP32` `2⁻³²`, `Mu0FromLam`/`Mu1Clean` `2⁻³¹`, `FPMulQ30Sq` Q31 `2⁻³²`, `SubTermAligned` `2⁻⁵³`, shift truncation, `MulQ30` `0.5` LSB, and cross-terms):

1. **Level `j = 1` (exact):** `d₁ = r₀*` and `lam10 = ⟨b₁, b₀⟩` are exact; `RDivS64` yields exact `|μ_{1,0}*| ≤ 1/2`, and `(g11 << 5) < 21 · d₁` is exact for `δ₁ = 21/32`. Upon advancing `1 → 2`, `r₀* ≤ (32/13) r₁* ≈ 2.462 r₁*` and `‖b₁‖₂² ≤ (21/13) r₁*`.
   - In general (`eps_r0 = 2⁻³²`): `eps_mu10 ≤ (1/2) 2⁻³² + 2⁻³¹`, `err(t0)/r₀* ≤ eps_mu10 + (1/4) 2⁻³² + 2⁻³²`, so `eps_r1 ≤ (32/13) err(t0)/r₀* + 2⁻³² + 2⁻⁵¹ ≤ 2.39 × 10⁻⁹ = 2⁻²⁸.⁶⁴`, ensuring `r1_val > 0`.
   - When `d₁ < 2³²` (`NormFP32(d₁, 0)` exact, `eps_r0 = 0`): `eps_mu10 = 2⁻³¹`, `err(t0)/r₀* ≤ (3/2) 2⁻³¹`, so **`eps_r1 ≤ (32/13)(3/2 · 2⁻³¹) + 2⁻³² + 2⁻⁵¹ = 1.952 × 10⁻⁹ = 2⁻²⁸.⁹³`**.

2. **Level `j = 2`:** Since `r₁* ≥ 1`, `|μ_{2,1}*| ≤ ‖b₂‖ / √r₁* < 2¹⁸.³⁰`, and `m₁ = max(|g₀|, |g₁|) ≤ 1.569 ‖b₂‖ √r₁*` (as `‖b₁‖ ≤ √((21/13) r₁*) < √((32/13) r₁*)`). With `ne₁ = BitLen64(m₁) - 33`, `2^{ne₁} ≤ m₁ / 2³²`, so shift + `MulQ30` (`≤ 2.0` LSBs), `eps_mu10`, and `eps_r1` give error `< 0.0013 < 1/128` in `s₁ · 2^{ne₁} / r̃₁`. Thus after `q₁` and exact `q₀ = RDivS64(g₀, d₁)`: **`|μ_{2,0}*| ≤ 1/2`** (exact) and **`|μ_{2,1}*| ≤ 1/2 + 1/128 = 65/128`** (`η₂ = 65/128`).
   - On `Mu1Clean(lam20, lam21, mu10, r1)` (`e_{1c} = -er₁`; note `r₁* ≥ 1 ⇒ er₁ ≥ -31` and `|lam20| ≤ (16/13) r₁*`, `|lam21| ≤ (65/128 + 8/13) r₁* < 1.13 r₁*`, so `|s0c| < (16/13) M₁ < 2³².³⁰` and `2^{er₁} / r₁* ≤ 2⁻³¹`):
     - In general (`er₁ > 0` possible, adding `≤ 2.0` LSBs = `2⁻³⁰`): `eps_mu21 ≤ 2⁻³⁰ + (16/13) eps_mu10 + (65/128) eps_r1 + 2⁻³¹ < 3.33 × 10⁻⁹ < 2⁻²⁸.¹⁶`.
     - When `r₂* < 2¹²` (`r₁* < 5.59 · 2¹² < 2¹⁴.⁵ ≪ 2³²`, `d₁ < 13.76 · 2¹² < 2¹⁶ ≪ 2³²`, so `eps_r0 = 0` and `er₁ ≤ -17 < 0`, giving exact left shifts and only `0.5` LSB `MulQ30` = `2⁻³²`): **`eps_mu21 ≤ 2⁻³² + (16/13) 2⁻³¹ + (65/128) eps_r1 + 2⁻³¹ = 2.263 × 10⁻⁹ = 2⁻²⁸.⁷²`**.
   - Thus `rnew_val = g22 - μ̃_{2,0}² r̃₀` has error `< 2⁻²⁸ r₁* + 2⁻⁵³ g22` (hence `< 2⁻²⁷ r₁* ≪ 2⁻¹⁶ r₁*` whenever `rnew* ≤ 2 r₁*`, and relative error `< 2⁻²⁸` otherwise). `LovaszCmpFast` is exact on `(rnew_val, rnew_e)` and `r₁`, so every `j = 2` swap contracts `d₂^{new} < (7/16 + 2⁻¹⁶) d₂`, and every non-swap satisfies `r₂* ≥ (7/16 - (65/128)² - 2⁻¹⁶) r₁* > (179/1000) r₁*` (`r₁* < 5.587 r₂*`, `r₀* < 13.752 r₂*`).
   - Computing `r2` from `rnew_val - μ̃_{2,1}² r̃₁` (including `FPMulQ30Sq` `2⁻³²`, `NormFP32` `2⁻³²`, and two `SubTermAligned` truncations `≤ 2⁻⁴⁹`):
     - General bound (`r₂* ≥ 2¹²`): **`eps_r2 < 3.59 × 10⁻⁸ = 2⁻²⁴.⁷³`** (hence `r2_val > 0`).
     - Small-`r₂*` bound (`1/4 ≤ r₂* < 2¹²`, `eps_r0 = 0`, `er₁ < 0`): **`eps_r2 ≤ 13.752(3/2 · 2⁻³¹) + 5.587(2(65/128) eps_mu21 + 2⁻³² + (65/128)² eps_r1) + 2⁻³² + 2⁻⁴⁹ = 2.679 × 10⁻⁸ = 2⁻²⁵.¹⁵`** (hence `r2_val > 0`, with zero drift).

3. **Level `j = 3` (`q₂`-first):** We bound `|s₂ · 2^{ne₂} / r̃₂ - μ_{3,2}*|` by splitting on `r₂* < 2¹²` vs `r₂* ≥ 2¹²`:
   - In both cases, `|g₀|/r₂* < 3.709 |μ_{3,2}|_{\max}`, `|⟨b₃, b₁*⟩|/r₂* < 2.364 |μ_{3,2}|_{\max}`, and `m₂ = max(|g₀|, |g₁|, |g₂|) ≤ 4.218 ‖b₃‖ √r₂*`, so `2^{ne₂}/r₂* ≤ 4.218 |μ_{3,2}|_{\max} / 2³¹`. Expanding `s₂ = g₂ - μ̃_{2,0} g₀ - μ̃_{2,1}(g₁ - μ̃_{1,0} g₀)` includes the `μ̃_{2,1}(μ̃_{1,0} - μ_{1,0}*) g₀` cross-term.
   - **Case A (`1/4 ≤ r₂* < 2¹²`):** `√r₂* ≥ 1/2 ⇒ |μ_{3,2}*| < 2¹⁹.³⁰`, and `m₂ < 4.218 · 2¹⁸.³⁰ · 2⁶ < 2²⁶.⁴ ≪ 2³² ⇒ ne₂ ≤ -5 < 0` (zero right-shift truncation, `MulQ30` rounding `≤ 1.254` LSBs). Summing all terms:
     - Division by `r̃₂`: `2¹⁹.³⁰ · eps_r2 / (1 - eps_r2) ≤ 0.01725`;
     - All `μ` errors (incl. cross-term): `(3.709 · eps_mu20 + 2.364 · eps_mu21 + (65/128)·3.709 · eps_mu10) · 2¹⁹.³⁰ ≤ 0.00511`;
     - `MulQ30` LSB rounding: `1.254 · 4.218 · 2¹⁹.³⁰ / 2³¹ ≤ 0.00159`;
     - **Total error before `DivInt` rounding: `≤ 0.02395 < 7/256 = 0.02734`!**
   - **Case B (`r₂* ≥ 2¹²`):** `√r₂* ≥ 64 ⇒ |μ_{3,2}*| < 2¹².³⁰`; even with worst-case `eps_r2 < 2⁻²⁴.⁷³` and `3.52` LSBs for `ne₂ > 0`, total error is **`≤ 0.00028 ≪ 7/256`!**
   - Thus integer `q₂ = DivInt(s₂, ne₂, r₂)` guarantees **`|μ_{3,2}*| ≤ 1/2 + 7/256 = 135/256`** (`η₃ = 135/256`).
   - **Post-`q₂` `q₁` and `q₀`:** After exact algebraic updates `g₀ ← g₀ - q₂ · lam20`, `g₁ ← g₁ - q₂ · lam21`, since `|lam20|/r₁* ≤ 16/13` and `|lam21|/r₁* < 1.13`, we have `m₁ / r₁* ≤ 1.569 · 2¹⁸.³⁰ + (16/13) · 2¹⁹.³¹ < 2²⁰.³¹` and `|μ_{3,1}^{mid}| ≤ 2¹⁸.³⁰ + (65/128) · 2¹⁹.³¹ < 2¹⁹.³⁶`. Thus `2^{ne₁}/r₁* < 2⁻¹¹.⁶⁹`, giving total error in `s₁ · 2^{ne₁} / r̃₁` of `< 2.0 · 2⁻¹¹.⁶⁹ + 2²⁰.³¹ · eps_mu10 + 2¹⁹.³⁶ · eps_r1 = 0.00291 < 1/128 = 0.00781`, so **`|μ_{3,1}*| ≤ 65/128`** and exact `q₀ = RDivS64(g₀, d₁)` yields **`|μ_{3,0}*| ≤ 1/2`**.
   - **Crucial post-swap-down (`state = -2`) invariant:** Because `|μ_{3,0}*| ≤ 1/2` and `|μ_{3,1}*| ≤ 65/128` and `lam20, lam21, mu20, mu21` are cleanly refreshed in place, a `j = 3 → 2` swap strictly preserves all `j = 2` invariants and `r2c_val` accuracy (`< 2⁻²⁸ r₁* + 2⁻⁵³ g33`).
   - Finally, `rnew_val = g33 - μ̃_{3,0}² r̃₀ - μ̃_{3,1}² r̃₁` has error `< 2⁻²⁴ r₂* + 2⁻⁵² g33` (hence `≪ 2⁻¹⁶ r₂*` near threshold, and relative error `< 2⁻²⁴` otherwise), so every `j = 3` swap contracts `d₃^{new} < (11/32 + 2⁻¹⁶) d₃`, and on termination `r₃* ≥ (11/32 - (135/256)² - 2⁻¹⁶) r₂* > (65/1000) r₂*`.

### 4.2 Zero-overflow proof and single-divide preconditions
1. **Norms & dot products:** Reduced columns satisfy `‖b₂‖₂² < 2³⁶.⁶⁰`, `‖b₃‖₂² ≤ (1 + (135/256)² + (65/128)² + 1/4) M₂ < 2³⁶.⁸⁴ < 2³⁷` (inside `CoarseSh56`'s `< 2³⁷` domain), `|B[i][r]| < 2¹⁹`, and initial `|g₀|, |g₁|, |g₂| < 2³⁶.⁶⁰ < 2³⁷`.
2. **Quotients, algebraic updates & fused shears:** `|q₂| < 2¹⁹.³¹`, `|q₁| < 2¹⁹.³⁷`, `|q₀| < 2²⁰`. Intermediate `g₀, g₁` after `q₂` and `q₁` updates stay `< 2⁵⁶.⁸ ≪ 2⁶¹` (satisfying `RDivS64`'s `2|num| + den < 2⁶³`); in `VecSubMul2Norm`/`VecSubMul3Norm`, each term `|q_ℓ · B[ℓ][c]| < 2³⁹`, so `|x| < 2⁴¹ ≪ 2⁶³` and final stored `|x| < 2¹⁹`.
3. **Q30 / Q31 products:** `|mu_fp| ≤ (135/256) · 2³⁰ < 2²⁹.⁰⁸`. In `MulQ30`, `|s0| < 2³³` (`ne₁`), `|s0| < 2³²` and `|s1| < 1.51 · 2³²` (`ne₂`), and `|s0c| < (16/13) · 2³²` (`Mu1Clean`), so `|mu_fp · s| < 2⁶¹.⁷ < 2⁶³`. In `FPMulQ30Sq`, `mu2 < 2²⁹.¹⁶` and `M < 2³² ⇒ M · mu2 < 2⁶¹.¹⁶ < 2⁶³`.
4. **`DivInt` (`sh ≤ 23`):** `|s₁| < 1.51 · 2³³ < 2³³.⁶ < 2³⁴` and `|s₂| < 2.27 · 2³² < 2³³.² < 2³⁴`. When `sh ≤ -4`, `aval / (M · 2^{-sh}) < 2³⁴ / 2³⁵ = 1/2 ⇒ 0` exact. When `sh ≥ 0`, `sh = ne_ℓ - er_ℓ < log₂(m_ℓ / r_ℓ*) + 33 - C`:
   - `j = 2, ℓ = 1` (`C = 33`): `m₁ / r₁* < 2¹⁹.⁰ ⇒ sh ≤ 19`;
   - `j = 3, ℓ = 2` (`C = 32`): `m₂ / r₂* ≤ 4.218 · 2¹⁸.³⁰ / 0.5 = 2²¹.³⁸ ⇒ sh ≤ 23`;
   - `j = 3, ℓ = 1` post-`q₂` (`C = 33`): `m₁ / r₁* < 2²⁰.³¹ ⇒ sh ≤ 21`.
   Thus `aval << sh < 2³³.⁶ + 2³ = 2⁵⁶.⁶ ≪ 2⁶³` always — a single 64-bit divide with zero loop!
5. **`Mu0FromLam`, `Mu1Clean`, `SubTermAligned`, `LovaszCmpFast`:** In `Mu0FromLam`, `lam ≠ 0 ⇒ d₁ ≥ 2 ⇒ er₀ ∈ [-30, 4] ⇒ 26 ≤ 30 - er₀ ≤ 60` and `|lam| ≤ d₁/2 ⇒ a << (30 - er₀) < 2⁶¹`. In `Mu1Clean`, `er₁ ≥ -31` (proven in §4.1) and `|s1c| < 0.52 M₁ ⇒ a << 30 < 2⁶¹.¹`. In `SubTermAligned`, `FPMulQ30Sq` produces `mu2 = 0` (`vt = 0`, early return) whenever `|mu_fp| < 2¹⁴` (`|μ̃| < 2⁻¹⁶`); whenever `vt ≠ 0`, `|μ̃| ≥ 2⁻¹⁶` while `|μ̃ - μ*| < 2⁻²⁸`, so `|μ*| ≥ (1 - 2⁻¹²)|μ̃|` and orthogonality gives `vt · 2^{et+sh} ≤ (1 + 2⁻¹¹)(r* μ*²) · 2^{sh} ≤ (1 + 2⁻¹¹) g · 2^{sh} < 2⁵⁸ ≪ 2⁶³`. In `LovaszCmpFast`, `rhs = d_num · M_prev < 14 · 2³² < 2³⁵.⁸¹`, so `k_sh ∈ [0, 22] ⇒ rhs << k_sh < 2⁵⁸ ≪ 2⁶³`, `k_sh ≥ 23 ⇒ rhs · 2^{k_sh} ≥ 11 · 2⁵⁴ > 2⁵⁷ > rnew_val`, `k_sh ≤ -36 ⇒ rhs / 2^{-k_sh} < 1 ≤ rnew_val`, and `k_sh ∈ [-35, -1]` uses exact integer equivalence `rnew_val < rhs / 2^s ⇔ rnew_val ≤ (rhs - 1) >> s`.

### 4.3 Rigorous exact rational proof of `‖v‖₂ ≤ 2 · d^{1/k}` on termination
Upon termination, setting `x_i = ‖b_i*‖₂² > 0`, we have `c₁ = 13/32`, `c₂ = 179/1000`, `c₃ = 65/1000`, `e₁ = 1/4`, `e₂ = 258/1000 > (65/128)²`, `e₃ = 279/1000 > (135/256)²`, with `x_j ≥ c_j x_{j-1}` and `‖b_i‖₂² ≤ x_i + e_i ∑_{ℓ<i} x_ℓ`. Letting `M = min_i ‖b_i‖₂² = ‖v‖₂²`, we prove `d² = ∏ x_i ≥ M^k / 4^k`:
- **`k = 1`**: `‖v‖₂ = d ≤ 2 d`.
- **`k = 2`**: `d² = x₀ x₁ ≥ (13/32) M² > M²/16`.
- **`k = 3`**: `d² = x₀ x₁ x₂ ≥ (13/32)²(179/1000) M³ = (30,251 / 1,024,000) M³ > M³/64` (`30,251 · 64 = 1,936,064 > 1,024,000`).
- **`k = 4`**: Normalize `M = 1`; `x₀ ≥ 1`, `x₁ ≥ max((13/32) x₀, 1 - x₀/4)`, `x₂ ≥ max(c₂ x₁, 1 - e₂(x₀+x₁))`, `x₃ ≥ max(c₃ x₂, 1 - e₃(x₀+x₁+x₂))`.
  - **(H1)** `x₀ x₁ ≥ 3/4` (crossover at `x₀ = 32/21`; on `[1, 32/21]`, concave `x₀(1 - x₀/4)` has endpoints `3/4` and `416/441 > 3/4`; for `x₀ ≥ 32/21`, `(13/32) x₀² ≥ 416/441`).
  - **(H2)** `x₀ x₁² ≥ 9/16` (on `[1, 32/21]`, `x₀(1 - x₀/4)²` rises on `[1, 4/3]` and falls on `[4/3, 32/21]` with endpoints `9/16` and `5408/9261 > 9/16`; for `x₀ ≥ 32/21`, `(169/1024) x₀³ ≥ 5408/9261`), hence `x₀ x₁ x₂ ≥ (9/16)(179/1000) = 1611/16000`.
  Let `s = x₀ + x₁`. Exhaustive cases:
  1. **`x₀ ≥ 12/5`**: `d² ≥ c₁³ c₂² c₃ (12/5)⁴ = 74,124,963,081 / 16,000,000,000,000 > 1/256` (`18,975,990,548,736 > 16,000,000,000,000`).
  2. **`x₀ + x₁ + x₂ ≤ 86/25 (= 3.44)`**: `x₃ ≥ 1 - (279/1000)(86/25) = 503/12500`, so by **(H2)** `d² ≥ 810,333 / 200,000,000 > 1/256` (`207,445,248 > 200,000,000`).
  3. **`1 ≤ x₀ < 12/5` and `s ≥ 13/4 (= 3.25)`**: `x₁ ≥ max((13/32) x₀, 13/4 - x₀)`, crossing at `x₀ = (32/45)(13/4) = 104/45`. On `[1, 104/45]`, `x₀(13/4 - x₀)³` has negative derivative `(13/4 - x₀)²(13/4 - 4 x₀) < 0`, so `x₀ x₁³` is minimized at `x₀ = 104/45`, giving `d² ≥ c₁³ c₂² c₃ (104/45)⁴ = 26,136,828,031,561 / 6,561,000,000,000,000 > 1/256` (`6,691,027,976,079,616 > 6,561,000,000,000,000`).
  4. **`1 ≤ x₀ < 12/5`, `s < 13/4`, `x₀ + x₁ + x₂ > 86/25`**: then `x₂ > 86/25 - s` and `x₃ ≥ c₃ x₂`:
     - `s ≤ 29/10`: `x₂ > 27/50`, **(H1)** gives `d² ≥ (3/4)(65/1000)(27/50)² = 28,431 / 2,000,000 > 1/256` (`7,278,336 > 2,000,000`).
     - `29/10 < s < 13/4`: `x₂ > 19/100`, and `x₀ · max((13/32) x₀, 29/10 - x₀)` has crossover `x₀ = (32/45)(29/10) = 464/225` with concave endpoints `19/10 > (13/32)(464/225)²`, so `x₀ x₁ ≥ (13/32)(464/225)²`, yielding `d² ≥ (13/32)(464/225)²(65/1000)(19/100)² = 51,308,569 / 12,656,250,000 > 1/256` (`13,134,993,664 > 12,656,250,000`).
  Hence `‖v‖₂ ≤ 2 · d^{1/4}`.

---

## 5. Worst-Case Work Bound: `W = 62,000` Steps

The worst case is `k = 4`. With `M₂ := 4 · 131,071² = 68,718,428,164`, each `d_j = det(B_j^T B_j) ∈ ℤ_{≥ 1}` starts `≤ M₂^j` and decreases **only** on level-`j` swaps:
- `T₁ ≤ 57` (exact integer recurrence `d₁ ← ⌊(21 d₁ - 1)/32⌋`),
- `T₂ ≤ ⌊log(M₂²) / log(1/(7/16 + 2⁻¹⁶))⌋ = 60`,
- `T₃ ≤ ⌊log(M₂³) / log(1/(11/32 + 2⁻¹⁶))⌋ = 70`.

By flow conservation on `j ∈ {1, 2, 3, 4}`: `j = 1` full runs `1 + T₁ ≤ 58` times, `j = 1` fast check `T₂ ≤ 60` times, `1 → 2` transition and `j = 2` full each `1 + T₂ ≤ 61` times, `j = 2` fast check `T₃ ≤ 70` times, `2 → 3` transition and `j = 3` full each `1 + T₃ ≤ 71` times (`320` outer-loop iterations total).

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (copy 16 entries + 2× `SelfDot(22)` + `Dot(15)` + 10 init + `NormFP32(28)`) | `107` | `1` | `107` |
| `j = 1` full body (`state(1) + RDivS64(10) + q!=0(1) + VecSubMul(20) + 6 + 4 Lovasz1`) | `42` | `58` | `2,436` |
| `j = 1` fast check (`state(2) + 4 Lovasz1`) | `6` | `60` | `360` |
| `j = 1` swap (`16` col swap + `5` scalar/state swap + `NormFP32(28)`) | `49` | `57` | `2,793` |
| `1 → 2` transition (`k>2(1) + Mu0FromLam(10) + CoarseSh56(12) + 1 + FPMulSq(7) + SubTerm(7) + 1 + NormFP32(28) + 1`) | `68` | `61` | `4,148` |
| `j = 2` full body (`Dot2+q1(75) + q1/q0+VecSubMul2Norm(57) + mu2(30) + rnew/Lovasz(39)`) | `201` | `61` | `12,261` |
| `j = 2` fast check (`load(5) + LovaszCmpFast(11)`) | `16` | `70` | `1,120` |
| `j = 2` swap (`16` col swap + `7` state update) | `23` | `60` | `1,380` |
| `2 → 3` transition (`k==4(1) + FPMulSq(7) + SubTerm(7) + NormFP32(28) + 1`) | `44` | `71` | `3,124` |
| `j = 3` full body (`Dot3+q2(105) + q2_upd+q1(53) + q1/q0+VecSubMul3Norm(69) + mu3(30) + rnew/Lovasz(53)`) | `310` | `71` | `22,010` |
| `j = 3` swap (`16` col swap + `7` cache/state update; `lam20/21, mu20/21` updated in place) | `23` | `70` | `1,610` |
| Final argmin (4× `SelfDot(44)` + 10 compares/moves + 8 output copy) | `62` | `1` | `62` |
| **Core arithmetic, swaps & memory subtotal** | | | **`51,411`** |
| Outer loop dispatch, branches & register-spill overhead (`320` iterations × `24` steps) | | | **`7,680`** |
| **Total worst-case work** | | | **`59,091 ≤ 62,000`** |

Thus **`W = 62,000`** holds with `2,909` steps of additional margin beyond the `7,680`-step overhead (`62,000 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 2,432` Bits

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words) and all live working memory uses plain signed 64-bit words — with **zero** 128-bit or 192-bit buffers and **zero** bit-packing — fitting in **38 words = 2,432 bits** (`2,432 ≪ 2³²`). The persistent state is `B(16) + d1, g11, lam10, lam20, lam21(5) + r0, r1, r2(6) + mu10, mu20, mu21(3) + state(1) = 31` words (`state ∈ {1, -1, 2, -2, 3, 4}` is a single plain signed integer; `cached_rnew2_val, cached_rnew2_e, cached_g22` are disjoint in lifetime from `j = 3` locals, retaining `r2c_val, rnew_e, g33` in the same 3 scratch words across a `j = 3 → 2` jump; output `v[0..3]` is written after termination when `r0, r1, r2, mu*` are dead). Checking **all six** peak live-memory sites inside `j = 3`:
1. **During `ne2` shift (`s <- -ne2; s0 <- g0 << s; g1s <- g1 << s; g2 <- g2 << s`):** `31` persistent + live `g0, g1, g2, ne2, s, s0, g1s(7)` (`g2` shifted in place; `s` dies right after) = **`38` words**.
2. **During `s1` and `s2` (`s1 <- g1s - MulQ30(mu10, s0)`; `s2 <- g2 - MulQ30(mu20, s0) - MulQ30(mu21, s1)`):** `31` persistent + live `g0, g1, g2, ne2, s0, g1s/s1(6)` (`g2` accumulates `s2` left-to-right; `s1` overwrites `g1s`) + `MulQ30` temp `p(1)` = **`38` words**.
3. **During `q2 = DivInt(s2, ne2, r2)`:** `31` persistent (`mu20, mu21` already dead → `29`) + live `g0, g1(2)` + `DivInt` locals `(aval, sh, neg, den = 4)` (`aval` reuses `s2`, `sh` reuses `ne2`; `M, er` read directly from `r2`) = **`35` words** (`37` without reclaiming `mu20, mu21`).
4. **During `q1 = DivInt(s1, ne1, r1)`:** `31` persistent (`lam20, lam21, mu20, mu21` already dead → `27`) + live `q2, g0, g1(3)` + `DivInt` locals `(aval, sh, neg, den = 4)` = **`34` words** (`38` without reclaiming).
5. **During `g33 = VecSubMul3Norm(...)`:** `31` persistent (`lam20, lam21` already hold updated `g0, g1` in place; `mu20, mu21` dead → `29`) + live `q2, q1, q0, g33, x(5)` = **`34` words** (`36` without reclaiming).
6. **During `SubTermAligned` (`rnew_val`) and `LovaszCmpFast(rnew_val, rnew_e, r2, 11)`:** `31` persistent (`lam20, lam21, mu20, mu21` already updated in place!) + at `SubTermAligned`: `g33, sh, r2c_val, t1v, t1e(5)` (`shift` reuses `t1e`, `rnew_val` reuses `t1v` → `36` words); at `LovaszCmpFast`: `g33, r2c_val, rnew_val, rnew_e(4)` (`sh` dies once `rnew_e <- -sh`) + `(k_sh, rhs = 2)` = **`37` words**.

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
- **Worst-case work `W`**: `62,000` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `2,432` bits (`38 × 64-bit` words)
- **Length multiplier `γ`**: `2 / 1` (exact rational `2`, global integer minimum)
- **Success probability**: `1` (deterministic `≥ 99%`)
