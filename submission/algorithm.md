# Single-Word Signed 64-Bit L² Lattice Basis Reduction (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 86000, 2560, 2/1)** for a deterministic, pure single-word signed 64-bit integer implementation of Nguyen–Stehlé `L²` basis reduction with asymmetric Lovász thresholds `δ = (5/8, 7/16, 3/8)` and shortest-column output. It uses **zero** 128-bit integers, **zero** 192-bit integers, **zero** floating-point operations, **zero** widening multiplies, and **zero** hardware `CLZ` instructions. It covers cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4` and all full-rank `B ∈ ℤ^{k×k}` with `|B_ij| < 2¹⁷`) and therefore also covers cutoff 2.

Because `D₄ ∈ B_{4,4}` has `λ₁(D₄) / det(D₄)^{1/4} = 2^{1/4} ≈ 1.1892 > 1` and the scorer rounds `γ` up to an integer, `γ = 2` is the global theoretical minimum on the length-multiplier axis. The algorithm is **deterministic** (`Pr = 1 ≥ 99/100`), with rigorous error, zero-overflow, termination, length, work, and space bounds established below.

---

## 1. Key Algorithmic Ideas

1. **Pure single-word signed 64-bit `L²` (zero multi-word arithmetic):**
   Whenever the loop visits `j ∈ {2, 3}`, the prefix `(b_0, …, b_{j-1})` is already `(5/8, 7/16)`-LLL reduced, bounding its condition number by a small constant (`r_0* ≤ (8/3) r_1*`, `r_1* < 5.85 r_2*`, `r_0* < 15.6 r_2*`). Moreover, because `d_1, d_2, d_3 ∈ ℤ_{≥ 1}` are positive integers, the prefix orthogonal norms satisfy universal integer-lattice lower bounds **`r_1* ≥ 1`** and **`r_2* ≥ 1/4`**. Consequently, Gram–Schmidt quantities do **not** require 108–192-bit exact determinants:
   - Each orthogonal squared norm `r_i = ‖b_i*‖²` (`i ∈ {0, 1, 2}`) is stored as a normalized 32-bit integer mantissa and signed exponent `(M_i, e_i)` representing `M_i · 2^{e_i}` with `2³¹ ≤ M_i < 2³²` (`2` signed 64-bit words, relative rounding error `≤ 2⁻³²`; exact whenever `d₁ < 2³²`).
   - Each reduced Gram–Schmidt coefficient `μ_{i,ℓ}` (`|μ_{i,ℓ}| ≤ 17/32`) is stored as a single Q30 signed integer `round(μ_{i,ℓ} · 2³⁰)` (`1` word), and its square `μ²` is computed in Q31 (`(mu_fp² + 2²⁸) >> 29`, error `≤ 2⁻³²`).
   - `r_j` is **never** computed after a swap (where catastrophic cancellation can occur); it is computed **only** after `j` passes the Lovász test, where `‖b_j‖² ≤ 7 · r_j` guarantees at most 3 bits of cancellation.
2. **Exact `ℓ = 0` reduction + zero-drift clean `μ` refresh + single-pass `j = 2, 3`:**
   - Reduction against `b_0` (`ℓ = 0`) uses the **exact** 1-word integer `d₁ = ‖b_0‖²` and exact `RDivS64` at all levels `j ∈ {1, 2, 3}`, keeping `|μ_{j,0}*| ≤ 1/2` exact and enabling an exact 6-step `j = 1` fast check after `j = 2` swaps.
   - After reducing `B[j]` (`j ∈ {2, 3}`), we refresh `μ_{j,0}, μ_{j,1}` directly from the reduced `B[j]` via `DivQ30Unit` (`15` steps, single 64-bit divide since `|μ| < 0.75 ⇒ aval << sh < 2⁶² < 2⁶³`). This prevents any multi-swap precision drift across `j = 3 → 2 → 3` transitions, keeping `|μ_{2,1}*| ≤ 33/64`, `|μ_{3,1}*| ≤ 33/64`, and `|μ_{3,2}*| ≤ 17/32` after a single reduction pass on every eligible basis.
   - Per-level dynamic shifting `e_1 = 33 - bitlen(max(|g_0|, |g_1|))`, `e_2 = 32 - bitlen(max(|g_0|, |g_1|, |g_2|))` prevents a large `r_2` from starving a tiny `r_1` of fractional bits while keeping every product strictly inside signed 64-bit.

---

## 2. Signed 64-Bit Subroutines and Exact Step Counts

Every operation uses plain **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]`. Let `Q = 30`, `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`. Each elementary signed 64-bit operation (add, sub, mul, div, shift, bitwise op, compare, load, or store) counts as 1 step:

```
Subroutine Dot(u, v, k) -> s64:                # Worst case (k=4, unrolled): 8 loads + 4 muls + 3 adds = 15 steps
    acc <- 0
    for c = 0 .. k-1: acc <- acc + u[c] * v[c]
    return acc

Subroutine VecSubMul(dst, src, q, k):          # Worst case (k=4, unrolled): 8 loads + 4 muls + 4 subs + 4 stores = 20 steps
    for c = 0 .. k-1: dst[c] <- dst[c] - q * src[c]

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

Subroutine NormFP32(val, e) -> (M, e_new):     # Normalize 1 <= val < 2^62 (val*2^e) to M in [2^31, 2^32); 17 + 10 = 27 steps
    L <- BitLen64(val)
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

Subroutine DivQ30Unit(num_val, num_e, r_fp) -> s64: # Single-divide Q30 rounding when |num/r| < 0.75 (s <= 6 when sh < 0); 15 steps
    if num_val == 0: return 0
    (M, er) <- r_fp; neg <- (num_val < 0); aval <- |num_val|
    sh <- num_e - er + 30
    if sh >= 0:
        res <- ((aval << sh) + (M >> 1)) // M       # aval << sh < 0.75 * 2^62 < 2^63!
    else:
        s <- -sh
        if s >= 62:   res <- 0
        elif s <= 30: den <- M << s; res <- (aval + (den >> 1)) // den
        else:         den <- M << 30; res <- ((aval >> (s - 30)) + (den >> 1)) // den
    return (-res if neg else res)

Subroutine DivQ30(num_val, num_e, r_fp) -> s64:     # General Q30 rounding for sh <= 52 (<= 2 loop iters, <= 3 divides); 32 steps
    if num_val == 0: return 0
    (M, er) <- r_fp; neg <- (num_val < 0); aval <- |num_val|
    sh <- num_e - er + 30
    if sh <= 0:
        s <- -sh
        if s >= 62:   res <- 0
        elif s <= 30: den <- M << s; res <- (aval + (den >> 1)) // den
        else:         den <- M << 30; res <- ((aval >> (s - 30)) + (den >> 1)) // den
    else:
        q_acc <- aval // M; rem <- aval - q_acc * M; rem_sh <- sh   # rem < M < 2^32 => rem << 30 < 2^62!
        while rem_sh > 0:                           # Runs at most 2 times (proven sh <= 52 <= 60)
            step <- 30 if rem_sh > 30 else rem_sh
            rem_sh <- rem_sh - step; num_step <- rem << step
            if rem_sh == 0:
                q_acc <- (q_acc << step) + ((num_step + (M >> 1)) // M)
            else:
                qp <- num_step // M; rem <- num_step - qp * M; q_acc <- (q_acc << step) + qp
        res <- q_acc
    return (-res if neg else res)

Subroutine RDivS64(num, den) -> s64:           # Exact round(num/den), 2*|num| + den < 2^63 (e.g. |num|, den < 2^61); 10 steps
    anum <- |num|
    if (anum << 1) <= den: return 0
    q <- ((anum << 1) + den) // (den << 1)
    return (-q if num < 0 else q)

Subroutine LovaszCmp(rnew_val, rnew_e, r_prev, d_num) -> bool:   # Check 16*rnew < d_num*r_prev; 27 + 11 = 38 steps
    if rnew_val <= 0: return True
    (M_new, e_new) <- NormFP32(rnew_val, rnew_e)
    (M_prev, e_prev) <- r_prev
    if e_new < e_prev - 10:   return True
    if e_new > e_prev + 10:   return False
    if e_new <= e_prev:       return (M_new << 4) < ((d_num * M_prev) << (e_prev - e_new))
    else:                     return ((M_new << 4) << (e_new - e_prev)) < (d_num * M_prev)
```

---

## 3. Main Algorithm

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷`. Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`.

```
Algorithm SingleWordL2(B_in, k):
    Copy B_in[0..k-1][0..k-1] into working array B[0..k-1][0..k-1] (signed 64-bit words)
    if k == 1:
        Copy B[0][0] into v[0] and return v

    d1 <- Dot(B[0], B[0], k); g11 <- Dot(B[1], B[1], k); lam10 <- Dot(B[1], B[0], k)
    r0 <- NormFP32(d1, 0)
    just_swapped_down <- False; j <- 1

    while j < k:
        if j == 1:
            if just_swapped_down:
                just_swapped_down <- False
            else:
                q <- RDivS64(lam10, d1)
                if q != 0:
                    old_lam10 <- lam10
                    VecSubMul(B[1], B[0], q, k)
                    lam10 <- lam10 - q * d1
                    g11 <- g11 - q * (old_lam10 + lam10)
            if (g11 << 4) < 10 * d1:           # Exact Lovasz j=1: delta_1 = 10/16 = 5/8
                Swap 4-word columns B[0][0..k-1] <-> B[1][0..k-1]
                Swap d1 <-> g11; r0 <- NormFP32(d1, 0)
            else:
                if k > 2:
                    mu10 <- DivQ30Unit(lam10, 0, r0)
                    sh <- CoarseSh56(g11)
                    (t0v, t0e) <- FPMulQ30Sq(r0, mu10)
                    r1_val <- SubTermAligned(g11 << sh, sh, t0v, t0e)
                    r1 <- NormFP32(r1_val, -sh)
                j <- 2

        elif j == 2:
            if just_swapped_down:
                just_swapped_down <- False
                g22 <- cached_g22; rnew_val <- cached_rnew2_val; rnew_e <- cached_rnew2_e
                sh <- -rnew_e                  # lam20, mu20, mu21 already cached from j=3 swap
            else:
                g0 <- Dot(B[2], B[0], k); g1 <- Dot(B[2], B[1], k)
                m1 <- max(|g0|, |g1|); e1 <- (33 - BitLen64(m1)) if m1 > 0 else 0
                if e1 >= 0: s0 <- g0 << e1; g1s <- g1 << e1
                else:       s <- -e1; s0 <- g0 >> s; g1s <- g1 >> s
                s1 <- g1s - MulQ30(mu10, s0)
                mc1 <- DivQ30(s1, -e1, r1)
                q1 <- ((mc1 + Q_HALF) >> 30) if mc1 >= 0 else -((-mc1 + Q_HALF) >> 30)
                if q1 != 0:
                    VecSubMul(B[2], B[1], q1, k)
                    g0 <- g0 - q1 * lam10      # exact update of <b2, b0>
                q0 <- RDivS64(g0, d1)          # exact l=0 reduction
                if q0 != 0:
                    VecSubMul(B[2], B[0], q0, k)
                    g0 <- g0 - q0 * d1
                lam20 <- g0
                # Zero-drift clean refresh of mu20, mu21 on reduced B[2]:
                mu20 <- DivQ30Unit(lam20, 0, r0)
                g1c <- Dot(B[2], B[1], k)
                m1c <- max(|lam20|, |g1c|); e1c <- (33 - BitLen64(m1c)) if m1c > 0 else 0
                if e1c >= 0: s0c <- lam20 << e1c; g1cs <- g1c << e1c
                else:        s <- -e1c; s0c <- lam20 >> s; g1cs <- g1c >> s
                s1c <- g1cs - MulQ30(mu10, s0c)
                mu21 <- DivQ30Unit(s1c, -e1c, r1)

                g22 <- Dot(B[2], B[2], k); sh <- CoarseSh56(g22)
                (t0v, t0e) <- FPMulQ30Sq(r0, mu20)
                rnew_val <- SubTermAligned(g22 << sh, sh, t0v, t0e); rnew_e <- -sh

            if LovaszCmp(rnew_val, rnew_e, r1, 7):   # Lovasz j=2: delta_2 = 7/16
                Swap 4-word columns B[1][0..k-1] <-> B[2][0..k-1]
                lam10 <- lam20; g11 <- g22
                just_swapped_down <- True
                j <- 1
            else:
                if k == 4:
                    (t1v, t1e) <- FPMulQ30Sq(r1, mu21)
                    r2_val <- SubTermAligned(rnew_val, sh, t1v, t1e)
                    r2 <- NormFP32(r2_val, rnew_e)
                j <- 3

        elif j == 3:
            g0 <- Dot(B[3], B[0], k); g1 <- Dot(B[3], B[1], k)
            m1 <- max(|g0|, |g1|); e1 <- (33 - BitLen64(m1)) if m1 > 0 else 0
            if e1 >= 0: s0 <- g0 << e1; g1s <- g1 << e1
            else:       s <- -e1; s0 <- g0 >> s; g1s <- g1 >> s
            s1 <- g1s - MulQ30(mu10, s0)
            mc1 <- DivQ30(s1, -e1, r1)          # g2 not yet live (keeps peak space <= 40 words!)

            g2 <- Dot(B[3], B[2], k)
            m2 <- max(m1, |g2|); e2 <- (32 - BitLen64(m2)) if m2 > 0 else 0
            if e2 >= 0: s0 <- g0 << e2; g1s <- g1 << e2; g2s <- g2 << e2
            else:       s <- -e2; s0 <- g0 >> s; g1s <- g1 >> s; g2s <- g2 >> s
            s1 <- g1s - MulQ30(mu10, s0)
            s2 <- g2s - MulQ30(mu20, s0) - MulQ30(mu21, s1)
            mc2 <- DivQ30(s2, -e2, r2)

            q2 <- ((mc2 + Q_HALF) >> 30) if mc2 >= 0 else -((-mc2 + Q_HALF) >> 30)
            if q2 != 0:
                VecSubMul(B[3], B[2], q2, k)
                mc1 <- mc1 - q2 * mu21; g0 <- g0 - q2 * lam20
            q1 <- ((mc1 + Q_HALF) >> 30) if mc1 >= 0 else -((-mc1 + Q_HALF) >> 30)
            if q1 != 0:
                VecSubMul(B[3], B[1], q1, k)
                g0 <- g0 - q1 * lam10
            q0 <- RDivS64(g0, d1)              # exact l=0 reduction
            if q0 != 0:
                VecSubMul(B[3], B[0], q0, k)
                g0 <- g0 - q0 * d1
            lam30 <- g0

            # Zero-drift clean refresh of mu30, mu31 on reduced B[3]:
            mu30 <- DivQ30Unit(lam30, 0, r0)
            g1c <- Dot(B[3], B[1], k)
            m1c <- max(|lam30|, |g1c|); e1c <- (33 - BitLen64(m1c)) if m1c > 0 else 0
            if e1c >= 0: s0c <- lam30 << e1c; g1cs <- g1c << e1c
            else:        s <- -e1c; s0c <- lam30 >> s; g1cs <- g1c >> s
            s1c <- g1cs - MulQ30(mu10, s0c)
            mu31 <- DivQ30Unit(s1c, -e1c, r1)

            g33 <- Dot(B[3], B[3], k); sh <- CoarseSh56(g33)
            (t0v, t0e) <- FPMulQ30Sq(r0, mu30)
            r2c_val <- SubTermAligned(g33 << sh, sh, t0v, t0e)
            (t1v, t1e) <- FPMulQ30Sq(r1, mu31)
            rnew_val <- SubTermAligned(r2c_val, sh, t1v, t1e); rnew_e <- -sh

            if LovaszCmp(rnew_val, rnew_e, r2, 6):   # Lovasz j=3: delta_3 = 6/16 = 3/8
                Swap 4-word columns B[2][0..k-1] <-> B[3][0..k-1]
                lam20 <- lam30; mu20 <- mu30; mu21 <- mu31
                cached_rnew2_val <- r2c_val; cached_rnew2_e <- rnew_e; cached_g22 <- g33
                just_swapped_down <- True
                j <- 2
            else:
                j <- 4

    best_i <- 0; best_n2 <- Dot(B[0], B[0], k)
    for i = 1 .. k-1:
        n2 <- Dot(B[i], B[i], k)
        if n2 < best_n2: best_n2 <- n2; best_i <- i
    Copy B[best_i][0..k-1] to output vector v and return v
```

---

## 4. Correctness, Error Analysis, Zero-Overflow, and Length Proof

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`). Every basis update is a unimodular integer column shear `B[i] ← B[i] - q B[ℓ]` (`q ∈ ℤ`) or column swap, preserving `L = B · ℤ^k` and `|det B| = d ≥ 1`; hence `v = B[best_i] ∈ L \ {0}`.

### 4.1 Rigorous floating-point error, integer-lattice lower bounds & invariants
Let `r_i* = ‖b_i*‖₂²`, `μ_{i,ℓ}*`, and `d_i = det(B_i^T B_i) = ∏_{ℓ=0}^{i-1} r_ℓ* ∈ ℤ_{≥ 1}` be the exact Gram–Schmidt quantities of `B`, and let `r̃_i = M_i · 2^{e_i}` and `μ̃_{i,ℓ} = mu_{i,ℓ} / 2³⁰`. Let `M₂ := 4 · 131,071² = 68,718,428,164 < 2³⁶`.

- **Monotonicity of `max_i r_i*`:** Size reduction leaves all `b_i*` unchanged. On any swap `b_{j-1} ↔ b_j` with Lovász tolerance `≤ 2⁻¹⁶`, `r_{j-1}*^{new} < (δ_j + 2⁻¹⁶) r_{j-1}*^{old} < r_{j-1}*^{old}` and `r_j*^{new} = r_{j-1}*^{old} r_j*^{old} / r_{j-1}*^{new} ≤ r_{j-1}*^{old}` (since `r_{j-1}*^{new} = r_j*^{old} + (μ_{j,j-1}*)² r_{j-1}*^{old} ≥ r_j*^{old}`). Hence `r_i* ≤ max_ℓ ‖B_in[ℓ]‖₂² ≤ M₂ < 2³⁶` holds throughout execution.
- **Integer-lattice lower bounds (`r_1* ≥ 1`, `r_2* ≥ 1/4`):** Whenever `(b_0, b_1)` passes `j = 1`, `r_1* = d_2 / d_1 ≥ (3/8) d_1`, so `d_2 ≥ ⌈(3/8) d_1²⌉`. Checking `d_1 = 1` (`d_2 ≥ 1 ⇒ r_1* ≥ 1`), `d_1 = 2` (`d_2 ≥ 2 ⇒ r_1* ≥ 1`), `d_1 = 3` (`d_2 ≥ 4 ⇒ r_1* ≥ 4/3`), and `d_1 ≥ 4` (`(3/8) d_1 ≥ 3/2`) proves **`r_1* ≥ 1`** always. Whenever `(b_0, b_1, b_2)` passes `j = 2` with `r_2* ≥ (171/1000) r_1*`, since `r_1* = d_2 / d_1 ≥ √((3/8) d_2)`, we have `d_3 ≥ ⌈(171/1000) √((3/8) d_2) · d_2⌉`. Checking `d_2 ∈ {1, 2, 3, 4}` (`r_2* = d_3/d_2 ≥ 1/d_2 ≥ 1/4`), `d_2 = 5` (`d_3 ≥ ⌈1.17⌉ = 2 ⇒ r_2* ≥ 2/5`), and `d_2 ≥ 6` (`(171/1000)√(18/8) = 0.2565 > 1/4`) proves **`r_2* ≥ 1/4` (`√r_2* ≥ 1/2`)** always.
- **Entry norm of `b_j`:** Upon entering full reduction at `j ∈ {2, 3}`, `b_j` is either an untouched input column (`‖b_j‖₂ < 2¹⁸`) or was reduced at `j - 1 ≤ 2` (`‖b_j‖₂² ≤ (1 + (33/64)² + 1/4) M₂ < 2³⁶.⁶⁰⁰² ⇒ ‖b_j‖₂ < 2¹⁸.³¹`); on a `j = 3 → 2` swap, `just_swapped_down = True` skips full reduction.

Now verify the error invariants at each level (explicitly accounting for **all** rounding/truncation sources: `NormFP32` `2⁻³²`, `DivQ30Unit`/`DivQ30` `2⁻³¹`, `FPMulQ30Sq` Q31 `mu2` `2⁻³²`, `SubTermAligned` `2⁻⁵³`, `e_1/e_2` shift truncation, `MulQ30` `0.5` LSB, and cross-terms):

1. **Level `j = 1` (exact):** `d₁ = r_0*` and `lam10 = ⟨b_1, b_0⟩` are exact; `RDivS64` yields exact `|μ_{1,0}*| ≤ 1/2` (`η₁ = 1/2`), and `(g11 << 4) < 10 · d₁` is exact for `δ₁ = 5/8`. Upon advancing `1 → 2`, `r_0* ≤ (8/3) r_1*` and `‖b_1‖² ≤ (5/3) r_1*`.
   - In general (`eps_r0 = 2⁻³²`): `eps_mu10 ≤ (1/2) 2⁻³² + 2⁻³¹`, `err(t0)/r_0* ≤ 2(1/2) eps_mu10 + (1/4) 2⁻³² + 2⁻³² (FPMulQ30Sq)`, so `eps_r1 ≤ (8/3) err(t0)/r_0* + 2⁻³² + 2⁻⁵¹ < 2⁻²⁸.⁴⁶` (`2.72 × 10⁻⁹`), ensuring `r1_val > 0`.
   - When `d₁ < 2³²` (`NormFP32(d₁, 0)` is **exact**, `eps_r0 = 0`): `eps_mu10 = 2⁻³¹`, `err(t0)/r_0* ≤ 2⁻³¹ + 2⁻³²`, so **`eps_r1 ≤ (8/3)(3/2 · 2⁻³¹) + 2⁻³² + 2⁻⁵¹ = 2.10 × 10⁻⁹ = 2⁻²⁸.⁸³`**.

2. **Level `j = 2`:** Because `r_1* ≥ 1`, `|μ_{2,1}*| ≤ ‖b_2‖ / √r_1* < 2¹⁸.³¹`, and `max(|g_0|, |g_1|) ≤ 2.46 ‖b_2‖ √r_1*`. With `e_1 = 33 - bitlen(m_1)`, `2⁻^{e_1} ≤ m_1 / 2³²`, so the shift + `MulQ30` error (at most `2.0` LSBs even if `e_1 < 0`), `eps_mu10`, and `eps_r1` give `|mc1/2³⁰ - μ_{2,1}*| < 0.0026 < 1/64`. Thus after `q1` and exact `q0 = RDivS64(g0, d1)`: **`|μ_{2,0}*| ≤ 1/2`** (exact) and **`|μ_{2,1}*| ≤ 1/2 + 1/64 = 33/64`** (`η₂ = 33/64`).
   - On the clean refresh of already-reduced `B[2]` (where `|lam20| ≤ (1/2) r_0* ≤ (4/3) r_1*` and `|g1c| ≤ (33/64) r_1* + (1/4) r_0* < 1.19 r_1*`, so `m1c ≤ (4/3) r_1*`), `2⁻^{e1c} / r_1* ≤ (4/3) 2⁻³²`:
     - In general: `eps_mu21 ≤ 2.0·(4/3)·2⁻³² + (4/3) eps_mu10 + (33/64) eps_r1 + 2⁻³¹ < 3.27 × 10⁻⁹ < 2⁻²⁸.¹⁸`.
     - When `r_2* < 2¹²` (which implies `r_1* < 5.85 · 2¹² < 2¹⁴.⁶` and `d₁ < 15.6 · 2¹² < 2¹⁶ ≪ 2³²`, so `eps_r0 = 0` and `e1c ≥ 18 > 0`, giving only `0.5` LSB `MulQ30` rounding): **`eps_mu21 ≤ (2/3) 2⁻³² + (4/3) 2⁻³¹ + (33/64) eps_r1 + 2⁻³¹ = 2.32 × 10⁻⁹ = 2⁻²⁸.⁶⁸`**.
   - Thus `rnew_val = g22 - μ̃_{2,0}² r̃_0` has error `< 2⁻²⁸ r_1* + 2⁻⁵³ g22` (hence `< 2⁻²⁷ r_1* ≪ 2⁻¹⁶ r_1*` whenever `rnew* ≤ 2 r_1*`, and relative error `< 2⁻²⁸` otherwise), so every `j = 2` swap (including `rnew_val ≤ 0`) satisfies `d₂^{new} < (7/16 + 2⁻¹⁶) d₂`, and every non-swap satisfies `r_2* ≥ (7/16 - (33/64)² - 2⁻¹⁶) r_1* > (171/1000) r_1*` (`r_1* < 5.85 r_2*`, `r_0* < 15.6 r_2*`).
   - Computing `r2` from `rnew_val - μ̃_{2,1}² r̃_1` (including `FPMulQ30Sq` `2⁻³²`, `NormFP32` `2⁻³²`, and two `SubTermAligned` truncations `≤ 2⁻⁴⁹`):
     - General bound (`r_2* ≥ 2¹²`): **`eps_r2 < 4.63 × 10⁻⁸ = 2⁻²⁴.³⁶`** (hence `r2_val > 0`).
     - Small-`r_2*` bound (`1/4 ≤ r_2* < 2¹²`, so `eps_r0 = 0`, `e1c > 0`): `err(t1)/r_1* ≤ 2(33/64) eps_mu21 + 2⁻³² + (33/64)² eps_r1`, giving **`eps_r2 ≤ 15.6·(3/2 · 2⁻³¹) + 5.85·err(t1)/r_1* + 2⁻³² + 2⁻⁴⁹ = 2.976 × 10⁻⁸ = 2⁻²⁵.⁰⁰`** (hence `r2_val > 0`, with zero multi-swap drift).

3. **Level `j = 3`:** We bound `|mc2/2³⁰ - μ_{3,2}*|` by splitting on `r_2* < 2¹²` vs `r_2* ≥ 2¹²`:
   - In both cases, `|g_0|/r_2* < 3.95 |μ_{3,2}|_{\max}`, `|⟨b_3, b_1*⟩|/r_2* < 2.42 |μ_{3,2}|_{\max}`, and `m_2 = max(|g_0|, |g_1|, |g_2|) ≤ 4.40 ‖b_3‖ √r_2*`, so `2⁻^{e_2} / r_2* ≤ 4.40 |μ_{3,2}|_{\max} / 2³¹`. Expanding `s_2 = g_2 - μ̃_{2,0} g_0 - μ̃_{2,1}(g_1 - μ̃_{1,0} g_0)` explicitly includes the `μ̃_{2,1}(μ̃_{1,0} - μ_{1,0}*) g_0` cross-term.
   - **Case A (`1/4 ≤ r_2* < 2¹²`):** Here `√r_2* ≥ 1/2`, so `|μ_{3,2}*| < 2¹⁸.³¹ / 0.5 = 2¹⁹.³¹`, and `m_2 ≤ 4.40 · 2¹⁸.³¹ · 2⁶ < 2²⁶.⁵ ≪ 2³² ⇒ e_2 ≥ 5 > 0` (zero right-shift truncation on `g_0, g_1, g_2`, so `MulQ30` rounding contributes at most `0.5 + 0.5 + (33/64)·0.5 < 1.26` LSBs). Summing all terms:
     - Division by `r̃_2`: `2¹⁹.³¹ · eps_r2 / (1 - eps_r2) ≤ 0.01934`;
     - All `μ` errors (incl. cross-term): `(3.95 · eps_mu20 + 2.42 · eps_mu21 + (33/64)·3.95 · eps_mu10) · 2¹⁹.³¹ ≤ 0.00546`;
     - `MulQ30` LSB rounding + `DivQ30`: `1.26 · 4.40 · 2¹⁹.³¹ / 2³¹ + 2⁻³¹ ≤ 0.00169`;
     - **Total error in `mc2 / 2³⁰`: `≤ 0.01934 + 0.00546 + 0.00169 = 0.02649 < 1/32 = 0.03125`!**
   - **Case B (`r_2* ≥ 2¹²`):** Here `√r_2* ≥ 64`, so `|μ_{3,2}*| < 2¹⁸.³¹ / 64 = 2¹².³¹`. Even with worst-case `eps_r2 < 2⁻²⁴.³⁶` and `3.54` LSBs for `e_2 < 0`, total error in `mc2 / 2³⁰` is **`≤ 0.00034 ≪ 1/32`!**
   - For `ℓ = 1`: in both cases, `err(mc1) + |q_2| · eps_mu21 ≤ 0.00151 + 0.00172 = 0.00323 < 1/64`, so **`|μ_{3,1}*| ≤ 1/2 + 1/64 = 33/64`**. Exact `q_0 = RDivS64(g_0, d_1)` yields **`|μ_{3,0}*| ≤ 1/2`**.
   - **Crucial `just_swapped_down` invariant:** Because `|μ_{3,1}*| ≤ 33/64` (and `|μ_{3,0}*| ≤ 1/2`), when a `j = 3` swap moves `B[3]` down to `B[2]` and skips size reduction at `j = 2`, the new `B[2]` **strictly preserves** `|μ_{2,0}*| ≤ 1/2` and `|μ_{2,1}*| ≤ 33/64`, and its clean refresh of `mu30, mu31` preserves `eps_mu20, eps_mu21` and `r2c_val` accuracy (`< 2⁻²⁸ r_1* + 2⁻⁵³ g33`, hence `≪ 2⁻¹⁶ r_1*` near threshold).
   - Finally, `rnew_val = g33 - μ̃_{3,0}² r̃_0 - μ̃_{3,1}² r̃_1` has error `< 2⁻²⁴ r_2* + 2⁻⁵² g33` (hence `< 2⁻²³ r_2* ≪ 2⁻¹⁶ r_2*` whenever `rnew* ≤ 2 r_2*`, and relative error `< 2⁻²⁴` otherwise), so every `j = 3` swap contracts `d₃^{new} < (3/8 + 2⁻¹⁶) d₃`, and on termination `r_3* ≥ (3/8 - (17/32)² - 2⁻¹⁶) r_2* > (92/1000) r_2*`.

### 4.2 Zero-overflow proof and `DivQ30` iteration bound (`sh ≤ 52`)
1. **Norms & dot products:** Reduced columns satisfy `‖b_2‖₂² ≤ (1 + (33/64)² + 1/4) M₂ < 2³⁶.⁶¹`, `‖b_3‖₂² ≤ (1 + (17/32)² + (33/64)² + 1/4) M₂ < 2³⁶.⁸⁵ < 2³⁷` (inside `CoarseSh56`'s `< 2³⁷` domain), `|B[i][r]| < 2¹⁹`, and `|g| < 2³⁶.⁶¹ < 2³⁷`.
2. **Quotients & `VecSubMul`:** `|q_2| < 2¹⁹.³²`, `|q_1| < 2¹⁹.³²`, `|q_0| < 2²⁰`, so intermediate coordinates stay `< 2⁴⁰ ≪ 2⁶³`, `|g0 - q2·lam20 - q1·lam10| < 2⁵⁶ ≪ 2⁶¹` (satisfying `RDivS64`'s `2|num| + den < 2⁶³`), and `|mc1 - q2·mu21| < 2⁵⁰ ≪ 2⁶³`.
3. **Q30 / Q31 products:** `|mu_fp| ≤ (17/32)·2³⁰ < 2²⁹.⁰⁹`. In `MulQ30`, `e_1` ensures `|s0| < 2³³` and `e_2` ensures `|s0| < 2³²`, `|s1| < 1.54 · 2³² < 2³².⁶³ ⇒ |mu_fp · s| < 2⁶¹.⁷² < 2⁶³`. In `FPMulQ30Sq`, `mu2 = (mu_fp² + 2²⁸) >> 29 < 2²⁹.¹⁸` and `M < 2³² ⇒ M · mu2 < 2⁶¹.¹⁸ < 2⁶³`.
4. **`DivQ30Unit` and `DivQ30` (`sh ≤ 52`):** In `DivQ30Unit`, `|num/r| < 0.75` and `M < 2³² ⇒ aval << sh < 0.75 · 2⁶² < 2⁶³` (and when `sh < 0`, `s = -sh ≤ 6`). In `DivQ30(s_ℓ, -e_ℓ, r_ℓ)`, `e_ℓ = C - bitlen(m_ℓ)` (`C = 33` for `ℓ = 1`, `32` for `ℓ = 2`) and `er_ℓ = ⌊log₂ r_ℓ*⌋ - 31`, so `sh = -e_ℓ - er_ℓ + 30 < log₂(m_ℓ / r_ℓ*) + 63 - C`:
   - `ℓ = 1` (`C = 33`, `r_1* ≥ 1`): `m_1 / r_1* ≤ 2.46 · 2¹⁸.³¹ / 1 = 2¹⁹.⁶¹ ⇒ sh ≤ 49`;
   - `ℓ = 2` (`C = 32`, `r_2* ≥ 1/4`): `m_2 / r_2* ≤ 4.40 · 2¹⁸.³¹ / 0.5 = 2²¹.⁴⁵ ⇒ sh ≤ 52`.
   Hence `sh ≤ 52 ≤ 60` always, so the `while rem_sh > 0` loop runs **at most 2 times** (`≤ 3` divides total), with `rem < M < 2³² ⇒ rem << 30 < 2⁶² < 2⁶³`.
5. **`SubTermAligned` and `LovaszCmp`:** `CoarseSh56` places `g << sh ∈ [2⁵³, 2⁵⁷)`. By orthogonality of `b_0*, b_1*, b_2*`, every subtracted term `(μ_{j,ℓ}*)² r_ℓ*` satisfies `≤ ‖b_j‖₂² = g`, so `vt << shift ≤ (1 + 2⁻²⁴)(g << sh) < 2⁵⁸ ≪ 2⁶³`. In `LovaszCmp`, `M_new << 4 < 2³⁶` and `d_num · M_prev < 2³⁶`, shifted by `≤ 10` bits is `< 2⁴⁶ ≪ 2⁶³`.

### 4.3 Rigorous exact rational proof of `‖v‖₂ ≤ 2 · d^{1/k}` on termination
Upon termination, setting `x_i = ‖b_i*‖₂² > 0`, we have `c₁ = 3/8`, `c₂ = 171/1000`, `c₃ = 92/1000`, `e₁ = 1/4`, `e₂ = 266/1000 > (33/64)²`, `e₃ = 283/1000 > (17/32)²`, with `x_j ≥ c_j x_{j-1}` and `‖b_i‖₂² ≤ x_i + e_i ∑_{ℓ<i} x_ℓ`. Letting `M = min_i ‖b_i‖₂² = ‖v‖₂²`, we prove `d² = ∏ x_i ≥ M^k / 4^k`:
- **`k = 1`**: `‖v‖₂ = d ≤ 2 d`.
- **`k = 2`**: `d² = x_0 x₁ ≥ (3/8) M² > M²/16`.
- **`k = 3`**: `d² = x_0 x₁ x₂ ≥ (3/8)²(171/1000) M³ = (1539 / 64,000) M³ > M³/64` (`1539 · 64 = 98,496 > 64,000`).
- **`k = 4`**: Normalize `M = 1`; `x_0 ≥ 1`, `x₁ ≥ max((3/8) x_0, 1 - x_0/4)`, `x₂ ≥ max(c₂ x₁, 1 - e₂(x_0+x₁))`, `x₃ ≥ max(c₃ x₂, 1 - e₃(x_0+x₁+x₂))`.
  - **(H1)** `x_0 x₁ ≥ 3/4` (on `[1, 8/5]`, concave `x_0(1 - x_0/4)` has endpoints `3/4` and `24/25`; for `x_0 ≥ 8/5`, `(3/8) x_0² ≥ 24/25`).
  - **(H2)** `x_0 x₁² ≥ 9/16` (on `[1, 8/5]`, `x_0(1 - x_0/4)²` rises on `[1, 4/3]` and falls on `[4/3, 8/5]` with endpoints `9/16` and `72/125 > 9/16`; for `x_0 ≥ 8/5`, `(9/64) x_0³ ≥ 72/125`), hence `x_0 x₁ x₂ ≥ (9/16)(171/1000) = 1539/16000`.
  Let `s = x_0 + x₁`. Exhaustive cases:
  1. **`x_0 ≥ 12/5`**: `d² ≥ c₁³ c₂² c₃ (12/5)⁴ = 1,470,851,541 / 312,500,000,000 > 1/256` (`376,537,994,496 > 312,500,000,000`).
  2. **`x_0 + x₁ + x₂ ≤ 169/50 (= 3.38)`**: `x₃ ≥ 1 - (283/1000)(169/50) = 2173/50000`, so by **(H2)** `d² ≥ 3,344,247 / 800,000,000 > 1/256` (`856,127,232 > 800,000,000`).
  3. **`1 ≤ x_0 < 12/5` and `s ≥ 16/5 (= 3.20)`**: `x₁ ≥ max((3/8) x_0, 16/5 - x_0)`, crossing at `x_0 = (8/11)(16/5) = 128/55`. On `[1, 128/55]`, `x_0(16/5 - x_0)³` has negative derivative `(16/5 - x_0)²(16/5 - 4 x_0) < 0`, so `x_0 x₁³` is minimized at `x_0 = 128/55`, giving `d² ≥ c₁³ c₂² c₃ (128/55)⁴ = 74,377,875,456 / 17,872,314,453,125 > 1/256` (`19,040,736,116,736 > 17,872,314,453,125`).
  4. **`1 ≤ x_0 < 12/5`, `s < 16/5`, `x_0 + x₁ + x₂ > 169/50`**: then `x₂ > 169/50 - s` and `x₃ ≥ c₃ x₂`:
     - `s ≤ 29/10`: `x₂ > 12/25`, **(H1)** gives `d² ≥ (3/4)(92/1000)(12/25)² = 1,242 / 78,125 > 1/256` (`317,952 > 78,125`).
     - `29/10 < s < 16/5`: `x₂ > 9/50`, and `x_0 · max((3/8) x_0, 29/10 - x_0)` has crossover `x_0 = 116/55` with concave endpoints `19/10 > (3/8)(116/55)²`, so `x_0 x₁ ≥ (3/8)(116/55)²`, yielding `d² ≥ (3/8)(116/55)²(92/1000)(9/50)² = 4,700,349 / 945,312,500 > 1/256` (`1,203,289,344 > 945,312,500`).
  Hence `‖v‖₂ ≤ 2 · d^{1/4}`.

---

## 5. Worst-Case Work Bound: `W = 86,000` Steps

The worst case is `k = 4`. With `M₂ := 4 · 131,071² = 68,718,428,164`, each `d_j = det(B_j^T B_j) ∈ ℤ_{≥ 1}` starts `≤ M₂^j` and decreases **only** on level-`j` swaps:
- `T₁ ≤ 51` (exact integer recurrence `d₁ ← ⌊(10 d₁ - 1)/16⌋`),
- `T₂ ≤ ⌊log(M₂²) / log(1/(7/16 + 2⁻¹⁶))⌋ = 60`,
- `T₃ ≤ ⌊log(M₂³) / log(1/(6/16 + 2⁻¹⁶))⌋ = 76`.

By flow conservation on `j ∈ {1, 2, 3, 4}`: `j = 1` full runs `1 + T₁ ≤ 52` times, `j = 1` fast check `T₂ ≤ 60` times, `1 → 2` transition and `j = 2` full each `1 + T₂ ≤ 61` times, `j = 2` fast check `T₃ ≤ 76` times, `2 → 3` transition and `j = 3` full each `1 + T₃ ≤ 77` times (`326` outer-loop iterations total).

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (copy 16 entries + 3× `Dot` + 10 init + `NormFP32(27)`) | `32 + 45 + 10 + 27 = 114` | `1` | `114` |
| `j = 1` full body (`flag(1) + RDivS64(10) + q!=0(1) + VecSubMul(20) + 6 + 4 Lovasz1`) | `42` | `52` | `2,184` |
| `j = 1` fast check (`2 flag + 4 Lovasz1`) | `6` | `60` | `360` |
| `j = 1` swap (`16` col swap + `4` scalar swap + `NormFP32(27)`) | `47` | `51` | `2,397` |
| `1 → 2` transition (`k>2(1) + DivQ30Unit(15) + CoarseSh56(12) + 1 + FPMulSq(7) + SubTerm(7) + 1 + NormFP32(27) + 1`) | `72` | `61` | `4,392` |
| `j = 2` full body (`flag(1) + 2·Dot+mc1(99) + q1/q0(62) + mu2_clean(82) + rnew/Lovasz(81)`) | `325` | `61` | `19,825` |
| `j = 2` fast check (`flag/load(6) + LovaszCmp(38)`) | `44` | `76` | `3,344` |
| `j = 2` swap (`16` col swap + `8` state update) | `24` | `60` | `1,440` |
| `2 → 3` transition (`k==4(1) + FPMulSq(7) + SubTerm(7) + NormFP32(27) + 1`) | `43` | `77` | `3,311` |
| `j = 3` full body (`2·Dot+mc1(99) + Dot+mc2(97) + q2/q1/q0(91) + mu3_clean(82) + rnew/Lovasz(95)`) | `464` | `77` | `35,728` |
| `j = 3` swap (`16` col swap + `12` state/cache update) | `28` | `76` | `2,128` |
| Final argmin (4× `Dot(60)` + 8 compares + 8 output copy) | `76` | `1` | `76` |
| **Core arithmetic, swaps & memory subtotal** | | | **`75,299`** |
| Outer loop dispatch, branches & register-spill overhead (`326` iterations × `24` steps) | | | **`7,824`** |
| **Total worst-case work** | | | **`83,123 ≤ 86,000`** |

Thus **`W = 86,000`** holds with `2,877` steps of additional margin beyond the `7,824`-step overhead (`86,000 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 2,560` Bits

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words) and all live working memory uses standard 64-bit signed words — with **zero** 128-bit or 192-bit buffers — fitting in **40 words = 2,560 bits** (`2,560 ≪ 2³²`). Checking **all four** peak live-memory sites inside `j = 3` (note `g11` is dead throughout `j = 2, 3`; `cached_rnew2_val, cached_rnew2_e, cached_g22` are disjoint in lifetime from `j = 3` locals, retaining `r2c_val, rnew_e, g33` in the same 3 scratch words across a `j = 3 → 2` jump; and output `v[0..3]` is written only after termination when `r0, r1, r2, mu*, cached_*` are dead):
1. **During `mc1 = DivQ30(s1, -e1, r1)`** (note `g2` is computed *after* this call!): persistent `B(16) + d1, lam10, lam20(3) + r0, r1, r2(6) + mu10, mu20, mu21(3) + ctrl(1) = 29` words, plus live `g0, g1, m1(3)` and `DivQ30` locals (`M, er` are read directly from persistent `r1`; `qp` reuses `aval`/`rem`, leaving `neg, rem_sh, q_acc, rem, step, num_step = 6`–`7` locals) = **`38`–`39` words** (`40` even keeping dead `g11` allocated).
2. **During `mc2 = DivQ30(s2, -e2, r2)`:** `29` persistent + live `g0, mc1(2)` (`g1, g2, m1, m2` are dead once `s2` is formed) + `6`–`7` `DivQ30` locals = **`37`–`38` words**.
3. **During `mu31 = DivQ30Unit(s1c, -e1c, r1)`:** `29` persistent + `lam30, mu30(2)` + `5` `DivQ30Unit` locals = **`36` words**.
4. **During `LovaszCmp(rnew_val, rnew_e, r2, 6)`:** `29` persistent (in fact `lam20, mu20, mu21` are already dead here, leaving `26`) + `lam30, mu30, mu31, g33, r2c_val, rnew_val, rnew_e(7)` (`sh` dies once `rnew_e <- -sh`) + `3` `NormFP32`/`LovaszCmp` locals `(L, M_new, e_new)` = **`36` words** (`39` without reclaiming dead `lam20, mu20, mu21`, and `40` even keeping dead `g11` allocated).

| Component (Conservative Peak Envelope inside `j = 3`) | Live Storage (64-bit words) | Bits |
| :--- | :---: | :---: |
| Working basis `B[0..3][0..3]` | `16` | `1,024` |
| Persistent exact integers (`d1, g11, lam10, lam20`; `g11` dead in `j = 2, 3`) | `4` | `256` |
| Normalized orthogonal norms `r0, r1, r2` (`(M_i, e_i)` pairs) | `6` | `384` |
| Persistent Q30 coefficients (`mu10, mu20, mu21`) | `3` | `192` |
| Control state (`j: 3b`, `just_swapped_down: 1b` in 1 word) | `1` | `64` |
| Peak `j = 3` locals & subroutine temps (envelope across `mc1`, `mc2`, `mu31`, `LovaszCmp`, `cached_*`) | `10` | `640` |
| **Total worst-case working space** | **`40` words** | **`2,560` bits** |

Thus **`S = 2,560` bits (`40 × 64-bit` words)** is an exact, conservative worst-case bound.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `86,000` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `2,560` bits (`40 × 64-bit` words)
- **Length multiplier `γ`**: `2 / 1` (exact rational `2`, global integer minimum)
- **Success probability**: `1` (deterministic `≥ 99%`)
