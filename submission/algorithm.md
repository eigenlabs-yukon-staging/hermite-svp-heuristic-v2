# 14-Word (896-Bit) Bit-Packed Single-Word 64-Bit L² Lattice Basis Reduction (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 138000, 896, 2/1)** for `MicroSpaceL2`, a deterministic, pure single-word signed 64-bit integer implementation of Nguyen–Stehlé `L²` basis reduction with asymmetric Lovász thresholds `δ = (21/32, 7/16, 11/32)` and shortest-column output that fits the entire 4D basis reduction state, Gram–Schmidt representation, and all scratch temporaries into **only 14 signed 64-bit words (896 bits)** beyond the read-only input. It uses **zero** 128-bit integers, **zero** 192-bit integers, **zero** floating-point operations, **zero** widening multiplies, **zero** multi-divide loops, and **zero** hardware `CLZ` instructions. It covers cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4` and all full-rank `B ∈ ℤ^{k×k}` with `|B_ij| < 2¹⁷`) and therefore also covers cutoff 2.

Because `D₄ ∈ B_{4,4}` has `λ₁(D₄) / det(D₄)^{1/4} = 2^{1/4} ≈ 1.1892 > 1` and the scorer rounds `γ` up to an integer, `γ = 2` is the global theoretical minimum on the length-multiplier axis. The algorithm is **deterministic** (`Pr = 1 ≥ 99/100`), with rigorous 20-bit/62-bit packing, floating-point error, zero-overflow, termination, exact rational `γ = 2` length, work, and 14-word (896-bit) register-schedule bounds established below.

---

## 1. Key Algorithmic Ideas

1. **14-word (896-bit) architecture: 9 persistent words (`W[0..5], p0, p1, p2`) + 5 scratch registers (`t0..t4`):**
   - **20-bit non-negative basis packing (`W[0..5]`, `6` words):** Every initial or fully-reduced basis entry satisfies `|B[c][r]| ≤ ‖b_c‖₂ < 350,327 < 2¹⁹ = 524,288`. Biasing by `BIAS20 = 2¹⁹` packs 3 entries (`60 < 63` bits) per non-negative signed 64-bit word `W[0..5]` with zero cross-word straddling; upper bits of `W[5]` store `state + 2` (bits `20..22`) and `e₀ + 64, e₁ + 64, e₂ + 64` (bits `23..43`, total `44 < 63` bits).
   - **62-bit paired words (`p0, p1, p2`, `3` words) with dead-half quotient reuse (`q₂, q₁`):** Each persistent word pairs a 31-bit mantissa `M_i - 2³¹` with a 31-bit signed field `v + 2³⁰`: normally `p0 = (M₀, mu10)`, `p1 = (M₁, mu20)`, `p2 = (M₂, mu21)`. At `j = 3`, immediately after Phase 1 computes `q₂`, `mu20` and `mu21` are **100% dead** (overwritten by `mu30, mu31` in Phase 4). Since `|q₂|, |q₁| < 2¹⁹.⁴ ≪ 2³⁰`, Phase 1 parks `q₂` in the upper 31 bits of `p1` (`p1 ← SetHi(p1, q₂)`) and Phase 2 parks `q₁` in the upper 31 bits of `p2` (`p2 ← SetHi(p2, q₁)`), eliminating both scratch slots so the entire algorithm fits strictly in **`9 + 5 = 14` signed 64-bit words (`896` bits)**!
   - **Fused final-only writeback (`VecSubMul2`, `VecSubMul3`):** All quotients `(q₂, q₁, q₀)` are computed before updating `B[j]`, so only final reduced coordinates `|x| < 2¹⁹` are ever packed into `W[0..5]`.
2. **Speedups keeping worst-case work at `W = 138,000`:**
   - **3-compare `NormFP32Hi` (`12` steps)** on `[2⁵⁰, 2⁵⁷)` for `r1_val` (`1 → 2`) and `r2_val` (`2 → 3`) (also reducing `1 → 2` scratch to `5` words).
   - **Zero-extra-word amortized monotonic `L₀` (`er₀ + 32`)** on `j = 1` swaps (`≤ 41` decrements total across `T₁ ≤ 57` swaps).
   - **Coarse shift-length estimators (`CoarseBitLen4 = 11` steps, `CoarseBitLen5 = 14` steps) + bitwise-OR masks (`|g₀| | |g₁|`, `|g₀| | |g₁| | |g₂|`)**.
   - **Lane-exact unrolled `W[0..5]` accessors:** Because lane 0 has `sh = 0` (no shift) and lane 2 on `W[0..4]` sits at bits `40..59` with upper bits `60..63 = 0` (no mask needed!), reading any 4-coordinate column takes at most `14` steps (`13` for cols 0, 2, 3; `14` for col 1) and writing takes at most `23` steps (`22` for cols 0, 3; `23` for cols 1, 2) with zero extra registers.

---

## 2. Bit-Packed Storage & Signed 64-Bit Subroutines

All operations use plain two's-complement **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (`~` is 64-bit bitwise NOT, keeping bit 63 = `0` on non-negative `W[w], p`; `>>` on signed operands is arithmetic right shift, and either floor or truncating shift has error `< 1`, preserving all §4.2 bounds). Let `BIAS20 = 2¹⁹`, `MASK20 = 2²⁰ - 1`, `BIAS30 = 2³⁰`, `MASK31 = 2³¹ - 1`, `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`. Setup, all vector kernels, and final argmin/output (with a 4-way branch on `best_i ∈ {0..3}`) are unrolled/guarded on `k`, so every `(w, sh)` is a compile-time constant with zero loop-counter registers:

```
# Lane-exact bit-packed accessors on W[0..5] (W[0..4] < 2^60, W[5] < 2^44) and p0, p1, p2 (< 2^62):
# GetB(W, c, r) with idx = 4c + r, w = floor(idx/3), lane = idx % 3:
#   lane == 0: (W[w] & MASK20) - BIAS20                 (3 steps: load, &, -)
#   lane == 1: ((W[w] >> 20) & MASK20) - BIAS20         (4 steps: load, >>, &, -)
#   lane == 2 (always w <= 4, W[w] < 2^60): (W[w] >> 40) - BIAS20  (3 steps: load, >>, -)
#   => per-column read cost: Col 0,2,3 = 13 steps; Col 1 = 14 steps (max 14 steps/col, 0 extra regs).
# SetB(W, c, r, val):
#   lane == 0: W[w] <- (W[w] & ~MASK20) | (val + BIAS20)           (5 steps: load, +, &, |, store)
#   lane in {1,2}: W[w] <- (W[w] & ~(MASK20<<sh)) | ((val+BIAS20)<<sh) (6 steps)
#   => per-column write cost: Col 0,3 = 22 steps; Col 1,2 = 23 steps (max 23 steps/col).
GetState(W)          := ((W[5] >> 20) & 7) - 2                                           # 4 steps
SetState(W, st)      := W[5] <- (W[5] & ~(7 << 20)) | ((st + 2) << 20)                  # 6 steps
GetExp(W, i)         := ((W[5] >> (23 + 7*i)) & 127) - 64                                # 4 steps (i in {0,1,2})
SetExp(W, i, e)      := W[5] <- (W[5] & ~(127 << (23+7*i))) | ((e + 64) << (23+7*i))    # 6 steps
UnpackM(p)           := (p & MASK31) + 2^31                                              # 2 steps
UnpackHi(p)          := (p >> 31) - BIAS30                                               # 2 steps (mu or q2/q1)
SetM(p, M)           := (p & ~MASK31) | (M - 2^31)                                       # 3 steps
SetHi(p, v)          := (p & MASK31) | ((v + BIAS30) << 31)                              # 4 steps (|v| < 2^30)

# Unrolled packed vector kernels (worst case k = 4):
Subroutine Dot(W, c1, c2, k) -> s64:           # <= 14 + 14 + 4 muls + 3 adds = 35 steps
    acc <- 0
    for r = 0 .. k-1: acc <- acc + GetB(W, c1, r) * GetB(W, c2, r)
    return acc

Subroutine SelfDot(W, c1, k) -> s64:           # <= 14 + 4 muls + 3 adds = 21 steps
    acc <- 0
    for r = 0 .. k-1: x <- GetB(W, c1, r); acc <- acc + x * x
    return acc

Subroutine SwapCols(W, c1, c2, k):             # <= 2*14 + 2*23 = 74 steps
    for r = 0 .. k-1:
        a <- GetB(W, c1, r); b <- GetB(W, c2, r)
        SetB(W, c1, r, b); SetB(W, c2, r, a)

Subroutine VecSubMul1(W, dst, src, q, k):      # <= 2*14 + 4 muls + 4 subs + 23 = 59 steps
    for r = 0 .. k-1: SetB(W, dst, r, GetB(W, dst, r) - q * GetB(W, src, r))

Subroutine VecSubMul2(W, dst, c1, q1, c0, q0, k):        # <= 3*14 + 8 muls + 8 subs + 23 = 81 steps
    for r = 0 .. k-1:
        x <- GetB(W, dst, r) - q1 * GetB(W, c1, r) - q0 * GetB(W, c0, r)
        SetB(W, dst, r, x)                               # |x| < 2^19 guaranteed after both shears

Subroutine VecSubMul3(W, p1, p2, q0, k):                 # Unpacks q2,q1 once (+4) + 4*14 + 24 arith + 22(Col 3) = 106 steps
    q2 <- UnpackHi(p1); q1 <- UnpackHi(p2)               # held in t3, t4 alongside t0=q0, t1=x, t2=y (5 scratch words)
    for r = 0 .. k-1:
        x <- GetB(W, 3, r) - q2 * GetB(W, 2, r) - q1 * GetB(W, 1, r) - q0 * GetB(W, 0, r)
        SetB(W, 3, r, x)                                 # |x| < 2^19 guaranteed after all three shears

# Scalar single-word signed 64-bit arithmetic subroutines:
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

Subroutine MulQ30(mu_fp, x) -> s64:            # Exact round(mu_fp * x / 2^30), |p|+2^29 <= 2^62, reuses 1 temp; 6 steps
    p <- mu_fp * x
    return ((p + Q_HALF) >> 30) if p >= 0 else -((-p + Q_HALF) >> 30)

Subroutine FPMulQ30Sq(M, er, mu_fp) -> (v, e): # Compute r * mu^2 with Q31 mu2 ((mu^2+2^28)>>29 < 2^29.2); 7 steps
    mu2 <- (mu_fp * mu_fp + Q29_HALF) >> 29
    return (M * mu2, er - 31)

Subroutine SubTermAligned(acc, sh, vt, et) -> s64:  # acc - vt * 2^(et + sh); 7 steps
    if vt == 0: return acc
    shift <- et + sh
    if shift >= 0: return acc - (vt << shift)
    s <- -shift
    return acc if s >= 62 else (acc - (vt >> s))

Subroutine DivInt(aval, ne, M, er) -> s64:     # In-place single-divide round(aval*2^ne / (M*2^er)), |aval|<2^34, sh<=24; 13 steps
    if aval == 0: return 0
    sh <- ne - er
    if sh <= -4: return 0
    neg <- (aval < 0); if neg: aval <- -aval
    if sh >= 0: aval <- ((aval << sh) + (M >> 1)) // M
    else:       M <- M << (-sh); aval <- (aval + (M >> 1)) // M
    return (-aval if neg else aval)

Subroutine Mu0FromLam(lam, M0, er0) -> s64:    # Branchless 1-divide Q30 round(lam / r0) for |lam|<=d1/2 (tests lam<0 directly); 10 steps
    if lam == 0: return 0
    a <- (-lam if lam < 0 else lam)
    a <- ((a << (30 - er0)) + (M0 >> 1)) // M0
    return (-a if lam < 0 else a)

Subroutine Mu1Clean(lam_j0, lam_j1, mu10, M1, er1) -> s64: # Zero-BitLen64 Q30 mu_{j,1} (er1 >= -31, in-place on lam_j0,lam_j1); 20 steps
    if er1 <= 0: s <- -er1; lam_j0 <- lam_j0 << s; lam_j1 <- lam_j1 << s
    else:        lam_j0 <- lam_j0 >> er1; lam_j1 <- lam_j1 >> er1
    lam_j1 <- lam_j1 - MulQ30(mu10, lam_j0)
    if lam_j1 == 0: return 0
    neg <- (lam_j1 < 0); a <- (-lam_j1 if neg else lam_j1)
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
Algorithm MicroSpaceL2(B_in, k):
    if k == 1:
        v[0] <- B_in[0][0]; return v

    W[0..5] <- 0; p1 <- 0; p2 <- 0
    for c = 0 .. k-1:
        for r = 0 .. k-1: SetB(W, c, r, B_in[c][r])
    SetState(W, 1)
    d1 <- SelfDot(W, 0, k); x <- d1; L <- BitLen64(x)
    (M0, e0) <- NormFP32FromLen(d1, 0, L)
    SetExp(W, 0, e0); p0 <- (M0 - 2^31) | (BIAS30 << 31)

    while GetState(W) < k:
        st <- GetState(W)
        if st == 1 or st == -1:
            d1 <- SelfDot(W, 0, k)
            if st == 1:
                q <- RDivS64(Dot(W, 1, 0, k), d1)
                if q != 0: VecSubMul1(W, 1, 0, q, k)
            g11 <- SelfDot(W, 1, k)
            if (g11 << 5) < 21 * d1:                    # Exact Lovasz j=1: delta_1 = 21/32
                SwapCols(W, 0, 1, k)
                L <- GetExp(W, 0) + 32                  # Amortized monotonic L0 (<= 41 decrements total)
                while (g11 >> (L - 1)) == 0: L <- L - 1
                (M0, e0) <- NormFP32FromLen(g11, 0, L)
                SetExp(W, 0, e0); p0 <- SetM(p0, M0); SetState(W, 1)
            else:
                if k > 2:
                    mu10 <- Mu0FromLam(Dot(W, 1, 0, k), UnpackM(p0), GetExp(W, 0))
                    p0 <- SetHi(p0, mu10)
                    sh <- CoarseSh56(g11)
                    (t0v, t0e) <- FPMulQ30Sq(UnpackM(p0), GetExp(W, 0), UnpackHi(p0))
                    r1_val <- SubTermAligned(g11 << sh, sh, t0v, t0e)
                    (M1, e1) <- NormFP32Hi(r1_val, -sh)
                    SetExp(W, 1, e1); p1 <- SetM(p1, M1)
                SetState(W, 2)

        elif st == 2 or st == -2:
            if st == 2:
                g0 <- Dot(W, 2, 0, k); g1 <- Dot(W, 2, 1, k)
                m1 <- |g0| | |g1|; ne1 <- (CoarseBitLen4(m1) - 33) if m1 > 0 else 0
                if ne1 <= 0: s <- -ne1; s0 <- g0 << s; g1 <- g1 << s
                else:        s0 <- g0 >> ne1; g1 <- g1 >> ne1
                g1 <- g1 - MulQ30(UnpackHi(p0), s0)
                q1 <- DivInt(g1, ne1, UnpackM(p1), GetExp(W, 1))
                g0 <- g0 - q1 * Dot(W, 1, 0, k)
                q0 <- RDivS64(g0, SelfDot(W, 0, k))
                VecSubMul2(W, 2, 1, q1, 0, q0, k)       # writes only final reduced coords |x| < 2^19
                lam20 <- Dot(W, 2, 0, k); lam21 <- Dot(W, 2, 1, k)
                p1 <- SetHi(p1, Mu0FromLam(lam20, UnpackM(p0), GetExp(W, 0)))
                p2 <- SetHi(p2, Mu1Clean(lam20, lam21, UnpackHi(p0), UnpackM(p1), GetExp(W, 1)))
            # For both st == 2 and st == -2: p1 holds (M1, mu20), p2 holds (_, mu21)
            g22 <- SelfDot(W, 2, k); sh <- CoarseSh56(g22)
            (t0v, t0e) <- FPMulQ30Sq(UnpackM(p0), GetExp(W, 0), UnpackHi(p1))
            rnew_val <- SubTermAligned(g22 << sh, sh, t0v, t0e)
            if LovaszCmpFast(rnew_val, -sh, UnpackM(p1), GetExp(W, 1), 14): # delta_2 = 14/32 = 7/16
                SwapCols(W, 1, 2, k); SetState(W, -1)
            else:
                if k == 4:
                    (t1v, t1e) <- FPMulQ30Sq(UnpackM(p1), GetExp(W, 1), UnpackHi(p2))
                    r2_val <- SubTermAligned(rnew_val, sh, t1v, t1e)
                    (M2, e2) <- NormFP32Hi(r2_val, -sh)
                    SetExp(W, 2, e2); p2 <- SetM(p2, M2)
                SetState(W, 3)

        else:                                           # st == 3
            # Phase 1: compute q2 in place (peak 14 words), then park q2 in dead upper 31 bits of p1:
            g0 <- Dot(W, 3, 0, k); g1 <- Dot(W, 3, 1, k); g2 <- Dot(W, 3, 2, k)
            m2 <- |g0| | |g1| | |g2|; ne2 <- (CoarseBitLen5(m2) - 32) if m2 > 0 else 0
            if ne2 <= 0: s <- -ne2; g0 <- g0 << s; g1 <- g1 << s; g2 <- g2 << s
            else:        g0 <- g0 >> ne2; g1 <- g1 >> ne2; g2 <- g2 >> ne2
            g1 <- g1 - MulQ30(UnpackHi(p0), g0)
            g2 <- g2 - MulQ30(UnpackHi(p1), g0) - MulQ30(UnpackHi(p2), g1)
            p1 <- SetHi(p1, DivInt(g2, ne2, UnpackM(p2), GetExp(W, 2)))     # p1.hi = q2 (mu20 dead!)

            # Phase 2: recompute updated (g0, g1), compute q1 (peak 14 words), park q1 in dead upper 31 bits of p2:
            g0 <- Dot(W, 3, 0, k); g0 <- g0 - UnpackHi(p1) * Dot(W, 2, 0, k)
            g1 <- Dot(W, 3, 1, k); g1 <- g1 - UnpackHi(p1) * Dot(W, 2, 1, k)
            m1 <- |g0| | |g1|; ne1 <- (CoarseBitLen4(m1) - 33) if m1 > 0 else 0
            if ne1 <= 0: s <- -ne1; s0 <- g0 << s; g1 <- g1 << s
            else:        s0 <- g0 >> ne1; g1 <- g1 >> ne1
            g1 <- g1 - MulQ30(UnpackHi(p0), s0)
            p2 <- SetHi(p2, DivInt(g1, ne1, UnpackM(p1), GetExp(W, 1)))     # p2.hi = q1 (mu21 dead!)

            # Phase 3: exact q0 and fused VecSubMul3 writeback (reads q2=p1.hi, q1=p2.hi; peak 14 words):
            g0 <- g0 - UnpackHi(p2) * Dot(W, 1, 0, k)
            q0 <- RDivS64(g0, SelfDot(W, 0, k))
            VecSubMul3(W, p1, p2, q0, k)

            # Phase 4: overwrite q2, q1 in p1.hi, p2.hi with clean mu30, mu31 and run Lovasz j=3 (peak 14 words):
            lam30 <- Dot(W, 3, 0, k); lam31 <- Dot(W, 3, 1, k)
            p1 <- SetHi(p1, Mu0FromLam(lam30, UnpackM(p0), GetExp(W, 0)))
            p2 <- SetHi(p2, Mu1Clean(lam30, lam31, UnpackHi(p0), UnpackM(p1), GetExp(W, 1)))
            g33 <- SelfDot(W, 3, k); sh <- CoarseSh56(g33)
            (t0v, t0e) <- FPMulQ30Sq(UnpackM(p0), GetExp(W, 0), UnpackHi(p1))
            rnew_val <- SubTermAligned(g33 << sh, sh, t0v, t0e)
            (t1v, t1e) <- FPMulQ30Sq(UnpackM(p1), GetExp(W, 1), UnpackHi(p2))
            rnew_val <- SubTermAligned(rnew_val, sh, t1v, t1e)
            if LovaszCmpFast(rnew_val, -sh, UnpackM(p2), GetExp(W, 2), 11): # delta_3 = 11/32
                SwapCols(W, 2, 3, k); SetState(W, -2)
            else:
                SetState(W, 4)

    # p0, p1, p2 are now dead; argmin uses 6 + 4 = 10 words, then 4-way branch on best_i writes v[0..k-1] (11 words):
    best_i <- 0; best_n2 <- SelfDot(W, 0, k)
    for i = 1 .. k-1:
        n2 <- SelfDot(W, i, k)
        if n2 < best_n2: best_n2 <- n2; best_i <- i
    for r = 0 .. k-1: v[r] <- GetB(W, best_i, r)
    return v
```

---

## 4. Correctness, Packing Safety, Error Analysis, Zero-Overflow, and Length Proof

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`). Every basis update is a unimodular integer column shear or column swap preserving `L = B · ℤ^k` and `|det B| = d ≥ 1`, so `v = B[best_i] ∈ L \ {0}`.

### 4.1 20-bit coordinate packing, 62-bit `(M, hi)` packing, and 44-bit `W[5]` safety
Let `r_i* = ‖b_i*‖₂²`, `μ_{i,ℓ}*`, `d_i = det(B_i^T B_i) ∈ ℤ_{≥ 1}`, `M₂ := 4 · 131,071² = 68,718,428,164 < 2³⁶`, `gmax₁ := max(|g₀|, |g₁|)`, and `gmax₂ := max(|g₀|, |g₁|, |g₂|)`.
- **Monotonicity & 20-bit packing invariant (`|B[c][r]| < 2¹⁹`):** `r_i* ≤ M₂ < 2³⁶` throughout execution. `SetB` is called **only** on: initial input (`< 2¹⁷`), `B[1]` after exact `j = 1` reduction (`< 293,084 < 2¹⁹`), `B[2]` after fused `VecSubMul2` (`‖b₂‖₂² ≤ (1 + (65/128)² + 1/4) M₂ < 2³⁶.⁵⁹³ ⇒ |B[2][r]| < 321,899 < 2¹⁹`), `B[3]` after fused `VecSubMul3` (`‖b₃‖₂² ≤ (1 + (135/256)² + (65/128)² + 1/4) M₂ < 2³⁶.⁸³⁷ ⇒ |B[3][r]| < 350,327 < 2¹⁹`), or column swaps. Thus `val + 2¹⁹ ∈ [1, 2²⁰ - 1]` fits strictly in 20 unsigned bits with zero field crosstalk, and `W[0..4] < 2⁶⁰` (justifying the mask-free lane-2 reads on `W[0..4]`).
- **62-bit `p0, p1, p2` (incl. `q₂, q₁` reuse) and 44-bit `W[5]` safety:** `M_i - 2³¹ ∈ [0, 2³¹ - 1]`. Every packed upper 31-bit value satisfies `|v| < 2³⁰`: for `mu`, `|mu| ≤ (65/128 + 10⁻⁸) · 2³⁰ < 2²⁹.⁰³ < 2³⁰`; for parked quotients `q₂, q₁` in `j = 3`, `|q₂| < 2¹⁹.³¹ ≪ 2³⁰` and `|q₁| < 2¹⁹.³⁷ ≪ 2³⁰`. Thus `v + 2³⁰ ∈ [1, 2³¹ - 1]` and `p0, p1, p2 ∈ [0, 2⁶² - 1] < 2⁶³`. Exponents satisfy `e_i ∈ [-34, 4] ⇒ e_i + 64 ∈ [30, 68] ⊂ [0, 127]` (7 bits each) and `state + 2 ∈ {0, 1, 3, 4, 5, 6} ⊂ [0, 7]` (3 bits), giving `W[5] < 2⁴⁴ ≪ 2⁶³`.

### 4.2 Exact numerical invariants, `NormFP32Hi`, monotonic `L₀`, and zero-overflow proof
Under `δ = (21/32, 7/16, 11/32)`, `MicroSpaceL2` maintains the following exact invariants:
- **Integer-lattice lower bounds (`r₁* ≥ 1`, `er₁ ≥ -31`, `r₂* ≥ 1/4`):** Passing `j = 1` gives `r₁* = d₂ / d₁ ≥ (13/32) d₁ ⇒ r₁* ≥ 1`; `r₁* = 1 ⇒ d₁ ∈ {1, 2}, lam10 = 0 ⇒ r̃₁ = 1` exact (`er₁ = -31`), and `r₁* > 1 ⇒ r₁* ≥ 39/32 > 1.21 ⇒ er₁ ≥ -31`. Passing `j = 2` with `r₂* ≥ (179/1000) r₁*` gives `r₂* ≥ 1/4` (`√r₂* ≥ 1/2`).
- **`NormFP32Hi` `[2⁵⁰, 2⁵⁷)` & monotonic `L₀` (`≤ 41` decrements):** `1 → 2` has `r1_val ≥ (13/21)(1 - 2⁻²⁷) · 2⁵³ > 4.95 · 2⁵⁰ > 2⁵⁰` and `2 → 3` has `g₂₂/r₂* ≤ 5.879 ⇒ r2_val ≥ 1.36 · 2⁵⁰ > 2⁵⁰`, both `< 2⁵⁷`. Initially `er₀^{(0)} + 32 ≤ 36` always (`L^{(0)} = 36` has no Setup carry since `M₂ < 2³⁶ - 8`; `L^{(0)} ≤ 35` has `≤ L^{(0)} + 1 ≤ 36`); iterating `⌊(21 d - 1)/32⌋` from `M₂` gives `d₁^{(6)} = 5,488,947,987 ≥ 2³²` and `d₁^{(7)} = 3,602,122,116 < 2³²` (`≤ 6` post-swap carries), so telescoping gives `∑ dec_t ≤ (36 - 1) + 6 = 41 ≤ 42`.
- **Level errors (`CoarseBitLen4/5` & bitwise-OR):** Since `BitLen(a | b) = BitLen(max(a, b))`, `CoarseBitLen4(m₁) = CoarseBitLen4(gmax₁)` (`2^{ne₁} ≤ 8 · gmax₁ / 2³²`) and `CoarseBitLen5(m₂) = CoarseBitLen5(gmax₂)` (`2^{ne₂} ≤ 2 · gmax₂ / 2³¹`).
  1. `j = 1` (exact): `|μ_{1,0}*| ≤ 1/2`, `r₀* ≤ (32/13) r₁*`, `eps_r1 ≤ 2.39 × 10⁻⁹` (general), `1.952 × 10⁻⁹` (`d₁ < 2³²`).
  2. `j = 2`: `err(q₁) ≤ 0.00295 < 1/128 ⇒ |μ_{2,0}*| ≤ 1/2` (exact), `|μ_{2,1}*| ≤ 65/128`; `Mu1Clean` gives `eps_mu21 < 3.33 × 10⁻⁹` (general) and `2.263 × 10⁻⁹` when `r₂* < 2¹²` (since `r₂* < 2¹² ⇒ r₁* < 5.59 · 2¹² < 2¹⁵ ≪ 2³²` and `d₁ < 13.76 · 2¹² < 2¹⁶ ≪ 2³²`, so `er₁ ≤ -17 < 0` gives zero right-shift truncation in `Mu1Clean` and `M₀` is exact with `eps_r0 = 0`); `r₂* > (179/1000) r₁*`, `eps_r2 < 3.59 × 10⁻⁸` (general), **`2.679 × 10⁻⁸ = 2⁻²⁵.¹⁵`** (`r₂* < 2¹²`).
  3. `j = 3` (`q₂`-first): Case A (`1/4 ≤ r₂* < 2¹²`, `ne₂ ≤ -4 < 0`) gives `err(q₂) ≤ 0.01725 + 0.00512 + 0.00317 = 0.02554 < 7/256`; Case B (`r₂* ≥ 2¹²`) gives `≤ 0.00031 ≪ 7/256`, proving **`|μ_{3,2}*| ≤ 135/256`**. Post-`q₂` `q₁` has `gmax₁ / r₁* < 2²⁰.³¹` and `err(q₁) ≤ 0.00721 < 1/128`, proving **`|μ_{3,1}*| ≤ 65/128`** and exact **`|μ_{3,0}*| ≤ 1/2`** (strictly preserving `j = 2` invariants across `state = -2` swaps!). `rnew_val` has error `< 2⁻²⁴ r₂* + 2⁻⁵² g₃₃` (near threshold `g₃₃ ≤ 5.88 r₂* ⇒ 2⁻⁵² g₃₃ < 2⁻⁴⁹ r₂*`), giving `d₃^{new} < (11/32 + 2⁻¹⁶) d₃` and `r₃* > (65/1000) r₂*`.
- **Zero signed 64-bit overflow:** `|q₂| < 2¹⁹.³¹`, `|q₁| < 2¹⁹.³⁷`, `|q₀| < 2²⁰`; intermediate `g₀, g₁ < 2⁵⁶.⁸ < 2⁵⁷ ≪ 2⁶¹`; `|x| < 2⁴¹ ≪ 2⁶³`; `|MulQ30| < 2⁶²` with `|p| + 2²⁹ ≤ 2⁶² < 2⁶³`; `FPMulQ30Sq` `< 2⁶¹.¹⁶`; `DivInt` `|aval| < 2³⁴`, `sh ≤ 24`, `aval << sh < 2⁵⁶.⁶ ≪ 2⁶³`, `sh ≤ -4 ⇒ 0`; `Mu0FromLam` `lam ≠ 0 ⇒ 26 ≤ 30 - er₀ ≤ 60`, `a << (30 - er₀) < 2⁶¹`; `Mu1Clean` `er₁ ≥ -31`, `a << 30 < 2⁶¹.¹`; `SubTermAligned` `|mu_fp| < 2¹⁴ ⇒ vt = 0` and `vt · 2^{et+sh} ≤ 2.01 g · 2^{sh} < 2⁵⁸.¹` otherwise; `LovaszCmpFast` exact on `k_sh ∈ [-35, 22]`.

### 4.3 Rigorous exact rational proof of `‖v‖₂ ≤ 2 · d^{1/k}` on termination
With `x_i = ‖b_i*‖₂² > 0`, `c₁ = 13/32`, `c₂ = 179/1000`, `c₃ = 65/1000`, `e₁ = 1/4`, `e₂ = 258/1000 > (65/128)²`, `e₃ = 279/1000 > (135/256)²`, and `M = min_i ‖b_i‖₂² = ‖v‖₂²`:
- **`k = 1`**: `‖v‖₂ = d ≤ 2 d`.
- **`k = 2`**: `d² = x₀ x₁ ≥ (13/32) M² > M²/16`.
- **`k = 3`**: `d² = x₀ x₁ x₂ ≥ (13/32)²(179/1000) M³ = (30,251 / 1,024,000) M³ > M³/64` (`1,936,064 > 1,024,000`).
- **`k = 4`**: Normalize `M = 1`; `x₀ ≥ 1`, `x₁ ≥ max((13/32) x₀, 1 - x₀/4)`, `x₂ ≥ max(c₂ x₁, 1 - e₂(x₀+x₁))`, `x₃ ≥ max(c₃ x₂, 1 - e₃(x₀+x₁+x₂))`.
  - **(H1)** `x₀ x₁ ≥ 3/4` (crossover `32/21`, concave endpoints `3/4` and `416/441 > 3/4`).
  - **(H2)** `x₀ x₁² ≥ 9/16` (strictly concave on `[1, 32/21]` since `g'' = -1 + 3x₀/8 ≤ -3/7 < 0`, endpoints `9/16` and `5408/9261 > 9/16`), hence `x₀ x₁ x₂ ≥ 1611/16000`.
  Let `s = x₀ + x₁`. Exhaustive cases:
  1. **`x₀ ≥ 12/5`**: `d² ≥ c₁³ c₂² c₃ (12/5)⁴ = 74,124,963,081 / 16,000,000,000,000 > 1/256`.
  2. **`x₀ + x₁ + x₂ ≤ 86/25 (= 3.44)`**: `x₃ ≥ 1 - (279/1000)(86/25) = 503/12500`, so by **(H2)** `d² ≥ 810,333 / 200,000,000 > 1/256` (`207,445,248 > 200,000,000`).
  3. **`1 ≤ x₀ < 12/5` and `s ≥ 13/4 (= 3.25)`**: `x₁ ≥ max((13/32) x₀, 13/4 - x₀)` (crossover `104/45`, negative derivative of `x₀(13/4 - x₀)³` on `[1, 104/45]`), giving `d² ≥ c₁³ c₂² c₃ (104/45)⁴ = 26,136,828,031,561 / 6,561,000,000,000,000 > 1/256`.
  4. **`1 ≤ x₀ < 12/5`, `s < 13/4`, `x₀ + x₁ + x₂ > 86/25`**: then `x₂ > 86/25 - s`, `x₃ ≥ c₃ x₂`:
     - `s ≤ 29/10`: `x₂ > 27/50`, **(H1)** gives `d² ≥ (3/4)(65/1000)(27/50)² = 28,431 / 2,000,000 > 1/256`.
     - `29/10 < s < 13/4`: `x₂ > 19/100`, crossover `464/225` gives `x₀ x₁ ≥ (13/32)(464/225)²`, so `d² ≥ (13/32)(464/225)²(65/1000)(19/100)² = 51,308,569 / 12,656,250,000 > 1/256` (`13,134,993,664 > 12,656,250,000`).
  Hence `‖v‖₂ ≤ 2 · d^{1/4}`.

---

## 5. Worst-Case Work Bound: `W = 138,000` Steps

The worst case is `k = 4`. Independent exact integer prefix-determinant contraction gives `T₁ ≤ 57` (`d₁ ← ⌊(21 d₁ - 1)/32⌋`), `T₂ ≤ 60`, `T₃ ≤ 70`, and flow conservation gives `58` `j = 1` full, `60` `j = 1` fast, `61` `1 → 2` & `j = 2` full, `70` `j = 2` fast, `71` `2 → 3` & `j = 3` full (`320` outer-loop iterations total). Actual outer-loop dispatch is ≤ `8` steps/iteration; we budget **16 steps/iteration** (`5,120` steps) including `+8` steps/iteration of spill/load cushion:

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (`6` zero `W` + `16` loads + `90` pack `B` + `SetState(6)` + `SelfDot(21)` + `1+BitLen64(17)+NormFromLen(10)` + `12`) | `179` | `1` | `179` |
| `j = 1` full (`GetState(4)` + `SelfDot(21)` + `1` + `Dot(35)` + `RDiv(10)` + `1` + `VecSubMul1(59)` + `SelfDot(21)` + `4`) | `156` | `58` | `9,048` |
| `j = 1` fast (`GetState(4)` + `SelfDot(21)` + `1` + `SelfDot(21)` + `4`) | `51` | `60` | `3,060` |
| `j = 1` swap (`SwapCols(74)` + `GetExp(4)+1+3(while)+NormFromLen(10)` + `SetExp(6)+SetM(3)+SetState(6)`) | `107` | `57` | `6,099` |
| `j = 1` swap amortized `L` decrements (`4` ops per decrement) | `4` | `42` (total) | `168` |
| `1 → 2` transition (`1` + `Dot(35)` + `6` + `Mu0(10)` + `4` + `CoarseSh56(12)` + `1` + `8` + `FPMulSq(7)` + `SubTerm(7)` + `1` + `NormFP32Hi(12)` + `6` + `3` + `6`) | `119` | `61` | `7,259` |
| `j = 2` full (`5` + `2·Dot+q1(120)` + `q0+VecSubMul2(149)` + `mu2_clean(122)` + `rnew+Lovasz(74)`) | `470` | `61` | `28,670` |
| `j = 2` fast (`GetState(4)` + `1` + `rnew+Lovasz(74)`) | `79` | `70` | `5,530` |
| `j = 2` swap (`SwapCols(74)` + `SetState(6)`) | `80` | `60` | `4,800` |
| `2 → 3` transition (`1` + `8` + `FPMulSq(7)` + `SubTerm(7)` + `1` + `NormFP32Hi(12)` + `6` + `3` + `6`) | `51` | `71` | `3,621` |
| `j = 3` full (`4` + `Phase1 q2(184)` + `Phase2 q1(202)` + `Phase3 q0+VecSubMul3(176)` + `Phase4 mu3+rnew+Lovasz(218)`) | `784` | `71` | `55,664` |
| `j = 3` swap (`SwapCols(74)` + `SetState(6)`) | `80` | `70` | `5,600` |
| Final exit & argmin (`SetState(6)` + `4×SelfDot(84)` + `10` compares/moves + `18` unpack/store output) | `118` | `1` | `118` |
| **Core arithmetic, packing, swaps & memory subtotal** | | | **`129,816`** |
| Outer loop dispatch (≤ 8/iter) + scalar load/spill cushion (+8/iter) (`320` iterations × `16` steps) | | | **`5,120`** |
| **Total worst-case work** | | | **`134,936 ≤ 138,000`** |

Thus **`W = 138,000`** holds with `3,064` steps of additional margin beyond the `5,120`-step overhead (`138,000 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 896` Bits (14 Words)

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words) and every live variable across the entire execution fits inside **14 signed 64-bit words = 896 bits** (`896 ≪ 2³²`): **9 persistent words** (`W[0..5], p0, p1, p2`) plus **5 scratch registers** (`t0, t1, t2, t3, t4`). Below is the explicit 5-register schedule verifying every single peak site across the entire algorithm:

| Execution Site | Live Persistent (`9` words) | Explicit Scratch Register Assignment (`t0..t4`, `≤ 5` words) | Total Words |
| :--- | :---: | :--- | :---: |
| Setup & `j = 1` swap (`NormFP32FromLen`) | `W[0..5], p0, p1, p2` | `t0=d1/g11, t1=x/L, t2=L/M0, t3=M0/e0, t4=e0/sh` | **`14`** |
| `j = 1` full (`VecSubMul1`) | `W[0..5], p0, p1, p2` | `t0=d1, t1=q, t2=x, t3=y` (`st` dead) | **`13`** |
| `1 → 2` (`FPMulQ30Sq`, `NormFP32Hi`) | `W[0..5], p0, p1, p2` | `t0=g11/r1_val, t1=sh, t2=t0v/sh_hi, t3=t0e/M1, t4=M0/e1` | **`14`** |
| `j = 2` full (`s1`, `DivInt`, `q0`, `Mu0FromLam`) | `W[0..5], p0, p1, p2` | `t0=g0/lam20, t1=g1/aval/q1/lam21, t2=ne1/sh/(M1>>1)/a, t3=s/e1/neg/(30-e0), t4=s0/M1/M0` (`Mu0FromLam` tests `t0<0` directly) | **`14`** |
| `j = 3` Phase 1 (`g2=Dot(3,2)`, `ne2` shift, `s2`) | `W[0..5], p0, p1, p2` | `t0=g0, t1=g1, t2=g2/acc, t3=ne2/x, t4=s/t/y` (`MulQ30` reuses `t4`) | **`14`** |
| `j = 3` Phase 1 (`q2 = DivInt` → `p1.hi`) | `W[0..5], p0, p1, p2` | `t0=aval(g2), t1=sh/(M2>>1), t2=e2/neg, t3=M2` (`g0, g1` dead) | **`13`** |
| `j = 3` Phase 2 (`g1 <- g1 - p1.hi * Dot(2,1)`) | `W[0..5], p0, p1, p2` | `t0=g0, t1=g1, t2=acc, t3=x/q2, t4=y` (`t3` loads `p1.hi` after `Dot` kills `x, y`) | **`14`** |
| `j = 3` Phase 2 (`ne1` shift & `g1 - MulQ30`) | `W[0..5], p0, p1, p2` | `t0=g0, t1=g1, t2=ne1, t3=s/t, t4=s0` (`t` reuses dead `s`) | **`14`** |
| `j = 3` Phase 2 (`q1 = DivInt` → `p2.hi`) | `W[0..5], p0, p1, p2` | `t0=g0, t1=aval(g1), t2=sh/(M1>>1), t3=e1/neg, t4=M1` (`t3` computes `e1` into `t2<-ne1-t3` before `neg`; `t2` holds `M1>>1` after shift kills `sh`; `t4` reused for `den`) | **`14`** |
| `j = 3` Phase 3 (`q0 = RDivS64`, `VecSubMul3`) | `W[0..5], p0, p1, p2` | `RDivS64`: `t0=g0, t1=den/(den<<1), t2=anum, t3=q0` (`13`); `VecSubMul3`: `t0=q0, t1=x, t2=y, t3=q2, t4=q1` (`14`) | **`14`** |
| `j = 3` Phase 4 (`Mu0FromLam`, `Mu1Clean`, `rnew`, `Lovasz`) | `W[0..5], p0, p1, p2` | `Mu0`: `t0=lam30, t1=lam31, t2=a, t3=(30-e0)/(M0>>1), t4=M0` (`t0<0` tested directly); `Mu1`: `t0..t3` (`13`); `Lovasz`: `t0=rnew, t1=sh, t2=M2, t3=k_sh, t4=rhs` | **`14`** |
| Final argmin, then output `v[0..k-1]` (`p0..p2` dead) | `W[0..5]` (`6` words) | Argmin: `best_i, best_n2, n2, x` (`6+4=10`); then `best_n2, n2, x` die and 4-way branch on `best_i` writes `v[0..3]` (`6+1+4=11`) | **`11`** |

Every single line of `MicroSpaceL2` stays strictly within **14 signed 64-bit words = 896 bits**.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `138,000` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `896` bits (`14 × 64-bit` words)
- **Length multiplier `γ`**: `2 / 1` (exact rational `2`, global integer minimum)
- **Success probability**: `1` (deterministic `≥ 99%`)
