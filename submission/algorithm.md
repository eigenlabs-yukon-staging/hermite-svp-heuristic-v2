# 14-Word (896-Bit) Early-Stopping Bit-Packed Single-Word 64-Bit L² Reduction (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 21000, 896, 65536/1)** for `EarlyStopMicroSpaceL2`, a deterministic, pure single-word signed 64-bit integer lattice reduction algorithm combining **14-word (896-bit) 20-bit/62-bit bit-packed `L²` reduction** (`9` persistent words `W[0..5], p0, p1, p2` + `5` scratch registers `t0..t4`) with **early-stopping potential truncation at `Γ = 65,536` (`THRESH_SQ = 2³²`)** under relaxed asymmetric thresholds `δ = (19/32, 3/8, 5/16)`. Whenever any basis column satisfies `‖b_i‖₂² ≤ 2³²`, the algorithm terminates immediately and returns `b_i` (`‖b_i‖₂ ≤ 65,536 ≤ 65,536 · |det B|^{1/k}` since `|det B| ≥ 1`); if the loop runs to completion, `L²` guarantees `‖v‖₂ ≤ 3 · |det B|^{1/k} ≪ 65,536 · |det B|^{1/k}`. Maintaining `‖b_i‖₂² ≥ 2³² + 1` throughout the loop collapses worst-case swap counts to **`T₁ ≤ 5, T₂ ≤ 7, T₃ ≤ 11`** (`44` outer iterations total) and total worst-case work to **`W = 21,000` steps** within **only `S = 896` bits (`14` signed 64-bit words)**. It uses **zero** 128-bit integers, **zero** floating-point operations, **zero** widening multiplies, and **zero** hardware `CLZ` instructions, covering cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4`, full-rank `B ∈ ℤ^{k×k}`, `|B_ij| < 2¹⁷`) and therefore also cutoff 2.

---

## 1. Key Algorithmic Ideas

1. **14-word (896-bit) bit-packed engine (`9` persistent words `W[0..5], p0, p1, p2` + `5` scratch registers `t0..t4`):**
   - **20-bit non-negative basis packing (`W[0..5]`, `6` words):** Every initial or post-reduction basis coordinate satisfies `|B[c][r]| ≤ ‖b_c‖₂ < 353,000 < 2¹⁹ = 524,288`. Biasing by `BIAS20 = 2¹⁹` packs 3 entries (`60 < 63` bits) per word `W[0..4] < 2⁶⁰` (mask-free lane-2 reads), while `W[5] < 2⁴⁴` holds `B[3][3] + 2¹⁹`, `state + 2`, and `e₀+64, e₁+64, e₂+64`.
   - **62-bit paired words (`p0, p1, p2`, `3` words) with dead-half quotient parking (`q₂, q₁`):** `p0 = (M₀, mu10)`, `p1 = (M₁, mu20)`, `p2 = (M₂, mu21)`. At `j = 3`, after Phase 1 computes `q₂`, `mu20` and `mu21` are dead, so Phase 1 parks `q₂` into `p1.hi` and Phase 2 parks `q₁` into `p2.hi`, fitting the entire reduction strictly inside **`9 + 5 = 14` signed 64-bit words (`896` bits)**!
   - **Fused final-only writeback (`VecSubMul2`, `VecSubMul3`):** Only final reduced coordinates `|x| < 2¹⁹` are ever packed into `W[0..5]`.
2. **Early-stopping potential truncation at `Γ = 2¹⁶ = 65,536` (`THRESH_SQ = 2³²`):**
   - Checking `SelfDot(W, i, k) ≤ 2³²` for all `i < k` at Setup and checking `g11 ≤ 2³²`, `g22 ≤ 2³²`, `g33 ≤ 2³²` right where those diagonal norms are already computed in `j = 1, 2, 3` adds **zero** working-space words (`2³²` is a compile-time constant) and **zero** extra `SelfDot` calls inside the loop, while guaranteeing `‖b_i‖₂² ≥ 2³² + 1` on every loop iteration.
   - Under `δ = (19/32, 3/8, 5/16)`, exact integer prefix-determinant contraction yields **`T₁ ≤ 5, T₂ ≤ 7, T₃ ≤ 11`** (`44` outer iterations) and **`≤ 8` total `L₀` decrements**, slashing worst-case work to **`W = 21,000` steps** at `896` bits while forcing `r₀* > 2³²`, `r₁* > 2³⁰`, `r₂* > 2²⁷ ≫ 2¹²` (eliminating small-`r₂*` precision loss completely).

---

## 2. Bit-Packed Storage & Signed 64-Bit Subroutines

All operations use plain two's-complement **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (`~` is 64-bit bitwise NOT, so `w & ~mask` on a non-negative packed word `w` keeps bit 63 = `0`; `>>` on signed operands is arithmetic right shift; either floor or truncating shift has error `< 1`, preserving all §4.2 bounds). Let `BIAS20 = 2¹⁹`, `MASK20 = 2²⁰ - 1`, `BIAS30 = 2³⁰`, `MASK31 = 2³¹ - 1`, `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`, `THRESH_SQ = 2³²`. Setup, vector kernels, and output copies are unrolled/guarded on `k` (zero loop-counter registers):

```
# Lane-exact bit-packed accessors on W[0..4] (< 2^60), W[5] (< 2^44), and p0, p1, p2 (< 2^62):
# GetB(W, c, r) with idx = 4c + r, w = floor(idx/3), lane = idx % 3:
#   lane == 0: (W[w] & MASK20) - BIAS20                            (3 steps)
#   lane == 1: ((W[w] >> 20) & MASK20) - BIAS20                    (4 steps)
#   lane == 2 (w <= 4, W[w] < 2^60): (W[w] >> 40) - BIAS20         (3 steps; mask-free)
#   => per-column read: Col 0,2,3 = 13 steps; Col 1 = 14 steps (max 14 steps/col, 0 extra regs).
# SetB(W, c, r, val):
#   lane == 0: W[w] <- (W[w] & ~MASK20) | (val + BIAS20)           (5 steps)
#   lane in {1,2}: W[w] <- (W[w] & ~(MASK20<<sh)) | ((val+BIAS20)<<sh) (6 steps)
#   => per-column write: Col 0,3 = 22 steps; Col 1,2 = 23 steps (max 23 steps/col).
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

Subroutine VecSubMul1(W, dst, src, q, k):      # <= 2*14 + 8 + 23 = 59 steps
    for r = 0 .. k-1: SetB(W, dst, r, GetB(W, dst, r) - q * GetB(W, src, r))

Subroutine VecSubMul2(W, dst, c1, q1, c0, q0, k):        # <= 3*14 + 16 + 23 = 81 steps
    for r = 0 .. k-1:
        x <- GetB(W, dst, r) - q1 * GetB(W, c1, r) - q0 * GetB(W, c0, r)
        SetB(W, dst, r, x)                               # |x| < 2^19 guaranteed after both shears

Subroutine VecSubMul3(W, p1, p2, q0, k):                 # Unpacks q2,q1 (+4) + 4*14 + 24 + 22(Col 3) = 106 steps
    q2 <- UnpackHi(p1); q1 <- UnpackHi(p2)               # held in t3, t4 alongside t0=q0, t1=x, t2=y (5 scratch words)
    for r = 0 .. k-1:
        x <- GetB(W, 3, r) - q2 * GetB(W, 2, r) - q1 * GetB(W, 1, r) - q0 * GetB(W, 0, r)
        SetB(W, 3, r, x)                                 # |x| < 2^19 guaranteed after all three shears

# Scalar single-word signed 64-bit arithmetic subroutines:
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

Subroutine MulQ30(mu_fp, x) -> s64:            # Exact round(mu_fp * x / 2^30), |p|+2^29 <= 2^62+2^29 < 2^63, 1 temp; 6 steps
    p <- mu_fp * x
    return ((p + Q_HALF) >> 30) if p >= 0 else -((-p + Q_HALF) >> 30)

Subroutine FPMulQ30Sq(M, er, mu_fp) -> (v, e): # Compute r * mu^2 with Q31 mu2 ((mu^2+2^28)>>29 < 2^29.2); 7 steps
    mu2 <- (mu_fp * mu_fp + Q29_HALF) >> 29
    return (M * mu2, er - 31)

Subroutine SubTermAligned(acc, sh, vt, et) -> s64: # acc - vt * 2^(et + sh); 7 steps
    if vt == 0: return acc
    shift <- et + sh
    if shift >= 0: return acc - (vt << shift)
    s <- -shift
    return acc if s >= 62 else (acc - (vt >> s))

Subroutine DivInt(aval, ne, M, er) -> s64:     # In-place 4-reg single-divide round(aval*2^ne / (M*2^er)); 13 steps
    if aval == 0: return 0
    sh <- ne - er
    if sh <= -4: return 0
    neg <- (aval < 0); if neg: aval <- -aval
    if sh >= 0: aval <- ((aval << sh) + (M >> 1)) // M
    else:       M <- M << (-sh); aval <- (aval + (M >> 1)) // M
    return (-aval if neg else aval)

Subroutine Mu0FromLam(lam, M0, er0) -> s64:    # Branchless 1-divide Q30 round(lam / r0) (tests lam<0 directly); 10 steps
    if lam == 0: return 0
    a <- (-lam if lam < 0 else lam)
    a <- ((a << (30 - er0)) + (M0 >> 1)) // M0
    return (-a if lam < 0 else a)

Subroutine Mu1Clean(lam_j0, lam_j1, mu10, M1, er1) -> s64: # Zero-BitLen64 Q30 mu_{j,1} (in-place on lam_j0, lam_j1); 20 steps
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
Algorithm EarlyStopMicroSpaceL2(B_in, k):
    if k == 1:
        v[0] <- B_in[0][0]; return v

    W[0..5] <- 0; p1 <- 0; p2 <- 0
    for c = 0 .. k-1:
        for r = 0 .. k-1: SetB(W, c, r, B_in[c][r])
    for c = 0 .. k-1:
        if SelfDot(W, c, k) <= THRESH_SQ:
            for r = 0 .. k-1: v[r] <- GetB(W, c, r)
            return v
    SetState(W, 1)
    d1 <- SelfDot(W, 0, k); x <- d1; L <- BitLen64(x)
    (M0, e0) <- NormFP32FromLen(d1, 0, L)
    SetExp(W, 0, e0); p0 <- (M0 - 2^31) | (BIAS30 << 31)

    while GetState(W) < k:                                  # Invariant: all k columns satisfy SelfDot(c) >= 2^32 + 1
        st <- GetState(W)
        if st == 1 or st == -1:
            d1 <- SelfDot(W, 0, k)
            if st == 1:
                q <- RDivS64(Dot(W, 1, 0, k), d1)
                if q != 0: VecSubMul1(W, 1, 0, q, k)
            g11 <- SelfDot(W, 1, k)
            if g11 <= THRESH_SQ:
                for r = 0 .. k-1: v[r] <- GetB(W, 1, r)
                return v
            if (g11 << 5) < 19 * d1:                        # Exact Lovasz j=1: delta_1 = 19/32
                SwapCols(W, 0, 1, k)
                L <- GetExp(W, 0) + 32                      # Amortized monotonic L0 (<= 8 decrements total!)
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
                    (M1, e1) <- NormFP32Hi8(r1_val, -sh)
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
                VecSubMul2(W, 2, 1, q1, 0, q0, k)
                lam20 <- Dot(W, 2, 0, k); lam21 <- Dot(W, 2, 1, k)
                p1 <- SetHi(p1, Mu0FromLam(lam20, UnpackM(p0), GetExp(W, 0)))
                p2 <- SetHi(p2, Mu1Clean(lam20, lam21, UnpackHi(p0), UnpackM(p1), GetExp(W, 1)))
            g22 <- SelfDot(W, 2, k)
            if g22 <= THRESH_SQ:
                for r = 0 .. k-1: v[r] <- GetB(W, 2, r)
                return v
            sh <- CoarseSh56(g22)
            (t0v, t0e) <- FPMulQ30Sq(UnpackM(p0), GetExp(W, 0), UnpackHi(p1))
            rnew_val <- SubTermAligned(g22 << sh, sh, t0v, t0e)
            if LovaszCmpFast(rnew_val, -sh, UnpackM(p1), GetExp(W, 1), 12): # delta_2 = 12/32 = 3/8
                SwapCols(W, 1, 2, k); SetState(W, -1)
            else:
                if k == 4:
                    (t1v, t1e) <- FPMulQ30Sq(UnpackM(p1), GetExp(W, 1), UnpackHi(p2))
                    r2_val <- SubTermAligned(rnew_val, sh, t1v, t1e)
                    (M2, e2) <- NormFP32Hi8(r2_val, -sh)
                    SetExp(W, 2, e2); p2 <- SetM(p2, M2)
                SetState(W, 3)

        else:                                               # st == 3 (k == 4)
            # Phase 1: compute q2 in place (peak 14 words), park q2 in dead p1.hi
            g0 <- Dot(W, 3, 0, 4); g1 <- Dot(W, 3, 1, 4); g2 <- Dot(W, 3, 2, 4)
            m2 <- |g0| | |g1| | |g2|; ne2 <- (CoarseBitLen5(m2) - 32) if m2 > 0 else 0
            if ne2 <= 0: s <- -ne2; g0 <- g0 << s; g1 <- g1 << s; g2 <- g2 << s
            else:        g0 <- g0 >> ne2; g1 <- g1 >> ne2; g2 <- g2 >> ne2
            g1 <- g1 - MulQ30(UnpackHi(p0), g0)
            g2 <- g2 - MulQ30(UnpackHi(p1), g0) - MulQ30(UnpackHi(p2), g1)
            p1 <- SetHi(p1, DivInt(g2, ne2, UnpackM(p2), GetExp(W, 2)))     # p1.hi = q2 (mu20 dead!)

            # Phase 2: recompute updated (g0, g1), compute q1 with CoarseBitLen5, park q1 in dead p2.hi
            g0 <- Dot(W, 3, 0, 4); g0 <- g0 - UnpackHi(p1) * Dot(W, 2, 0, 4)
            g1 <- Dot(W, 3, 1, 4); g1 <- g1 - UnpackHi(p1) * Dot(W, 2, 1, 4)
            m1 <- |g0| | |g1|; ne1 <- (CoarseBitLen5(m1) - 33) if m1 > 0 else 0
            if ne1 <= 0: s <- -ne1; s0 <- g0 << s; g1 <- g1 << s
            else:        s0 <- g0 >> ne1; g1 <- g1 >> ne1
            g1 <- g1 - MulQ30(UnpackHi(p0), s0)
            p2 <- SetHi(p2, DivInt(g1, ne1, UnpackM(p1), GetExp(W, 1)))     # p2.hi = q1 (mu21 dead!)

            # Phase 3: exact q0 and fused VecSubMul3 writeback
            g0 <- g0 - UnpackHi(p2) * Dot(W, 1, 0, 4)
            q0 <- RDivS64(g0, SelfDot(W, 0, 4))
            VecSubMul3(W, p1, p2, q0, 4)

            # Phase 4: clean mu30, mu31 into p1.hi, p2.hi; early-stop on g33 <= 2^32; Lovasz j=3
            lam30 <- Dot(W, 3, 0, 4); lam31 <- Dot(W, 3, 1, 4)
            p1 <- SetHi(p1, Mu0FromLam(lam30, UnpackM(p0), GetExp(W, 0)))
            p2 <- SetHi(p2, Mu1Clean(lam30, lam31, UnpackHi(p0), UnpackM(p1), GetExp(W, 1)))
            g33 <- SelfDot(W, 3, 4)
            if g33 <= THRESH_SQ:
                for r = 0 .. 3: v[r] <- GetB(W, 3, r)
                return v
            sh <- CoarseSh56(g33)
            (t0v, t0e) <- FPMulQ30Sq(UnpackM(p0), GetExp(W, 0), UnpackHi(p1))
            rnew_val <- SubTermAligned(g33 << sh, sh, t0v, t0e)
            (t1v, t1e) <- FPMulQ30Sq(UnpackM(p1), GetExp(W, 1), UnpackHi(p2))
            rnew_val <- SubTermAligned(rnew_val, sh, t1v, t1e)
            if LovaszCmpFast(rnew_val, -sh, UnpackM(p2), GetExp(W, 2), 10): # delta_3 = 10/32 = 5/16
                SwapCols(W, 2, 3, 4); SetState(W, -2)
            else:
                SetState(W, 4)

    # Normal exit (p0, p1, p2 dead): argmin uses 6 + 4 = 10 words, then 4-way branch writes v[0..k-1] (11 words):
    best_i <- 0; best_n2 <- SelfDot(W, 0, k)
    for i = 1 .. k-1:
        n2 <- SelfDot(W, i, k)
        if n2 < best_n2: best_n2 <- n2; best_i <- i
    for r = 0 .. k-1: v[r] <- GetB(W, best_i, r)
    return v
```

---

## 4. Correctness, Packing Safety, Potential Truncation, Error Analysis, and Length Proof

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`). Every basis update is a unimodular integer column shear or swap preserving `L = B_in · ℤ^k` and `|det B| = d ≥ 1`, so any returned column satisfies `v ∈ L \ {0}`.

### 4.1 20-bit/62-bit packing safety and exact truncated swap counts `T₁ ≤ 5, T₂ ≤ 7, T₃ ≤ 11`
Let `M₂ := 4 · 131,071² = 68,718,428,164 < 2³⁶`, `d_i = det(B_i^T B_i) ∈ ℤ_{≥ 1}`, and `G₂⁺ := 2³² + 1 = 4,294,967,297`.
- **20-bit/62-bit/44-bit packing safety:** `r_i* ≤ M₂ < 2³⁶` throughout. `SetB` is called only on initial input (`< 2¹⁷`), reduced `B[1]` (`< 293,084`), reduced `B[2]` (`< 321,899`), reduced `B[3]` (`‖b₃‖₂² ≤ (1 + (547/1000)² + (65/128)² + 1/4) M₂ < 2³⁶.⁸⁵⁴ ⇒ |B[3][r]| < 352,442 < 2¹⁹ = 524,288`), or column swaps. Thus `val + 2¹⁹ ∈ [1, 2²⁰ - 1]`, `W[0..4] < 2⁶⁰`, `W[5] < 2⁴⁴`, and `p0, p1, p2 < 2⁶²` (`|mu| < 2²⁹.⁰³`, `|q₂|, |q₁| < 32 ≪ 2³⁰`).
- **Early-stop invariant & exact swap bounds (`T₁ ≤ 5, T₂ ≤ 7, T₃ ≤ 11`, `L₀` decs `≤ 8`):** Setup checks `SelfDot(c) ≤ 2³²` for all `c < k` (note `d1 = SelfDot(0)` in Setup can be reused from `c = 0` or recomputed; §5 conservatively bills all 4 Setup `SelfDot`s plus `d1`). Every shear checks `g11 ≤ 2³²`, `g22 ≤ 2³²`, `g33 ≤ 2³²` before any Lovász test or swap, and swaps only permute columns; hence every column satisfies `‖b_i‖₂² ≥ G₂⁺` throughout the `while` loop.
  1. **`T₁ ≤ 5` & `≤ 8` total `L₀` decrements:** At each `j = 1` swap `t`, post-swap `d₁^{(t)} = g11 ≥ G₂⁺` and `d₁^{(t)} ≤ ⌊(19 d₁^{(t-1)} - 1)/32⌋`: `d₁^{(5)} ≤ 5,070,973,373 ≥ G₂⁺`, while **`d₁^{(6)} ≤ 3,010,890,440 < G₂⁺`** ⇒ **`T₁ ≤ 5`**. Since `g11 ≥ G₂⁺` has bit length `≥ 33` and `e₀^{(0)} + 32 ≤ 36`, telescoping gives `∑ dec_t ≤ (36 - 33) + 5 = 8`.
  2. **`T₂ ≤ 7`:** Just before swap `T₂`, `(b₀, b₁)` passed `j = 1` with `‖b₀‖₂² ≥ G₂⁺`, so `d₂^{(T₂-1)} ≥ f₂ := ⌈11 (G₂⁺)² / 32⌉ = 6,341,068,278,290,448,385`. Contracting via `⌊((12·2048 + 1) d₂ - 1)/65536⌋` from `M₂²` gives `d₂^{(6)} ≤ 13,135,302,150,230,301,515 ≥ f₂` and **`d₂^{(7)} ≤ 4,925,938,735,141,145,634 < f₂`** ⇒ **`T₂ ≤ 7`**.
  3. **`T₃ ≤ 11`:** Just before swap `T₃`, `(b₀, b₁, b₂)` passed `j = 1, 2` with `‖b₀‖₂² ≥ G₂⁺`, so `d₃^{(T₃-1)} ≥ f₃ := ⌈121 · 117 · (G₂⁺)³ / 1,024,000⌉ = 1,095,344,821,775,285,053,758,526,981`. Contracting via `⌊((10·2048 + 1) d₃ - 1)/65536⌋` from `M₂³` gives `d₃^{(10)} ≤ 2,883,579,442,362,370,469,563,066,757 ≥ f₃` and **`d₃^{(11)} ≤ 901,162,575,668,696,740,526,140,903 < f₃`** ⇒ **`T₃ ≤ 11`**.

### 4.2 Exact numerical invariants, `NormFP32Hi8`, and zero-overflow proof
Throughout the loop `r₀* ≥ G₂⁺ > 2³²`, `r₁* ≥ (11/32) r₀* > 2³⁰` (`e₁ ≥ -1 > -31`), and `r₂* ≥ (117/1000) r₁* > 2²⁷ ≫ 2¹²`. Every numerical invariant of `δ = (19/32, 3/8, 5/16)` therefore holds with huge headroom:
- **`NormFP32Hi8` `[2⁴⁹, 2⁵⁷)`:** `1 → 2` has `r1_val ≥ 9.26·2⁴⁹`; `2 → 3` has `r2_val ≥ 1.69·2⁴⁹`, both `< 2⁵⁷`.
- **Level errors:** Conservatively (already holding for any `r₂* ≥ 2¹²`; under `r₂* > 2²⁷`, actual `err(q₂), err(q₁) < 10⁻⁴`): `j = 1` exact (`|μ_{1,0}*| ≤ 1/2`, `eps_r1 ≤ 2.78 × 10⁻⁹`); `j = 2` gives `err(q₁) ≤ 0.00327 < 1/128 ⇒ |μ_{2,1}*| ≤ 65/128`, `|μ_{2,0}*| ≤ 1/2`, `r₂* > (117/1000) r₁*`, `d₂^{new} < (3/8 + 2⁻¹⁶) d₂`, `eps_r2 < 6.18 × 10⁻⁸`; `j = 3` (where `r₂* > 2²⁷`, well above `2¹²`) gives `err(q₂) ≤ 0.00048 ≪ 47/1000 ⇒ |μ_{3,2}*| ≤ 547/1000`, post-`q₂` `err(q₁) ≤ 0.00512 < 1/128 ⇒ |μ_{3,1}*| ≤ 65/128`, exact `|μ_{3,0}*| ≤ 1/2`, `d₃^{new} < (5/16 + 2⁻¹⁶) d₃`, and `r₃* > (13/1000) r₂*`. Note that even if `VecSubMul2`/`VecSubMul3` produces a short vector with `g_{jj} ≤ 2³²`, `Mu0FromLam` and `Mu1Clean` before the `g_{jj} ≤ 2³²` check still read untouched `(B[0], B[1])` with `r₀* > 2³², r₁* > 2³⁰` and `|lam_{j,0}| ≤ r₀*/2`, so they remain 100% overflow-free.
- **Zero signed 64-bit overflow:** By Bessel's inequality under `r₀* > 2³², r₁* > 2³⁰, r₂* > 2²⁷`, all quotients satisfy `|q₂| ≤ 25, |q₁| ≤ 15, |q₀| ≤ 20 < 32 = 2⁵`, so all intermediate inner products, shear coordinates `|x| < 2²⁴`, `MulQ30` (`|p| + 2²⁹ < 2⁶³`), `FPMulQ30Sq` (`< 2⁶¹.¹⁶`), `DivInt` (`sh ≤ 11 ≤ 24`), `Mu0FromLam` (`e₀ ∈ {1..4} ⇒ 30 - e₀ ∈ {26..29}`), `Mu1Clean` (`e₁ ≥ -1`), `SubTermAligned` (`< 2⁵⁸.¹`), and `LovaszCmpFast` (`k_sh ∈ [-35, 22]`) stay far below `2⁶³`.

### 4.3 Rigorous exact rational proof of `‖v‖₂ ≤ 65,536 · d^{1/k}` on EVERY exit
1. **`k = 1`:** `v = [B_in[0][0]]` has `‖v‖₂ = d ≤ 65,536 · d`.
2. **Any early exit (`SelfDot ≤ 2³²` at Setup or after `j ∈ {1, 2, 3}`):** `‖v‖₂ ≤ 2¹⁶ = 65,536 ≤ 65,536 · d^{1/k}` (since `d ≥ 1`).
3. **Normal exit (`state == k`):** With `c₁ = 11/32, c₂ = 117/1000, c₃ = 13/1000, e₁ = 1/4, e₂ = 258/1000, e₃ = 300/1000`, and `M = min_i ‖b_i‖₂² = ‖v‖₂²`:
   - `k = 2`: `d² ≥ (11/32) M² > M²/81 ⇒ ‖v‖₂ ≤ 3 d^{1/2} < 65,536 d^{1/2}`.
   - `k = 3`: `d² ≥ (11/32)²(117/1000) M³ > M³/729 ⇒ ‖v‖₂ ≤ 3 d^{1/3} < 65,536 d^{1/3}`.
   - `k = 4`: Normalizing `M = 1`, **(H1)** `x₀ x₁ ≥ 3/4` and **(H2)** `x₀ x₁² ≥ 9/16`. Cases: (1) `x₀ ≥ 11/5 ⇒ d² ≥ c₁³ c₂² c₃ (11/5)⁴ > 1/6,561`; (2) `x₀+x₁+x₂ ≤ 33/10 ⇒ x₃ ≥ 1/100 ⇒ d² ≥ (9/16)(117/1000)/100 > 1/6,561`; (3a) `x₁ ≥ 19/20 ⇒ d² ≥ c₂² c₃ (19/20)³ > 1/6,561`; (3b) `x₁ < 19/20, x₀ < 11/5, x₀+x₁+x₂ > 33/10 ⇒ x₂ > 3/20 ⇒ d² ≥ (3/4)(13/1000)(3/20)² > 1/6,561`. Hence `‖v‖₂ ≤ 3 · d^{1/4} ≪ 65,536 · d^{1/4}`.

---

## 5. Worst-Case Work Bound: `W = 21,000` Steps

The worst case is `k = 4` running to normal exit (any early exit unpacks `v[0..k-1]` in `≤ 18` steps, strictly less than the `126`-step normal Final exit, and skips the remainder of the loop). With `T₁ ≤ 5, T₂ ≤ 7, T₃ ≤ 11`, flow conservation yields `6` `j = 1` full, `7` `j = 1` fast, `8` `1 → 2` & `j = 2` full, `11` `j = 2` fast, `12` `2 → 3` & `j = 3` full (**`44` outer-loop iterations total**). Actual outer-loop dispatch is ≤ `8` steps/iteration; we budget **16 steps/iteration** (`704` steps) including `+8` steps/iteration of scalar load/spill cushion:

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (`1` `k==1` + `6` zero `W` + `16` loads + `90` pack `B` + `4×SelfDot(84)` + `8` early checks + `SetState(6)` + `SelfDot(21)` + `1+BitLen64(17)+NormFromLen(10)` + `12`) | `272` | `1` | `272` |
| `j = 1` full (`GetState(4)` + `SelfDot(21)` + `1` + `Dot(35)` + `RDiv(10)` + `1` + `VecSubMul1(59)` + `SelfDot(21)` + `2` early check + `4`) | `158` | `6` | `948` |
| `j = 1` fast (`GetState(4)` + `SelfDot(21)` + `1` + `SelfDot(21)` + `2` early check + `4`) | `53` | `7` | `371` |
| `j = 1` swap (`SwapCols(74)` + `GetExp(4)+1+3(while)+NormFromLen(10)` + `SetExp(6)+SetM(3)+SetState(6)`) | `107` | `5` | `535` |
| `j = 1` swap amortized `L` decrements (`4` ops per decrement) | `4` | `8` (total) | `32` |
| `1 → 2` transition (`1` + `Dot(35)` + `6` + `Mu0(10)` + `4` + `CoarseSh56(12)` + `1` + `8` + `FPMulSq(7)` + `SubTerm(7)` + `1` + `NormFP32Hi8(12)` + `6+3+6`) | `119` | `8` | `952` |
| `j = 2` full (`5` + `2·Dot+q1(120)` + `q0+VecSubMul2(149)` + `mu2_clean(122)` + `2` early check + `rnew+Lovasz(74)`) | `472` | `8` | `3,776` |
| `j = 2` fast (`GetState(4)` + `1` + `2` early check + `rnew+Lovasz(74)`) | `81` | `11` | `891` |
| `j = 2` swap (`SwapCols(74)` + `SetState(6)`) | `80` | `7` | `560` |
| `2 → 3` transition (`1` + `8` + `FPMulSq(7)` + `SubTerm(7)` + `1` + `NormFP32Hi8(12)` + `6+3+6`) | `51` | `12` | `612` |
| `j = 3` full (`4` + `Phase1 q2(184)` + `Phase2 q1 w/ CBL5(205)` + `Phase3 q0+VecSubMul3(176)` + `Phase4 mu3+early(2)+rnew+Lovasz(220)`) | `789` | `12` | `9,468` |
| `j = 3` swap (`SwapCols(74)` + `SetState(6)`) | `80` | `11` | `880` |
| Final exit & argmin (`SetState(6)` + `5`(loop exit) + `4×SelfDot(84)` + `10` compares/moves + `3`(4-way branch) + `18` unpack/store output) | `126` | `1` | `126` |
| **Core arithmetic, packing, swaps, checks & memory subtotal** | | | **`19,423`** |
| Outer loop dispatch (≤ 8/iter) + scalar load/spill cushion (+8/iter) (`44` iterations × `16` steps) | | | **`704`** |
| **Total worst-case work** | | | **`20,127 ≤ 21,000`** |

Thus **`W = 21,000`** holds with `873` steps of additional margin beyond the `704`-step overhead (`21,000 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 896` Bits (14 Words)

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words) and every live variable fits strictly inside **14 signed 64-bit words = 896 bits** (`896 ≪ 2³²`): **9 persistent words** (`W[0..5], p0, p1, p2`) plus **5 scratch registers** (`t0..t4`). The constant `THRESH_SQ = 2³²` is a compile-time immediate (0 words), and on any early or normal exit `p0, p1, p2` are dead so writing `v[0..3]` uses `≤ 11 ≪ 14` words:

| Execution Site | Live Persistent (`9` words) | Explicit Scratch Register Assignment (`t0..t4`, `≤ 5` words) | Total Words |
| :--- | :---: | :--- | :---: |
| Setup & `j = 1` swap (`NormFP32FromLen`) | `W[0..5], p0, p1, p2` | `t0=d1/g11, t1=x/L, t2=L/M0, t3=M0/e0, t4=e0/sh` | **`14`** |
| `j = 1` full (`RDivS64`, `VecSubMul1`) | `W[0..5], p0, p1, p2` | `RDivS64`: `t0=d1, t1=num, t2=anum, t3=den2` (`13`); `VecSubMul1`: `t0=d1, t1=q, t2=x, t3=y` (`13`) | **`13`** |
| `1 → 2` (`FPMulQ30Sq`, `NormFP32Hi8`) | `W[0..5], p0, p1, p2` | `t0=g11/r1_val, t1=sh, t2=t0v/sh_hi, t3=t0e/M1, t4=M0/e1` | **`14`** |
| `j = 2` full (`s1`, `DivInt`, `q0`, `Mu0FromLam`) | `W[0..5], p0, p1, p2` | `t0=g0/lam20, t1=g1/aval/q1/lam21, t2=ne1/sh/(M1>>1)/a, t3=s/e1/neg/(30-e0), t4=s0/M1/M0` | **`14`** |
| `j = 3` Phase 1 (`g2=Dot(3,2)`, `ne2` shift, `s2`, `DivInt`) | `W[0..5], p0, p1, p2` | `t0=g0, t1=g1, t2=g2/acc, t3=ne2/x, t4=s/t/y` (`14`); `DivInt`: `t0=aval(g2), t1=sh/(M2>>1), t2=e2/neg, t3=M2` (`13`) | **`14`** |
| `j = 3` Phase 2 (`Dot(2,1)`, `ne1` shift, `s1`, `DivInt`) | `W[0..5], p0, p1, p2` | `Dot`: `t0=g0, t1=g1, t2=acc, t3=x/q2, t4=y` (`14`); shift/`s1`: `t0=g0, t1=g1, t2=ne1, t3=s/t, t4=s0` (`14`); `DivInt`: `t0=g0, t1=aval(g1), t2=sh/(M1>>1), t3=e1/neg, t4=M1` (`14`) | **`14`** |
| `j = 3` Phase 3 (`q0 = RDivS64`, `VecSubMul3`) | `W[0..5], p0, p1, p2` | `RDivS64`: `t0=g0, t1=den/(den<<1), t2=anum, t3=q0` (`13`); `VecSubMul3`: `t0=q0, t1=x, t2=y, t3=q2, t4=q1` (`14`) | **`14`** |
| `j = 3` Phase 4 (`Mu0`, `Mu1Clean`, `g33`, `rnew`, `Lovasz`) | `W[0..5], p0, p1, p2` | `Mu0`: `t0=lam30, t1=lam31, t2=a, t3=(30-e0)/(M0>>1), t4=M0` (`14`); `Mu1`: `t0..t3` (`13`); `Lovasz`: `t0=rnew, t1=sh, t2=M2, t3=k_sh, t4=rhs` (`14`) | **`14`** |
| Any early exit or normal exit (`p0..p2` dead) | `W[0..5]` (`6` words) | Early exit: `v[0..3]` (`6+4=10`); normal argmin (`6+4=10`), then 4-way branch writes `v[0..3]` (`6+1+4=11`) | **`11`** |

Every single line of `EarlyStopMicroSpaceL2` stays strictly within **14 signed 64-bit words = 896 bits**.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `21,000` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `896` bits (`14 × 64-bit` words)
- **Length multiplier `γ`**: `65,536 / 1` (exact rational `65,536 = 2¹⁶`)
- **Success probability**: `1` (deterministic `≥ 99%`)
