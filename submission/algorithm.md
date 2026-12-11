# Two's-Complement Fused Exact Integral Asymmetric-δ LLL (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 90000, 3072, 2/1)** for a deterministic, exact-integer lattice basis reduction algorithm operating purely on signed 64-bit word-sized integers (with zero floating-point, CLZ, or widening-multiply assumptions). It covers cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4` and all full-rank `B ∈ ℤ^{k×k}` with `|B_ij| < 2¹⁷`) and therefore also covers cutoff 2.

Because `D₄ ∈ B_{4,4}` satisfies `λ₁(D₄) / det(D₄)^{1/4} = 2^{1/4} ≈ 1.1892 > 1` and the scorer rounds `γ` up to an integer, `γ = 2` is the global theoretical minimum on the length-multiplier axis. The algorithm is **deterministic** (success probability `1 ≥ 99%`) and its length, termination, bit-width, work `W`, and space `S` guarantees are established rigorously.

---

## 1. Key Algorithmic Design Choices

1. **Asymmetric per-level Lovász thresholds `δ = (δ₁, δ₂, δ₃) = (9/16, 7/16, 5/16)` with shortest-column output:**
   Let `d_i = det(B_i^T B_i) = ∏_{ℓ=0}^{i-1} ‖b_ℓ*‖₂² ∈ ℤ_{≥ 1}` (`i ∈ {1, 2, 3}`, `d_0 = 1`). Size reduction leaves all `d_i` unchanged, and swapping `b_{j-1} ↔ b_j` changes **only** `d_j` (strictly reducing it via `d_j^{new} ≤ ⌊(num_j · d_j - 1) / 16⌋`), leaving `d_i` (`i ≠ j`) invariant. Exact integer iteration from `d_j^{init} ≤ (4 · 131,071²)^j` down to `1` yields independent swap bounds `T₁ ≤ 42`, `T₂ ≤ 59`, `T₃ ≤ 64`. Returning `v = argmin_{0 ≤ i < k} ‖b_i‖₂` guarantees `‖v‖₂ ≤ 2 · |det B|^{1/k}` for all `k ∈ {1, 2, 3, 4}`.
2. **Signed-high-word two's-complement base-`2⁵⁸` representation (`tc128`, `tc192`):**
   A 2-word integer `A = (w1, w0)` represents `w1 · 2⁵⁸ + w0` with `0 ≤ w0 < 2⁵⁸` and signed `w1 ∈ [-2⁵⁸, 2⁵⁸ - 1]`. This eliminates all sign-bit pack/unpack overhead and reduces `Add128`/`Sub128` to **5 steps**.
3. **Single-buffer in-place `Mul74To192` + `SubMul74From192` / `SubSq74From192`:**
   We compute `buf <- A · B` into a single 3-word buffer `buf` and subtract `C · D` (or `C²`) directly in place diagonal-by-diagonal, eliminating any second 3-word buffer (`-192` bits) and `Sub192`.
4. **4-division `ExactDiv192ByD1`, monotonic shift cache `(s2, s3)`, and fused `RDivRem128`:**
   Because every call satisfies `|N / d₁| < 2¹⁰⁹`, the top chunk above bit 108 is `r = (w2 << 8) + (w1 >> 50) < 2 d₁`, needing at most one conditional subtraction and **only 4** single-word 64-bit divisions. Because `d₂` and `d₃` decrease monotonically across swaps, maintaining cached shifts `s2 ∈ [0, 32]` and `s3 ∈ [0, 68]` via `UpdateShift` takes at most `32 + 68 = 100` decrements across the entire run, eliminating binary-search `BitLen` from every division; `RDivRem128` returns `(q, lam - q · d)` directly (avoiding duplicate multiplication), and skips remainder maintenance for `q₂` where `λ_{3,2}` is dead afterwards.

---

## 2. Number Representation and Primitive Subroutines

All operations use **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (no unsigned wraparound, no widening 64×64→128 multiply, no `CLZ`, no floating point). Let `B58 = 2⁵⁸`, `M58 = 2⁵⁸ - 1`, `M29 = 2²⁹ - 1`, `M27 = 2²⁷ - 1`. For any signed integer `x` and `k ≥ 0`, `x >> k` denotes floor arithmetic right shift `⌊x / 2^k⌋` and `x & (2^k - 1)` denotes the non-negative low-bit residue `x - (x >> k) · 2^k ∈ [0, 2^k - 1]` (standard two's-complement bit semantics).

- **`tc128`**: pair `(w1, w0)` of signed 64-bit words with `0 ≤ w0 < 2⁵⁸`, `-2⁵⁸ ≤ w1 < 2⁵⁸`, representing `w1 · 2⁵⁸ + w0` (range `[-2¹¹⁶, 2¹¹⁶ - 1]`). Non-negativity is simply `w1 >= 0`.
- **`tc192`**: triple `(w2, w1, w0)` of signed 64-bit words with `0 ≤ w0, w1 < 2⁵⁸`, `-2⁵⁸ ≤ w2 < 2⁵⁸`, representing `w2 · 2¹¹⁶ + w1 · 2⁵⁸ + w0`.

Every step count below counts each elementary signed 64-bit operation (add, sub, mul, div, shift, bitwise op, compare, load, or store) as 1 step:

```
Subroutine Dot(u, v, k) -> s64:                # Worst case (k=4, unrolled): 8 loads + 4 muls + 3 adds = 15 steps
    acc <- 0
    for r = 0 .. k-1: acc <- acc + u[r] * v[r]
    return acc

Subroutine VecSubMul(dst, src, q, k):          # Worst case (k=4, unrolled): 8 loads + 4 muls + 4 subs + 4 stores = 20 steps
    for r = 0 .. k-1: dst[r] <- dst[r] - q * src[r]

Subroutine Add128(A, B) -> tc128:              # 5 steps
    s0 <- A.w0 + B.w0; return (A.w1 + B.w1 + (s0 >> 58), s0 & M58)

Subroutine Sub128(A, B) -> tc128:              # 5 steps
    s0 <- A.w0 - B.w0; return (A.w1 - B.w1 + (s0 >> 58), s0 & M58)

Subroutine Neg128(A) -> tc128:                 # 5 steps
    s0 <- -A.w0; return (-A.w1 + (s0 >> 58), s0 & M58)

Subroutine MulS37(a, b) -> tc128:              # |a|, |b| < 2^40; 27 steps worst case
    sa <- (a < 0); sb <- (b < 0); aa <- |a|; bb <- |b|
    a0 <- aa & M29; a1 <- aa >> 29; b0 <- bb & M29; b1 <- bb >> 29
    m0 <- a0 * b0; m1 <- a0 * b1 + a1 * b0; m2 <- a1 * b1
    lo <- m0 + ((m1 & M29) << 29); w0 <- lo & M58; w1 <- m2 + (m1 >> 29) + (lo >> 58)
    return Neg128((w1, w0)) if (sa != sb) else (w1, w0)

Subroutine SqS37(a) -> tc128:                  # |a| < 2^40; 16 steps (incl. |a|)
    aa <- |a|; a0 <- aa & M29; a1 <- aa >> 29
    m0 <- a0 * a0; m1 <- (a0 * a1) << 1; m2 <- a1 * a1
    lo <- m0 + ((m1 & M29) << 29); w0 <- lo & M58; w1 <- m2 + (m1 >> 29) + (lo >> 58)
    return (w1, w0)

Subroutine Mul74SmallQ(A, q) -> tc128:         # |A| < 2^75 (3 halves), |q| < 2^22; 27 steps signed (16 if A,q >= 0)
    sa <- (A.w1 < 0); (a1, a0) <- Neg128(A) if sa else A
    sq <- (q < 0); aq <- |q|
    h0 <- a0 & M29; h1 <- a0 >> 29
    p0 <- h0 * aq; p1 <- h1 * aq; p2 <- a1 * aq
    t0 <- p0 + ((p1 & M29) << 29); r0 <- t0 & M58; r1 <- p2 + (p1 >> 29) + (t0 >> 58)
    return Neg128((r1, r0)) if (sa != sq) else (r1, r0)

Subroutine Mul112PosSmallQ(A, q) -> tc128:     # 0 <= A < 2^110 (4 halves), 0 <= q < 2^22, A*q < 2^116; 20 steps (actual 18)
    h0 <- A.w0 & M29; h1 <- A.w0 >> 29; h2 <- A.w1 & M29; h3 <- A.w1 >> 29
    p0 <- h0 * q; p1 <- h1 * q; p2 <- h2 * q; p3 <- h3 * q     # A*q < 2^116 => p3 < 2^29
    t0 <- p0 + ((p1 & M29) << 29); r0 <- t0 & M58
    t1 <- p2 + (p1 >> 29) + (t0 >> 58); r1 <- t1 + (p3 << 29)  # r1 < 2^58 since A*q < 2^116
    return (r1, r0)

Subroutine Mul74To192(A, B) -> tc192:          # 0 <= A < 2^75, |B| < 2^75; 49 steps signed (33 if B >= 0)
    sb <- (B.w1 < 0); (b1, b0) <- Neg128(B) if sb else B
    al0 <- A.w0 & M29; al1 <- A.w0 >> 29; bl0 <- b0 & M29; bl1 <- b0 >> 29
    # Let sg(x) = -x if sb else x (no-op when B >= 0):
    t <- sg(al0*bl0);                                   u <- t & M29; c <- t >> 29
    t <- sg(al0*bl1 + al1*bl0) + c;                     w0 <- u | ((t & M29) << 29); c <- t >> 29
    t <- sg(al0*b1 + al1*bl1 + A.w1*bl0) + c;           u <- t & M29; c <- t >> 29
    t <- sg(al1*b1 + A.w1*bl1) + c;                     w1 <- u | ((t & M29) << 29); c <- t >> 29
    w2 <- sg(A.w1*b1) + c
    return (w2, w1, w0)

Subroutine SubMul74From192(buf, C, D) -> tc192: # In-place buf <- buf - C*D (|C|,|D| < 2^75); 60 steps
    sc <- (C.w1 < 0); (c1, c0) <- Neg128(C) if sc else C
    sd <- (D.w1 < 0); (d1, d0) <- Neg128(D) if sd else D
    add_mag <- (sc != sd)                       # -(C*D) = +(|C|*|D|) iff C, D have opposite signs
    cl0 <- c0 & M29; cl1 <- c0 >> 29; dl0 <- d0 & M29; dl1 <- d0 >> 29   # c0, d0 dead hereafter
    # Let sg(x) = x if add_mag else -x:
    t <- (buf.w0 & M29) + sg(cl0*dl0);                              u <- t & M29; c <- t >> 29
    t <- (buf.w0 >> 29) + sg(cl0*dl1 + cl1*dl0) + c;                buf.w0 <- u | ((t & M29) << 29); c <- t >> 29
    t <- (buf.w1 & M29) + sg(cl0*d1 + cl1*dl1 + c1*dl0) + c;        u <- t & M29; c <- t >> 29
    t <- (buf.w1 >> 29) + sg(cl1*d1 + c1*dl1) + c;                  buf.w1 <- u | ((t & M29) << 29); c <- t >> 29
    buf.w2 <- buf.w2 + sg(c1*d1) + c
    return buf

Subroutine SubSq74From192(buf, C) -> tc192:     # In-place buf <- buf - C^2 (|C| < 2^75); 43 steps
    sc <- (C.w1 < 0); (c1, c0) <- Neg128(C) if sc else C
    cl0 <- c0 & M29; cl1 <- c0 >> 29
    t <- (buf.w0 & M29) - cl0*cl0;                                  u <- t & M29; c <- t >> 29
    t <- (buf.w0 >> 29) - ((cl0*cl1) << 1) + c;                     buf.w0 <- u | ((t & M29) << 29); c <- t >> 29
    t <- (buf.w1 & M29) - (((cl0*c1) << 1) + cl1*cl1) + c;          u <- t & M29; c <- t >> 29
    t <- (buf.w1 >> 29) - ((cl1*c1) << 1) + c;                      buf.w1 <- u | ((t & M29) << 29); c <- t >> 29
    buf.w2 <- buf.w2 - c1*c1 + c
    return buf

Subroutine ExactDiv192ByD1(N, d1) -> tc128:     # |N| < 2^147, 1 <= d1 < 2^36, d1 | N, |N/d1| < 2^109;
                                                # 44 steps when N >= 0, 60 steps signed
    neg <- (N.w2 < 0)
    if neg:                                     # 11-step tc192 negation (skipped when N >= 0)
        s0 <- -N.w0; w0 <- s0 & M58; s1 <- -N.w1 + (s0 >> 58); w1 <- s1 & M58; w2 <- -N.w2 + (s1 >> 58)
    else: (w2, w1, w0) <- N
    r <- (w2 << 8) + (w1 >> 50)                 # floor(|N| / 2^108) < 2*d1 < 2^37
    if r >= d1: r <- r - d1; rw1 <- 2^50
    else:       rw1 <- 0
    # Only 4 single-word 64-bit divisions (chunks of 27 bits; cur < 2^36 * 2^27 = 2^63):
    cur <- (r << 27) + ((w1 >> 23) & M27);                    q <- cur // d1; r <- cur - q * d1; rw1 <- rw1 + (q << 23)
    cur <- (r << 27) + ((w0 >> 54) | ((w1 & (2^23-1)) << 4)); q <- cur // d1; r <- cur - q * d1
    rw1 <- rw1 + (q >> 4); rw0 <- (q & 15) << 54
    cur <- (r << 27) + ((w0 >> 27) & M27);                    q <- cur // d1; r <- cur - q * d1; rw0 <- rw0 + (q << 27)
    cur <- (r << 27) + (w0 & M27);                            q <- cur // d1; r <- cur - q * d1; rw0 <- rw0 + q
    return Neg128((rw1, rw0)) if neg else (rw1, rw0)

Subroutine CmpLovasz128(d_new, d_old, num) -> bool:   # 16*d_new < num*d_old (num in {5,7}); 15 steps
    p0 <- d_new.w0 << 4; l0 <- p0 & M58; l1 <- (d_new.w1 << 4) + (p0 >> 58)
    q0 <- d_old.w0 * num; r0 <- q0 & M58; r1 <- d_old.w1 * num + (q0 >> 58)
    return (l1 < r1) or (l1 == r1 and l0 < r0)

Subroutine ShiftTop(A, s) -> s64:              # floor(A / 2^s) for non-neg tc128 A, 0 <= s <= 68; 6 steps
    if s == 0:    return A.w0 + (A.w1 << 58)
    elif s < 58:  return (A.w0 >> s) + (A.w1 << (58 - s))
    else:         return A.w1 >> (s - 58)

Subroutine UpdateShift(d, s) -> s64:           # 8 steps per call + 9 steps per decrement (<= 32 for s2, <= 68 for s3 total)
    while s > 0 and ShiftTop(d, s) < 2^39:
        s <- s - 1
    return s

Subroutine RDivS64(num, den) -> s64:           # Exact round(num/den), |num|, den < 2^62; 12 steps
    anum <- |num|
    if (anum << 1) <= den: return 0
    q <- ((anum << 1) + den) // (den << 1)
    return (-q if num < 0 else q)

Subroutine RDivRem128(lam, d, s, is_d2, need_rem) -> (s64, tc128):
    # Exact q = round(lam/d) and (if need_rem) rem = lam - q*d; 82 steps (d2, with rem), 72 steps (d3, no rem)
    neg <- (lam.w1 < 0); alam <- Neg128(lam) if neg else lam
    t0 <- alam.w0 << 1; t1 <- (alam.w1 << 1) + (t0 >> 58); t0 <- t0 & M58
    if (t1 < d.w1) or (t1 == d.w1 and t0 <= d.w0): return (0, lam)
    d_hat <- ShiftTop(d, s); lam_hat <- ShiftTop(alam, s)
    q <- (lam_hat + (d_hat >> 1)) // d_hat     # Single 64-bit integer divide
    qd <- Mul74SmallQ(d, q) if is_d2 else Mul112PosSmallQ(d, q)
    rem <- Sub128(alam, qd)
    rneg <- (rem.w1 < 0); arem <- Neg128(rem) if rneg else rem
    u0 <- arem.w0 << 1; u1 <- (arem.w1 << 1) + (u0 >> 58); u0 <- u0 & M58
    if (u1 > d.w1) or (u1 == d.w1 and u0 > d.w0):
        if not rneg:
            q <- q + 1
            if need_rem: rem <- Sub128(rem, d)
        else:
            q <- q - 1
            if need_rem: rem <- Add128(rem, d)
    if neg:
        q <- -q
        if need_rem: rem <- Neg128(rem)
    return (q, rem)
```

---

## 3. Main Algorithm

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷`. Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`.

```
Algorithm AsymmetricExactLLLv2(B_in, k):
    Copy B_in[0..k-1][0..k-1] into working array B[0..k-1][0..k-1] (signed 64-bit words)
    if k == 1:
        Copy B[0][0] into v[0] and return v

    d1 <- Dot(B[0], B[0], k); g11 <- Dot(B[1], B[1], k); lam10 <- Dot(B[1], B[0], k)
    d2_init <- False; d3_init <- False; just_swapped_down <- False
    s2 <- 32; s3 <- 68; j <- 1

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
            if (g11 << 4) < 9 * d1:            # Lovasz j=1: delta_1 = 9/16
                Swap 4-word columns B[0][0..k-1] <-> B[1][0..k-1]
                Swap d1 <-> g11
            else:
                if k > 2 and not d2_init:
                    d2 <- Sub128(MulS37(d1, g11), SqS37(lam10))
                    s2 <- UpdateShift(d2, s2)
                    d2_init <- True
                j <- 2

        elif j == 2:
            if just_swapped_down:
                just_swapped_down <- False
                d2_new <- tmp128; g22 <- g33   # cached from j=3 swap
            else:
                lam20 <- Dot(B[2], B[0], k); g21 <- Dot(B[2], B[1], k)
                lam21 <- Sub128(MulS37(d1, g21), MulS37(lam20, lam10))
                (q1, lam21) <- RDivRem128(lam21, d2, s2, is_d2=True, need_rem=True)
                if q1 != 0:
                    VecSubMul(B[2], B[1], q1, k)
                    lam20 <- lam20 - q1 * lam10
                q0 <- RDivS64(lam20, d1)
                if q0 != 0:
                    VecSubMul(B[2], B[0], q0, k)
                    lam20 <- lam20 - q0 * d1
                g22 <- Dot(B[2], B[2], k)
                d2_new <- Sub128(MulS37(d1, g22), SqS37(lam20))
            if CmpLovasz128(d2_new, d2, 7):    # Lovasz j=2: delta_2 = 7/16
                Swap 4-word columns B[1][0..k-1] <-> B[2][0..k-1]
                d2 <- d2_new; s2 <- UpdateShift(d2, s2)
                lam10 <- lam20; g11 <- g22
                just_swapped_down <- True
                j <- 1
            else:
                if k == 4 and not d3_init:
                    buf <- Mul74To192(d2, d2_new)             # both >= 0 (33 steps)
                    buf <- SubSq74From192(buf, lam21)
                    d3 <- ExactDiv192ByD1(buf, d1)            # buf >= 0 (44 steps)
                    s3 <- UpdateShift(d3, s3)
                    d3_init <- True
                j <- 3

        elif j == 3:
            lam30 <- Dot(B[3], B[0], k); g31 <- Dot(B[3], B[1], k)
            lam31 <- Sub128(MulS37(d1, g31), MulS37(lam30, lam10))
            g32 <- Dot(B[3], B[2], k)
            tmp128 <- Sub128(MulS37(d1, g32), MulS37(lam30, lam20))   # t32
            buf <- Mul74To192(d2, tmp128)                             # signed (49 steps)
            buf <- SubMul74From192(buf, lam31, lam21)                 # 60 steps
            tmp128 <- ExactDiv192ByD1(buf, d1)                        # lam32 reuses tmp128 (60 steps)

            (q2, _) <- RDivRem128(tmp128, d3, s3, is_d2=False, need_rem=False)
            if q2 != 0:
                VecSubMul(B[3], B[2], q2, k)
                lam31 <- Sub128(lam31, Mul74SmallQ(lam21, q2))
                lam30 <- lam30 - q2 * lam20
            (q1, lam31) <- RDivRem128(lam31, d2, s2, is_d2=True, need_rem=True)
            if q1 != 0:
                VecSubMul(B[3], B[1], q1, k)
                lam30 <- lam30 - q1 * lam10
            q0 <- RDivS64(lam30, d1)
            if q0 != 0:
                VecSubMul(B[3], B[0], q0, k)
                lam30 <- lam30 - q0 * d1

            g33 <- Dot(B[3], B[3], k)
            tmp128 <- Sub128(MulS37(d1, g33), SqS37(lam30))           # t33 (also cached_d2_new)
            buf <- Mul74To192(d2, tmp128)                             # both >= 0 (33 steps)
            buf <- SubSq74From192(buf, lam31)
            d3_new <- ExactDiv192ByD1(buf, d1)                        # buf >= 0 (44 steps); overwrites buf

            if CmpLovasz128(d3_new, d3, 5):    # Lovasz j=3: delta_3 = 5/16
                Swap 4-word columns B[2][0..k-1] <-> B[3][0..k-1]
                d3 <- d3_new; s3 <- UpdateShift(d3, s3)
                lam20 <- lam30; lam21 <- lam31                        # tmp128=t33 and g33 stay live for j=2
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

## 4. Correctness and Exact-Arithmetic Proof on Every Eligible Basis

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷`, so `|B_in[c][r]| ≤ 131,071`. The algorithm is deterministic, so its success probability is `1 ≥ 99/100`.

### 4.1 Nonzero lattice vector and Bareiss / LLL invariants
Every basis update is a unimodular column swap `B[j-1] ↔ B[j]` or integer shear `B[i] ← B[i] - q B[ℓ]` (`ℓ < i, q ∈ ℤ`), preserving `L = B · ℤ^k` and `|det B| = d ≥ 1`. Hence every column is nonzero in `L`, and the returned `v = B[best_i]` satisfies `v ∈ L \ {0}`.

Let `b_0*, …, b_{k-1}*` be the Gram-Schmidt orthogonalization, `μ_{i,ℓ} = ⟨b_i, b_ℓ*⟩ / ‖b_ℓ*‖²`, `d_0 = 1`, `d_i = det(B_i^T B_i) = ∏_{ℓ=0}^{i-1} ‖b_ℓ*‖² ∈ ℤ_{≥ 1}`, and `λ_{i,ℓ} = d_{ℓ+1} μ_{i,ℓ} ∈ ℤ`. Standard Bareiss determinant identities establish:
- `λ_{i,0} = ⟨b_i, b_0⟩`, `d₁ = ‖b_0‖²`, `λ_{i,1} = d₁ ⟨b_i, b₁⟩ - λ_{i,0} λ_{1,0}`, `d₂ = d₁ ‖b₁‖² - λ_{1,0}²`.
- `λ_{3,2} = (d₂ (d₁ ⟨b₃, b₂⟩ - λ_{3,0} λ_{2,0}) - λ_{3,1} λ_{2,1}) / d₁` and `d₃ = (d₂ (d₁ ‖b₂‖² - λ_{2,0}²) - λ_{2,1}²) / d₁` (both exact integer divisions by `d₁`).
- Swapping `b_{j-1} ↔ b_j` replaces `d_j` by `d_j^{new} = d_{j-1} ‖π_{j-1}(b_j)‖²`, leaving `d_i` (`i ≠ j`) unchanged; thus `16 · d_j^{new} < (16 δ_j) · d_j` is exact for the Lovász test.
- Because `d₂` is invariant under `j = 1` swaps and `d₃` under `j = 1, 2` swaps, `d₂` and `d₃` are initialized at most once each and decrease monotonically across swaps. Hence `s2` (initialized to `32`, since `d₂ < 2⁷² ⇒ bitlen(d₂) - 40 ≤ 32`) and `s3` (initialized to `68`, since `d₃ < 2¹⁰⁸ ⇒ bitlen(d₃) - 40 ≤ 68`) never need to increase, and `UpdateShift` maintains the exact invariant `(s == 0 ∧ d < 2⁴⁰) ∨ (2³⁹ ≤ ⌊d / 2^s⌋ < 2⁴⁰)`.
- After a swap at `j ∈ {2, 3}`, `b_j` was just fully size-reduced against `b_0, …, b_{j-1}`, so moving it to `j - 1` leaves it size-reduced against `b_0, …, b_{j-2}` with exact `λ` values and exact `d_{j-1}^{new}` (`g22` at `j = 1`, `tmp128 = t33` and `g33` at `j = 2`). Setting `just_swapped_down = True` preserves exactness while skipping redundant work.

### 4.2 Rigorous proof of `‖v‖₂ ≤ 2 · d^{1/k}` on termination
Upon termination (`j = k`), all `|μ_{i,ℓ}| ≤ 1/2` (`0 ≤ ℓ < i < k`) and all Lovász conditions hold with `(δ₁, δ₂, δ₃) = (9/16, 7/16, 5/16)`. Setting `x_i = ‖b_i*‖₂² > 0` and `c_j = δ_j - 1/4` gives `(c₁, c₂, c₃) = (5/16, 3/16, 1/16)`, `x_j ≥ c_j x_{j-1}`, `d² = ∏_{i=0}^{k-1} x_i`, and `‖b_i‖₂² ≤ x_i + (1/4) ∑_{ℓ<i} x_ℓ`. Letting `M = min_i ‖b_i‖₂² = ‖v‖₂²`, we prove `d² ≥ M^k / 4^k`:
- **`k = 1`**: `‖v‖₂ = |b_{0,0}| = d ≤ 2 d`.
- **`k = 2`**: `d² = x_0 x₁ ≥ (5/16) M² > M²/16`.
- **`k = 3`**: `d² = x_0 x₁ x₂ ≥ (5/16)(15/256) M³ = (75/4096) M³ > (64/4096) M³ = M³/64`.
- **`k = 4`**: Normalize `M = 1`; we have `x_0 ≥ 1`, `x₁ ≥ max((5/16) x_0, 1 - x_0/4)`, `x₂ ≥ max((3/16) x₁, 1 - (x_0 + x₁)/4)`, `x₃ ≥ max((1/16) x₂, 1 - (x_0 + x₁ + x₂)/4)`.
  - **(H1)** `x_0 x₁ ≥ 3/4` for all `x_0 ≥ 1` (on `[1, 16/9]`, concave `x_0(1 - x_0/4)` has endpoints `3/4` and `80/81`; for `x_0 ≥ 16/9`, `(5/16) x_0² ≥ 80/81`).
  - **(H2)** `x_0 x₁² ≥ 400/729`, hence `x_0 x₁ x₂ ≥ (3/16)(400/729) = 25/243` for all `x_0 ≥ 1` (for `x_0 ≥ 16/9`, `(25/256) x_0³ ≥ 400/729`; on `[1, 16/9]`, `f(x_0) = x_0(1 - x_0/4)²` rises on `[1, 4/3]` and falls on `[4/3, 16/9]`, so `min f = min(9/16, 400/729) = 400/729`).
  Let `s = x_0 + x₁`. Exhaustive cases:
  1. **`x_0 ≥ 14/5`**: `d² ≥ c₁³ c₂² c₃ x_0⁴ = (1125 / 16777216)(14/5)⁴ = 21,609 / 5,242,880 > 1/256` (`21,609 · 256 = 5,531,904 > 5,242,880`).
  2. **`x_0 + x₁ + x₂ ≤ 96/25 (= 3.84)`**: `x₃ ≥ 1/25`, so by **(H2)** `d² ≥ (25/243)(1/25) = 1/243 > 1/256`.
  3. **`1 ≤ x_0 < 14/5` and `s ≥ 367/100 (= 3.67)`**: `x₁ ≥ 367/100 - x_0`, and `x_0(367/100 - x_0)³` has negative derivative `(367/100 - x_0)²(367/100 - 4 x_0) < 0` on `[1, 14/5]`, so `x_0 x₁³ ≥ (14/5)(87/100)³`, giving `d² ≥ (9/4096)(14/5)(87/100)³ = 41,485,689 / 10,240,000,000 > 1/256` (`41,485,689 · 256 = 10,620,336,384 > 10,240,000,000`).
  4. **`1 ≤ x_0 < 14/5`, `s < 367/100`, `x_0 + x₁ + x₂ > 96/25`**: then `x₂ > 96/25 - s`, `x₃ ≥ x₂/16`, and for any `s ≥ s_lo ∈ [17/5, 367/100]`, concave `x_0(s_lo - x_0)` on `[1, 14/5]` is minimized at `x_0 = 14/5`, giving `x_0 x₁ ≥ (14/5)(s_lo - 14/5)`:
     - `s ≤ 17/5`: `x₂ > 11/25`, **(H1)** gives `d² ≥ (3/4)(1/16)(11/25)² = 363 / 40,000 > 1/256` (`92,928 > 40,000`).
     - `17/5 < s ≤ 71/20`: `x_0 x₁ ≥ 42/25`, `x₂ > 29/100` ⇒ `d² ≥ 17,661 / 2,000,000 > 1/256` (`4,521,216 > 2,000,000`).
     - `71/20 < s ≤ 18/5`: `x_0 x₁ ≥ 21/10`, `x₂ > 6/25` ⇒ `d² ≥ 189 / 25,000 > 1/256` (`48,384 > 25,000`).
     - `18/5 < s < 367/100`: `x_0 x₁ ≥ 56/25`, `x₂ > 17/100` ⇒ `d² ≥ 2,023 / 500,000 > 1/256` (`517,888 > 500,000`).
  Hence `‖v‖₂ ≤ 2 · d^{1/4}`.

### 4.3 Zero-overflow and exact bit-width proof (signed 64-bit arithmetic)
Initially `‖b_i‖₂² ≤ 4 · 131,071² = 68,718,428,164 < 2³⁶`.
1. **Gram-Schmidt norms & determinants:** `max_i ‖b_i*‖₂²` never increases during LLL (size reduction preserves `b_i*`; swapping `b_{j-1}, b_j` yields `‖b_{j-1}*^{new}‖² < δ_j ‖b_{j-1}*‖² < ‖b_{j-1}*‖²` and `‖b_j*^{new}‖² = ‖b_{j-1}*‖² (‖b_j*‖² / ‖b_{j-1}*^{new}‖²) ≤ ‖b_{j-1}*‖²`). Hence `1 ≤ d₁ < 2³⁶`, `1 ≤ d₂ < 2⁷²`, `1 ≤ d₃ < 2¹⁰⁸` at all times.
2. **Reduced vectors & dot products:** After size-reducing `b_i` against `b_0, …, b_{i-1}`, `‖b_i‖₂² ≤ (7/4) 2³⁶ < 2³⁷`, so `|B[i][r]| < 2¹⁹` and `|⟨b_i, b_ℓ⟩| < 2³⁷ < 2⁴⁰`.
3. **Quotients & intermediates:** Whenever full size reduction runs at `j ∈ {1, 2, 3}`, `(b_0, …, b_{j-1})` is `(9/16, 7/16)`-LLL reduced, giving `‖b_0*‖² ≥ 1`, `‖b_1*‖² ≥ 5/16`, `‖b_2*‖² ≥ 15/256`. Upon entry, `‖b_j‖₂ < √(3/2) · 2¹⁸ < 2¹⁸.³⁰` (either an untouched input column `< 2¹⁸`, or previously reduced at `j - 1 ≤ 2`; on a `j = 3 → 2` swap, `just_swapped_down = True` skips full reduction, and the pre-swap `b₃` moved to `b₂` satisfies `‖b₃‖₂² < (5/16 + 1/4 + 1/4) 2³⁶ = (13/16) 2³⁶ < 2³⁶`). Thus at `j = 3`:
   - `|μ_{3,2}| < (√(3/2) · 2¹⁸)/(√15/16) < 2²⁰.³⁵ ⇒ |q₂| < 2²¹`,
   - `|μ_{3,1}^{new}| < 2¹⁹.¹⁴ + 2¹⁹.³⁵ < 2²⁰.²⁵ ⇒ |q₁| < 2²¹`,
   - `|μ_{3,0}^{new}| < 2¹⁸.³⁰ + 2¹⁹.³⁵ + 2¹⁹.²⁵ < 2²⁰.⁶³ ⇒ |q₀| < 2²¹`.
   During `VecSubMul`, `|B[3][r]| < 2¹⁸.³⁰ + (2²⁰.³⁵ + 2²⁰.²⁵ + 2²⁰.⁶³) · 2¹⁸.³⁰ < 2⁴⁰.³¹ < 2⁴¹ ≪ 2⁶³`, and `|λ_{3,0}| < 2³⁶.³⁰ + (2²⁰.³⁵ + 2²⁰.²⁵) · 2³⁵ < 2⁵⁶.⁶³ < 2⁵⁷ ≪ 2⁶³`.
4. **Two's-complement `tc128` / `tc192` & in-place `SubMul74From192`:** Every `tc128` value has magnitude `< 2¹¹⁰ < 2¹¹⁶`. In `Add128`/`Sub128`/`Neg128`, `a0, b0 ∈ [0, 2⁵⁸ - 1] ⇒ |a0 ± b0| < 2⁵⁹ ≪ 2⁶³`. In `Mul74To192`, `SubMul74From192`, and `SubSq74From192`, all inputs have magnitude `< 2⁷⁴ < 2⁸⁷` (3 halves of 29 bits), so each diagonal combines at most three products of 29-bit halves plus one 29-bit buffer half plus carry: `|t| < 3 · 2⁵⁸ + 2²⁹ + 2³¹ < 2⁶⁰ ≪ 2⁶³`.
5. **4-division `ExactDiv192ByD1`:** Every numerator satisfies `|N| < 2¹⁴⁷` and every quotient satisfies `|N / d₁| < 2¹⁰⁹`: specifically `0 < d₃ < 2¹⁰⁸`, `0 < d₃^{new} = d₂ (‖b₃*‖² + μ_{3,2}² ‖b₂*‖²) < (5/4) 2¹⁰⁸ < 2¹⁰⁹`, and `|λ_{3,2}| ≤ d₂ ‖b₃‖ ‖b₂*‖ < 2⁷² · 2¹⁸.³⁰ · 2¹⁸ = 2¹⁰⁸.³⁰ < 2¹⁰⁹`. Therefore `r = ⌊|N| / 2¹⁰⁸⌋ = (w2 << 8) + (w1 >> 50) < 2 d₁ < 2³⁷ ≪ 2⁶³`, so one conditional subtraction reduces `r` into `[0, d₁ - 1]`. At each of the 4 remaining 27-bit chunks, `cur = (r << 27) + chunk ≤ 68,718,428,163 · 2²⁷ + (2²⁷ - 1) = 9,223,231,299,903,291,391 < 2⁶³ - 1`.
6. **`RDivRem128` and `Mul112PosSmallQ`:** With `s` maintained by `UpdateShift`, `lam_hat + (d_hat >> 1) < 2⁶¹ < 2⁶³`, truncation error is `< 2²⁰.³⁵ / 2³⁹ = 2⁻¹⁸.⁶⁵ < 1/2` (so `q` is within `±1` of exact), and `(q + 1) · d₃ ≤ |λ_{3,2}| + (3/2) d₃ < 2¹¹⁰ < 2¹¹⁶`. In `Mul112PosSmallQ`, `A · q < 2¹¹⁶` and `A ≥ h3 · 2⁸⁷` imply `p3 = h3 · q < 2²⁹` and `r1 < 2⁵⁸`, so no bits above 116 are ever produced or lost.

---

## 5. Worst-Case Work Bound: `W = 90,000` Steps

The worst case is `k = 4`. Exact integer iteration of `d_j ← ⌊(num_j · d_j - 1) / 16⌋` from `(4 · 131,071²)^j` down to `1` yields `T₁ ≤ 42, T₂ ≤ 59, T₃ ≤ 64`. By flow conservation on `j ∈ {1, 2, 3, 4}`:
- `init_d2`: `≤ 1`, `init_d3`: `≤ 1`;
- `j = 1` full: `1 + T₁ ≤ 43`, `j = 1` fast check: `T₂ ≤ 59`;
- `j = 2` full: `1 + T₂ ≤ 60`, `j = 2` fast check: `T₃ ≤ 64`;
- `j = 3` full: `1 + T₃ ≤ 65`; total outer-loop iterations `= 291`.
- `UpdateShift` amortized total across the entire execution: `60` calls on `d₂` (`60 · 8 = 480`) + `≤ 32` decrements (`32 · 9 = 288`) + `65` calls on `d₃` (`65 · 8 = 520`) + `≤ 68` decrements (`68 · 9 = 612`) = **`1,900` steps**.

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (copy 16 entries + 3× `Dot` + 10 init) | `32 + 45 + 10 = 87` | `1` | `87` |
| `init_d2` (`MulS37(27) + SqS37(16) + Sub128(5) + 4`) | `52` | `1` | `52` |
| `init_d3` (`Mul74Pos(33) + SubSq74(43) + ExactDivPos(44) + 4`) | `124` | `1` | `124` |
| `UpdateShift` (all calls & decrements on `s2, s3` combined) | amortized | total | `1,900` |
| `j = 1` full body (`RDivS64(12) + VecSubMul(20) + 8 + 4 Lovasz1`) | `44` | `43` | `1,892` |
| `j = 1` fast check (`2 flag + 4 Lovasz1`) | `6` | `59` | `354` |
| `j = 1` swap (`16` 4-word col swap + `4` `d1, g11` swap) | `20` | `42` | `840` |
| `j = 2` full body (`2·Dot(30) + lam21(59) + q1/rem(105) + q0(35) + d2_new(63) + Lovasz2/misc(23)`) | `315` | `60` | `18,900` |
| `j = 2` fast check (`CmpLovasz128(15) + 6`) | `21` | `64` | `1,344` |
| `j = 2` swap (`16` 4-word col swap + `8` state update) | `24` | `59` | `1,416` |
| `j = 3` full body (`lam30/31/32(332) + q2(127) + q1/rem(105) + q0(35) + t33(63) + d3_new(120) + Lovasz3/misc(29)`) | `811` | `65` | `52,715` |
| `j = 3` swap (`16` 4-word col swap + `12` state update) | `28` | `64` | `1,792` |
| Final argmin (4× `Dot(60)` + 8 compares + 8 output copy) | `76` | `1` | `76` |
| **Core arithmetic, swaps & memory subtotal** | | | **`81,492`** |
| Outer loop dispatch, branches & register-spill overhead (`291` iterations × `24` steps) | | | **`6,984`** |
| **Total worst-case work** | | | **`88,476 ≤ 90,000`** |

Thus **`W = 90,000`** holds with `> 1,500` steps of additional margin beyond the `6,984`-step overhead (`90,000 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 3,072` Bits

Beyond the read-only input `B_in` and `k`, all live working memory uses standard 64-bit signed words and fits in **48 words = 3,072 bits** (`3,072 ≪ 2³²`). Note that the 6 control fields `(j: 3b, s2: 6b, s3: 7b, d2_init: 1b, d3_init: 1b, just_swapped_down: 1b)` sum to only `19` bits (fitting in 1 word; we budget 2 words), `lam32` and `cached_d2_new` both reuse `tmp128`, `d3_new` overwrites 2 of the 3 words of dead `buf` upon return from `ExactDiv192ByD1`, and output `v[0..3]` is written only after termination when `d2, d3, lam21, lam31, tmp128, buf` (`13` words) are all dead.

Checking all three peak live-memory sites inside `j = 3`:
1. **During `SubMul74From192(buf, lam31, lam21)`**: live state is `B` (`16`), `d1, lam10, lam20, lam30` (`4`; `g11` and `g33` are dead), `d2, d3, lam21, lam31` (`8`; `tmp128` is dead), control (`2`), `buf` (`3`), and `10` simultaneously live scalar temps (`c1, d1, cl0, cl1, dl0, dl1, add_mag, t, c, u`, since `c0, d0` die once halves are extracted) = **`43` words** (`45` words even keeping `g11, g33` allocated).
2. **During `RDivRem128(tmp128, d3, s3, ...)`**: `buf` (`3`) and `g33` (`1`) are dead, and `tmp128` (`2`) dies once `alam` is formed, leaving `B` (`16`) + persistent scalars (`5`) + `d2, d3, lam21, lam31` (`8`) + control (`2`) + up to `12` `RDivRem128`/`Mul112PosSmallQ` temps (`alam(2), neg, q, h0..h3, p0..p3` / `rem(2), arem(2), rneg, u0, u1`) = **`43` words** (`45` words even keeping `tmp128` live).
3. **During `ExactDiv192ByD1(buf, d1)` / `CmpLovasz128(d3_new, d3, 5)`**: `B` (`16`) + persistent scalars (`6`, incl. `g33`) + `d2, d3, lam21, lam31, tmp128` (`10`) + control (`2`) + `buf`/`d3_new` (`3`) + `≤ 6` division/compare temps (`r, cur, q, rw1, rw0` or `l0, l1, r0, r1, p0, q0`) = **`43` words**.

| Component (Conservative Envelope of Peak Live Set) | Live Storage (64-bit words) | Bits |
| :--- | :---: | :---: |
| Working basis `B[0..3][0..3]` | `16` | `1,024` |
| Persistent 1-word scalars (`d1, g11, lam10, lam20, lam30, g33`) | `6` | `384` |
| Persistent 2-word `tc128` values (`d2, d3, lam21, lam31, tmp128`) | `10` | `640` |
| Control state (`j, s2, s3, d2_init, d3_init, just_swapped_down`: 19 bits in 2 words) | `2` | `128` |
| Single 3-word `tc192` buffer `buf` (overwritten by 2-word `d3_new` after `ExactDiv`) | `3` | `192` |
| Peak subroutine temporaries (envelope across `SubMul74`, `RDivRem128`, `ExactDiv`) | `11` | `704` |
| **Total worst-case working space** | **`48` words** | **`3,072` bits** |

True simultaneous peak across all lines is `≤ 45` words (`2,880` bits), leaving `≥ 3` full 64-bit words of cushion inside **`S = 3,072` bits (`48` words)**.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `90,000` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `3,072` bits (`48 × 64-bit` words)
- **Length multiplier `γ`**: `2 / 1` (exact rational `2`, global integer minimum)
- **Success probability**: `1` (deterministic `≥ 99%`)
