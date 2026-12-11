# Deterministic Lazy-Incremental Exact Integral Asymmetric-δ LLL (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 120000, 3584, 2/1)** for a deterministic, exact-integer lattice basis reduction algorithm operating purely on signed 64-bit word-sized integers (with explicit 2-word and 3-word routines for intermediates up to 147 bits and zero floating-point, CLZ, or widening-multiply assumptions). It covers cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4` and all full-rank `B ∈ ℤ^{k×k}` with `|B_ij| < 2¹⁷`) and therefore also covers cutoff 2.

Because `D₄ ∈ B_{4,4}` satisfies `λ₁(D₄) / det(D₄)^{1/4} = 2^{1/4} ≈ 1.1892 > 1` and the scorer rounds `γ` up to an integer, `γ = 2` is the global theoretical minimum on the length-multiplier axis. The algorithm is **deterministic** (success probability `1 ≥ 99%`) and its length, termination, bit-width, work `W`, and space `S` guarantees are established rigorously without relying on unverified heuristics.

---

## 1. Key Ideas

1. **Asymmetric per-level Lovász thresholds `δ = (δ₁, δ₂, δ₃) = (9/16, 7/16, 5/16)` with shortest-column output.**
   Let `d_i = det(B_i^T B_i) = ∏_{ℓ=0}^{i-1} ‖b_ℓ*‖₂² ∈ ℤ_{≥ 1}` for `i ∈ {1, 2, 3}` (with `d_0 = 1`). Size reduction leaves all `d_i` unchanged, and swapping `b_{j-1}` with `b_j` changes **only** `d_j` (strictly reducing `d_j` to `d_j^{new} ≤ ⌊(16 δ_j · d_j - 1) / 16⌋`), leaving `d_i` for `i ≠ j` invariant. Since `d_j^{init} ≤ (4 · 131071²)^j` and `d_j ≥ 1`, exact integer iteration of the recurrence `d ← ⌊(num · d - 1) / 16⌋` yields independent worst-case swap bounds:
   - `T₁ ≤ 42` (for `num = 9`, `d₁^{init} ≤ 68,718,428,164`),
   - `T₂ ≤ 59` (for `num = 7`, `d₂^{init} ≤ 68,718,428,164²`),
   - `T₃ ≤ 64` (for `num = 5`, `d₃^{init} ≤ 68,718,428,164³`).
   Returning the **shortest** column `v = argmin_{0 ≤ i < k} ‖b_i‖₂` instead of `b_0` allows using the aggressive thresholds `(9/16, 7/16, 5/16)` while rigorously guaranteeing `‖v‖₂ ≤ 2 · |det B|^{1/k}` for every `k ∈ {1, 2, 3, 4}`.

2. **Elimination of `d₄ = (det B)²` and lazy Gram-Schmidt updates.**
   Instead of computing `d₄` (up to 144 bits) and performing 4-word (256-bit) multiplications, the candidate new Gram determinant `d_j^{new}` is computed directly from `‖b_j‖₂²` and the lower Gram-Schmidt coefficients `λ_{j,ℓ} = d_{ℓ+1} μ_{j,ℓ} ∈ ℤ`:
   - `d₁^{new} = ‖b₁‖₂²` (1 word),
   - `d₂^{new} = d₁ ‖b₂‖₂² - λ_{2,0}²` (2 words),
   - `d₃^{new} = (d₂ (d₁ ‖b₃‖₂² - λ_{3,0}²) - λ_{3,1}²) / d₁` (exact division by 1-word `d₁`).
   Because `d₂` is invariant under `j = 1` swaps and `d₃` is invariant under `j = 1, 2` swaps, `d₂` and `d₃` are initialized **at most once** each and updated only upon swaps at their own levels. Furthermore, after a swap at `j ∈ {2, 3}` that moves a fully size-reduced vector down to position `j - 1`, its `λ` values and candidate `d_{j-1}^{new}` are already exact, so the immediately following check at `j - 1` skips all dot products and size reductions.

3. **Pure signed 64-bit arithmetic with bounded quotients.**
   Whenever the loop is at index `j`, the prefix `(b_0, …, b_{j-1})` is already `(9/16, 7/16)`-LLL reduced, which implies `‖b_0*‖² ≥ 1`, `‖b_1*‖² ≥ 5/16`, `‖b_2*‖² ≥ 15/256`. Consequently every size-reduction quotient satisfies `|q| < 2²¹`, every intermediate coordinate stays strictly below `2⁴¹ < 2⁶³`, and every multi-word rounded division `round(λ / d)` reduces to **one** 64-bit integer division on top 40-bit shifted limbs plus at most one `±1` exact correction.

---

## 2. Number Representation and Primitive Subroutines

All operations use **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (no unsigned wraparound, no widening 64×64→128 instruction, no hardware `CLZ`, no floating point). Define `B58 = 2⁵⁸`, `M58 = 2⁵⁸ - 1`, `B29 = 2²⁹`, `M29 = 2²⁹ - 1`, `M27 = 2²⁷ - 1`.

- **1-word (`s64`)**: standard signed 64-bit integer.
- **2-word (`i128`)**: sign-magnitude integer in base `2⁵⁸`, stored in **two** signed 64-bit words `(w1_s, w0)` with `0 ≤ w0 < 2⁵⁸`, `0 ≤ w1 = w1_s & M58 < 2⁵⁸`, and sign bit `sgn = (w1_s >> 58) & 1` (`0` for non-negative, `1` for negative; zero is normalized to `sgn = 0`). Packing (`(sgn << 58) | w1`) costs 2 ops; unpacking (`(w1_s >> 58) & 1`, `w1_s & M58`) costs 2 ops. Capacity is `2 · 58 = 116` magnitude bits, covering all `d₂, d₃, λ_{2,1}, λ_{3,1}, λ_{3,2}` (`< 2¹¹⁰`).
- **3-word (`i192`)**: sign-magnitude integer in base `2⁵⁸`, stored in **three** signed 64-bit words `(w2_s, w1, w0)` with sign bit packed in bit 58 of `w2_s`. Capacity is `174` magnitude bits, covering all intermediate numerators `< 2¹⁴⁷`.

Every subroutine step count below **explicitly includes** all sign-bit `pack`/`unpack` operations, shifts, masks, comparisons, loads, and stores (each elementary operation on a signed 64-bit word = 1 step):

```
Subroutine Dot(u, v, k) -> s64:                # Worst case (k=4, unrolled): 8 loads + 4 muls + 3 adds = 15 steps
    acc <- 0
    for r = 0 .. k-1: acc <- acc + u[r] * v[r]
    return acc

Subroutine VecSubMul(dst, src, q, k):          # Worst case (k=4, unrolled): 8 loads + 4 muls + 4 subs + 4 stores = 20 steps
    for r = 0 .. k-1: dst[r] <- dst[r] - q * src[r]

Subroutine MulS37(a, b) -> i128:               # |a|, |b| < 2^40; 24 core + 2 pack = 26 steps
    sa <- (a < 0); sb <- (b < 0); aa <- |a|; bb <- |b|; sgn <- sa ^ sb
    a0 <- aa & M29; a1 <- aa >> 29; b0 <- bb & M29; b1 <- bb >> 29
    m0 <- a0 * b0; m1 <- a0 * b1 + a1 * b0; m2 <- a1 * b1
    lo <- m0 + ((m1 & M29) << 29); c <- lo >> 58; w0 <- lo & M58
    w1 <- m2 + (m1 >> 29) + c
    if w0 == 0 and w1 == 0: sgn <- 0
    return ((sgn << 58) | w1, w0)

Subroutine SqS37(a) -> i128:                   # |a| < 2^40; 16 core + 2 pack = 18 steps
    aa <- |a|; a0 <- aa & M29; a1 <- aa >> 29
    m0 <- a0 * a0; m1 <- (a0 * a1) << 1; m2 <- a1 * a1
    lo <- m0 + ((m1 & M29) << 29); c <- lo >> 58; w0 <- lo & M58
    w1 <- m2 + (m1 >> 29) + c
    return (w1, w0)                            # sign = 0

Subroutine AddSub128(A, B, negB) -> i128:      # Exact A + B (or A - B if negB); 4 unpack + 16 core + 2 pack = 22 steps
    (sa, a1, a0) <- unpack(A); (sb, b1, b0) <- unpack(B)
    if negB and (b1 != 0 or b0 != 0): sb <- sb ^ 1
    if sa == sb:
        s0 <- a0 + b0; c <- s0 >> 58; r0 <- s0 & M58; r1 <- a1 + b1 + c
        return pack_i128(sa if (r1 or r0) else 0, r1, r0)
    else:
        if (a1 < b1) or (a1 == b1 and a0 < b0): swap (a1,a0) <-> (b1,b0); rs <- sb
        else: rs <- sa
        r0 <- a0 - b0; borrow <- 0
        if r0 < 0: r0 <- r0 + B58; borrow <- 1
        r1 <- a1 - b1 - borrow
        return pack_i128(rs if (r1 or r0) else 0, r1, r0)

Subroutine Mul128SmallQ(A, q) -> i128:         # |A| < 2^112, |q| < 2^22, |A*q| < 2^116; 2 unpack + 24 core + 2 pack = 28 steps
    (sa, a1, a0) <- unpack(A); sq <- (q < 0); aq <- |q|; rs <- sa ^ sq
    h0 <- a0 & M29; h1 <- a0 >> 29; h2 <- a1 & M29; h3 <- a1 >> 29
    p0 <- h0 * aq; p1 <- h1 * aq; p2 <- h2 * aq; p3 <- h3 * aq
    t0 <- p0 + ((p1 & M29) << 29); c0 <- t0 >> 58; r0 <- t0 & M58
    t1 <- p2 + (p1 >> 29) + c0; t2 <- t1 + ((p3 & M29) << 29); r1 <- t2 & M58
    return pack_i128(rs if (r1 or r0) else 0, r1, r0)

Subroutine Mul74To192(A, B) -> i192:           # |A|, |B| < 2^76 (streamed, 8 scalar temps); 4 unpack + 44 core + 2 pack = 50 steps
    (sa, a1, a0) <- unpack(A); (sb, b1, b0) <- unpack(B); rs <- sa ^ sb
    al0 <- a0 & M29; al1 <- a0 >> 29           # al2 = a1 directly
    bl0 <- b0 & M29; bl1 <- b0 >> 29           # bl2 = b1 directly
    t <- al0 * bl0;                       w0 <- t & M29;  c <- t >> 29
    t <- al0*bl1 + al1*bl0 + c;           w0 <- w0 | ((t & M29) << 29); c <- t >> 29
    t <- al0*b1 + al1*bl1 + a1*bl0 + c;   w1 <- t & M29;  c <- t >> 29
    t <- al1*b1 + a1*bl1 + c;             w1 <- w1 | ((t & M29) << 29); c <- t >> 29
    t <- a1*b1 + c;                       w2 <- (t & M29) | ((t >> 29) << 29)
    if (w0 | w1 | w2) == 0: rs <- 0
    return pack_i192(rs, w2, w1, w0)

Subroutine Sq74To192(A) -> i192:               # |A| < 2^76 (streamed); 2 unpack + 38 core + 2 pack = 42 steps
    (_, a1, a0) <- unpack(A); al0 <- a0 & M29; al1 <- a0 >> 29
    t <- al0 * al0;                       w0 <- t & M29;  c <- t >> 29
    t <- ((al0 * al1) << 1) + c;          w0 <- w0 | ((t & M29) << 29); c <- t >> 29
    t <- ((al0 * a1) << 1) + al1*al1 + c; w1 <- t & M29;  c <- t >> 29
    t <- ((al1 * a1) << 1) + c;           w1 <- w1 | ((t & M29) << 29); c <- t >> 29
    t <- a1 * a1 + c;                     w2 <- (t & M29) | ((t >> 29) << 29)
    return pack_i192(0, w2, w1, w0)

Subroutine Sub192(A, B) -> i192:               # Exact A - B in base 2^58; 4 unpack + 24 core + 2 pack = 30 steps
    # Same sign-magnitude compare + 3-word add/sub with carry/borrow as AddSub128

Subroutine ExactDiv192ByD1(N, d1) -> i128:     # |N| < 2^148, 1 <= d1 < 2^36, d1 | N, |N/d1| < 2^116 (streamed, unrolled);
                                               # 2 unpack + 14 extract + 30 (6*5 div/rem) + 12 pack/norm + 2 pack = 60 steps
    (sgn, w2, w1, w0) <- unpack_i192(N)
    r <- 0; rw0 <- 0; rw1 <- 0
    # Six 27-bit chunks extracted top-down (bits 135..161 down to 0..26); at every step cur < 2^36 * 2^27 = 2^63:
    # idx = 5 (q5 == 0 since |N/d1| < 2^116 < 2^135):
    cur <- w2 >> 19;                                   q <- cur // d1; r <- cur - q * d1
    # idx = 4 (q4 < 2^8):
    cur <- (r << 27) + ((w1 >> 50) | ((w2 & (2^19 - 1)) << 8)); q <- cur // d1; r <- cur - q * d1; rw1 <- q << 50
    # idx = 3:
    cur <- (r << 27) + ((w1 >> 23) & M27);             q <- cur // d1; r <- cur - q * d1; rw1 <- rw1 + (q << 23)
    # idx = 2:
    cur <- (r << 27) + ((w0 >> 54) | ((w1 & (2^23 - 1)) << 4)); q <- cur // d1; r <- cur - q * d1
    rw1 <- rw1 + (q >> 4); rw0 <- (q & 15) << 54
    # idx = 1:
    cur <- (r << 27) + ((w0 >> 27) & M27);             q <- cur // d1; r <- cur - q * d1; rw0 <- rw0 + (q << 27)
    # idx = 0 (final r == 0 because d1 | N):
    cur <- (r << 27) + (w0 & M27);                     q <- cur // d1; r <- cur - q * d1; rw0 <- rw0 + q
    if rw0 == 0 and rw1 == 0: sgn <- 0
    return pack_i128(sgn, rw1, rw0)

Subroutine CmpLovasz128(d_new, d_old, num) -> bool:   # Check 16*d_new < num*d_old (num in {5,7}); 4 unpack + 14 core = 18 steps
    (_, n1, n0) <- unpack(d_new); (_, o1, o0) <- unpack(d_old)
    p0 <- n0 << 4; l0 <- p0 & M58; l1 <- (n1 << 4) + (p0 >> 58)
    q0 <- o0 * num; r0 <- q0 & M58; r1 <- o1 * num + (q0 >> 58)
    return (l1 < r1) or (l1 == r1 and l0 < r0)

Subroutine BitLen58(x) -> s64:                 # Exact bit length of 1 <= x < 2^58 via 6-stage binary search; 18 steps
    n <- 1
    if x >= 2^32: x <- x >> 32; n <- n + 32
    if x >= 2^16: x <- x >> 16; n <- n + 16
    if x >= 2^8:  x <- x >> 8;  n <- n + 8
    if x >= 2^4:  x <- x >> 4;  n <- n + 4
    if x >= 2^2:  x <- x >> 2;  n <- n + 2
    if x >= 2:    n <- n + 1
    return n

Subroutine RDivS64(num, den) -> s64:           # Exact round(num/den), |num|, den < 2^62; 12 steps
    anum <- |num|
    if (anum << 1) <= den: return 0
    q <- ((anum << 1) + den) // (den << 1)
    return (-q if num < 0 else q)

Subroutine RDiv128(lam, d) -> s64:             # Exact round(lam/d), d < 2^110, |lam/d| < 2^21;
                                               # 4 unpack + 8 check + 18 BitLen58 + 3 s + 10 extract + 3 div + 28 Mul128SmallQ + 22 AddSub128 + 10 adj = 106 steps
    (s_lam, l1, l0) <- unpack(lam); (_, d1, d0) <- unpack(d)
    t0 <- l0 << 1; t1 <- (l1 << 1) + (t0 >> 58); t0 <- t0 & M58
    if (t1 < d1) or (t1 == d1 and t0 <= d0): return 0
    L <- (58 + BitLen58(d1)) if d1 > 0 else BitLen58(d0)
    s <- max(0, L - 40)
    if s == 0:
        d_hat <- d0; lam_hat <- l0 + (l1 << 58)
    elif s < 58:
        d_hat <- (d0 >> s) + (d1 << (58 - s))
        lam_hat <- (l0 >> s) + (l1 << (58 - s))
    else:
        sh <- s - 58; d_hat <- d1 >> sh; lam_hat <- l1 >> sh
    q <- (lam_hat + (d_hat >> 1)) // d_hat     # Single 64-bit integer divide!
    qd <- Mul128SmallQ(d, q)
    (sr, r1, r0) <- unpack(AddSub128(pack_i128(0, l1, l0), qd, negB=True))
    u0 <- r0 << 1; u1 <- (r1 << 1) + (u0 >> 58); u0 <- u0 & M58
    if (u1 > d1) or (u1 == d1 and u0 > d0):
        q <- (q + 1) if sr == 0 else (q - 1)
    return (-q if s_lam else q)
```

---

## 3. Main Algorithm

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷`. Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`.

```
Algorithm AsymmetricExactLLL(B_in, k):
    Copy B_in[0..k-1][0..k-1] into working array B[0..k-1][0..k-1] (signed 64-bit words)
    if k == 1:
        Copy B[0][0] into v[0] and return v

    d1 <- Dot(B[0], B[0], k)
    g11 <- Dot(B[1], B[1], k)
    lam10 <- Dot(B[1], B[0], k)
    d2_init <- False; d3_init <- False; just_swapped_down <- False
    j <- 1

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
            if (g11 << 4) < 9 * d1:            # Lovasz at j=1: delta_1 = 9/16
                Swap 4-word columns B[0][0..k-1] <-> B[1][0..k-1]
                Swap d1 <-> g11                # lam10 is symmetric, unchanged
            else:
                if not d2_init:
                    d2 <- AddSub128(MulS37(d1, g11), SqS37(lam10), negB=True)
                    d2_init <- True
                j <- 2

        elif j == 2:
            if just_swapped_down:
                just_swapped_down <- False
                d2_new <- cached_d2_new; g22 <- cached_g22
            else:
                lam20 <- Dot(B[2], B[0], k)
                g21 <- Dot(B[2], B[1], k)
                lam21 <- AddSub128(MulS37(d1, g21), MulS37(lam20, lam10), negB=True)
                q1 <- RDiv128(lam21, d2)
                if q1 != 0:
                    VecSubMul(B[2], B[1], q1, k)
                    lam21 <- AddSub128(lam21, Mul128SmallQ(d2, q1), negB=True)
                    lam20 <- lam20 - q1 * lam10
                q0 <- RDivS64(lam20, d1)
                if q0 != 0:
                    VecSubMul(B[2], B[0], q0, k)
                    lam20 <- lam20 - q0 * d1
                g22 <- Dot(B[2], B[2], k)
                d2_new <- AddSub128(MulS37(d1, g22), SqS37(lam20), negB=True)
            if CmpLovasz128(d2_new, d2, 7):    # Lovasz at j=2: delta_2 = 7/16
                Swap 4-word columns B[1][0..k-1] <-> B[2][0..k-1]
                d2 <- d2_new; lam10 <- lam20; g11 <- g22
                just_swapped_down <- True
                j <- 1
            else:
                if k == 4 and not d3_init:
                    bufA <- Mul74To192(d2, d2_new)
                    bufB <- Sq74To192(lam21)
                    bufA <- Sub192(bufA, bufB)
                    d3 <- ExactDiv192ByD1(bufA, d1)
                    d3_init <- True
                j <- 3

        elif j == 3:
            lam30 <- Dot(B[3], B[0], k)
            g31 <- Dot(B[3], B[1], k)
            lam31 <- AddSub128(MulS37(d1, g31), MulS37(lam30, lam10), negB=True)
            g32 <- Dot(B[3], B[2], k)
            tmp128 <- AddSub128(MulS37(d1, g32), MulS37(lam30, lam20), negB=True)   # t32
            bufA <- Mul74To192(d2, tmp128)
            bufB <- Mul74To192(lam31, lam21)
            bufA <- Sub192(bufA, bufB)
            lam32 <- ExactDiv192ByD1(bufA, d1)

            q2 <- RDiv128(lam32, d3)
            if q2 != 0:
                VecSubMul(B[3], B[2], q2, k)
                lam32 <- AddSub128(lam32, Mul128SmallQ(d3, q2), negB=True)
                lam31 <- AddSub128(lam31, Mul128SmallQ(lam21, q2), negB=True)
                lam30 <- lam30 - q2 * lam20
            q1 <- RDiv128(lam31, d2)
            if q1 != 0:
                VecSubMul(B[3], B[1], q1, k)
                lam31 <- AddSub128(lam31, Mul128SmallQ(d2, q1), negB=True)
                lam30 <- lam30 - q1 * lam10
            q0 <- RDivS64(lam30, d1)
            if q0 != 0:
                VecSubMul(B[3], B[0], q0, k)
                lam30 <- lam30 - q0 * d1

            g33 <- Dot(B[3], B[3], k)
            tmp128 <- AddSub128(MulS37(d1, g33), SqS37(lam30), negB=True)           # t33
            bufA <- Mul74To192(d2, tmp128)
            bufB <- Sq74To192(lam31)
            bufA <- Sub192(bufA, bufB)
            d3_new <- ExactDiv192ByD1(bufA, d1)

            if CmpLovasz128(d3_new, d3, 5):    # Lovasz at j=3: delta_3 = 5/16
                Swap 4-word columns B[2][0..k-1] <-> B[3][0..k-1]
                d3 <- d3_new; lam20 <- lam30; lam21 <- lam31
                cached_d2_new <- tmp128; cached_g22 <- g33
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

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷`, so `|B_in[c][r]| ≤ 131071`. The algorithm is deterministic, so its success probability is `1 ≥ 99%`.

### 4.1 Nonzero lattice vector and Gram-Schmidt algebraic identities
Every modification to `B` is either a column swap `B[j-1] ↔ B[j]` or an integer column operation `B[i] ← B[i] - q B[ℓ]` (`ℓ < i, q ∈ ℤ`), both unimodular. Hence `B` always generates `L = B_in · ℤ^k` with `|det B| = |det B_in| = d ≥ 1`, and every column of `B` is a **nonzero** vector in `L`. Thus the returned `v = B[best_i]` satisfies `v ∈ L \ {0}`.

Let `b_0*, …, b_{k-1}*` be the Gram-Schmidt orthogonalization of `B`, `μ_{i,ℓ} = ⟨b_i, b_ℓ*⟩ / ‖b_ℓ*‖²`, `d_0 = 1`, `d_i = ∏_{ℓ=0}^{i-1} ‖b_ℓ*‖² = det(B_i^T B_i) ∈ ℤ_{≥ 1}`, and `λ_{i,ℓ} = d_{ℓ+1} μ_{i,ℓ} ∈ ℤ`. Standard Bareiss / Sylvester determinant identities give:
- `λ_{i,0} = ⟨b_i, b_0⟩`, `d₁ = ‖b_0‖²`.
- `λ_{i,1} = d₁ ⟨b_i, b₁⟩ - λ_{i,0} λ_{1,0}`, `d₂ = d₁ ‖b₁‖² - λ_{1,0}²`.
- `λ_{3,2} = (d₂ (d₁ ⟨b₃, b₂⟩ - λ_{3,0} λ_{2,0}) - λ_{3,1} λ_{2,1}) / d₁` (exact integer division by `d₁` by Bareiss's theorem, as the numerator equals `d₁` times the `(3,2)`-cofactor determinant of `B^T B`).
- `d₃ = (d₂ (d₁ ‖b₂‖² - λ_{2,0}²) - λ_{2,1}²) / d₁` (exact integer division by `d₁`, equal to `det(B_3^T B_3)`).
- Swapping `b_{j-1}` and `b_j` replaces `d_j` by `d_{j-1} ‖π_{j-1}(b_j)‖² = d_j^{new}`:
  - for `j = 1`: `d₁^{new} = ‖b₁‖² = g11`;
  - for `j = 2`: `d₂^{new} = d₁ ‖b₂‖² - λ_{2,0}²`;
  - for `j = 3`: `d₃^{new} = (d₂ (d₁ ‖b₃‖² - λ_{3,0}²) - λ_{3,1}²) / d₁`.
  Hence `16 · d_j^{new} < (16 δ_j) · d_j` is **exact** for the Lovász condition `‖b_j*‖² + μ_{j,j-1}² ‖b_{j-1}*‖² < δ_j ‖b_{j-1}*‖²`.
- When `j ∈ {2, 3}` swaps `b_{j-1} ↔ b_j`, `b_j` was just fully size-reduced against `b_0, …, b_{j-1}` (`|2 λ_{j,ℓ}| ≤ d_{ℓ+1}` for all `ℓ < j`). Moving `b_j` to position `j - 1` leaves its projections onto `b_0*, …, b_{j-2}*` unchanged, so `b_{j-1}` is already size-reduced against `b_0, …, b_{j-2}`, and its `λ` values and `d_{j-1}^{new}` (`g22` at `j = 1`, `tmp128 = t33` at `j = 2`) are already exact. Setting `just_swapped_down = True` therefore preserves exactness while skipping redundant recomputation.

### 4.2 Rigorous proof of `‖v‖₂ ≤ 2 · d^{1/k}` on termination
Upon termination (`j = k`), all pairs satisfy `|μ_{i,ℓ}| ≤ 1/2` (`0 ≤ ℓ < i < k`), and the Lovász conditions hold with `(δ₁, δ₂, δ₃) = (9/16, 7/16, 5/16)`. Letting `x_i = ‖b_i*‖₂² > 0` and `c_j = δ_j - 1/4`, we have `c₁ = 5/16`, `c₂ = 3/16`, `c₃ = 1/16`, and:
`x_j ≥ (δ_j - μ_{j,j-1}²) x_{j-1} ≥ c_j x_{j-1}` for `1 ≤ j < k`,
`d² = ∏_{i=0}^{k-1} x_i`, and `‖b_i‖₂² = x_i + ∑_{ℓ=0}^{i-1} μ_{i,ℓ}² x_ℓ ≤ x_i + (1/4) ∑_{ℓ=0}^{i-1} x_ℓ`.

Let `M = min_{0 ≤ i < k} ‖b_i‖₂² = ‖v‖₂²`. We prove `M ≤ 4 · d^{2/k}`, equivalently `d² ≥ M^k / 4^k`:
- **`k = 1`**: `‖v‖₂ = |b_{0,0}| = d ≤ 2 d`.
- **`k = 2`**: `x_0 ≥ M` and `x₁ ≥ (5/16) x_0`, so `d² = x_0 x₁ ≥ (5/16) M² > (1/16) M² = M²/4²`.
- **`k = 3`**: `x_0 ≥ M`, `x₁ ≥ (5/16) x_0`, `x₂ ≥ (3/16) x₁ ≥ (15/256) x_0`, so `d² = x_0 x₁ x₂ ≥ (75/4096) M³ > (64/4096) M³ = M³/4³`.
- **`k = 4`**: By scaling, normalize `M = 1`; we prove `d² = x_0 x₁ x₂ x₃ ≥ 1/256`. From `M ≤ ‖b_i‖₂²` and `x_j ≥ c_j x_{j-1}` we have:
  - `x_0 ≥ 1`,
  - `x₁ ≥ max((5/16) x_0, 1 - x_0/4)`,
  - `x₂ ≥ max((3/16) x₁, 1 - (x_0 + x₁)/4)`,
  - `x₃ ≥ max((1/16) x₂, 1 - (x_0 + x₁ + x₂)/4)`.

  *Helper bounds (valid for every `x_0 ≥ 1`):*
  - **(H1)** `x_0 x₁ ≥ 3/4`: on `[1, 16/9]`, `x_0(1 - x_0/4)` is concave with endpoint values `3/4` and `80/81`; for `x_0 ≥ 16/9`, `(5/16) x_0² ≥ 80/81 > 3/4`.
  - **(H2)** `x_0 x₁² ≥ 400/729`, hence `x_0 x₁ x₂ ≥ (3/16)(400/729) = 25/243`: for `x_0 ≥ 16/9`, `x_0 x₁² ≥ (25/256) x_0³ ≥ 400/729`; on `[1, 16/9]`, `f(x_0) = x_0(1 - x_0/4)²` has `f'(x_0) = (1 - x_0/4)(1 - 3x_0/4)`, which rises on `[1, 4/3]` and falls on `[4/3, 16/9]`, so `min f = min(f(1), f(16/9)) = min(9/16, 400/729) = 400/729`.

  Now exhaustively split `(x_0, x₁, x₂)` using `s = x_0 + x₁`:
  1. **`x_0 ≥ 14/5`**: `x_0 x₁ x₂ x₃ ≥ c₁³ c₂² c₃ x_0⁴ = (1125 / 16777216)(14/5)⁴ = 21609 / 5242880 > 1/256` (since `21609 · 256 = 5,531,904 > 5,242,880`).
  2. **`x_0 + x₁ + x₂ ≤ 96/25 (= 3.84)`**: then `x₃ ≥ 1 - 24/25 = 1/25`. By **(H2)**, `x_0 x₁ x₂ x₃ ≥ (25/243)(1/25) = 1/243 > 1/256`.
  3. **`1 ≤ x_0 < 14/5` and `s ≥ 367/100 (= 3.67)`**: then `x₁ ≥ 367/100 - x_0`. On `[1, 14/5]`, `g(x_0) = x_0(367/100 - x_0)³` has `g'(x_0) = (367/100 - x_0)²(367/100 - 4 x_0) < 0` (since `4 x_0 ≥ 4 > 3.67`), so `x_0 x₁³ ≥ (14/5)(87/100)³`. Thus `x_0 x₁ x₂ x₃ ≥ c₂² c₃ x_0 x₁³ ≥ (9/4096)(14/5)(87/100)³ = 41,485,689 / 10,240,000,000 > 1/256` (since `41,485,689 · 256 = 10,620,336,384 > 10,240,000,000`).
  4. **`1 ≤ x_0 < 14/5`, `s < 367/100`, and `x_0 + x₁ + x₂ > 96/25`**: then `x₂ > 96/25 - s`, `x₃ ≥ x₂ / 16`, and for any lower bound `s ≥ s_lo` with `s_lo ∈ [17/5, 367/100]`, the concave quadratic `x_0(s_lo - x_0)` on `[1, 14/5]` is minimized at `x_0 = 14/5` (since `14/5 + 1 = 3.8 > s_lo`), giving `x_0 x₁ ≥ (14/5)(s_lo - 14/5)`. Sub-intervals:
     - `s ≤ 17/5`: `x₂ > 96/25 - 17/5 = 11/25`, and by **(H1)** `x_0 x₁ ≥ 3/4`, so `d² ≥ (3/4)(1/16)(11/25)² = 363 / 40,000 > 1/256` (since `363 · 256 = 92,928 > 40,000`).
     - `17/5 < s ≤ 71/20`: `x_0 x₁ ≥ (14/5)(3/5) = 42/25` and `x₂ > 96/25 - 71/20 = 29/100`, so `d² ≥ (42/25)(1/16)(29/100)² = 17,661 / 2,000,000 > 1/256` (since `17,661 · 256 = 4,521,216 > 2,000,000`).
     - `71/20 < s ≤ 18/5`: `x_0 x₁ ≥ (14/5)(3/4) = 21/10` and `x₂ > 96/25 - 18/5 = 6/25`, so `d² ≥ (21/10)(1/16)(6/25)² = 189 / 25,000 > 1/256` (since `189 · 256 = 48,384 > 25,000`).
     - `18/5 < s < 367/100`: `x_0 x₁ ≥ (14/5)(4/5) = 56/25` and `x₂ > 96/25 - 367/100 = 17/100`, so `d² ≥ (56/25)(1/16)(17/100)² = 2,023 / 500,000 > 1/256` (since `2,023 · 256 = 517,888 > 500,000`).

  Every case yields `d² > 1/256`, proving `‖v‖₂ ≤ 2 · d^{1/4}`.

### 4.3 Zero-overflow and exact bit-width proof (signed 64-bit arithmetic)
Initially every column satisfies `‖b_i‖₂² ≤ 4 · 131071² = 68,718,428,164 < 2³⁶`.
1. **Monotonicity of `max_i ‖b_i*‖₂²`:** Size reduction leaves all `b_i*` unchanged. Swapping `b_{j-1}, b_j` replaces `‖b_{j-1}*‖²` by `‖b_{j-1}*^{new}‖² < δ_j ‖b_{j-1}*‖² < ‖b_{j-1}*‖²`, and `‖b_j*^{new}‖² = ‖b_{j-1}*‖² · (‖b_j*‖² / ‖b_{j-1}*^{new}‖²) ≤ ‖b_{j-1}*‖²` (since `‖b_{j-1}*^{new}‖² = ‖b_j*‖² + μ_{j,j-1}² ‖b_{j-1}*‖² ≥ ‖b_j*‖²`). Thus `‖b_i*‖₂² < 2³⁶` holds for all `i` throughout execution.
2. **Gram determinant bounds:** `1 ≤ d₁ < 2³⁶`, `1 ≤ d₂ < 2⁷²`, `1 ≤ d₃ < 2¹⁰⁸` at all times (all strictly `< 2¹¹⁶`, fitting in 2-word base-`2⁵⁸` `i128`).
3. **Reduced vector norms:** Whenever a column `b_i` is size-reduced against `b_0, …, b_{i-1}`, `‖b_i‖₂² ≤ (1 + i/4) · 2³⁶ ≤ (7/4) · 2³⁶ < 2³⁷`, so every coordinate has `|B[i][r]| < √(7/4) · 2¹⁸ < 2¹⁸.⁴¹ < 2¹⁹`, and every dot product satisfies `|⟨b_i, b_ℓ⟩| < (7/4) · 2³⁶ < 2³⁷ < 2⁴⁰`.
4. **Norm of `b_j` upon entering full size reduction, and quotient bounds:** Whenever full size reduction runs at `j ∈ {1, 2, 3}`, the prefix `(b_0, …, b_{j-1})` is already `(9/16, 7/16)`-LLL reduced, so `‖b_0*‖² ≥ 1`, `‖b_1*‖² ≥ 5/16`, `‖b_2*‖² ≥ 15/256`. Moreover, `‖b_j‖₂ < √(3/2) · 2¹⁸ < 2¹⁸.³⁰`:
   - `b_j` is either an untouched input column (`‖b_j‖₂ < 2¹⁸`),
   - or was previously at position `j - 1 ≤ 2` and size-reduced against `b_0, …, b_{j-2}` (`‖b_j‖₂² ≤ (1 + (j-1)/4) · 2³⁶ ≤ (3/2) · 2³⁶`),
   - or (when `j = 2` after a `j = 3` swap) note that a `j = 3` swap sets `just_swapped_down = True` so `j = 2` skips full reduction, and furthermore because Lovász failed at `j = 3` (`‖π₂(b₃)‖² < (5/16)‖b₂*‖²`), the swapped-down vector actually satisfies `‖b₃‖₂² < (5/16 + 1/4 + 1/4) · 2³⁶ = (13/16) · 2³⁶ < 2³⁶`.

   Therefore at `j = 3` (the worst case):
   - `|μ_{3,2}| ≤ ‖b₃‖ / ‖b₂*‖ < (√(3/2) · 2¹⁸) / (√15 / 16) = √(8/5) · 2²⁰ < 2²⁰.³⁵ ⇒ |q₂| < 2²¹`,
   - Before `q₂`, `|μ_{3,1}^{old}| ≤ ‖b₃‖ / ‖b₁*‖ < (√(3/2) · 2¹⁸) / (√5 / 4) < 2¹⁹.¹⁴`; after `q₂`, `|μ_{3,1}^{new}| ≤ |μ_{3,1}^{old}| + (1/2)|q₂| < 2¹⁹.¹⁴ + 2¹⁹.³⁵ < 2²⁰.²⁵ ⇒ |q₁| < 2²¹`,
   - After `q₁`, `|μ_{3,0}^{new}| ≤ 2¹⁸.³⁰ + (1/2)|q₂| + (1/2)|q₁| < 2¹⁸.³⁰ + 2¹⁹.³⁵ + 2¹⁹.²⁵ < 2²⁰.⁶³ ⇒ |q₀| < 2²¹`.
   Hence during `VecSubMul`, intermediate coordinates satisfy `|B[3][r]| < 2¹⁸.³⁰ + (2²⁰.³⁵ + 2²⁰.²⁵ + 2²⁰.⁶³) · 2¹⁸.³⁰ < 2⁴⁰.³¹ < 2⁴¹ ≪ 2⁶³`, and `|λ_{3,0}| < 2³⁶.³⁰ + (2²⁰.³⁵ + 2²⁰.²⁵) · 2³⁵ < 2⁵⁶.⁶³ < 2⁵⁷ ≪ 2⁶³`.
5. **`RDiv128` accuracy and zero overflow:** For `s = max(0, L - 40)`, when `s = 0` we have `d < 2⁴⁰` and `|λ| < 2²⁰.³⁵ · 2⁴⁰ = 2⁶⁰.³⁵`; when `s > 0` we have `2³⁹ ≤ d_hat < 2⁴⁰` and `lam_hat < 2²⁰.³⁵ (d_hat + 1) < 2⁶⁰.³⁶`. In both cases `lam_hat + (d_hat >> 1) < 2⁶¹ < 2⁶³`, and the truncation error is `|lam_hat/d_hat - |λ|/d| < 2²⁰.³⁵ / 2³⁹ = 2⁻¹⁸.⁶⁵ < 1/2`. Therefore `q` is within `±1` of the exact rounded quotient, and the single exact check `2|rem| > d` guarantees exact rounding. Moreover, `|λ_{3,2}| ≤ d₂ ‖b₃‖ ‖b₂*‖ < 2⁷² · 2¹⁸.³⁰ · 2¹⁸ = 2¹⁰⁸.³⁰`, so `(q + 1) · d₃ ≤ |λ_{3,2}| + (3/2) d₃ < 2¹¹⁰ < 2¹¹⁶`, fitting in `i128` without overflow.
6. **3-word `i192` and exact division by `d₁`:** Every input to `Mul74To192` / `Sq74To192` (`d₂`, `d₂_new`, `λ_{2,1}`, `λ_{3,1}`, `t32`, `t33`) has magnitude `< 2⁷⁴ < 2⁸⁷`, fitting in three 29-bit halves (`3 · 29 = 87`). Each diagonal sum of at most three products of 29-bit halves plus carry is `< 3 · 2⁵⁸ + 2³¹ < 2⁶⁰ < 2⁶³`. The resulting numerator `N` satisfies `|N| < 2¹⁴⁷ < 2¹⁵²`, and every quotient satisfies `|N / d₁| < 2¹¹⁰ < 2¹¹⁶` (since `d₃ < 2¹⁰⁸` and `|λ_{3,2}| < 2¹⁰⁸.³⁰`), so `q₅ = 0` and `q₄ < 4` in `ExactDiv192ByD1`. At every 27-bit chunk, `r ≤ d₁ - 1 ≤ 68,718,428,163`, so `cur = (r << 27) + chunk ≤ (68,718,428,163 · 2²⁷) + (2²⁷ - 1) = 9,223,231,299,903,291,391 < 9,223,372,036,854,775,807 = 2⁶³ - 1` — strictly within signed 64-bit!
7. **`CmpLovasz128`:** `16 · n0 < 2⁶² < 2⁶³` and `7 · o0 < 2⁶¹ < 2⁶³`.

---

## 5. Worst-Case Work Bound: `W = 120,000` Steps

The worst case is `k = 4` (for `k ≤ 3`, levels `j ≥ k` never execute).

### 5.1 Proven swap and event counts
Each `d_j` (`j ∈ {1, 2, 3}`) is a positive integer `≥ 1` initially bounded by `M₂^j` (`M₂ = 4 · 131071² = 68,718,428,164`) that changes **only** on a level-`j` swap, where `16 · d_j^{new} ≤ (16 δ_j) · d_j - 1`, i.e. `d_j^{new} ≤ ⌊(num_j · d_j - 1) / 16⌋`. Iterating this exact integer recurrence down to `1` yields:
- `T₁ ≤ 42` (`num₁ = 9`), `T₂ ≤ 59` (`num₂ = 7`), `T₃ ≤ 64` (`num₃ = 5`).

By flow conservation on the index walk `j ∈ {1, 2, 3, 4}` (starting at `j = 1`, ending at `j = 4`):
- `init_d2`: at most **1** time; `init_d3`: at most **1** time.
- `j = 1` fast check (`just_swapped_down == True`): occurs only after a `j = 2` swap, hence **`T₂ ≤ 59`** times.
- `j = 1` full body: occurs once initially plus once after each `j = 1` swap, hence **`1 + T₁ ≤ 43`** times.
- `j = 2` fast check (`just_swapped_down == True`): occurs only after a `j = 3` swap, hence **`T₃ ≤ 64`** times.
- `j = 2` full body: occurs once on first entry to `j = 2` plus once after each `j = 2` swap (after `j = 1` finishes and advances to `j = 2`), hence **`1 + T₂ ≤ 60`** times.
- `j = 3` full body: occurs once on first entry to `j = 3` plus once after each `j = 3` swap, hence **`1 + T₃ ≤ 65`** times.
Total outer-loop iterations: `43 + 59 + 60 + 64 + 65 = 291`.

### 5.2 Itemized worst-case signed 64-bit step count (`k = 4`)
Every entry below includes all sign-bit `pack`/`unpack` ops, 18-step binary-search `BitLen58`, explicit 16-step 4-word column swaps (`8 loads + 8 stores`), and persistent-variable loads/stores:

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (copy 16 entries + 3× `Dot` + 8 scalar/flag init) | `32 + 45 + 8 = 85` | `1` | `85` |
| `init_d2` (`MulS37(26) + SqS37(18) + AddSub128(22) + 4`) | `70` | `1` | `70` |
| `init_d3` (`Mul74To192(50) + Sq74To192(42) + Sub192(30) + ExactDiv(60) + 4`) | `186` | `1` | `186` |
| `j = 1` full body (`RDivS64(12) + VecSubMul(20) + 8 update + 4 Lovasz1`) | `44` | `43` | `1,892` |
| `j = 1` fast check (`2 flag + 4 Lovasz1`) | `6` | `59` | `354` |
| `j = 1` swap (`16` 4-word col swap + `4` `d1, g11` swap) | `20` | `42` | `840` |
| `j = 2` full body (`2·Dot(30) + lam21(74) + q1(179) + q0(35) + d2_new(81) + Lovasz2(18) + 8 misc`) | `425` | `60` | `25,500` |
| `j = 2` fast check (`CmpLovasz128(18) + 6 flag/copy`) | `24` | `64` | `1,536` |
| `j = 2` swap (`16` 4-word col swap + `8` state update) | `24` | `59` | `1,416` |
| `j = 3` full body (`lam30/31/32(383) + q2(229) + q1(179) + q0(35) + t33(81) + d3_new(182) + Lovasz3(18) + 16 misc`) | `1,123` | `65` | `72,995` |
| `j = 3` swap (`16` 4-word col swap + `12` state/cache update) | `28` | `64` | `1,792` |
| Final argmin (4× `Dot(60)` + 8 compares/stores + 8 output copy) | `76` | `1` | `76` |
| **Core arithmetic, pack/unpack, swap & memory subtotal** | | | **`106,742`** |
| Outer loop dispatch, branches & register-spill loads/stores (`291` iterations × `24` steps) | | | **`6,984`** |
| **Total worst-case work** | | | **`113,726 ≤ 120,000`** |

Thus **`W = 120,000`** is a conservative, fully itemized worst-case step bound with `> 6,200` steps of additional margin (`120,000 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 3,584` Bits

Beyond the read-only input `B_in` and `k`, all live working memory at every point in execution fits in **56 signed 64-bit words = 3,584 bits** (`3,584 < 3,776` starter, `≪ 2³²`). Because `Mul74To192`, `Sq74To192`, and `ExactDiv192ByD1` are streamed (no `c[0..5]` or `q[0..5]` arrays, at most 10 scalar scratch words), and the output vector `v[0..3]` is only populated after the `while` loop terminates (reusing dead scratch/Gram-Schmidt space), peak live memory occurs inside `j = 3` during `bufB <- Mul74To192(lam31, lam21)` and `d3_new <- ExactDiv192ByD1(bufA, d1)`:

| Component (Peak Live Set inside `j = 3`) | Live Storage (64-bit words) | Bits |
| :--- | :---: | :---: |
| Working basis `B[0..3][0..3]` | `16` | `1,024` |
| Persistent 1-word scalars (`d1, g11, lam10, lam20, lam30, g33`) | `6` | `384` |
| Persistent 2-word `i128` values (`d2, d3, lam21, lam31, lam32, tmp128`) | `12` | `768` |
| Control state (`j`, `d2_init`, `d3_init`, `just_swapped_down`, loop indices) | `2` | `128` |
| Two 3-word `i192` buffers (`bufA`, `bufB`) | `6` | `384` |
| Streamed subroutine scalar temporaries (`al0, al1, bl0, bl1, t, c, r, q` + 2 return/sign regs) | `10` | `640` |
| Cushion / output `v[0..3]` (only allocated after loop when `bufA, bufB, lam*` are dead) | `4` | `256` |
| **Total worst-case working space** | **`56` words** | **`3,584` bits** |

Note that `cached_d2_new` and `cached_g22` are written only at the end of `j = 3` (reusing `tmp128` and `g33`, when `bufA`, `bufB`, and `lam32` are dead), and `v[0..3]` is written only after termination. Peak simultaneous live memory is therefore at most **52 words (`3,328` bits)**, comfortably within **`S = 3,584` bits (`56` words)**.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `120,000` elementary word-sized integer steps
- **Worst-case space `S`**: `3,584` bits
- **Length multiplier `γ`**: `2 / 1` (exact rational `2`, achieving the global integer minimum `2`)
- **Success probability**: `1` (deterministic `≥ 99%`)
