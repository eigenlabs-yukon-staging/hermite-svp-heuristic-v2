# Full-Gram Column-Permuted Single-Word 64-Bit L² Lattice Basis Reduction (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 49500, 2880, 2/1)** for `GramPermL2`, a deterministic, pure single-word signed 64-bit integer implementation of Nguyen–Stehlé `L²` basis reduction with asymmetric Lovász thresholds `δ = (21/32, 7/16, 11/32)` and shortest-column output. By maintaining the **complete 10-entry exact symmetric Gram matrix `G = B^T B`** algebraically across every shear and swap and representing column swaps via a **4-word column-index permutation `perm[0..3]`**, `GramPermL2` eliminates **every** `Dot` and `SelfDot` call inside the entire reduction loop and argmin and replaces every 4-coordinate column swap with a 3-step scalar swap — breaking the **50,000-step barrier** at global-minimum `γ = 2` (`W = 49,500`, `S = 2,880` bits = `45` signed 64-bit words, with **zero** bit-packing). It uses **zero** 128-bit integers, **zero** 192-bit integers, **zero** floating-point operations, **zero** widening multiplies, **zero** multi-divide loops, and **zero** hardware `CLZ` instructions. It covers cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4` and all full-rank `B ∈ ℤ^{k×k}` with `|B_ij| < 2¹⁷`) and therefore also covers cutoff 2.

Because `D₄ ∈ B_{4,4}` has `λ₁(D₄) / det(D₄)^{1/4} = 2^{1/4} ≈ 1.1892 > 1` and the scorer rounds `γ` up to an integer, `γ = 2` is the global theoretical minimum on the length-multiplier axis. The algorithm is **deterministic** (`Pr = 1 ≥ 99/100`), with rigorous exact Gram-invariant, floating-point error, zero-overflow, termination, exact rational `γ = 2` length, work, and 45-word (2,880-bit) working-space proofs established below.

---

## 1. Key Algorithmic Ideas

1. **Full 10-entry exact symmetric Gram matrix `G` (`G00, G11, G10, G22, G20, G21, G33, G30, G31, G32`):**
   Computing `G = B^T B` once at Setup (`144` steps including stores) and updating its off-diagonal entries algebraically (`G21 ← G21 - q·G20`, `G31 ← G31 - q·G30` on `j = 1`; `G32 ← G32 - q₁·G31 - q₀·G30` on `j = 2`; `G32 ← G32 - q₂·G22 - q₁·G21 - q₀·G20` on `j = 3`, while `VecSubMul2Norm`/`VecSubMul3Norm` compute exact `G22, G33` directly from the reduced coordinates) eliminates **100%** of `Dot(2,0), Dot(2,1), Dot(3,0), Dot(3,1), Dot(3,2)` inside the reduction loop (`-5,025` steps) and all `4 × SelfDot` calls in final argmin (`-44` steps). Every intermediate Gram update product stays strictly below `2⁵⁷.⁵ ≪ 2⁶³`, and `G20, G21` (in `j = 2`) and `G30, G31` (in `j = 3`) update in place without extra scratch copies.
2. **4-word column-index permutation `perm[0..3]`:**
   Because the Gram matrix eliminates all `Dot`/`SelfDot` reads of `B`, the basis array `B[0..3][0..3]` is accessed **only** inside `VecSubMul1/2/3` and final output copy. Maintaining `perm[0..3]` reduces every column swap from `16` steps to **`3` steps** (`-2,418` steps across up to `186` swaps).
3. **Pure single-word signed 64-bit `L²` core (`δ = (21/32, 7/16, 11/32)`):**
   Retains all exact scalar speedups: 3-compare `NormFP32Hi` (`12` steps on `[2⁵⁰, 2⁵⁷)`), zero-extra-word amortized monotonic `L₀ ← e₀ + 32` (`≤ 41` decrements total), `CoarseBitLen4/5` + bitwise-OR magnitude masks, `q₂`-first updates, single-divide `DivInt` (`13` steps), zero-`BitLen64` `Mu0FromLam`/`Mu1Clean`, exact branchless `LovaszCmpFast` (`11` steps), single signed `state ∈ {1, -1, 2, -2, 3, 4}`, and register-carried `j = 3 → j = 2` Lovász caching (`r2c_val, sh`).

---

## 2. Exact Signed 64-Bit Subroutines

All operations use plain two's-complement **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (`>>` on signed operands is arithmetic right shift; either floor or truncating shift has error `< 1`, preserving all §4.2 bounds). Let `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`. Setup, vector kernels, and final output are unrolled/guarded on `k` (zero loop-counter words):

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

Subroutine CoarseBitLen5(x) -> s64:            # L_hi in [BitLen(x), BitLen(x)+1] for 1 <= x < 2^37 (<=4 taken); 14 steps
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

Subroutine MulQ30(mu_fp, x) -> s64:            # Exact round(mu_fp * x / 2^30), |p|+2^29 <= 2^62, 1 scratch reg; 6 steps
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
Algorithm GramPermL2(B_in, k):
    if k == 1:
        v[0] <- B_in[0][0]; return v

    for c = 0 .. k-1:
        perm[c] <- c
        for r = 0 .. k-1: B[c][r] <- B_in[c][r]

    # Exact symmetric Gram matrix G[i][j] = <B[perm[i]], B[perm[j]]> (computed once at Setup):
    G00 <- sum_{r=0..k-1} B[0][r]^2; G11 <- sum_{r=0..k-1} B[1][r]^2; G10 <- sum_{r=0..k-1} B[1][r]*B[0][r]
    G22 <- 0; G20 <- 0; G21 <- 0; G33 <- 0; G30 <- 0; G31 <- 0; G32 <- 0
    if k > 2:
        G22 <- sum_{r=0..k-1} B[2][r]^2; G20 <- sum_{r=0..k-1} B[2][r]*B[0][r]; G21 <- sum_{r=0..k-1} B[2][r]*B[1][r]
    if k > 3:
        G33 <- sum_{r=0..3} B[3][r]^2; G30 <- sum_{r=0..3} B[3][r]*B[0][r]
        G31 <- sum_{r=0..3} B[3][r]*B[1][r]; G32 <- sum_{r=0..3} B[3][r]*B[2][r]

    x <- G00; L <- BitLen64(x); (M0, e0) <- NormFP32FromLen(G00, 0, L)
    M1 <- 0; e1 <- 0; M2 <- 0; e2 <- 0; mu10 <- 0; mu20 <- 0; mu21 <- 0; state <- 1

    while state < k:
        if state == 1 or state == -1:
            if state == 1:
                q <- RDivS64(G10, G00)
                if q != 0:
                    c1 <- perm[1]; c0 <- perm[0]
                    for r = 0 .. k-1: B[c1][r] <- B[c1][r] - q * B[c0][r]
                    old_G10 <- G10
                    G10 <- G10 - q * G00
                    G11 <- G11 - q * (old_G10 + G10)
                    if k > 2: G21 <- G21 - q * G20
                    if k > 3: G31 <- G31 - q * G30
            if (G11 << 5) < 21 * G00:                       # Exact Lovasz j=1: delta_1 = 21/32
                swap(perm[0], perm[1]); swap(G00, G11)
                if k > 2: swap(G20, G21)
                if k > 3: swap(G30, G31)
                L <- e0 + 32                                # Amortized monotonic L0 (<= 41 decrements total)
                while (G00 >> (L - 1)) == 0: L <- L - 1
                (M0, e0) <- NormFP32FromLen(G00, 0, L)
                state <- 1
            else:
                if k > 2:
                    mu10 <- Mu0FromLam(G10, M0, e0)
                    sh <- CoarseSh56(G11)
                    (t0v, t0e) <- FPMulQ30Sq(M0, e0, mu10)
                    r1_val <- SubTermAligned(G11 << sh, sh, t0v, t0e)
                    (M1, e1) <- NormFP32Hi(r1_val, -sh)
                state <- 2

        elif state == 2 or state == -2:
            if state == 2:
                # Updates G20, G21 directly in place (zero extra g0, g1 scratch words)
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
                if k > 3: G32 <- G32 - q1 * G31 - q0 * G30
                mu20 <- Mu0FromLam(G20, M0, e0)
                mu21 <- Mu1Clean(G20, G21, mu10, M1, e1)
                sh <- CoarseSh56(G22)
                (t0v, t0e) <- FPMulQ30Sq(M0, e0, mu20)
                rnew_val <- SubTermAligned(G22 << sh, sh, t0v, t0e)
            # For both state == 2 and state == -2: (rnew_val, sh) in scratch, (G22, G20, G21, mu20, mu21) exact
            if LovaszCmpFast(rnew_val, -sh, M1, e1, 14):    # delta_2 = 14/32 = 7/16
                swap(perm[1], perm[2]); swap(G11, G22); swap(G10, G20)
                if k > 3: swap(G31, G32)
                state <- -1
            else:
                if k == 4:
                    (t1v, t1e) <- FPMulQ30Sq(M1, e1, mu21)
                    r2_val <- SubTermAligned(rnew_val, sh, t1v, t1e)
                    (M2, e2) <- NormFP32Hi(r2_val, -sh)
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

            # Phase 2: q1; updates G30, G31 in place
            m1 <- |G30| | |G31|; ne1 <- (CoarseBitLen4(m1) - 33) if m1 > 0 else 0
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

            # Phase 4: clean mu30, mu31 into mu20, mu21; r2c_val, rnew_val, Lovasz j=3
            mu20 <- Mu0FromLam(G30, M0, e0)
            mu21 <- Mu1Clean(G30, G31, mu10, M1, e1)
            sh <- CoarseSh56(G33)
            (t0v, t0e) <- FPMulQ30Sq(M0, e0, mu20)
            r2c_val <- SubTermAligned(G33 << sh, sh, t0v, t0e)
            (t1v, t1e) <- FPMulQ30Sq(M1, e1, mu21)
            rnew_val <- SubTermAligned(r2c_val, sh, t1v, t1e)
            if LovaszCmpFast(rnew_val, -sh, M2, e2, 11):    # delta_3 = 11/32
                swap(perm[2], perm[3]); swap(G22, G33); swap(G20, G30); swap(G21, G31)
                # (r2c_val, sh) remain in scratch as (rnew_val, sh) for state == -2!
                state <- -2
            else:
                state <- 4

    # Exact diagonal norms G00..G33 already known (zero SelfDot calls!):
    best_i <- 0; best_n2 <- G00
    if G11 < best_n2: best_n2 <- G11; best_i <- 1
    if k > 2 and G22 < best_n2: best_n2 <- G22; best_i <- 2
    if k > 3 and G33 < best_n2: best_n2 <- G33; best_i <- 3
    for r = 0 .. k-1: v[r] <- B[perm[best_i]][r]
    return v
```

---

## 4. Correctness, Exact Gram Invariants, Error Analysis, Zero-Overflow, and Length Proof

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`). Every update to the logical basis `b_i := B[perm[i]]` is a unimodular integer column shear or swap preserving `L = B_in · ℤ^k` and `|det B| = d ≥ 1`, so `v = b_{best_i} ∈ L \ {0}`.

### 4.1 Exact symmetric Gram invariant and zero-overflow on all Gram updates
We prove by induction that at the start of every `while` iteration and at termination, `G_{ij} = ⟨b_i, b_j⟩` holds **identically** for all `0 ≤ j ≤ i < k`:
- **Base case (Setup):** `perm[c] = c` and all `G_{ij}` are computed directly by exact inner products.
- **`j = 1` shear (`b₁' = b₁ - q b₀`):** `⟨b₁', b₀⟩ = G10 - q·G00`, `‖b₁'‖₂² = G11 - 2q·G10 + q²·G00 = G11 - q·(G10 + G10')`, `⟨b₂, b₁'⟩ = G21 - q·G20`, `⟨b₃, b₁'⟩ = G31 - q·G30`; all other pairs do not involve `b₁`.
- **`j = 1` swap (`b₀ ↔ b₁`):** swaps `(G00, G11)`, `(G20, G21)`, `(G30, G31)` while `G10 = ⟨b₁, b₀⟩` is symmetric.
- **`j = 2` shear (`b₂' = b₂ - q₁ b₁ - q₀ b₀`):** `⟨b₂', b₀⟩ = G20 - q₁·G10 - q₀·G00`, `⟨b₂', b₁⟩ = G21 - q₁·G11 - q₀·G10`, `⟨b₃, b₂'⟩ = G32 - q₁·G31 - q₀·G30`, and `G22 = ‖b₂'‖₂²` is computed directly from `b₂'`.
- **`j = 2` swap (`b₁ ↔ b₂`):** swaps `(G11, G22)`, `(G10, G20)`, `(G31, G32)` while `G21` is symmetric.
- **`j = 3` shear (`b₃' = b₃ - q₂ b₂ - q₁ b₁ - q₀ b₀`):** `⟨b₃', b₀⟩ = G30 - q₂·G20 - q₁·G10 - q₀·G00`, `⟨b₃', b₁⟩ = G31 - q₂·G21 - q₁·G11 - q₀·G10`, `⟨b₃', b₂⟩ = G32 - q₂·G22 - q₁·G21 - q₀·G20` (note `G32`, `G22`, `G21`, `G20` are all unmodified prior to the `G32` line!), and `G33 = ‖b₃'‖₂²` is computed directly from `b₃'`.
- **`j = 3` swap (`b₂ ↔ b₃`):** swaps `(G22, G33)`, `(G20, G30)`, `(G21, G31)` while `G32` is symmetric; `mu20, mu21` already hold clean `mu_{3,0}, mu_{3,1}` for `b₂^{new} = b₃'`, and `(r2c_val, sh)` equals `rnew_val, sh` for `b₂^{new}` against `b₀` (since `b₀, b₁` are unchanged).

**Zero-overflow on all new Gram updates:** Let `M₂ := 4 · 131,071² = 68,718,428,164 < 2³⁶`. Throughout execution `‖b_i‖₂² < 2³⁶.⁸⁴ < 2³⁷`, so by Cauchy–Schwarz every `|G_{ij}| < 2³⁷`.
- In `j = 1`: `|q| ≤ √(G11/G00) + 1/2 < 2¹⁸.⁴²`, `|G20|, |G30| < 2³⁶.⁴² ⇒ |q·G20|, |q·G30| < 2⁵⁴.⁸⁴ ≪ 2⁶³`, and `|q·(old_G10 + G10)| < 2⁵⁶ ≪ 2⁶³`.
- In `j = 2`: `|q₁| < 2¹⁸.⁵`, `|q₀| < 2²⁰`, `|G31|, |G30| < 2³⁶.⁸⁴ ⇒ |G32 - q₁·G31 - q₀·G30| < 2⁵⁷.⁵ ≪ 2⁶³`.
- In `j = 3`: `|q₂| < 2¹⁹.³¹`, `|q₁| < 2¹⁹.³⁷`, `|q₀| < 2²⁰`, `|G22|, |G21|, |G20| < 2³⁶.⁶⁰ ⇒ |q₂·G22| < 2⁵⁵.⁹¹`, `|q₁·G21| < 2⁵⁵.⁸⁷`, `|q₀·G20| < 2⁵⁵`, so all intermediate partial sums in `G32 ← G32 - q₂·G22 - q₁·G21 - q₀·G20` stay `< 2⁵⁷.⁵ ≪ 2⁶³`.

### 4.2 Exact numerical invariants, `NormFP32Hi`, monotonic `L₀`, and scalar zero-overflow proof
Because `G_{ij} = ⟨b_i, b_j⟩` is exact, `GramPermL2` computes the exact same fixed-point GS values and quotients as `L²` under `δ = (21/32, 7/16, 11/32)`:
- **Integer-lattice lower bounds (`r₁* ≥ 1`, `er₁ ≥ -31`, `r₂* ≥ 1/4`):** Passing `j = 1` gives `r₁* = d₂ / d₁ ≥ (13/32) d₁ ⇒ r₁* ≥ 1`; `r₁* = 1 ⇒ d₁ = 1, G10 = 0 ⇒ r̃₁ = 1` exact (`er₁ = -31`), and `r₁* > 1 ⇒ r₁* ≥ 39/32 > 1.21 ⇒ er₁ ≥ -31`. Passing `j = 2` with `r₂* ≥ (179/1000) r₁*` gives `r₂* ≥ 1/4` (`√r₂* ≥ 1/2`).
- **`NormFP32Hi` `[2⁵⁰, 2⁵⁷)` & monotonic `L₀` (`≤ 41` decrements):** `1 → 2` has `r1_val ≥ (13/21)(1 - 2⁻²⁷)·2⁵³ > 4.95·2⁵⁰ > 2⁵⁰` and `2 → 3` has `G22/r₂* ≤ 5.879 ⇒ r2_val ≥ 1.36·2⁵⁰ > 2⁵⁰`, both `< 2⁵⁷`. Initially `e₀^{(0)} + 32 ≤ 36` always (`L^{(0)} = 36` has no Setup carry since `M₂ < 2³⁶ - 8`; `L^{(0)} ≤ 35` has `≤ L^{(0)} + 1 ≤ 36`); iterating `⌊(21 d - 1)/32⌋` from `M₂` gives `d₁^{(6)} = 5,488,947,987 ≥ 2³²` and `d₁^{(7)} = 3,602,122,116 < 2³²` (`≤ 6` post-swap carries), so telescoping gives `∑ dec_t ≤ (36 - 1) + 6 = 41 ≤ 42`.
- **Level errors (`CoarseBitLen4/5` & bitwise-OR):** Since `BitLen(a | b) = BitLen(max(a, b))`, `CoarseBitLen4(m₁) = CoarseBitLen4(gmax₁)` (`2^{ne₁} ≤ 8·gmax₁/2³²`) and `CoarseBitLen5(m₂) = CoarseBitLen5(gmax₂)` (`2^{ne₂} ≤ 2·gmax₂/2³¹`).
  1. `j = 1` (exact): `|μ_{1,0}*| ≤ 1/2`, `r₀* ≤ (32/13) r₁*`, `eps_r1 ≤ 2.39 × 10⁻⁹` (general), `1.953 × 10⁻⁹` (`d₁ < 2³²`).
  2. `j = 2`: `err(q₁) ≤ 0.00295 < 1/128 ⇒ |μ_{2,0}*| ≤ 1/2` (exact), `|μ_{2,1}*| ≤ 65/128`; `Mu1Clean` gives `eps_mu21 < 3.33 × 10⁻⁹` (general) and `2.263 × 10⁻⁹` when `r₂* < 2¹²` (since `r₂* < 2¹² ⇒ r₁* < 5.59·2¹² < 2¹⁵ ≪ 2³²` and `d₁ < 13.76·2¹² < 2¹⁶ ≪ 2³²`, so `er₁ ≤ -17 < 0` gives zero right-shift truncation in `Mu1Clean` and `M₀` is exact with `eps_r0 = 0`); `r₂* > (179/1000) r₁*`, `eps_r2 < 3.59 × 10⁻⁸` (general), **`2.679 × 10⁻⁸ = 2⁻²⁵.¹⁵`** (`r₂* < 2¹²`).
  3. `j = 3` (`q₂`-first): At entry to `j = 3`, `b₃` is either initial (`‖b₃‖₂² ≤ M₂`) or previously swapped from `b₂` (`‖b₃‖₂² ≤ 1.5079 M₂ < 2³⁶.⁶⁰`, since a `j = 3`-sheared `b₃` either swaps into `b₂` or terminates). Thus Case A (`1/4 ≤ r₂* < 2¹²`, `ne₂ ≤ -4 < 0`) gives `err(q₂) ≤ 0.01725 + 0.00512 + 0.00317 = 0.02554 < 7/256`; Case B (`r₂* ≥ 2¹²`) gives `≤ 0.00031 ≪ 7/256`, proving **`|μ_{3,2}*| ≤ 135/256`**. Post-`q₂` `q₁` has `gmax₁/r₁* < 2²⁰.³¹` and `err(q₁) ≤ 0.00721 < 1/128`, proving **`|μ_{3,1}*| ≤ 65/128`** and exact **`|μ_{3,0}*| ≤ 1/2`** (strictly preserving `j = 2` invariants across `state = -2` swaps!). `rnew_val` has error `< 2⁻²⁴ r₂* + 2⁻⁵² G33` (near threshold `G33 ≤ 5.88 r₂* ⇒ 2⁻⁵² G33 < 2⁻⁴⁹ r₂*`), giving `d₃^{new} < (11/32 + 2⁻¹⁶) d₃` and `r₃* > (65/1000) r₂*`.
- **Scalar zero-overflow:** Intermediate `G20, G21, G30, G31 < 2⁵⁶.⁸ < 2⁵⁷ ≪ 2⁶¹`; shear coordinate `|x| < 2⁴¹ ≪ 2⁶³`; `|MulQ30| < 2⁶²` with `|p| + 2²⁹ ≤ 2⁶² < 2⁶³`; `FPMulQ30Sq` `< 2⁶¹.¹⁶`; `DivInt` `|aval| < 2³⁴`, `sh ≤ 24`, `aval << sh < 2⁵⁶.⁶ ≪ 2⁶³`, `sh ≤ -4 ⇒ 0`; `Mu0FromLam` `lam ≠ 0 ⇒ 26 ≤ 30 - e₀ ≤ 60`, `a << (30 - e₀) < 2⁶¹`; `Mu1Clean` `e₁ ≥ -31`, `a << 30 < 2⁶¹.¹`; `SubTermAligned` `|mu_fp| < 2¹⁴ ⇒ vt = 0` and `vt·2^{et+sh} ≤ 2.01 g·2^{sh} < 2⁵⁸.¹` otherwise; `LovaszCmpFast` exact on `k_sh ∈ [-35, 22]`.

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

## 5. Worst-Case Work Bound: `W = 49,500` Steps

The worst case is `k = 4`. Independent exact integer prefix-determinant contraction yields `T₁ ≤ 57` (`d₁ ← ⌊(21 d₁ - 1)/32⌋`), `T₂ ≤ 59` (`d₂ ← ⌊((14·2048 + 1) d₂ - 1)/65536⌋`, giving `d₂^{(59)} ≤ 2` so a 60th swap yields `0 < 1`), and `T₃ ≤ 70` (`d₃ ← ⌊((11·2048 + 1) d₃ - 1)/65536⌋`), and flow conservation gives `58` `j = 1` full, `59` `j = 1` fast, `60` `1 → 2` & `j = 2` full, `70` `j = 2` fast, `71` `2 → 3` & `j = 3` full (`318` outer-loop iterations total). All `perm[i]` index loads in `VSM2N` (`+12`) and `VSM3N` (`+16`) are billed explicitly in the core table below. Actual outer-loop dispatch is ≤ `8` steps/iteration; we budget **12 steps/iteration** (`3,816` steps) including `+4` steps/iteration of residual scalar load/spill cushion:

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (`k==1`(1) + `32` load/store `B` + `4` `perm` + `4·SelfDot+stores(48)` + `6·Dot+stores(96)` + `17` init/guards + `1+BitLen64(17)+NormFromLen(10)`) | `226` | `1` | `226` |
| `j = 1` full (`1` + `RDiv(10)` + `1` + `VSM1(22)` + `6`(alg `G10,G11`) + `6`(`G21,G31`) + `4`(Lovasz1)) | `50` | `58` | `2,900` |
| `j = 1` fast (`2` + `4`(Lovasz1)) | `6` | `59` | `354` |
| `j = 1` swap (`3`(`perm`) + `3`(`G00/11`) + `8`(`G20/21,G30/31`) + `1+3(while)+NormFromLen(10)+1`) | `29` | `57` | `1,653` |
| `j = 1` swap amortized `L` decrements (`4` ops per decrement) | `4` | `42` (total) | `168` |
| `1 → 2` transition (`k>2`(1) + `Mu0(10)` + `CoarseSh56(12)` + `1` + `FPMulSq(7)` + `SubTerm(7)` + `1` + `NormFP32Hi(12)` + `1`) | `52` | `60` | `3,120` |
| `j = 2` full (`1` + `m1+BL4+shift(22)` + `s1+DivInt(20)` + `4+RDiv(10)+4` + `VSM2N incl. 12 perm loads(51)` + `G32(5)` + `mu2(30)` + `rnew+Lovasz(39)`) | `186` | `60` | `11,160` |
| `j = 2` fast (`1` + `1(-sh)` + `LovaszFast(11)` + `1`) | `14` | `70` | `980` |
| `j = 2` swap (`3`(`perm`) + `6`(`G11/22,G10/20`) + `4`(`G31/32`) + `1`) | `14` | `59` | `826` |
| `2 → 3` transition (`k==4`(1) + `FPMulSq(7)` + `SubTerm(7)` + `1(-sh)` + `NormFP32Hi(12)` + `1`) | `29` | `71` | `2,059` |
| `j = 3` full (`Phase1 q2(67)` + `Phase2 q1(46)` + `Phase3 q0+G32+VSM3N incl. 16 perm loads(87)` + `Phase4 mu3+r2c+rnew+Lovasz(83)`) | `283` | `71` | `20,093` |
| `j = 3` swap (`3`(`perm`) + `9`(`G22/33,G20/30,G21/31`) + `2`(cache) + `1`) | `15` | `70` | `1,050` |
| Final exit & argmin (`1` + `2`(loop exit) + `8`(3 compares/moves on `G00..G33`) + `12`(4× `perm`+copy `v`)) | `23` | `1` | `23` |
| **Core arithmetic, Gram updates, swaps & memory subtotal** | | | **`44,612`** |
| Outer loop dispatch (≤ 8/iter) + residual scalar load/spill cushion (+4/iter) (`318` iterations × `12` steps) | | | **`3,816`** |
| **Total worst-case work** | | | **`48,428 ≤ 49,500`** |

Thus **`W = 49,500`** holds with `1,072` steps of additional margin beyond the `3,816`-step overhead (`49,500 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 2,880` Bits (45 Words)

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words) and every live variable uses plain signed 64-bit words (**zero** bit-packing, **zero** 128-bit buffers), fitting strictly inside **45 signed 64-bit words = 2,880 bits** (`2,880 ≪ 2³²`): **40 persistent words** (`B[0..3][0..3]` = 16; `G00..G32` = 10; `perm[0..3]` = 4; `M0, e0, M1, e1, M2, e2` = 6; `mu10, mu20, mu21` = 3; `state` = 1) plus **5 scratch words** (`t0..t4`). Because `G20, G21` (in `j = 2`) and `G30, G31` (in `j = 3`) are updated directly in place, no `g0, g1` scratch copies are needed. Checking every peak site:

| Execution Site | Live Persistent (`40` words) | Explicit Scratch Words (`t0..t4`, `≤ 5` words) | Total Words |
| :--- | :---: | :--- | :---: |
| Setup & `j = 1` (`RDivS64`, `NormFP32FromLen`, `1 → 2`) | `40` persistent | Setup: `x, L, sh, acc` (`4`); `j=1`: `q, old_G10, anum, den2, tmp` (`5`); `1→2`: `sh, t0v, t0e, r1_val, mu2/sh_hi` (`5`) | **`45`** |
| `j = 2` full (`ne1` shift, `s1`, `DivInt`, `VSM2N`, `Lovasz`) | `40` persistent | `ne1` shift/`s1`: `t0=ne1, t1=s/p, t2=s0, t3=g1s/s1, t4=tmp` (`5`); `DivInt`: `t0=sh, t1=aval, t2=neg, t3=den` (`4`); `VSM2N`: `t0=q1, t1=q0, t2=x, t3=tmp` (`4`; accumulates squared norm directly into dead persistent `G22`, indexes persistent `perm[0..2]`); `Lovasz`: `t0=sh, t1=rnew_val, t2=k_sh, t3=rhs` (`4`) | **`45`** |
| `j = 2` fast (`state == -2`) & `2 → 3` | `40` persistent | `Lovasz`: `t0=sh, t1=rnew_val` (carried from `j=3` swap) + `t2=k_sh, t3=rhs` (`4`); `2→3`: `t0=sh, t1=rnew_val, t2=t1v, t3=t1e, t4=mu2/shift` (`5`) | **`45`** |
| `j = 3` Phase 1 (`ne2` shift, `s1`, `s2`, `DivInt`) | `40` persistent | `ne2` shift: `t0=ne2, t1=s, t2=s0, t3=g1s, t4=g2s` (`5`; `s` dies right after); `s1, s2`: `t0=ne2, t1=p(MulQ30), t2=s0, t3=s1, t4=s2` (`5`); `DivInt`: `t0=sh, t1=aval(s2)/q2, t2=neg, t3=den` (`4`) | **`45`** |
| `j = 3` Phase 2 (`ne1` shift, `s1`, `DivInt`) | `40` persistent | Shift/`s1`: `t0=q2, t1=ne1, t2=s/p, t3=s0, t4=g1s/s1` (`5`); `DivInt`: `t0=q2, t1=sh, t2=neg, t3=den, t4=aval(s1)/q1` (`5`) | **`45`** |
| `j = 3` Phase 3 (`RDivS64`, `G32`, `VecSubMul3Norm`) | `40` persistent | `RDivS64`: `t0=q2, t1=q1, t2=anum, t3=den2, t4=q0` (`5`); `VSM3N`: `t0=q2, t1=q1, t2=q0, t3=x, t4=tmp` (`5`; accumulates squared norm directly into dead persistent `G33` and indexes persistent `perm[0..3]`, so `t4` holds each product `q_i * B[perm[i]][r]` and `x * x`) | **`45`** |
| `j = 3` Phase 4 (`Mu1Clean`, `r2c_val`, `rnew_val`, `Lovasz`) | `40` persistent | `Mu1Clean`: `t0=s0c, t1=g1cs/s1c, t2=s/neg, t3=a/p, t4=res` (`5`); `FPMulSq`/`SubTerm`: `t0=sh, t1=r2c_val, t2=t1v/rnew_val, t3=t1e, t4=mu2/shift` (`5`; `SubTermAligned` overwrites `t2` with `rnew_val`); `Lovasz`: `t0=sh, t1=r2c_val, t2=rnew_val, t3=k_sh, t4=rhs` (`5`; on swap, `t0, t1` carry straight into `state == -2`) | **`45`** |
| Final argmin & output `v[0..k-1]` (`10` GS/state words dead) | `B(16), G(10), perm(4)` (`30`) | `best_i, best_n2, v[0..3]` (`6`) | **`36`** |

Every single line of `GramPermL2` stays strictly within **45 signed 64-bit words = 2,880 bits**.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `49,500` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `2,880` bits (`45 × 64-bit` words)
- **Length multiplier `γ`**: `2 / 1` (exact rational `2`, global integer minimum)
- **Success probability**: `1` (deterministic `≥ 99%`)
