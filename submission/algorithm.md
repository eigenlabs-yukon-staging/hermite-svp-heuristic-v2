# Early-Stopping `Γ = 3` Branchless-Q30 Full-Gram Column-Permuted Single-Word 64-Bit L² Reduction (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 37000, 3136, 3/1)** for `EarlyStopGramPermL2Fast_G3`, a deterministic, pure single-word signed 64-bit integer lattice reduction algorithm achieving **`W = 37,000` worst-case steps** at **Hermite factor `γ = 3`** within **`S = 3,136` bits (`49` signed 64-bit words, zero bit-packing)**. It combines full-Gram column-permuted `L²` reduction (`perm[0..3]` hoisted across `VecSubMul2Norm`/`VecSubMul3Norm`, 3-step branchless `MulQ30Fast`, 5-step `FPMulQ30Sq`, 7-step `RDivS64Fast`, sign-branched `Mu0FromLamFast`/`Mu1CleanFast`) with **zero-extra-space early-stopping potential truncation at `Γ = 3` (`THRESH_SQ = 9`, `G₂⁺ = 10`)**, which simultaneously:

1. **Truncates exact potential floors (`G₂⁺ = 10`):** Whenever any basis column satisfies `‖b_i‖₂² ≤ 9`, the algorithm terminates immediately and returns `b_i` (`‖b_i‖₂ ≤ 3 ≤ 3 · |det B|^{1/k}` since `|det B| ≥ 1`). Throughout the loop, `G_{ii} ≥ 10` together with `G11 ≥ (19/32) G00` forces the tightened floors `r₁* ≥ (11/19) · 10 = 110/19 > 5.7894` and `r₂* ≥ (148/1000) · (110/19) > 0.8568`, raising the exact integer prefix-determinant floors to `d₁ ≥ 10`, `d₂ ≥ f₂ = 58`, and `d₃ ≥ f₃ = 50`.
2. **Unlocks aggressive `δ = (19/32, 13/32, 9/32)` at `γ = 3`:** Raising the `r₂*` floor to `0.8568` keeps worst-case `j = 3` Phase-1 quotient error at **`err(q₂) < 0.0180 < 19/1000` (`|μ₃₂*| ≤ 519/1000`, `e₃ = 270/1000`)**, maintaining `c₃ = 9/32 - 2⁻¹⁶ - 270/1000 > 11/1000` and `G22 / r₂* ≤ 7.66 < 8` (exact `NormFP32Hi` `[2⁵⁰, 2⁵⁷)` compatibility!). A 4-case exact rational proof establishes `‖v‖₂ ≤ 3 · |det B|^{1/k}` on normal exit, while collapsing swap bounds to **`T₁ ≤ 43, T₂ ≤ 51, T₃ ≤ 56`** (`260` outer iterations total, `36,489 ≤ 37,000` worst-case steps!).

It uses **zero** 128-bit integers, **zero** floating-point operations, **zero** widening multiplies, and **zero** hardware `CLZ` instructions, covering cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4`, full-rank `B ∈ ℤ^{k×k}`, `|B_ij| < 2¹⁷`) and therefore also cutoff 2.

---

## 1. Exact Signed 64-Bit Subroutines

All operations use standard two's-complement **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]`, where `>> k` denotes standard two's-complement arithmetic right shift (`x >> k = ⌊x / 2^k⌋`). Compile-time immediates (0 working-space words): `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`, `THRESH_SQ = 9`. Setup, vector kernels, and final output are unrolled/guarded on `k` (zero loop-counter words):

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

Subroutine MulQ30Fast(mu_fp, x) -> s64:        # Branchless floor-shift round(mu_fp*x/2^30), |err|<=0.5, |p|<=2^62; 3 steps
    return (mu_fp * x + Q_HALF) >> 30

Subroutine FPMulQ30Sq(M, er, mu_fp) -> (v, e): # Compute r * mu^2 with Q31 mu2 (mu*mu, +, >>29, M*mu2, er-31); 5 steps
    mu2 <- (mu_fp * mu_fp + Q29_HALF) >> 29
    return (M * mu2, er - 31)

Subroutine SubTermAligned(acc, sh, vt, et) -> s64: # acc - vt * 2^(et + sh); 7 steps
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

Subroutine Mu0FromLamFast(lam, M0, er0) -> s64: # Sign-branched 1-divide Q30 round(lam / r0) for |lam|<=G00/2; <= 9 steps
    if lam == 0: return 0
    if lam > 0:  return ((lam << (30 - er0)) + (M0 >> 1)) // M0
    else:        return -((((-lam) << (30 - er0)) + (M0 >> 1)) // M0)

Subroutine Mu1CleanFast(lam_j0, lam_j1, mu10, M1, er1) -> s64: # Zero-BitLen64 Q30 mu_{j,1} (er1 >= -31); <= 16 steps
    if er1 <= 0: s <- -er1; s0c <- lam_j0 << s; g1cs <- lam_j1 << s
    else:        s0c <- lam_j0 >> er1; g1cs <- lam_j1 >> er1
    s1c <- g1cs - MulQ30Fast(mu10, s0c)
    if s1c == 0: return 0
    if s1c > 0:  return ((s1c << 30) + (M1 >> 1)) // M1
    else:        return -((((-s1c) << 30) + (M1 >> 1)) // M1)

Subroutine RDivS64Fast(num, den) -> s64:       # Exact round(num/den) (tie away from 0: |num-q*den|<=den/2); <= 7 steps
    h <- den >> 1
    if num >= 0: return (num + h) // den
    else:        return -((-num + h) // den)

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

## 2. Main Algorithm

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷`. Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`.

```
Algorithm EarlyStopGramPermL2Fast_G3(B_in, k):
    if k == 1:
        v[0] <- B_in[0][0]; return v

    for c = 0 .. k-1:
        perm[c] <- c
        for r = 0 .. k-1: B[c][r] <- B_in[c][r]

    # Exact symmetric Gram matrix G[i][j] = <B[perm[i]], B[perm[j]]> with immediate early-stop checks (<= 4):
    G00 <- sum_{r=0..k-1} B[0][r]^2
    if G00 <= THRESH_SQ:
        for r = 0 .. k-1: v[r] <- B[0][r]
        return v
    G11 <- sum_{r=0..k-1} B[1][r]^2
    if G11 <= THRESH_SQ:
        for r = 0 .. k-1: v[r] <- B[1][r]
        return v
    G10 <- sum_{r=0..k-1} B[1][r]*B[0][r]
    G22 <- 0; G20 <- 0; G21 <- 0; G33 <- 0; G30 <- 0; G31 <- 0; G32 <- 0
    if k > 2:
        G22 <- sum_{r=0..k-1} B[2][r]^2
        if G22 <= THRESH_SQ:
            for r = 0 .. k-1: v[r] <- B[2][r]
            return v
        G20 <- sum_{r=0..k-1} B[2][r]*B[0][r]; G21 <- sum_{r=0..k-1} B[2][r]*B[1][r]
    if k > 3:
        G33 <- sum_{r=0..3} B[3][r]^2
        if G33 <= THRESH_SQ:
            for r = 0 .. 3: v[r] <- B[3][r]
            return v
        G30 <- sum_{r=0..3} B[3][r]*B[0][r]; G31 <- sum_{r=0..3} B[3][r]*B[1][r]; G32 <- sum_{r=0..3} B[3][r]*B[2][r]

    x <- G00; L <- BitLen64(x); (M0, e0) <- NormFP32FromLen(G00, 0, L)
    M1 <- 0; e1 <- 0; M2 <- 0; e2 <- 0; mu10 <- 0; mu20 <- 0; mu21 <- 0; state <- 1

    while state < k:                                        # Invariant: G00, G11, (G22, G33) >= 10!
        if state == 1 or state == -1:
            if state == 1:
                q <- RDivS64Fast(G10, G00)                  # exact |G10_new| <= G00/2, G11_new <= G11
                if q != 0:
                    c1 <- perm[1]; c0 <- perm[0]
                    for r = 0 .. k-1: B[c1][r] <- B[c1][r] - q * B[c0][r]
                    old_G10 <- G10
                    G10 <- G10 - q * G00
                    G11 <- G11 - q * (old_G10 + G10)
                    if G11 <= THRESH_SQ:
                        for r = 0 .. k-1: v[r] <- B[c1][r]
                        return v
                    if k > 2: G21 <- G21 - q * G20
                    if k > 3: G31 <- G31 - q * G30
            if (G11 << 5) < 19 * G00:                       # Exact Lovasz j=1: delta_1 = 19/32
                swap(perm[0], perm[1]); swap(G00, G11)
                if k > 2: swap(G20, G21)
                if k > 3: swap(G30, G31)
                L <- e0 + 32                                # Amortized monotonic L0 (<= 37 decrements total)
                while (G00 >> (L - 1)) == 0: L <- L - 1
                (M0, e0) <- NormFP32FromLen(G00, 0, L)
                state <- 1
            else:
                if k > 2:
                    mu10 <- Mu0FromLamFast(G10, M0, e0)
                    sh <- CoarseSh56(G11)
                    (t0v, t0e) <- FPMulQ30Sq(M0, e0, mu10)
                    r1_val <- SubTermAligned(G11 << sh, sh, t0v, t0e)
                    (M1, e1) <- NormFP32Hi(r1_val, -sh)
                state <- 2

        elif state == 2 or state == -2:
            if state == 2:
                m1 <- |G20| | |G21|; ne1 <- (CoarseBitLen4(m1) - 33) if m1 > 0 else 0
                if ne1 <= 0: s <- -ne1; s0 <- G20 << s; g1s <- G21 << s
                else:        s0 <- G20 >> ne1; g1s <- G21 >> ne1
                s1 <- g1s - MulQ30Fast(mu10, s0)
                q1 <- DivInt(s1, ne1, M1, e1)
                G20 <- G20 - q1 * G10; G21 <- G21 - q1 * G11
                q0 <- RDivS64Fast(G20, G00)
                G20 <- G20 - q0 * G00; G21 <- G21 - q0 * G10
                c2 <- perm[2]; c1 <- perm[1]; c0 <- perm[0]
                for r = 0 .. k-1:                           # unrolled: r=0 sets G22 <- x*x, r>=1 adds x*x
                    x <- B[c2][r] - q1 * B[c1][r] - q0 * B[c0][r]
                    B[c2][r] <- x; G22 <- (x * x) if r == 0 else (G22 + x * x)
                if G22 <= THRESH_SQ:
                    for r = 0 .. k-1: v[r] <- B[c2][r]
                    return v
                if k > 3: G32 <- G32 - q1 * G31 - q0 * G30
                mu20 <- Mu0FromLamFast(G20, M0, e0)
                mu21 <- Mu1CleanFast(G20, G21, mu10, M1, e1)
                sh <- CoarseSh56(G22)
                (t0v, t0e) <- FPMulQ30Sq(M0, e0, mu20)
                rnew_val <- SubTermAligned(G22 << sh, sh, t0v, t0e)
            if LovaszCmpFast(rnew_val, -sh, M1, e1, 13):    # delta_2 = 13/32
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
            s1 <- g1s - MulQ30Fast(mu10, s0)
            s2 <- g2s - MulQ30Fast(mu20, s0) - MulQ30Fast(mu21, s1)
            q2 <- DivInt(s2, ne2, M2, e2)
            G30 <- G30 - q2 * G20; G31 <- G31 - q2 * G21

            # Phase 2: q1; updates G30, G31 in place
            m1 <- |G30| | |G31|; ne1 <- (CoarseBitLen4(m1) - 33) if m1 > 0 else 0
            if ne1 <= 0: s <- -ne1; s0 <- G30 << s; g1s <- G31 << s
            else:        s0 <- G30 >> ne1; g1s <- G31 >> ne1
            s1 <- g1s - MulQ30Fast(mu10, s0)
            q1 <- DivInt(s1, ne1, M1, e1)
            G30 <- G30 - q1 * G10; G31 <- G31 - q1 * G11

            # Phase 3: exact q0, exact G30, G31, G32 updates, hoisted-index fused VecSubMul3Norm -> G33, early stop
            q0 <- RDivS64Fast(G30, G00)
            G30 <- G30 - q0 * G00; G31 <- G31 - q0 * G10
            G32 <- G32 - q2 * G22 - q1 * G21 - q0 * G20
            c3 <- perm[3]; c2 <- perm[2]; c1 <- perm[1]; c0 <- perm[0]
            for r = 0 .. 3:                                 # unrolled: r=0 sets G33 <- x*x, r>=1 adds x*x
                x <- B[c3][r] - q2 * B[c2][r] - q1 * B[c1][r] - q0 * B[c0][r]
                B[c3][r] <- x; G33 <- (x * x) if r == 0 else (G33 + x * x)
            if G33 <= THRESH_SQ:
                for r = 0 .. 3: v[r] <- B[c3][r]
                return v

            # Phase 4: clean mu30, mu31 into mu20, mu21; r2c_val, rnew_val, Lovasz j=3 (delta_3 = 9/32)
            mu20 <- Mu0FromLamFast(G30, M0, e0)
            mu21 <- Mu1CleanFast(G30, G31, mu10, M1, e1)
            sh <- CoarseSh56(G33)
            (t0v, t0e) <- FPMulQ30Sq(M0, e0, mu20)
            r2c_val <- SubTermAligned(G33 << sh, sh, t0v, t0e)
            (t1v, t1e) <- FPMulQ30Sq(M1, e1, mu21)
            rnew_val <- SubTermAligned(r2c_val, sh, t1v, t1e)
            if LovaszCmpFast(rnew_val, -sh, M2, e2, 9):     # delta_3 = 9/32
                swap(perm[2], perm[3]); swap(G22, G33); swap(G20, G30); swap(G21, G31)
                rnew_val <- r2c_val                          # carry (rnew_val, sh) to state == -2
                state <- -2
            else:
                state <- 4

    # Normal exit: exact diagonal norms G00..G33 already known (zero SelfDot calls):
    best_i <- 0; best_n2 <- G00
    if G11 < best_n2: best_n2 <- G11; best_i <- 1
    if k > 2 and G22 < best_n2: best_n2 <- G22; best_i <- 2
    if k > 3 and G33 < best_n2: best_n2 <- G33; best_i <- 3
    cb <- perm[best_i]
    for r = 0 .. k-1: v[r] <- B[cb][r]
    return v
```

---

## 3. Correctness, Potential Truncation, Error Analysis, Zero-Overflow & Exact `γ = 3` Proof

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`), and every column operation is a unimodular integer shear or swap preserving `L = B_in · ℤ^k` and `|det B| = d ≥ 1`, so any returned column satisfies `v ∈ L \ {0}`.

Let `N_max := 4 · 131,071² = 68,718,428,164 < 2³⁶`, `G₂ := 9`, `G₂⁺ := 10`, and `d_i := det(B_i^T B_i) ∈ ℤ_{≥ 1}`.

### 3.1 Exact Gram invariants, `G₂⁺ = 10` floors & exact truncated swap counts `T₁ ≤ 43, T₂ ≤ 51, T₃ ≤ 56`
- **Exact Gram, `MulQ30Fast` & `RDivS64Fast`:** `G_{ij} = ⟨b_i, b_j⟩` holds identically throughout. `MulQ30Fast(mu_fp, x)` has exact `≤ 1/2`-LSB rounding across all signs for `|p| ≤ 2⁶²` (`p + 2²⁹ ∈ [-2⁶³, 2⁶³ - 1]`). `RDivS64Fast(num, den)` satisfies exact `|num - q · den| ≤ den / 2` for all `den ≥ 10` (and in `j = 1`, `G11^{new} = G11 - q(old_G10 + G10) ≤ G11` identically).
- **Early-stop invariant & tightened floors:** Setup and every shear check `G_{ii} ≤ 9`, so `G_{ii} ≥ 10` throughout the `while` loop. Whenever `(b₀, b₁)` passes `j = 1` (`G11 ≥ (19/32) G00`) with exact `|μ₁₀| ≤ 1/2`:
  - `r₁* = G11 - μ₁₀² G00 ≥ G11 - (1/4)(32/19) G11 = (11/19) G11 ≥ (11/19) · 10 = 110/19 > 5.7894` (and `r₁* ≥ (11/32) r₀*`, `e₁ ≥ -29 > -31`).
  - Passing `j = 2` (`δ₂ = 13/32`) with `|μ₂₁*| ≤ 65/128` gives `r₂* ≥ (13/32 - 2⁻¹⁶ - (65/128)²) r₁* > (148/1000) r₁* ≥ (148/1000)(110/19) > 0.8568`!
- **Exact truncated swap bounds & monotonic `L₀` (`≤ 37` decrements):**
  1. **`T₁ ≤ 43` (`δ₁ = 19/32`) & `decs ≤ 37`:** Post-swap `d₁^{(t)} ≥ 10` and `d₁^{(t)} ≤ ⌊(19 d₁^{(t-1)} - 1)/32⌋`: `d₁^{(43)} ≤ 11 ≥ 10`, **`d₁^{(44)} ≤ 6 ≤ G₂`** ⇒ **`T₁ ≤ 43`**. Since `e₀^{(0)} + 32 ≤ 36`, `BitLen(10) = 4`, and `d₁^{(5)} = 5,070,973,373 ≥ 2³²` while `d₁^{(6)} = 3,010,890,440 < 2³²` (`≤ 5` post-swap rounding carries), total `L`-decrements satisfy **`∑ dec_t ≤ (36 - 4) + 5 = 37`**.
  2. **`T₂ ≤ 51` (`δ₂ = 13/32`):** Before swap `T₂`, `d₂ = G00 · r₁* ≥ f₂ := ⌈(11/19) · 100⌉ = 58`. Contracting via `⌊(26,625 d₂ - 1)/65,536⌋` from `N_max²`: `d₂^{(50)} ≤ 130 ≥ 58`, **`d₂^{(51)} ≤ 52 < 58`** ⇒ **`T₂ ≤ 51`**.
  3. **`T₃ ≤ 56` (`δ₃ = 9/32`):** Before swap `T₃`, `d₃ = G00 · r₁* · r₂* ≥ f₃ := ⌈(11/19)² (148/1000) · 1000⌉ = 50`. Contracting via `⌊(18,433 d₃ - 1)/65,536⌋` from `N_max³`: `d₃^{(55)} ≤ 162 ≥ 50`, **`d₃^{(56)} ≤ 45 < 50`** ⇒ **`T₃ ≤ 56`**.

### 3.2 Exact numerical invariants, tightened `|μ₃₂*| ≤ 519/1000`, `NormFP32Hi` & zero signed 64-bit overflow
- **`NormFP32Hi` `[2⁵⁰, 2⁵⁷)`:** `1 → 2` has `r₁*/G11 ≥ 11/19 ⇒ r1_val ≥ 4.63 · 2⁵⁰`; `2 → 3` has `G22/r₂* ≤ 1 + (65/128)²/0.148 + 0.25/(0.34375·0.148) = 7.6564 < 8 ⇒ r2_val ≥ 1.044 · 2⁵⁰`, both strictly inside `[2⁵⁰, 2⁵⁷)`.
- **Level errors (with `r₂* ≥ 0.8568` and exact Q31 `FPMulQ30Sq`):**
  1. `j = 1` (exact): `|μ₁₀*| ≤ 1/2`, `eps_r1 ≤ 2.78 × 10⁻⁹` (general), `2.27 × 10⁻⁹` (`d₁ < 2³²`).
  2. `j = 2`: `err(q₁) ≤ 0.00081 < 1/128 ⇒ |μ₂₁*| ≤ 65/128`, exact `|μ₂₀*| ≤ 1/2`, `eps_mu21 < 3.66 × 10⁻⁹` (general, accounting for floor shift with `μ₁₀ < 0` when `e₁ > 0`) and `2.53 × 10⁻⁹` (`r₂* < 2¹² ⇒ e₁ ≤ -16 < 0, eps_r0 = 0`), `r₂* > (148/1000) r₁*`, `d₂^{new} < (13/32 + 2⁻¹⁶) d₂` (Lovász error `< 3.7 × 10⁻⁹ ≪ 2⁻¹⁶`), `eps_r2 < 4.89 × 10⁻⁸` (general), `3.69 × 10⁻⁸` (`r₂* < 2¹²`).
  3. **`j = 3` (`q₂`-first, unlocked `|μ₃₂*| ≤ 519/1000`):** Globally `G00, G11, r₂* ≤ N_max`, and any `b₂` swapped into `b₃` satisfies `G22 = r₂* + (μ₂₁*)² r₁* + (μ₂₀*)² r₀* ≤ (1 + (65/128)² + 1/4) N_max = 1.5079 N_max < 1.51 N_max` (while a `b₃'` swapped into `b₂` fails Lovász `j = 3`, so `G22 < 0.79 N_max`). Hence at entry to `j = 3`, `G33 < 1.51 N_max`, `G00 ≤ 19.66 r₂*`, `G11 ≤ 11.68 r₂*`, `G22 ≤ 7.66 r₂*`, so `max(|G30|, |G31|, |G32|) ≤ 5.448 √(N_max r₂*)`.
     - **Case A (`0.8568 ≤ r₂* < 2¹²`):** `r₀* < 80,520 ≪ 2³²` (`eps_r0 = 0`, `eps_mu0 ≤ 0.5 · 2⁻³⁰`), `max(|G30|, |G31|, |G32|) ≤ 5.448 √(N_max · 2¹²) < 9.15 × 10⁷ ⇒ BitLen(m₂) ≤ 27 ⇒ CoarseBitLen5(m₂) ≤ 28 ≤ 32 ⇒ ne₂ ≤ 0` (**left shift, zero shift truncation error!**) with `2^{ne₂} ≤ max(|G30|, |G31|, |G32|) / 2³⁰`. Thus:
       `err_A(q₂) ≤ (1.254 · 5.448 / 2³⁰ + 1.190 × 10⁻⁸ + 4.531 × 10⁻⁸) √(N_max / 0.8568) = 0.00180 + 0.00337 + 0.01283 = 0.01800 < 19/1000`!
     - **Case B (`r₂* ≥ 2¹²`):** `err_B(q₂) ≤ 0.00046 ≪ 19/1000`.
     - Therefore **`|μ₃₂*| ≤ 519/1000`** (`e₃ = 270/1000 > (519/1000)² = 0.269361`), post-`q₂` `err(q₁) ≤ 0.00128 < 1/128` (`r₁* < 2¹²` vs `≥ 2¹²`; `≤ 0.00301 < 1/128` without splitting) `⇒ |μ₃₁*| ≤ 65/128`, exact `|μ₃₀*| ≤ 1/2`, `d₃^{new} < (9/32 + 2⁻¹⁶) d₃` (Lovász error `< 6.3 × 10⁻⁸ ≪ 2⁻¹⁶`), and **`r₃* ≥ (9/32 - 2⁻¹⁶ - 270/1000) r₂* > (11/1000) r₂*`**!
- **Zero signed 64-bit overflow:** From `r₀* ≥ 10`, `r₁* > 5.789`, `r₂* > 0.8568`, entry `G_{ii} < 1.51 N_max < 2³⁶.⁶`, and post-`j = 3` shear `G33_new = r₃* + (μ₃₂*)² r₂* + (μ₃₁*)² r₁* + (μ₃₀*)² r₀* < 1.78 N_max < 2³⁷` (still safe for `CoarseSh56`): all basis coordinates satisfy `|B[c][r]| ≤ √(1.78 N_max) < 3.50 × 10⁵ < 2¹⁹`; shear quotients satisfy `|q₂| ≤ √(1.51 N_max / 0.8568) + 1 < 3.48 × 10⁵`, `|q₁| ≤ √(4.14 N_max / 5.789) + 1 < 2.22 × 10⁵`, and `|q₀| ≤ √(19.45 N_max / 10) + 1 < 3.66 × 10⁵`, so every vector-update product `q · B[c][r]` has magnitude `< 1.28 × 10¹¹ < 2³⁷ ≪ 2⁶³`; post-`q₂` Gram values satisfy `|G30'| ≤ 3.95 N_max`, `|G31'| ≤ 5.17 N_max < 2³⁹ ≪ 2⁵⁷` (safe for `CoarseBitLen4`) and all `G32`/Gram update sums `< 11 N_max < 2⁴⁰ ≪ 2⁶³`; `|MulQ30Fast|` product `|p| ≤ 2⁶²` (`p + 2²⁹ ∈ [-2⁶³, 2⁶³ - 1]`); `FPMulQ30Sq < 2^{61.06}`; `DivInt` has `|aval| < 2³⁴`, `sh ≤ 22 ≤ 24`; `Mu0FromLamFast` shifts `a << (30 - e₀) < 2⁶¹`; `Mu1CleanFast` has `e₁ ≥ -29`, `a << 30 < 2^{61.03}`; `SubTermAligned < 2^{58}`; and `LovaszCmpFast` is exact across `k_sh ∈ [-35, 22]`. Every intermediate stays strictly inside `[-2⁶³, 2⁶³ - 1]`.

### 3.3 Exact rational proof of `‖v‖₂ ≤ 3 · d^{1/k}` on EVERY exit (`δ = (19/32, 13/32, 9/32)`)
1. **`k = 1`:** `‖v‖₂ = d ≤ 3 d`.
2. **Any early exit (`G_{ii} ≤ 9`):** `‖v‖₂ ≤ 3 ≤ 3 · d^{1/k}` since `d ≥ 1`.
3. **Normal exit (`state == k`, returning shortest column `M = min_i ‖b_i‖₂² = ‖v‖₂²`):** With `x_i = ‖b_i*‖₂² > 0`, `c₁ = 11/32`, `c₂ = 148/1000`, `c₃ = 11/1000`, `e₁ = 1/4`, `e₂ = 258/1000`, and `e₃ = 270/1000`:
   - **`k = 2`:** `d² = x₀ x₁ ≥ (11/32) M² > M²/81 ⇒ ‖v‖₂ ≤ 3 d^{1/2}`.
   - **`k = 3`:** `d² = x₀ x₁ x₂ ≥ (11/32)²(148/1000) M³ = (4,477 / 256,000) M³ > M³/729 ⇒ ‖v‖₂ ≤ 3 d^{1/3}`.
   - **`k = 4`:** Normalize `M = 1`; `x₀ ≥ 1`, `x₁ ≥ max(c₁ x₀, 1 - e₁ x₀)`, `x₂ ≥ max(c₂ x₁, 1 - e₂ x₁ - e₁ x₀)`, `x₃ ≥ max(c₃ x₂, 1 - e₃ x₂ - e₂ x₁ - e₁ x₀)`. On `[1, 32/19]`, concave `x₀(1 - x₀/4)` and `x₀(1 - x₀/4)²` (derivative `(1 - x₀/4)(1 - 3x₀/4)` has a single local max at `4/3`) attain their minima at the endpoints `x₀ = 1` (`3/4` and `9/16`) and `x₀ = 32/19` (`352/361 > 3/4` and `3872/6859 > 9/16`), while on `[32/19, ∞)`, `x₀ x₁ ≥ c₁ x₀²` and `x₀ x₁² ≥ c₁² x₀³` strictly increase; thus **(H1)** `x₀ x₁ ≥ 3/4` and **(H2)** `x₀ x₁² ≥ 9/16` hold globally. Four elementary rational cases prove `d² = x₀ x₁ x₂ x₃ > 1/6,561 = 1/3⁸ ≈ 0.000152416`:
     - **Case 1 (`x₃ ≥ 1/500`):** `d² = (x₀ x₁²)(x₂/x₁) x₃ ≥ (9/16) c₂ (1/500) = 0.0001665 > 1/6,561`.
     - **Case 2a (`x₀ ≥ 11/5`):** `d² ≥ c₁³ c₂² c₃ (11/5)⁴ > 0.0002292 > 1/6,561`.
     - **Case 2b (`x₁ ≥ 3/2`):** `d² ≥ x₀ c₂² c₃ x₁³ ≥ c₂² c₃ (3/2)³ > 0.0008131 > 1/6,561`.
     - **Case 2c (else: `x₀ < 11/5, x₁ < 3/2, x₃ < 1/500`):** `e₁ x₀ + e₂ x₁ + e₃ x₂ > 499/500 ⇒ x₂ > (499/500 - 11/20 - 258·3/2000) / (270/1000) = 0.22592 ⇒ d² ≥ (3/4) c₃ (0.22592)² > 0.0004210 > 1/6,561`.
     - Hence `d² > 1/3⁸` unconditionally ⇒ **`‖v‖₂ ≤ 3 · d^{1/4}`**!

---

## 4. Worst-Case Work Bound: `W = 37,000` Steps

With `T₁ ≤ 43, T₂ ≤ 51, T₃ ≤ 56`, flow conservation yields `44` `j = 1` full, `51` `j = 1` fast, `52` `1 → 2` & `j = 2` full, `56` `j = 2` fast, and `57` `2 → 3` & `j = 3` full (**`260` outer-loop iterations total**). Actual outer-loop dispatch is ≤ `8` steps/iteration; we budget **12 steps/iteration** (`3,120` steps) including `+4` steps/iteration of scalar cushion:

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (`k==1`(1) + `32` copy `B` + `4` `perm` + `4×(SelfDot+early)(60)` + `6×Dot(96)` + `17` init/guards + `1+BitLen64(17)+NormFromLen(10)`) | `238` | `1` | `238` |
| `j = 1` full (`1` + `RDivFast(7)` + `1` + `VSM1(22)` + `6`(alg `G10,G11`) + `2`(early) + `6`(`G21,G31`) + `4`(Lov1)) | `49` | `44` | `2,156` |
| `j = 1` fast (`2` + `4`(Lov1)) | `6` | `51` | `306` |
| `j = 1` swap (`3`(`perm`) + `3`(`G00/11`) + `8`(`G20/21,G30/31`) + `1+3(while)+NormFromLen(10)+1`) | `29` | `43` | `1,247` |
| `j = 1` swap amortized `L` decrements (`4` ops per decrement) | `4` | `37` (total) | `148` |
| `1 → 2` transition (`k>2`(1) + `Mu0Fast(9)` + `CoarseSh56(12)` + `1` + `FPMulSq(5)` + `SubTerm(7)` + `1` + `NormFP32Hi(12)` + `1`) | `49` | `52` | `2,548` |
| `j = 2` full (`1` + `m1+BL4+shift(22)` + `MulQ30Fast+sub+DivInt(17)` + `4+RDivFast(7)+4` + `VSM2N w/ hoisted c0..c2(42)` + `2`(early) + `G32(5)` + `Mu0Fast(9)+Mu1Fast(16)` + `rnew+Lovasz(37)`) | `166` | `52` | `8,632` |
| `j = 2` fast (`1` + `1(-sh)` + `LovaszFast(11)` + `1`) | `14` | `56` | `784` |
| `j = 2` swap (`3`(`perm`) + `6`(`G11/22,G10/20`) + `4`(`G31/32`) + `1`) | `14` | `51` | `714` |
| `2 → 3` transition (`k==4`(1) + `FPMulSq(5)` + `SubTerm(7)` + `1(-sh)` + `NormFP32Hi(12)` + `1`) | `27` | `57` | `1,539` |
| `j = 3` full (`P1 q2(58)` + `P2 q1(43)` + `P3 RDivFast+G32+VSM3N w/ hoisted c0..c3+early(74)` + `P4 Mu0/1Fast+r2c+rnew+Lovasz(74)`) | `249` | `57` | `14,193` |
| `j = 3` swap (`3`(`perm`) + `9`(`G22/33,G20/30,G21/31`) + `2`(cache) + `1`) | `15` | `56` | `840` |
| Final exit & argmin (`1` + `1`(loop exit) + `2`(init) + `11`(3 guarded compares/moves on `G00..G33`) + `1`(`cb`) + `8`(copy `v`)) | `24` | `1` | `24` |
| **Core arithmetic, Gram updates, swaps, checks & memory subtotal** | | | **`33,369`** |
| Outer loop dispatch (≤ 8/iter) + residual scalar load/spill cushion (+4/iter) (`260` iterations × `12` steps) | | | **`3,120`** |
| **Total worst-case work** | | | **`36,489 ≤ 37,000`** |

Thus **`W = 37,000`** holds with `511` steps of additional margin beyond the `3,120`-step overhead (`37,000 ≪ 2⁴⁸`).

---

## 5. Worst-Case Working Space Bound: `S = 3,136` Bits (49 Words)

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words), inner loops are unrolled/guarded on `k` (0 loop-counter words), and `THRESH_SQ = 9` is a compile-time immediate (0 words). Persistent state is `40` words (`B(16) + G(10) + perm(4) + M0,e0,M1,e1,M2,e2,mu10,mu20,mu21,state(10)`) and peak scratch is `9` words (`VSM3N`: `q2, q1, q0, c3, c2, c1, c0, x, tmp`, accumulating directly into dead `G33`), for a strict peak of **`49` signed 64-bit words = `3,136` bits** (`3,136 ≪ 2³²`):

| Execution Site | Live Persistent (`40` words) | Explicit Scratch Words (`≤ 9` words) | Total Words |
| :--- | :---: | :--- | :---: |
| Setup & `j = 1` (`RDivFast`, `VSM1`, `NormFP32FromLen`, `1 → 2`) | `40` persistent | `j = 1` `VSM1`: `q, c1, c0, tmp1, tmp2` (`5`); `1→2`: `sh, t0v, t0e, r1_val, mu2/sh_hi` (`5`) | **`45`** |
| `j = 2` full (`ne1` shift, `s1`, `DivInt`, `VSM2N`, `Lovasz`) | `40` persistent | `VSM2N`: `q1, q0, c2, c1, c0, x, tmp` (`7`, direct into dead `G22`); all other `j=2` sites `≤ 5` | **`47`** |
| `j = 2` fast (`state == -2`) & `2 → 3` | `40` persistent | `Lovasz`: `sh, rnew_val` (carried from `j=3` swap) + `k_sh, rhs` (`4`); `2→3`: `5` | **`45`** |
| `j = 3` Phase 1 (`q2`) & Phase 2 (`q1`) | `40` persistent | P1: `ne2, s/p, s0, g1s/s1, g2s/s2` (`5`); P2: `q2, ne1, s/p, s0, g1s/s1` (`5`) | **`45`** |
| `j = 3` Phase 3 (`RDivFast`, `G32`, `VecSubMul3Norm`) | `40` persistent | `RDivFast`: `q2, q1, q0, h, tmp` (`5`); **`VSM3N` (peak)**: `q2, q1, q0, c3, c2, c1, c0, x, tmp` (`9`, direct into dead `G33`) | **`49`** |
| `j = 3` Phase 4 (`Mu1CleanFast`, `r2c_val`, `rnew_val`, `Lovasz`) | `40` persistent | `sh, r2c_val, t1v/rnew_val, t1e/k_sh, mu2/rhs` (`5`; on swap, `sh, r2c_val` carry into `state == -2`) | **`45`** |
| Any early exit or normal exit (`10` GS/state words dead) | `B(16), G(10), perm(4)` (`30`) | `best_i, best_n2, cb, v[0..3]` (`7`) | **`37`** |

Peak working space is strictly **49 signed 64-bit words = 3,136 bits**.

---

## 6. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `37,000` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `3,136` bits (`49 × 64-bit` words)
- **Length multiplier `γ`**: `3 / 1`
- **Success probability**: `1` (deterministic `≥ 99%`)
