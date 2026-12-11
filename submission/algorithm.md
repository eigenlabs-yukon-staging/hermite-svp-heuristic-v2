# 12-Word (768-Bit) Early-Stopping Zero-Cache Bit-Packed Single-Word 64-Bit L² Reduction (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 50000, 768, 65536/1)** for `EarlyStopNanoSpaceL2_65k`, a deterministic, pure single-word signed 64-bit integer lattice reduction algorithm combining **12-word (768-bit) zero-cache bit-packed `L²` reduction** (`6` persistent words `W[0..5]` + `6` working registers `R[0..5]`) with **early-stopping potential truncation at `Γ = 65,536 = 2¹⁶` (`THRESH_SQ = 2³²`)** under relaxed asymmetric thresholds `δ = (19/32, 3/8, 5/16)`. Whenever any basis column satisfies `‖b_i‖₂² ≤ 2³²`, the algorithm terminates immediately and returns `b_i` (`‖b_i‖₂ ≤ 65,536 ≤ 65,536 · |det B|^{1/k}` since `|det B| ≥ 1`); if the loop runs to completion, `L²` guarantees `‖v‖₂ ≤ 3 · |det B|^{1/k} ≪ 65,536 · |det B|^{1/k}`. Maintaining `‖b_i‖₂² ≥ 2³² + 1` throughout the loop collapses worst-case swap counts to **`T₁ ≤ 5, T₂ ≤ 7, T₃ ≤ 11`** (`44` outer iterations total) and total worst-case work to **`W = 50,000` steps** within **only `S = 768` bits (`12` signed 64-bit words)**. It uses **zero** 128-bit integers, **zero** floating-point operations, **zero** widening multiplies, and **zero** hardware `CLZ` instructions, covering cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4`, full-rank `B ∈ ℤ^{k×k}`, `|B_ij| < 2¹⁷`) and therefore also cutoff 2.

---

## 1. Key Algorithmic Ideas

1. **Zero-cache 12-word (768-bit) architecture: ONLY `6` persistent words (`W[0..5]`) + `6` working registers (`R[0..5]`):**
   - **20-bit basis packing + 58-bit control word `W[5]`:** Every initial or post-reduction coordinate satisfies `|B[c][r]| < 352,442 < 2¹⁹ = 524,288`. Biasing by `BIAS20 = 2¹⁹` packs 3 coordinates (`60 < 63` bits) into each of `W[0..4] < 2⁶⁰` (mask-free lane-2 reads). Word `W[5] < 2⁵⁸` holds `B[3][3] + 2¹⁹` (bits `0..19`), `state + 2` (bits `20..22`), `e₀+64, e₁+64, e₂+64` (bits `23..43`), `ne + 64` (bits `44..50`), and `sh` (bits `51..57`, mask-free `W[5] >> 51`). Disjoint `ne` and `sh` slots allow `MakeM1` to park `sh` without ever clobbering `ne₁` or `ne₂`.
   - **Zero persistent GS cache + on-demand recomputation (`MakeP0`, `MakeM1`, `MakeP1P2`):** Recomputes `(M₀, mu10)`, `(M₁, mu20)`, `(M₂, mu21)` on demand in `R[0..5]` via linear-term accumulation (`term10, term20, term201`) in `j = 3` Phase 1, kill-`p0` `MakeM1` in Phase 2, and `(M₂, mu31)` pairing in Phase 4.
2. **Early-stopping potential truncation at `Γ = 2¹⁶ = 65,536` (`THRESH_SQ = 2³²`) & streamlined scalar ops:**
   - Checking `SelfDot(W, c, k) ≤ 2³²` at Setup and right where `SelfDot` is already computed in `j = 1, 2, 3` adds **0 working-space words** (`2³²` is a compile-time immediate) and guarantees `‖b_i‖₂² ≥ 2³² + 1` on every loop iteration, proving **`T₁ ≤ 5, T₂ ≤ 7, T₃ ≤ 11`** (`44` outer iterations) under `δ = (19/32, 3/8, 5/16)`.
   - Uses 3-step branchless two's-complement floor-shift `MulQ30Fast`, 5-step `FPMulQ30Sq`, sign-branched 3-register `Mu0FromLamFast`/`DivMu1Fast` (`≤ 9` steps), 7-step `RDivS64Fast` (in `j = 2, 3`), and 3-compare `NormFP32Hi8` (`12` steps on `[2⁴⁹, 2⁵⁷)`), bringing total worst-case work to **`49,051 ≤ 50,000` steps** at `768` bits!

---

## 2. Bit-Packed Storage & Signed 64-Bit Subroutines

All operations use standard two's-complement **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (`~` is 64-bit bitwise NOT, so `w & ~mask` on a non-negative packed word `w` keeps bit 63 = `0`; `>> k` denotes standard two's-complement arithmetic right shift `⌊· / 2^k⌋`). Let `BIAS20 = 2¹⁹`, `MASK20 = 2²⁰ - 1`, `BIAS30 = 2³⁰`, `MASK31 = 2³¹ - 1`, `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`, `THRESH_SQ = 2³²`. Setup, vector kernels, and output copies are unrolled/guarded on `k` (zero loop-counter registers):

```
# Lane-exact accessors on W[0..4] (< 2^60), W[5] (< 2^58), and temporary 62-bit packed register pairs p (< 2^62):
# GetB(W, c, r) with idx = 4c + r, w = floor(idx/3), lane = idx % 3:
#   lane == 0: (W[w] & MASK20) - BIAS20                            (3 steps)
#   lane == 1: ((W[w] >> 20) & MASK20) - BIAS20                    (4 steps)
#   lane == 2 (w <= 4, W[w] < 2^60): (W[w] >> 40) - BIAS20         (3 steps; mask-free)
#   => per-column read: Col 0,2,3 = 13 steps; Col 1 = 14 steps (max 14 steps/col, 0 extra regs).
# SetB(W, c, r, val):
#   lane == 0: W[w] <- (W[w] & ~MASK20) | (val + BIAS20)           (5 steps)
#   lane in {1,2}: W[w] <- (W[w] & ~(MASK20<<sh)) | ((val+BIAS20)<<sh) (6 steps)
#   => per-column write: Col 0,3 = 22 steps; Col 1,2 = 23 steps (max 23 steps/col).
GetState(W)      := ((W[5] >> 20) & 7) - 2                                              # 4 steps
SetState(W, st)  := W[5] <- (W[5] & ~(7 << 20)) | ((st + 2) << 20)                     # 6 steps
GetExp(W, i)     := ((W[5] >> (23 + 7*i)) & 127) - 64                                   # 4 steps (i in {0,1,2})
SetExp(W, i, e)  := W[5] <- (W[5] & ~(127 << (23+7*i))) | ((e + 64) << (23+7*i))       # 6 steps
GetNe(W)         := ((W[5] >> 44) & 127) - 64                                           # 4 steps (bits 44..50)
SetNe(W, ne)     := W[5] <- (W[5] & ~(127 << 44)) | ((ne + 64) << 44)                  # 6 steps
GetSh(W)         := W[5] >> 51                                                          # 3 steps (bits 51..57, W[5]<2^58)
SetSh(W, sh)     := W[5] <- (W[5] & ~(127 << 51)) | (sh << 51)                         # 6 steps (sh in [17,53])
UnpackM(p)       := (p & MASK31) + 2^31                                                 # 2 steps
UnpackHi(p)      := (p >> 31) - BIAS30                                                  # 2 steps
SetM(p, M)       := (p & ~MASK31) | (M - 2^31)                                          # 3 steps
SetHi(p, v)      := (p & MASK31) | ((v + BIAS30) << 31)                                 # 4 steps
ShiftNe(val, ne) := (val << (-ne)) if ne <= 0 else (val >> ne)                          # 4 steps

# Unrolled packed vector kernels (worst case k = 4):
Subroutine Dot(W, c1, c2, k) -> s64:           # <= 14 + 14 + 4 muls + 3 adds = 35 steps (3 regs: acc, x, y)
    acc <- 0
    for r = 0 .. k-1: acc <- acc + GetB(W, c1, r) * GetB(W, c2, r)
    return acc

Subroutine SelfDot(W, c1, k) -> s64:           # <= 14 + 4 muls + 3 adds = 21 steps (2 regs: acc, x)
    acc <- 0
    for r = 0 .. k-1: x <- GetB(W, c1, r); acc <- acc + x * x
    return acc

Subroutine SwapCols(W, c1, c2, k):             # <= 2*14 + 2*23 = 74 steps (3 regs: a, b, tmp)
    for r = 0 .. k-1:
        a <- GetB(W, c1, r); b <- GetB(W, c2, r)
        SetB(W, c1, r, b); SetB(W, c2, r, a)

Subroutine VecSubMul1(W, dst, src, q, k):      # <= 2*14 + 8 + 23 = 59 steps (3 regs: q, x, y)
    for r = 0 .. k-1: SetB(W, dst, r, GetB(W, dst, r) - q * GetB(W, src, r))

Subroutine VecSubMul2(W, dst, c1, q1, c0, q0, k):        # <= 3*14 + 16 + 23 = 81 steps (4 regs: q1, q0, x, y)
    for r = 0 .. k-1:
        x <- GetB(W, dst, r) - q1 * GetB(W, c1, r) - q0 * GetB(W, c0, r)
        SetB(W, dst, r, x)

Subroutine VecSubMul3(W, q2, q1, q0):                    # k=4; 4*14 + 24 + 22(Col 3) = 102 steps (5 regs: q2, q1, q0, x, y)
    for r = 0 .. 3:
        x <- GetB(W, 3, r) - q2 * GetB(W, 2, r) - q1 * GetB(W, 1, r) - q0 * GetB(W, 0, r)
        SetB(W, 3, r, x)

# Scalar single-word signed 64-bit arithmetic subroutines:
Subroutine BitLen64(x) -> s64:                 # Exact bit length of 1 <= x < 2^37 (<=5 taken branches); <= 17 steps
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

Subroutine MulQ30Fast(mu_fp, x) -> s64:        # Branchless floor-shift round(mu_fp*x/2^30), |err|<=0.5, 1 reg; 3 steps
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

Subroutine DivInt(aval, ne, M, er) -> s64:     # In-place 4-reg single-divide round(aval*2^ne / (M*2^er)); 13 steps
    if aval == 0: return 0
    sh <- ne - er
    if sh <= -4: return 0
    neg <- (aval < 0); if neg: aval <- -aval
    if sh >= 0: aval <- ((aval << sh) + (M >> 1)) // M
    else:       M <- M << (-sh); aval <- (aval + (M >> 1)) // M
    return (-aval if neg else aval)

Subroutine Mu0FromLamFast(lam, M0, er0) -> s64: # Sign-branched 3-reg Q30 round(lam / r0); <= 9 steps
    if lam == 0: return 0
    if lam > 0:  return ((lam << (30 - er0)) + (M0 >> 1)) // M0
    else:        return -((((-lam) << (30 - er0)) + (M0 >> 1)) // M0)

Subroutine DivMu1Fast(s1c, M1) -> s64:         # Sign-branched 3-reg final divide of Q30 mu_{j,1}; <= 9 steps
    if s1c == 0: return 0
    if s1c > 0:  return ((s1c << 30) + (M1 >> 1)) // M1
    else:        return -((((-s1c) << 30) + (M1 >> 1)) // M1)

Subroutine RDivS64(num, den) -> s64:           # Exact round(num/den) with tie-to-0 fast skip for j=1; 10 steps
    anum <- |num|
    if (anum << 1) <= den: return 0
    q <- ((anum << 1) + den) // (den << 1)
    return (-q if num < 0 else q)

Subroutine RDivS64Fast(num, den) -> s64:       # Exact round(num/den) (|num-q*den|<=den/2) for j=2,3 (4 regs); <= 7 steps
    if num >= 0: return ((num << 1) + den) // (den << 1)
    else:        return -((((-num) << 1) + den) // (den << 1))

Subroutine LovaszCmpFast(rnew_val, rnew_e, M_prev, e_prev, d_num) -> bool: # Exact 32*rnew < d_num*r_prev; 11 steps
    if rnew_val <= 0: return True
    k_sh <- e_prev - rnew_e - 5
    if k_sh >= 23:  return True
    if k_sh <= -36: return False
    rhs <- d_num * M_prev
    if k_sh >= 0:   return rnew_val < (rhs << k_sh)
    else:           return rnew_val <= ((rhs - 1) >> (-k_sh))

# On-demand GS recomputation helpers (inlined; every register explicitly bounded):
Subroutine MakeP0(W, k) -> p0:                 # Uses 4 regs {dst, t1, t2, t3}; sets W[5].e0; 109 steps
    d1 <- SelfDot(W, 0, k); L <- BitLen64(d1); (M0, e0) <- NormFP32FromLen(d1, 0, L)
    SetExp(W, 0, e0)
    mu10 <- Mu0FromLamFast(Dot(W, 1, 0, k), M0, GetExp(W, 0))
    return SetHi(SetM(0, M0), mu10)

Subroutine MakeM1(W, p0, k) -> M1:             # Uses 5 regs (or 4 regs when p0 dies after t0v); sets W[5].sh, W[5].e1; 88 steps
    g11 <- SelfDot(W, 1, k); SetSh(W, CoarseSh56(g11))
    (t0v, t0e) <- FPMulQ30Sq(UnpackM(p0), GetExp(W, 0), UnpackHi(p0))
    r1_val <- SubTermAligned(g11 << GetSh(W), GetSh(W), t0v, t0e)
    (M1, e1) <- NormFP32Hi8(r1_val, -GetSh(W)); SetExp(W, 1, e1)
    return M1

Subroutine MakeP1P2(W) -> (p1, p2):            # k=4; uses all 6 regs R[0..5]; sets e0, e1, e2, sh in W[5]; 440 steps
    R[2] <- MakeP0(W, 4)                                # R[2] = p0 = (M0, mu10)
    R[0] <- MakeM1(W, R[2], 4)                          # R[0] = M1
    R[3] <- Dot(W, 2, 0, 4)                             # R[3] = lam20 (uses R[3..5])
    R[0] <- SetHi(SetM(0, R[0]), Mu0FromLamFast(R[3], UnpackM(R[2]), GetExp(W, 0))) # R[0] = (M1, mu20)
    R[3] <- MulQ30Fast(UnpackHi(R[2]), ShiftNe(R[3], GetExp(W, 1)))                 # R[3] = term10
    R[1] <- Dot(W, 2, 1, 4)                             # uses R[1,4,5] (R[0],R[2],R[3] untouched!)
    R[1] <- ShiftNe(R[1], GetExp(W, 1)) - R[3]          # R[1] = s1c; R[3] dead!
    R[1] <- SetHi(0, DivMu1Fast(R[1], UnpackM(R[0])))   # R[1] = (0, mu21)
    R[3] <- SelfDot(W, 2, 4); SetSh(W, CoarseSh56(R[3]))
    (R[4], R[5]) <- FPMulQ30Sq(UnpackM(R[2]), GetExp(W, 0), UnpackHi(R[0]))         # R[2]=p0 dies here
    R[3] <- SubTermAligned(R[3] << GetSh(W), GetSh(W), R[4], R[5])
    (R[4], R[5]) <- FPMulQ30Sq(UnpackM(R[0]), GetExp(W, 1), UnpackHi(R[1]))
    R[3] <- SubTermAligned(R[3], GetSh(W), R[4], R[5])
    (M2, e2) <- NormFP32Hi8(R[3], -GetSh(W)); SetExp(W, 2, e2)
    R[1] <- SetM(R[1], M2)                              # R[0] = (M1, mu20), R[1] = (M2, mu21)
    return (R[0], R[1])
```

---

## 3. Main Algorithm

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷`. Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`. All live temporaries map explicitly to `R[0..5]` alongside `W[0..5]` (`12` words total):

```
Algorithm EarlyStopNanoSpaceL2_65k(B_in, k):
    if k == 1:
        v[0] <- B_in[0][0]; return v

    W[0..5] <- 0
    for c = 0 .. k-1:
        for r = 0 .. k-1: SetB(W, c, r, B_in[c][r])
    for c = 0 .. k-1:
        if SelfDot(W, c, k) <= THRESH_SQ:
            for r = 0 .. k-1: v[r] <- GetB(W, c, r)
            return v
    SetState(W, 1)

    while GetState(W) < k:                                                  # Invariant: all k columns have SelfDot >= 2^32+1
        R[0] <- GetState(W)
        if R[0] == 1 or R[0] == -1:
            R[1] <- SelfDot(W, 0, k)                                        # d1 in R[1]
            if R[0] == 1:
                R[2] <- RDivS64(Dot(W, 1, 0, k), R[1])                      # q in R[2]
                if R[2] != 0: VecSubMul1(W, 1, 0, R[2], k)
            R[2] <- SelfDot(W, 1, k)                                        # g11 in R[2]
            if R[2] <= THRESH_SQ:
                for r = 0 .. k-1: v[r] <- GetB(W, 1, r)
                return v
            if (R[2] << 5) < 19 * R[1]:                                     # Exact Lovasz j=1: delta_1 = 19/32
                SwapCols(W, 0, 1, k); SetState(W, 1)
            else:
                SetState(W, 2)

        elif R[0] == 2 or R[0] == -2:
            if R[0] == 2:
                R[0] <- MakeP0(W, k); R[1] <- MakeM1(W, R[0], k)            # R[0]=p0, R[1]=M1
                R[2] <- Dot(W, 2, 0, k); R[3] <- Dot(W, 2, 1, k)            # R[2]=g0, R[3]=g1 (uses R[2..5])
                R[4] <- |R[2]| | |R[3]|
                SetNe(W, (CoarseBitLen4(R[4]) - 33) if R[4] > 0 else 0)     # ne1 in W[5] bits 44..50
                R[4] <- ShiftNe(R[2], GetNe(W))                             # s0 in R[4]
                R[3] <- ShiftNe(R[3], GetNe(W)) - MulQ30Fast(UnpackHi(R[0]), R[4]) # s1 in R[3]; R[0], R[4] dead!
                R[3] <- DivInt(R[3], GetNe(W), R[1], GetExp(W, 1))          # q1 in R[3]; R[1] dead!
                R[2] <- R[2] - R[3] * Dot(W, 1, 0, k)                       # g0 updated (Dot uses R[4,5,0])
                R[2] <- RDivS64Fast(R[2], SelfDot(W, 0, k))                 # q0 in R[2]
                VecSubMul2(W, 2, 1, R[3], 0, R[2], k)                       # uses R[2..5]
            # For both st == 2 and st == -2 (all R[0..5] free):
            R[0] <- MakeP0(W, k); R[1] <- MakeM1(W, R[0], k)                # R[0]=p0, R[1]=M1
            R[2] <- Mu0FromLamFast(Dot(W, 2, 0, k), UnpackM(R[0]), GetExp(W, 0)) # mu20 in R[2]
            R[3] <- SelfDot(W, 2, k)                                        # g22 in R[3]
            if R[3] <= THRESH_SQ:
                for r = 0 .. k-1: v[r] <- GetB(W, 2, r)
                return v
            SetSh(W, CoarseSh56(R[3]))                                      # sh in W[5] bits 51..57
            (R[4], R[5]) <- FPMulQ30Sq(UnpackM(R[0]), GetExp(W, 0), R[2])   # R[0], R[2] dead!
            R[3] <- SubTermAligned(R[3] << GetSh(W), GetSh(W), R[4], R[5])  # rnew_val in R[3]
            if LovaszCmpFast(R[3], -GetSh(W), R[1], GetExp(W, 1), 12):      # delta_2 = 12/32 = 3/8
                SwapCols(W, 1, 2, k); SetState(W, -1)
            else:
                SetState(W, 3)

        else:                                                               # st == 3 (k == 4)
            # Phase 0: compute R[0]=p1=(M1,mu20), R[1]=p2=(M2,mu21)
            (R[0], R[1]) <- MakeP1P2(W)

            # Phase 1: compute q2 into R[0] (R[0]=p1, R[1]=p2 live; R[2..5] free)
            R[2] <- |Dot(W, 3, 0, 4)|; R[2] <- R[2] | |Dot(W, 3, 1, 4)|; R[2] <- R[2] | |Dot(W, 3, 2, 4)|
            SetNe(W, (CoarseBitLen5(R[2]) - 32) if R[2] > 0 else 0)         # ne2 in W[5] bits 44..50
            R[2] <- MakeP0(W, 4)                                            # R[2]=p0 (uses R[2..5])
            R[3] <- ShiftNe(Dot(W, 3, 0, 4), GetNe(W))                      # R[3]=s0 (uses R[3..5])
            R[2] <- MulQ30Fast(UnpackHi(R[2]), R[3])                        # R[2]=term10 (p0 dead!)
            R[4] <- MulQ30Fast(UnpackHi(R[0]), R[3])                        # R[4]=term20 (s0 & R[0]=p1 BOTH dead!)
            R[0] <- ShiftNe(Dot(W, 3, 1, 4), GetNe(W)) - R[2]               # R[0]=s1 (uses R[0,3,5]; R[2] dead!)
            R[4] <- R[4] + MulQ30Fast(UnpackHi(R[1]), R[0])                 # R[4]=term20+term21 (R[0] & p2.hi dead!)
            R[0] <- ShiftNe(Dot(W, 3, 2, 4), GetNe(W)) - R[4]               # R[0]=s2 (uses R[0,2,3]; R[4] dead!)
            R[0] <- DivInt(R[0], GetNe(W), UnpackM(R[1]), GetExp(W, 2))     # R[0]=q2 (ONLY R[0] live!)

            # Phase 2: compute q1 into R[1] using CoarseBitLen5 (ONLY R[0]=q2 live; R[1..5] free)
            R[1] <- Dot(W, 3, 0, 4); R[2] <- Dot(W, 2, 0, 4); R[1] <- |R[1] - R[0] * R[2]|
            R[2] <- Dot(W, 3, 1, 4); R[3] <- Dot(W, 2, 1, 4); R[1] <- R[1] | |R[2] - R[0] * R[3]|
            SetNe(W, (CoarseBitLen5(R[1]) - 33) if R[1] > 0 else 0)         # ne1 in W[5] bits 44..50
            R[1] <- MakeP0(W, 4)                                            # R[1]=p0 (uses R[1..4])
            R[2] <- Dot(W, 3, 0, 4); R[3] <- Dot(W, 2, 0, 4)                # uses R[2..5]
            R[1] <- MulQ30Fast(UnpackHi(R[1]), ShiftNe(R[2] - R[0] * R[3], GetNe(W))) # R[1]=term10
            R[2] <- Dot(W, 3, 1, 4); R[3] <- Dot(W, 2, 1, 4)                # uses R[2..5]
            R[1] <- ShiftNe(R[2] - R[0] * R[3], GetNe(W)) - R[1]            # R[1]=s1 (R[0]=q2, R[1]=s1 live!)
            R[3] <- MakeP0(W, 4)                                            # R[3]=p0 (uses R[2..5])
            R[2] <- MakeM1(W, R[3], 4)                                      # R[2]=M1 (kills R[3]; W[5].sh disjoint from W[5].ne!)
            R[1] <- DivInt(R[1], GetNe(W), R[2], GetExp(W, 1))              # R[1]=q1 (uses R[1..5]; R[0]=q2 untouched!)

            # Phase 3: exact q0 -> R[2] and fused VecSubMul3 (ONLY R[0]=q2, R[1]=q1 live; R[2..5] free)
            R[2] <- Dot(W, 3, 0, 4)                                         # uses R[2..4]
            R[3] <- Dot(W, 2, 0, 4); R[2] <- R[2] - R[0] * R[3]             # uses R[3..5]
            R[3] <- Dot(W, 1, 0, 4); R[2] <- R[2] - R[1] * R[3]             # uses R[3..5]
            R[2] <- RDivS64Fast(R[2], SelfDot(W, 0, 4))                     # R[2]=q0 (uses R[2..5])
            VecSubMul3(W, R[0], R[1], R[2])                                 # uses R[0..4] (all R[0..5] dead after!)

            # Phase 4: Lovasz j=3 with early-stop check on g33 <= 2^32 (all R[0..5] free)
            # Step 4a: compute M2 (and e2 in W[5]) into R[0].lo
            (R[0], R[1]) <- MakeP1P2(W); R[0] <- SetM(0, UnpackM(R[1]))     # R[0]=(M2, 0); R[1..5] free!
            # Step 4b: compute mu31 into R[0].hi (R[0]=(M2, mu31))
            R[1] <- MakeP0(W, 4); R[2] <- MakeM1(W, R[1], 4)                # R[1]=p0, R[2]=M1
            R[3] <- Dot(W, 3, 0, 4)                                         # uses R[3..5]
            R[3] <- MulQ30Fast(UnpackHi(R[1]), ShiftNe(R[3], GetExp(W, 1))) # R[3]=term10 (R[1]=p0 dead!)
            R[1] <- Dot(W, 3, 1, 4)                                         # uses R[1,4,5]
            R[1] <- ShiftNe(R[1], GetExp(W, 1)) - R[3]                      # R[1]=s1c (R[3] dead!)
            R[0] <- SetHi(R[0], DivMu1Fast(R[1], R[2]))                     # R[0]=(M2, mu31); R[1..5] free!
            # Step 4c: compute mu30, check g33 <= 2^32, compute rnew_val and run LovaszCmpFast
            R[1] <- MakeP0(W, 4); R[2] <- MakeM1(W, R[1], 4)                # R[1]=p0, R[2]=M1
            R[3] <- Dot(W, 3, 0, 4)                                         # uses R[3..5]
            R[2] <- SetHi(SetM(0, R[2]), Mu0FromLamFast(R[3], UnpackM(R[1]), GetExp(W, 0))) # 3-reg Mu0 -> R[2]=(M1, mu30)
            R[3] <- SelfDot(W, 3, 4)                                        # R[3]=g33
            if R[3] <= THRESH_SQ:
                for r = 0 .. 3: v[r] <- GetB(W, 3, r)
                return v
            SetSh(W, CoarseSh56(R[3]))                                      # sh in W[5] bits 51..57
            (R[4], R[5]) <- FPMulQ30Sq(UnpackM(R[1]), GetExp(W, 0), UnpackHi(R[2])) # R[1]=p0 dead!
            R[3] <- SubTermAligned(R[3] << GetSh(W), GetSh(W), R[4], R[5])
            (R[4], R[5]) <- FPMulQ30Sq(UnpackM(R[2]), GetExp(W, 1), UnpackHi(R[0])) # R[2] dead!
            R[3] <- SubTermAligned(R[3], GetSh(W), R[4], R[5])              # R[3]=rnew_val
            if LovaszCmpFast(R[3], -GetSh(W), UnpackM(R[0]), GetExp(W, 2), 10): # delta_3 = 10/32 = 5/16
                SwapCols(W, 2, 3, 4); SetState(W, -2)
            else:
                SetState(W, 4)

    # Normal exit (all R[0..5] free): argmin uses 6 + 4 = 10 words, then 4-way branch writes v[0..k-1] (11 words):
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

### 4.1 20-bit/58-bit/62-bit packing safety and exact truncated swap counts `T₁ ≤ 5, T₂ ≤ 7, T₃ ≤ 11`
Let `M₂ := 4 · 131,071² = 68,718,428,164 < 2³⁶`, `d_i = det(B_i^T B_i) ∈ ℤ_{≥ 1}`, and `G₂⁺ := 2³² + 1 = 4,294,967,297`.
- **Packing safety:** `r_i* ≤ M₂ < 2³⁶` throughout. `SetB` is called only on initial input (`< 2¹⁷`) or post-reduction columns (`|B[3][r]| < 352,442 < 2¹⁹ = 524,288`), so `W[0..4] < 2⁶⁰`. In `W[5]`, bits `0..19` (`B[3][3]+2¹⁹`), `20..22` (`state+2 ∈ [0, 6]`), `23..43` (`e_i+64 ∈ [60, 68]`), `44..50` (`ne+64 ∈ [33, 73] ⊂ [0, 127]`), and `51..57` (`sh ∈ [17, 53]`) are strictly disjoint and total `58 < 63` bits (`W[5] < 2⁵⁸ ≪ 2⁶³`, justifying mask-free `W[5] >> 51`). Temporary pairs `R[0..2]` satisfy `M_i - 2³¹ ∈ [0, 2³¹ - 1]` and `|mu| < 2²⁹.⁰³ < 2³⁰ ⇒ p < 2⁶²`.
- **Early-stop invariant & exact swap bounds (`T₁ ≤ 5, T₂ ≤ 7, T₃ ≤ 11`):** Setup checks `SelfDot(c) ≤ 2³²` for all `c < k`, every shear checks `g11 ≤ 2³²`, `g22 ≤ 2³²`, `g33 ≤ 2³²` before any Lovász test or swap, and swaps only permute columns; hence every column satisfies `‖b_i‖₂² ≥ G₂⁺` throughout the `while` loop.
  1. **`T₁ ≤ 5`:** Post-swap `d₁^{(t)} ≥ G₂⁺` and `d₁^{(t)} ≤ ⌊(19 d₁^{(t-1)} - 1)/32⌋`: `d₁^{(5)} ≤ 5,070,973,373 ≥ G₂⁺`, **`d₁^{(6)} ≤ 3,010,890,440 < G₂⁺`** ⇒ **`T₁ ≤ 5`**.
  2. **`T₂ ≤ 7`:** Before swap `T₂`, `(b₀, b₁)` passed `j = 1` with `‖b₀‖₂² ≥ G₂⁺`, so `d₂^{(T₂-1)} ≥ f₂ := ⌈11 (G₂⁺)²/32⌉ = 6,341,068,278,290,448,385`. Contracting via `⌊(24577 d₂ - 1)/65536⌋` from `M₂²` gives `d₂^{(6)} ≤ 13,135,302,150,230,301,515 ≥ f₂` and **`d₂^{(7)} ≤ 4,925,938,735,141,145,634 < f₂`** ⇒ **`T₂ ≤ 7`**.
  3. **`T₃ ≤ 11`:** Before swap `T₃`, `(b₀, b₁, b₂)` passed `j = 1, 2` with `‖b₀‖₂² ≥ G₂⁺`, so `d₃^{(T₃-1)} ≥ f₃ := ⌈121 · 117 · (G₂⁺)³/1,024,000⌉ = 1,095,344,821,775,285,053,758,526,981`. Contracting via `⌊(20481 d₃ - 1)/65536⌋` from `M₂³` gives `d₃^{(10)} ≤ 2,883,579,442,362,370,469,563,066,757 ≥ f₃` and **`d₃^{(11)} ≤ 901,162,575,668,696,740,526,140,903 < f₃`** ⇒ **`T₃ ≤ 11`**.

### 4.2 Exact numerical invariants, `NormFP32Hi8`, and zero-overflow proof
Throughout the loop `r₀* ≥ G₂⁺ > 2³²`, `r₁* ≥ (11/32) r₀* > 2³⁰` (`e₁ ≥ -1`), and `r₂* ≥ (117/1000) r₁* > 2²⁷ ≫ 2¹²`. `MulQ30Fast` gives exact `≤ 1/2`-LSB rounding for all signs (`|p| ≤ 2⁶² ⇒ p + 2²⁹ ∈ [-2⁶² + 2²⁹, 2⁶² + 2²⁹] ⊂ [-2⁶³, 2⁶³ - 1]`), and `RDivS64Fast` gives exact `|num - q · den| ≤ den / 2`.
- **`NormFP32Hi8` `[2⁴⁹, 2⁵⁷)`:** `1 → 2` has `r1_val ≥ 9.26·2⁴⁹`; `2 → 3` has `r2_val ≥ 1.69·2⁴⁹`, both `< 2⁵⁷`.
- **Level errors:** Conservatively (already holding for `r₂* ≥ 2¹²`; under `r₂* > 2²⁷`, actual `err(q₂), err(q₁) < 10⁻⁴`): `j = 1` exact (`|μ_{1,0}*| ≤ 1/2`, `eps_r1 ≤ 2.78 × 10⁻⁹`); `j = 2` gives `err(q₁) ≤ 0.00327 < 1/128 ⇒ |μ_{2,1}*| ≤ 65/128`, `|μ_{2,0}*| ≤ 1/2`, `r₂* > (117/1000) r₁*`, `d₂^{new} < (3/8 + 2⁻¹⁶) d₂`, `eps_r2 < 6.18 × 10⁻⁸`; `j = 3` (`r₂* > 2²⁷`) gives `err(q₂) ≤ 0.00048 ≪ 47/1000 ⇒ |μ_{3,2}*| ≤ 547/1000`, post-`q₂` `err(q₁) ≤ 0.00512 < 1/128 ⇒ |μ_{3,1}*| ≤ 65/128`, exact `|μ_{3,0}*| ≤ 1/2`, `d₃^{new} < (5/16 + 2⁻¹⁶) d₃`, and `r₃* > (13/1000) r₂*`. Even when `VecSubMul2`/`VecSubMul3` produces `g_{jj} ≤ 2³²`, Steps 4a/4b and `Mu0FromLamFast` before the `g_{jj} ≤ 2³²` check read untouched `(B[0], B[1], B[2])` with `r₀* > 2³², r₁* > 2³⁰, r₂* > 2²⁷` and remain 100% overflow-free.
- **Zero signed 64-bit overflow:** Under `r₀* > 2³², r₁* > 2³⁰, r₂* > 2²⁷`, `|q₂| ≤ 25, |q₁| ≤ 15, |q₀| ≤ 20 < 32 = 2⁵`, `|term20 + term21| < 2³³`, `|x| < 2²⁴`, `FPMulQ30Sq < 2⁶¹.¹⁶`, `DivInt sh ≤ 11 ≤ 24`, `Mu0FromLamFast` (`30 - e₀ ∈ {26..29}`), `DivMu1Fast` (`e₁ ≥ -1`), `SubTermAligned < 2⁵⁸.¹`, and `LovaszCmpFast` exact on `k_sh ∈ [-35, 22]`.

### 4.3 Rigorous exact rational proof of `‖v‖₂ ≤ 65,536 · d^{1/k}` on EVERY exit
1. **`k = 1`:** `v = [B_in[0][0]]` has `‖v‖₂ = d ≤ 65,536 · d`.
2. **Any early exit (`SelfDot ≤ 2³²` at Setup or after `j ∈ {1, 2, 3}`):** `‖v‖₂ ≤ 2¹⁶ = 65,536 ≤ 65,536 · d^{1/k}` (since `d ≥ 1`).
3. **Normal exit (`state == k`):** With `c₁ = 11/32, c₂ = 117/1000, c₃ = 13/1000, e₁ = 1/4, e₂ = 258/1000, e₃ = 300/1000`, and `M = min_i ‖b_i‖₂² = ‖v‖₂²`:
   - `k = 2`: `d² ≥ (11/32) M² > M²/81 ⇒ ‖v‖₂ ≤ 3 d^{1/2} < 65,536 d^{1/2}`.
   - `k = 3`: `d² ≥ (11/32)²(117/1000) M³ > M³/729 ⇒ ‖v‖₂ ≤ 3 d^{1/3} < 65,536 d^{1/3}`.
   - `k = 4`: Normalizing `M = 1`, **(H1)** `x₀ x₁ ≥ 3/4` and **(H2)** `x₀ x₁² ≥ 9/16`. Cases: (1) `x₀ ≥ 11/5 ⇒ d² ≥ c₁³ c₂² c₃ (11/5)⁴ > 1/6,561`; (2) `x₀+x₁+x₂ ≤ 33/10 ⇒ x₃ ≥ 1/100 ⇒ d² ≥ (9/16)(117/1000)/100 > 1/6,561`; (3a) `x₁ ≥ 19/20 ⇒ d² ≥ c₂² c₃ (19/20)³ > 1/6,561`; (3b) `x₁ < 19/20, x₀ < 11/5, x₀+x₁+x₂ > 33/10 ⇒ x₂ > 3/20 ⇒ d² ≥ (3/4)(13/1000)(3/20)² > 1/6,561`. Hence `‖v‖₂ ≤ 3 · d^{1/4} ≪ 65,536 · d^{1/4}`.

---

## 5. Worst-Case Work Bound: `W = 50,000` Steps

The worst case is `k = 4` running to normal exit (any early exit unpacks `v` in `≤ 18` steps vs `126` for normal exit and skips the remaining iterations). With `T₁ ≤ 5, T₂ ≤ 7, T₃ ≤ 11`, flow conservation yields `6` `j = 1` full, `7` `j = 1` fast, `8` `1 → 2` & `j = 2` full, `11` `j = 2` fast, `12` `2 → 3` & `j = 3` full (**`44` outer-loop iterations total**). Actual outer-loop dispatch is ≤ `10` steps/iteration (`≤ 6` when reusing the loop-header `GetState(W)` in `R[0]`); we budget **16 steps/iteration** (`704` steps) including `+6` to `+10` steps/iteration of scalar load/spill cushion:

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (`k==1`(1) + `6` zero `W` + `16` loads + `90` pack `B` + `4×SelfDot(84)` + `8` early checks + `SetState(6)`) | `211` | `1` | `211` |
| `j = 1` full (`GetState(4)` + `SelfDot(21)` + `1` + `Dot(35)` + `RDiv(10)` + `1` + `VecSubMul1(59)` + `SelfDot(21)` + `2` early + `4`) | `158` | `6` | `948` |
| `j = 1` fast (`GetState(4)` + `SelfDot(21)` + `1` + `SelfDot(21)` + `2` early + `4`) | `53` | `7` | `371` |
| `j = 1` swap (`SwapCols(74)` + `SetState(6)`) | `80` | `5` | `400` |
| `1 → 2` transition (`SetState(6)`) | `6` | `8` | `48` |
| `j = 2` full (`GetState(4)` + `st==2 red(481: MakeP0(109)+MakeM1(88)+q1/q0/VSM2(284))` + `common Lovasz w/ early(332)`) | `817` | `8` | `6,536` |
| `j = 2` fast (`GetState(4)` + `1` + `common Lovasz w/ early(332)`) | `337` | `11` | `3,707` |
| `j = 2` swap (`SwapCols(74)` + `SetState(6)`) | `80` | `7` | `560` |
| `2 → 3` transition (`SetState(6)`) | `6` | `12` | `72` |
| `j = 3` full (`4` + `P0 MakeP1P2(440)` + `P1 q2(414)` + `P2 q1 w/ CBL5(664)` + `P3 q0+VSM3(239)` + `P4 Lovasz w/ early(1,113)`) | `2,874` | `12` | `34,488` |
| `j = 3` swap (`SwapCols(74)` + `SetState(6)`) | `80` | `11` | `880` |
| Final exit & argmin (`SetState(6)` + `5`(loop exit) + `4×SelfDot(84)` + `10` compares/moves + `3`(4-way branch) + `18` unpack/store output) | `126` | `1` | `126` |
| **Core arithmetic, packing, swaps, checks & memory subtotal** | | | **`48,347`** |
| Outer loop dispatch (≤ 8/iter) + scalar load/spill cushion (+8/iter) (`44` iterations × `16` steps) | | | **`704`** |
| **Total worst-case work** | | | **`49,051 ≤ 50,000`** |

Thus **`W = 50,000`** holds with `949` steps of additional margin beyond the `704`-step overhead (`50,000 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 768` Bits (12 Words)

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words) and every live variable fits strictly inside **12 signed 64-bit words = 768 bits** (`768 ≪ 2³²`): **6 persistent words** (`W[0..5]`) plus **6 working registers** (`R[0..5]`). `THRESH_SQ = 2³²` is a compile-time immediate (0 words):

| Execution Site | Persistent (`6` words) | Explicit Working Register Assignment (`R[0..5]`, `≤ 6` words) | Total Words |
| :--- | :---: | :--- | :---: |
| Setup & `j = 1` (`RDivS64`, `VecSubMul1`, `SwapCols`) | `W[0..5]` | `R[0]=st, R[1]=d1, R[2]=q/g11, R[3..5]` scratch (`SwapCols` uses 3 regs) | **`12`** |
| `MakeP0` (4-reg) & `MakeM1` (4-reg kill-`p0` or 5-reg) | `W[0..5]` | `MakeP0`: `{dst, t1, t2, t3}` (`10`); `MakeM1`: `FPMulQ30Sq` uses 2 temps; in `j=3` Phase 2 `R[3]=p0` dies after `t0v`, freeing `R[3]` for `GetSh(W)` (`4` regs total; `5` regs free at all other call sites) | **`12`** |
| `MakeP1P2` (`j = 3` Phase 0 & Phase 4a) | `W[0..5]` | `R[2]=p0, R[0]=p1, R[1]=p2, R[3..5]` scratch (`R[2]=p0` dies before `SubTermAligned`) | **`12`** |
| `j = 2` full (`Dot`, `s1`, `DivInt`, `RDivS64Fast`, `VSM2`, `Lovasz`) | `W[0..5]` | `Dot(2,1)`/`s1`: `R[0]=p0, R[1]=M1, R[2]=g0, R[3]=g1/s1, R[4]=s0, R[5]=tmp` (`12`); `DivInt`: `R[0]` dead (`12`); `VSM2`: `R[2..5]` (`10`); `Lovasz`: `R[1]=M1, R[3]=rnew, R[0,2,4,5]` (`12`) | **`12`** |
| `j = 3` Phase 1 (`q2 -> R[0]`) & Phase 2 (`q1 -> R[1]`) | `W[0..5]` | P1: `s1` uses `R[1]=p2, R[2]=term10, R[4]=term20, R[0,3,5]` (`12`, `p0, s0, p1` dead); P2: `MakeP0->R[3]`, `MakeM1->R[2]` (`R[0]=q2, R[1]=s1, R[2..5]`, `W[5].sh` disjoint from `W[5].ne`) (`12`) | **`12`** |
| `j = 3` Phase 3 (`q0 -> R[2]`, `VecSubMul3`) | `W[0..5]` | `Dot`/`RDivS64Fast`: `R[0]=q2, R[1]=q1, R[2]=g0/q0, R[3..5]` (`12`); `VecSubMul3`: `R[0..4]` (`11`) | **`12`** |
| `j = 3` Phase 4 (`M2`, `mu31`, `g33`, `rnew_val`, `Lovasz`) | `W[0..5]` | 4a: `MakeP1P2` -> `R[0]=M2` (`12`); 4b: `R[0]=M2, R[1]=p0, R[2]=M1, R[3..5]` -> `R[0]=(M2,mu31)` (`12`); 4c: 3-reg `Mu0FromLamFast` runs in `R[3..5]` preserving `R[0..2]` (`12`), then `R[3]=g33 <= 2^32`, `SubTermAligned`/`Lovasz` (`12`) | **`12`** |
| Any early exit or normal exit (`R[0..5]` dead) | `W[0..5]` | Early exit: `v[0..3]` (`6+4=10`); normal argmin (`6+4=10`), then 4-way branch writes `v[0..3]` (`6+1+4=11`) | **`11`** |

Every single line of `EarlyStopNanoSpaceL2_65k` stays strictly within **12 signed 64-bit words = 768 bits**.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `50,000` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `768` bits (`12 × 64-bit` words)
- **Length multiplier `γ`**: `65,536 / 1` (exact rational `65,536 = 2¹⁶`)
- **Success probability**: `1` (deterministic `≥ 99%`)
