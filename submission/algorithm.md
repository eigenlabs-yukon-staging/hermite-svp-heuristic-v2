# 14-Word (896-Bit) Cached Constant-Shift Early-Stopping Bit-Packed Single-Word 64-Bit L² Reduction (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 14500, 896, 65536/1)** for `EarlyStopConstShiftMicroL2_65k`, a deterministic, pure single-word signed 64-bit integer lattice reduction algorithm operating strictly inside **14 signed 64-bit words (`S = 896` bits: `6` bit-packed basis/state/`M₁` words `W[0..5]` + `3` packed GS-cache words `C[0..2]` + `5` working registers `R[0..4]`)** within **`W = 14,500` worst-case steps** and **`γ = 65,536 = 2¹⁶`**.

## 1. Key Algorithmic Ideas

1. **14-Word (`896`-Bit) Full-GS-Cached Bit-Packed Architecture (`W[0..5] + C[0..2] + R[0..4]`):**
   - **6 packed basis/metadata words `W[0..5]`:** `W[0..4]` pack 15 of the 16 reduced basis coordinates (3 biased 20-bit signed lanes `val + 2¹⁹` per word, strictly `< 2⁶⁰`, mask-free lane-2 reads). `W[5]` packs `B[3][3] + 2¹⁹` (bits `0..19`), `state + 2` (bits `20..22`), and the full 32-bit constant-scale mantissa **`M₁`** (bits `23..54`, `W[5] < 2⁵⁵ ≪ 2⁶³`, mask-free `W[5] >> 23`).
   - **3 packed GS-cache words `C[0..2]` (caching ALL remaining GS scalars with 1–2-step unpacks):**
     - `C[0]`: **`M₀`** (bits `0..31`, 32 unsigned bits) + **`μ₁₀ + 2³⁰`** (bits `32..62`, 31 unsigned bits; since `|μ₁₀| ≤ 2²⁹ + 1`, `μ₁₀ + 2³⁰ ∈ [2²⁹ - 1, 3·2²⁹ + 1] ⊂ (0, 2³¹)` and `0 < C[0] < 3·2⁶¹ + 2³³ < 2⁶³`, mask-free `(C[0] >> 32) - 2³⁰`).
     - `C[1]`: **`μ₂₀ + 2³⁰`** (bits `0..30`, 31 unsigned bits; strictly positive in `(0, 2³¹)`) + **`μ₂₁ + 2³⁰`** (bits `31..61`, 31 unsigned bits; `0 < C[1] < 2⁶² ≪ 2⁶³`, mask-free `(C[1] >> 31) - 2³⁰`).
     - `C[2]`: **`M₂`** (full 64-bit word, `M₂ ∈ (2²⁸, 2³⁶)`).
   - **5 working registers `R[0..4]`:** Caching all six GS scalars `(M₀, M₁, M₂, μ₁₀, μ₂₀, μ₂₁)` eliminates on-demand `MakeMuJ0`/`MakeMuJ1`/`MakeM2` recomputation completely, slashes `j = 2` fast (`state == -2`) to `43` steps and `2 → 3` fast to `18` steps (by pre-packing `(μ₃₀, μ₃₁)` into dead `C[1]` during `j = 3` Phase 4 / swap), and slashes `j = 3` full to `622` steps — all strictly inside **`6 + 3 + 5 = 14` words = `896` bits**!
2. **Early-Stopping Potential Truncation at `Γ = 65,536` (`THRESH_SQ = 2³²`) with `δ = (18/32, 13/32, 9/32)`:**
   - Whenever any basis column satisfies `‖b_i‖₂² ≤ 2³²`, the algorithm terminates immediately and returns `b_i` (`‖b_i‖₂ ≤ 65,536 ≤ 65,536 · |det B|^{1/k}` since `|det B| ≥ 1`).
   - Maintaining `G_{ii} ≥ G₂⁺ := 2³² + 1` together with `G11 ≥ (18/32) G00` forces **`r₁* ≥ (5/9) G₂⁺ > 2.386 × 10⁹`** and **`r₂* ≥ (155/1000) r₁* > 3.698 × 10⁸`**, collapsing worst-case swap counts to **`T₁ ≤ 4, T₂ ≤ 7, T₃ ≤ 9`** (**`39` outer iterations total**, **`14,043 ≤ 14,500` worst-case steps**). On normal exit, `b₀` itself satisfies `‖b₀‖₂ < 3.83 · |det B|^{1/k} ≪ 65,536 · |det B|^{1/k}`.
3. **Compile-Time Constant-Scale Fixed-Point Arithmetic (`e₀ = 4, e₁ = 4, e₂ = 0, sh = 20, ne₁ = 6, ne₂ = 8`):**
   - Eliminates `BitLen64`, `CoarseBitLen4/5`, `CoarseSh56`, `NormFP32*`, `SubTermAligned`, `DivInt`, and `LovaszCmpFast`, leaving only 3-step `MulQ30`, 5-step `FPMulSqSh7`, and 7-step `RDiv1`.

The algorithm uses **zero** 128-bit integers, **zero** floating-point operations, **zero** widening multiplies, and **zero** hardware `CLZ` instructions, covering cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4`, full-rank `B ∈ ℤ^{k×k}`, `|B_ij| < 2¹⁷`) and therefore also cutoff 2.

---

## 2. Bit-Packed `W[0..5]` / `C[0..2]` Accessors & Strict 5-Register (`R[0..4]`) Subroutines

All operations use standard two's-complement **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (`>> k` denotes arithmetic right shift `⌊· / 2^k⌋`; `~` is 64-bit bitwise NOT). Compile-time immediates (0 working-space words): `BIAS20 = 2¹⁹`, `MASK20 = 2²⁰ - 1`, `MASK31 = 2³¹ - 1`, `MASK32 = 2³² - 1`, `Q28 = 2²⁸`, `Q29 = 2²⁹`, `Q30 = 2³⁰`, `THRESH_SQ = 2³² = 4,294,967,296`. All inner `r = 0..k-1` loops are unrolled/guarded on `k` (0 loop-counter registers) and all subroutines are inlined (0 call-stack words):

```
# Lane-exact coordinate accessors on W[0..4] (< 2^60) and W[5] (< 2^55), idx = 4*c + r, w = floor(idx/3), lane = idx % 3:
#   GetB(W, c, r):
#     lane == 0: (W[w] & MASK20) - BIAS20                                (3 steps)
#     lane == 1: ((W[w] >> 20) & MASK20) - BIAS20                        (4 steps)
#     lane == 2 (w <= 4, W[w] < 2^60): (W[w] >> 40) - BIAS20             (3 steps; mask-free)
#     => per-column read (k=4): Col 0,2,3 = 13 steps; Col 1 = 14 steps.
#   SetB(W, c, r, val):
#     lane == 0: W[w] <- (W[w] & ~MASK20) | (val + BIAS20)               (5 steps)
#     lane in {1,2}: W[w] <- (W[w] & ~(MASK20<<sh)) | ((val+BIAS20)<<sh) (6 steps)
#     => per-column write (k=4): Col 0,3 = 22 steps; Col 1,2 = 23 steps.
#
# W[5] metadata fields (strictly disjoint, non-negative < 2^55):
#   bits  0..19: B[3][3] + 2^19  in [0, 2^20 - 1]
#   bits 20..22: state + 2       in [0, 6]  (state in {-2,-1,1,2,3,4})
#     GetState(W): ((W[5] >> 20) & 7) - 2                                (<= 4 steps)
#     SetState(W, s): W[5] <- (W[5] & ~(7 << 20)) | ((s + 2) << 20)      (6 steps)
#   bits 23..54: M1              in (2^27, 2^32)
#     GetM1(W): W[5] >> 23                                               (1 step; mask-free)
#     SetM1(W, m1): W[5] <- (W[5] & ((1 << 23) - 1)) | (m1 << 23)        (4 steps)
#
# C[0..2] GS-cache fields (strictly non-negative signed 64-bit words):
#   C[0] (< 3*2^61 + 2^33 < 2^63): bits 0..31 = M0 in [2^28, 2^32), bits 32..62 = mu10 + Q30 in [2^29-1, 3*2^29+1]
#     GetM0(C):   C[0] & MASK32                                          (1 step)
#     GetMu10(C): (C[0] >> 32) - Q30                                     (2 steps; mask-free)
#     SetC0(C, m0, mu10): C[0] <- m0 | ((mu10 + Q30) << 32)              (4 steps)
#   C[1] (< 2^62): bits 0..30 = mu20 + Q30 in [2^29-1, 3*2^29+1], bits 31..61 = mu21 + Q30 in (0, 2^31)
#     GetMu20(C): (C[1] & MASK31) - Q30                                  (2 steps)
#     GetMu21(C): (C[1] >> 31) - Q30                                     (2 steps; mask-free)
#   C[2]: M2 in (2^28, 2^36)                                             (0-step direct read/write)

# Unrolled packed vector kernels (worst case k = 4; explicit register indices in R[0..4]):
Subroutine SelfDot(dst, t1, c, k):                              # 2 regs {dst, t1}; 22 (Col 0,2,3) / 23 (Col 1) steps
    R[dst] <- 0
    for r = 0 .. k-1: R[t1] <- GetB(W, c, r); R[t1] <- R[t1] * R[t1]; R[dst] <- R[dst] + R[t1]

Subroutine Dot(dst, t1, t2, c1, c2, k):                         # 3 regs {dst, t1, t2}; 35 / 36 steps
    R[dst] <- 0
    for r = 0 .. k-1: R[t1] <- GetB(W, c1, r); R[t2] <- GetB(W, c2, r); R[t1] <- R[t1] * R[t2]; R[dst] <- R[dst] + R[t1]

Subroutine SwapCols(a, b, k):                                   # 2 regs {R[0], R[1]}; <= 74 steps
    for r = 0 .. k-1: R[0] <- GetB(W, a, r); R[1] <- GetB(W, b, r); SetB(W, a, r, R[1]); SetB(W, b, r, R[0])

# Constant-scale single-word signed 64-bit scalar primitives:
Subroutine RDiv1(num, den, tmp):                                # 3 regs {num, den, tmp}; <= 7 steps
    R[tmp] <- R[den] >> 1
    if R[num] >= 0: R[num] <- (R[num] + R[tmp]) / R[den]
    else:           R[num] <- -((-R[num] + R[tmp]) / R[den])

Subroutine MulQ30(dst, mu, x):                                  # 3 steps; 0 extra regs (|p| <= 2^62)
    R[dst] <- (R[mu] * R[x] + Q29) >> 30

Subroutine FPMulSqSh7(dst, M, mu, t1):                          # 5 steps; 1 extra reg t1 (M < 2^32)
    R[t1] <- (R[mu] * R[mu] + Q28) >> 29
    R[dst] <- (R[M] * R[t1]) >> 7

# Fused post-q2 / post-(q2,q1) inner products for j = 3 (strictly 3 regs {dst,t1,t2}, reading q2=R[0], q1=R[1]):
Subroutine MakeG3AfterQ2(dst, t1, t2, col):                     # <b3 - R[0]*b2, b_col>; 57 (col=0) / 58 (col=1) steps
    R[dst] <- 0
    for r = 0 .. 3:
        R[t1] <- GetB(W, 3, r); R[t2] <- GetB(W, 2, r); R[t2] <- R[0] * R[t2]; R[t1] <- R[t1] - R[t2]
        R[t2] <- GetB(W, col, r); R[t1] <- R[t1] * R[t2]; R[dst] <- R[dst] + R[t1]

Subroutine MakeG30AfterQ2Q1(dst, t1, t2):                       # <b3 - R[0]*b2 - R[1]*b1, b0>; 78 steps
    R[dst] <- 0
    for r = 0 .. 3:
        R[t1] <- GetB(W, 3, r)
        R[t2] <- GetB(W, 2, r); R[t2] <- R[0] * R[t2]; R[t1] <- R[t1] - R[t2]
        R[t2] <- GetB(W, 1, r); R[t2] <- R[1] * R[t2]; R[t1] <- R[t1] - R[t2]
        R[t2] <- GetB(W, 0, r); R[t1] <- R[t1] * R[t2]; R[dst] <- R[dst] + R[t1]
```

---

## 3. Main Algorithm (Strict 14-Word `W[0..5] + C[0..2] + R[0..4]` Schedule)

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷`. Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`. All live state fits strictly in **`W[0..5]` (6 words) + `C[0..2]` (3 words) + `R[0..4]` (5 words) = 14 words = 896 bits**:

```
Algorithm EarlyStopConstShiftMicroL2_65k(B_in, k):
    if k == 1:
        R[0] <- B_in[0][0]; return (R[0])

    W[0..5] <- 0; C[0..2] <- 0
    for c = 0 .. k-1:
        for r = 0 .. k-1: SetB(W, c, r, B_in[c][r])
    for c = 0 .. k-1:
        SelfDot(0, 1, c, k)
        if R[0] <= THRESH_SQ:
            for r = 0 .. k-1: R[r] <- GetB(W, c, r)             # 6 + 4 = 10 words (C dead)
            return (R[0], ..., R[k-1])
    SetState(W, 1)

    while (R[0] <- GetState(W)) < k:                            # Invariant: all k columns have SelfDot >= 2^32 + 1
        if R[0] == 1 or R[0] == -1:
            SelfDot(1, 2, 0, k)                                 # R[1] = G00
            if R[0] == 1:
                Dot(2, 3, 4, 1, 0, k); RDiv1(2, 1, 3)           # R[2] = q (|q| <= 4)
                if R[2] != 0:
                    for r = 0 .. k-1:                           # VecSubMul1 (58 steps; uses R[3,4])
                        R[3] <- GetB(W, 1, r); R[4] <- GetB(W, 0, r); R[4] <- R[2] * R[4]
                        SetB(W, 1, r, R[3] - R[4])
            SelfDot(2, 3, 1, k)                                 # R[2] = G11
            if R[2] <= THRESH_SQ:
                for r = 0 .. k-1: R[r] <- GetB(W, 1, r)
                return (R[0], ..., R[k-1])
            if (R[2] << 5) < 18 * R[1]:                         # Exact Lovasz j = 1: delta_1 = 18/32 = 9/16
                SwapCols(0, 1, k); SetState(W, 1)
            else:
                if k > 2:                                       # 1 -> 2: cache (M0, mu10) in C[0] & M1 in W[5]!
                    R[1] <- (R[1] + 8) >> 4                     # R[1] = M0 (reuses live G00!)
                    Dot(0, 3, 4, 1, 0, k)                       # R[0] = G10 (R[1]=M0, R[2]=G11 untouched)
                    R[0] <- R[0] << 26; RDiv1(0, 1, 3)          # R[0] = mu10
                    SetC0(C, R[1], R[0])                        # C[0] <- (M0, mu10)
                    FPMulSqSh7(0, 1, 0, 3)                      # R[0] = term0_sq
                    R[0] <- (((R[2] << 20) - R[0]) + (1 << 23)) >> 24
                    SetM1(W, R[0])                              # W[5] bits 23..54 <- M1
                SetState(W, 2)

        elif R[0] == 2:                                         # Full j = 2 reduction (C[0], W[5].M1 cached!)
            # Phase 1: q1 into R[1] (keep R[0] = G20 live)
            Dot(0, 3, 4, 2, 0, k)                               # R[0] = G20
            Dot(1, 3, 4, 2, 1, k)                               # R[1] = G21
            R[2] <- GetMu10(C)
            R[3] <- R[0] >> 6; MulQ30(3, 2, 3); R[1] <- (R[1] >> 6) - R[3]
            R[2] <- GetM1(W); R[1] <- R[1] << 2; RDiv1(1, 2, 3) # R[1] = q1 (ne1=6, e1=4 => << 2)
            # Phase 2: exact q0 into R[0] & fused VecSubMul2
            Dot(2, 3, 4, 1, 0, k)                               # R[2] = G10
            R[0] <- R[0] - R[1] * R[2]                          # R[0] = G20 - q1*G10
            SelfDot(2, 3, 0, k); RDiv1(0, 2, 3)                 # R[0] = q0, R[1] = q1
            if R[1] != 0 or R[0] != 0:
                for r = 0 .. k-1:                               # VecSubMul2 (79 steps; uses R[2,3])
                    R[2] <- GetB(W, 2, r)
                    R[3] <- GetB(W, 1, r); R[3] <- R[1] * R[3]; R[2] <- R[2] - R[3]
                    R[3] <- GetB(W, 0, r); R[3] <- R[0] * R[3]; R[2] <- R[2] - R[3]
                    SetB(W, 2, r, R[2])
            # Phase 3: Early-stop & Lovasz j = 2 (delta_2 = 13/32)
            SelfDot(0, 1, 2, k)                                 # R[0] = G22
            if R[0] <= THRESH_SQ:
                for r = 0 .. k-1: R[r] <- GetB(W, 2, r)
                return (R[0], ..., R[k-1])
            Dot(1, 3, 4, 2, 0, k)                               # R[1] = G20 (kept for 2 -> 3!)
            R[2] <- GetM0(C)
            R[3] <- R[1] << 26; RDiv1(3, 2, 4)                  # R[3] = mu20 (kept for 2 -> 3!)
            FPMulSqSh7(2, 2, 3, 4)                              # R[2] = term0_sq
            R[0] <- (R[0] << 20) - R[2]                         # R[0] = rnew_val_2
            R[2] <- GetM1(W)
            if R[0] < ((13 * R[2]) << 19):                      # k_sh = e1 + 20 - 5 = 19
                SwapCols(1, 2, k); SetState(W, -1)
            else:
                if k == 4:                                      # 2 -> 3 (full): cache C[1]=(mu20,mu21), C[2]=M2!
                    C[1] <- R[3] + Q30                          # store mu20 in C[1] bits 0..30 (strictly > 0), freeing R[3]!
                    Dot(2, 3, 4, 2, 1, 4)                       # R[2] = G21 (R[0]=rnew_2, R[1]=G20 live)
                    R[3] <- GetMu10(C)
                    R[1] <- R[1] >> 4; MulQ30(3, 3, 1); R[2] <- (R[2] >> 4) - R[3]
                    R[1] <- GetM1(W); R[2] <- R[2] << 30; RDiv1(2, 1, 3) # R[2] = mu21
                    C[1] <- C[1] | ((R[2] + Q30) << 31)         # pack mu21 in C[1] bits 31..61
                    FPMulSqSh7(2, 1, 2, 3)                      # R[2] = term1_sq (reuses R[1]=M1)
                    C[2] <- ((R[0] - R[2]) + (1 << 19)) >> 20   # C[2] = M2 (e2 = 0!)
                SetState(W, 3)

        elif R[0] == -2:                                        # Fast j = 2 (C[1] ALREADY holds mu20,mu21; G22>THRESH_SQ!)
            SelfDot(0, 1, 2, k)                                 # R[0] = G22
            R[3] <- GetMu20(C); R[2] <- GetM0(C)
            FPMulSqSh7(2, 2, 3, 4); R[0] <- (R[0] << 20) - R[2] # R[0] = rnew_val_2
            R[2] <- GetM1(W)
            if R[0] < ((13 * R[2]) << 19):
                SwapCols(1, 2, k); SetState(W, -1)
            else:
                if k == 4:                                      # 2 -> 3 (fast, 18 steps!): mu21 already in C[1]!
                    R[1] <- R[2]; R[2] <- GetMu21(C)
                    FPMulSqSh7(2, 1, 2, 3)
                    C[2] <- ((R[0] - R[2]) + (1 << 19)) >> 20   # C[2] = M2
                SetState(W, 3)

        else:                                                   # state == 3 (k == 4; ALL 6 GS scalars cached!)
            # Phase 1: q2 into R[0] (ne1 = 6, e2 = 0 => << 6):
            Dot(0, 3, 4, 3, 0, 4); R[0] <- R[0] >> 6            # R[0] = s0
            Dot(1, 3, 4, 3, 1, 4)                               # R[1] = G31
            R[2] <- GetMu10(C); MulQ30(2, 2, 0); R[1] <- (R[1] >> 6) - R[2]  # R[1] = s1
            Dot(2, 3, 4, 3, 2, 4)                               # R[2] = G32
            R[3] <- GetMu20(C); MulQ30(3, 3, 0); R[2] <- (R[2] >> 6) - R[3]
            R[3] <- GetMu21(C); MulQ30(3, 3, 1); R[2] <- R[2] - R[3]         # R[2] = s2
            R[0] <- R[2] << 6; R[1] <- C[2]; RDiv1(0, 1, 2)     # R[0] = q2 (|q2| <= 18)

            # Phase 2: q1 into R[1] (ne2 = 8, e1 = 4 => << 4; R[0] = q2 stays live!):
            MakeG3AfterQ2(1, 3, 4, 0)                           # R[1] = G30'
            MakeG3AfterQ2(2, 3, 4, 1)                           # R[2] = G31'
            R[3] <- GetMu10(C); R[1] <- R[1] >> 8; MulQ30(3, 3, 1); R[1] <- (R[2] >> 8) - R[3]
            R[2] <- GetM1(W); R[1] <- R[1] << 4; RDiv1(1, 2, 3) # R[1] = q1 (|q1| <= 12)

            # Phase 3: exact q0 into R[2] & fused VecSubMul3 (R[0]=q2, R[1]=q1 stay live!):
            MakeG30AfterQ2Q1(2, 3, 4)                           # R[2] = G30''
            SelfDot(3, 4, 0, 4); RDiv1(2, 3, 4)                 # R[2] = q0 (|q0| <= 19)
            if R[0] != 0 or R[1] != 0 or R[2] != 0:
                for r = 0 .. 3:                                 # VecSubMul3 (99 steps; uses R[3,4])
                    R[3] <- GetB(W, 3, r)
                    R[4] <- GetB(W, 2, r); R[4] <- R[0] * R[4]; R[3] <- R[3] - R[4]
                    R[4] <- GetB(W, 1, r); R[4] <- R[1] * R[4]; R[3] <- R[3] - R[4]
                    R[4] <- GetB(W, 0, r); R[4] <- R[2] * R[4]; R[3] <- R[3] - R[4]
                    SetB(W, 3, r, R[3])

            # Phase 4: Early-stop & constant-shift Lovasz j = 3 (delta_3 = 9/32; C[1] is DEAD here!):
            SelfDot(0, 1, 3, 4)                                 # R[0] = G33
            if R[0] <= THRESH_SQ:
                for r = 0 .. 3: R[r] <- GetB(W, 3, r)
                return (R[0], R[1], R[2], R[3])
            R[0] <- R[0] << 20
            Dot(1, 3, 4, 3, 0, 4)                               # R[1] = G30 (kept for mu31)
            R[2] <- GetM0(C); R[3] <- R[1] << 26; RDiv1(3, 2, 4)# R[3] = mu30
            FPMulSqSh7(2, 2, 3, 4); R[0] <- R[0] - R[2]         # R[0] = (G33<<20) - term0_sq
            C[1] <- R[3] + Q30                                  # C[1] dead now: pre-pack mu30 (strictly > 0), freeing R[3]!
            Dot(2, 3, 4, 3, 1, 4)                               # R[2] = G31
            R[3] <- GetMu10(C); R[1] <- R[1] >> 4; MulQ30(3, 3, 1); R[2] <- (R[2] >> 4) - R[3]
            R[1] <- GetM1(W); R[2] <- R[2] << 30; RDiv1(2, 1, 3)# R[2] = mu31
            FPMulSqSh7(3, 1, 2, 4); R[0] <- R[0] - R[3]         # R[0] = rnew_val_3
            if R[0] < ((9 * C[2]) << 15):                       # k_sh = e2 + 20 - 5 = 15
                C[1] <- C[1] | ((R[2] + Q30) << 31)             # finish packing (mu30, mu31) into C[1] for state == -2!
                SwapCols(2, 3, 4); SetState(W, -2)
            else:
                SetState(W, 4)

    # Normal exit (state == k): b0 itself satisfies ||b0||_2 < 3.83 * |det B|^{1/k} << 65,536 * |det B|^{1/k}!
    for r = 0 .. k-1: R[r] <- GetB(W, 0, r)
    return (R[0], ..., R[k-1])
```

---

## 4. Correctness, Bit-Packing Safety, Tightened Swap Counts, Precision & Length Proof

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`), and every column operation is a unimodular integer shear or swap preserving `L = B_in · ℤ^k` and `|det B| = d ≥ 1`, so any returned column satisfies `v ∈ L \ {0}`.

Let `N_max := 4 · 131,071² = 68,718,428,164 < 2³⁶`, `G₂ := 2³² = 4,294,967,296`, `G₂⁺ := G₂ + 1 = 4,294,967,297`, and `d_i := det(B_i^T B_i) ∈ ℤ_{≥ 1}`.

### 4.1 Bit-packing safety (`W[0..5], C[0..2]`), tightened `(5/9) G₂⁺` floor & exact swap bounds `T₁ ≤ 4, T₂ ≤ 7, T₃ ≤ 9`
- **Packing & cache coherence:** Because `r_i* ≤ N_max` throughout, `SetB` is called only on initial input (`|B_in[c][r]| ≤ 131,071`) or post-reduction columns (`‖b₁‖₂² ≤ N_max`, `‖b₂‖₂² ≤ (1 + (501/1000)² + 1/4) N_max < 1.51 N_max`, `‖b₃‖₂² ≤ (1 + 2·(501/1000)² + 1/4) N_max < 1.76 N_max ⇒ |B[3][r]| < 347,771 < 524,288 = 2¹⁹`), so `W[0..4] < 2⁶⁰`. In `W[5]`, bits `0..19` (`B[3][3]+2¹⁹`), `20..22` (`state+2 ∈ [0, 6]`), and `23..54` (`M₁ ∈ [1.49 × 10⁸, 4.295 × 10⁹] ⊂ (2²⁷, 2³²)`) are disjoint (`W[5] < 2⁵⁵ ≪ 2⁶³`). Because `M₀ = (G₀₀ + 8) >> 4` satisfies `16 M₀ ≥ G₀₀ - 7` and `|G_{j0}| ≤ G₀₀ / 2`, exact `RDiv1(G_{j0} << 26, M₀)` satisfies `|μ_{j0}| ≤ 2²⁹ + 1` (reaching `±(2²⁹ + 1)` when `G₀₀ ≡ 4, 6 (mod 16)` and `|G_{j0}| = G₀₀ / 2`), so biasing by **`Q30 = 2³⁰`** places `μ_{j0} + Q30 ∈ [2²⁹ - 1, 3·2²⁹ + 1] ⊂ (0, 2³¹)` strictly positive in 31 bits (zero sign-extension!). Thus in `C[0]`, `M₀ ∈ [2²⁸, 2³²)` (bits `0..31`) and `μ₁₀ + Q30` (bits `32..62`) satisfy `0 < C[0] < 3·2⁶¹ + 2³³ < 2⁶³` (mask-free `(C[0] >> 32) - Q30`); in `C[1]`, `μ₂₀ + Q30 ∈ (0, 2³¹)` (bits `0..30`) and `μ₂₁ + Q30 ∈ (0, 2³¹)` (bits `31..61`, since `|μ₂₁| ≤ 0.501 · 2³⁰ < 2³⁰`) satisfy `0 < C[1] < 2⁶² ≪ 2⁶³` (mask-free `(C[1] >> 31) - Q30`). `C[0]` and `W[5].M1` are refreshed on every `1 → 2` transition; `C[1]` is refreshed on every `2 → 3` (full) and on every `j = 3` swap (carrying exact `(μ₃₀, μ₃₁)` to `state == -2`, where `C[1]` was dead during `j = 3` Phase 4 because passing exits to `state = 4`); `C[2]` (`M₂`) is refreshed on every `2 → 3` (full or fast).
- **Tightened `r₁* ≥ (5/9) G₂⁺` lemma:** Whenever `(b₀, b₁)` passes `j = 1` (`G11 ≥ (18/32) G00 = (9/16) G00`) with exact `|μ₁₀| ≤ 1/2` and `G00, G11 ≥ G₂⁺`:
  - `r₁* = G11 - μ₁₀² G00 ≥ G11 - (1/4)(16/9) G11 = (5/9) G11 ≥ (5/9) G₂⁺ > 2,386,092,942` (and `r₁* ≥ (5/16) r₀*`).
- **Exact truncated swap bounds:**
  1. **`T₁ ≤ 4` (`δ₁ = 18/32 = 9/16`):** `d₁^{(4)} ≤ 6,879,602,159 ≥ G₂⁺`, **`d₁^{(5)} ≤ 3,869,776,214 ≤ G₂`** ⇒ **`T₁ ≤ 4`**.
  2. **`T₂ ≤ 7` (`δ₂ = 13/32`, contraction `< 26,625/65,536`):** Before swap `T₂`, `d₂ = G00 · r₁* ≥ f₂ := ⌈(5/9)(G₂⁺)²⌉ = 10,248,191,156,833,047,894`. From `N_max²`: `d₂^{(6)} ≤ 21,232,667,023,406,356,948 ≥ f₂`, **`d₂^{(7)} ≤ 8,626,094,963,046,176,967 < f₂`** ⇒ **`T₂ ≤ 7`**.
  3. **`T₃ ≤ 9` (`δ₃ = 9/32`, contraction `< 18,433/65,536`):** Before swap `T₃`, `|μ₂₁*| ≤ 501/1000 ⇒ r₂* ≥ (13/32 - 2⁻¹⁶ - (501/1000)²) r₁* > (155/1000) r₁* > 369,844,406`, giving `d₃ ≥ f₃ := ⌈(5/9)² (155/1000) (G₂⁺)³⌉ = 3,790,236,172,311,329,729,404,757,283`. From `N_max³`: `d₃^{(8)} ≤ 12,710,083,126,062,265,461,365,074,972 ≥ f₃`, **`d₃^{(9)} ≤ 3,574,904,819,682,399,585,713,843,184 < f₃`** ⇒ **`T₃ ≤ 9`**.

### 4.2 Constant-scale precision, zero signed 64-bit overflow & length proof `‖v‖₂ ≤ 65,536 · d^{1/k}`
Throughout the loop `r₀* ≥ 4,294,967,297`, `r₁* > 2,386,092,942` (`≥ (5/16) r₀*`), and `r₂* > 369,844,406` (`≥ (5/16)(155/1000) r₀*`, `G00 / r₂* ≤ 20.65`):
- **Precision (`r₀*`-cancelled):** `M₀ ∈ [2²⁸, 2³²)`, `M₁ ∈ (2²⁷, 2³²)` (`eps_M1 < 8.2 × 10⁻⁹`), Lovász `j = 2` rel err `< 9.7 × 10⁻⁷ ≪ 2⁻¹⁶`, `eps_mu21 < 2.1 × 10⁻⁸`, `M₂ ∈ (2²⁸, 2³⁶)` (`eps_M2 < 2.0 × 10⁻⁷`), Lovász `j = 3` rel err `< 2.5 × 10⁻⁷ ≪ 2⁻¹⁶`, `j = 2 err(q₁) < 1.3 × 10⁻⁷ ≪ 1/1000`, `j = 3` P1 `err(q₂) < 4.9 × 10⁻⁶ ≪ 1/1000`, `j = 3` P2 `err(q₁) < 4.7 × 10⁻⁷ ≪ 1/1000` (all `|μ_{ji}*| ≤ 501/1000`).
- **Zero signed 64-bit overflow:** Exact Cauchy–Schwarz quotient bounds: `j = 1: |q| ≤ 4`; `j = 2: |q₁| ≤ 7, |q₀| ≤ 9`; `j = 3: |q₂| ≤ 18, |q₁| ≤ 12, |q₀| ≤ 19`. Post-`q₂` Gram values satisfy `|G30'| ≤ 4.01 N_max`, `|G31'| ≤ 5.27 N_max`; `MulQ30` has `|p| < 2^{59.9} ≪ 2⁶²` in P1 (`ne₁ = 6`) and `< 2^{59.0} ≪ 2⁶²` in P2 (`ne₂ = 8`); `FPMulSqSh7` has `M · mu2 < 2^{61.1} < 2⁶³`; `RDiv1` has `|num| + den/2 < 2^{61.1} < 2⁶³`; Lovász RHS `(13 · M₁) << 19 < 2⁵⁵ ≪ 2⁶³` and `(9 · M₂) << 15 < 2⁵⁵ ≪ 2⁶³` (strictly positive, handling `rnew ≤ 0` automatically); `MakeG3AfterQ2` and `MakeG30AfterQ2Q1` intermediates `< 2⁴⁴ ≪ 2⁶³`.
- **Length guarantee on EVERY exit:**
  1. `k = 1`: `‖v‖₂ = d ≤ 65,536 · d`.
  2. Any early exit (`SelfDot ≤ 2³²`): `‖v‖₂ ≤ 65,536 ≤ 65,536 · d^{1/k}`.
  3. Normal exit (returning `b₀`): with `c₁ = 5/16`, `c₂ = 155/1000`, `c₃ = 9/32 - 2⁻¹⁶ - (501/1000)² > 3/100`: `k = 2: ‖b₀‖₂ < 1.34 · d^{1/2}`, `k = 3: < 2.02 · d^{1/3}`, `k = 4: < 3.83 · d^{1/4} ≪ 65,536 · d^{1/4}`.

---

## 5. Worst-Case Work Bound: `W = 14,500` Steps

The worst case is `k = 4` running to normal exit. With `T₁ ≤ 4, T₂ ≤ 7, T₃ ≤ 9`, flow conservation yields `5` `j = 1` full, `7` `j = 1` fast, `8` `1 → 2` & `j = 2` full, `9` `j = 2` fast, and `10` `j = 3` full (**`39` outer iterations total**). Of the `T₃ + 1 ≤ 10` total `2 → 3` transitions, at most `T₂ + 1 ≤ 8` originate from `state == 2` (`72` steps) and the remaining transitions originate from `state == -2` (`18` steps), maximizing `72 a + 18 b` over `a + b ≤ 10, a ≤ 8` at `a = 8, b = 2` (`612` steps). Actual outer-loop dispatch is ≤ `10` steps/iteration; we budget **16 steps/iteration** (`624` steps) including `+6` steps/iteration of scalar cushion:

| Block | Worst-Case Steps per Execution | Max Executions | Worst-Case Total |
| :--- | :---: | :---: | :---: |
| Setup (`k==1`(2) + `9` zero `W,C` + `16` loads + `90` pack `B` + `4×SelfDot(89)` + `8` early + `SetState(6)`) | `220` | `1` | `220` |
| `j = 1` full (`GetState(4)` + `SelfDot0(22)` + `1` + `Dot10(36)` + `RDiv1(7)` + `1` + `VSM1(58)` + `SelfDot1(23)` + `2` + `Lov1(4)`) | `158` | `5` | `790` |
| `j = 1` fast (`GetState(4)` + `SelfDot0(22)` + `2` + `SelfDot1(23)` + `2` + `Lov1(4)`) | `57` | `7` | `399` |
| `j = 1` swap (`SwapCols(74)` + `SetState(6)`) | `80` | `4` | `320` |
| `1 → 2` transition (`k>2`(1) + `M0`(2) + `Dot10`(36) + `mu10`(8) + `SetC0`(4) + `FPMulSqSh7`(5) + `M1`(4) + `SetM1`(4) + `SetState`(6)) | `70` | `8` | `560` |
| `j = 2` full (`GetState(4)` + `1` + `P1 q1(88)` + `P2 q0+VSM2(149)` + `P3 early+mu20+Lov2(80)`) | `322` | `8` | `2,576` |
| `j = 2` fast (`GetState(4)` + `2` + `SelfDot2(22)` + `GetMu20/M0(3)` + `FPMulSqSh7(5)` + `rnew(2)` + `GetM1(1)+Lov2(4)`) | `43` | `9` | `387` |
| `j = 2` swap (`SwapCols(74)` + `SetState(6)`) | `80` | `7` | `560` |
| `2 → 3` transition (full: `k==4(1)+C[1](1)+Dot21(36)+mu21(17)+packC1(3)+FPMulSqSh7(5)+C[2](3)+SetState(6)`) | `72` | `8` | `576` |
| `2 → 3` transition (fast: `k==4(1)+GetMu21(2)+copy(1)+FPMulSqSh7(5)+C[2](3)+SetState(6)`) | `18` | `2` | `36` |
| `j = 3` full (`GetState(4)` + `P1 q2(136)` + `P2 q1(132)` + `P3 q0+VSM3(211)` + `P4 early+mu30/31+Lov3(139)`) | `622` | `10` | `6,220` |
| `j = 3` swap (`pack C[1](3)` + `SwapCols(74)` + `SetState(6)`) | `83` | `9` | `747` |
| Final exit (`SetState(6)` + `5`(loop exit) + `13`(unpack `B[0]`) + `4`(stores)) | `28` | `1` | `28` |
| **Core arithmetic, packing, cache, swaps, checks & memory subtotal** | | | **`13,419`** |
| Outer loop dispatch (≤ 10/iter) + scalar cushion (+6/iter) (`39` iterations × `16` steps) | | | **`624`** |
| **Total worst-case work** | | | **`14,043 ≤ 14,500`** |

Thus **`W = 14,500`** holds with `457` steps of additional margin beyond the `624`-step overhead (all 14 words fit in registers so `GetB`/`SetB` load/store charges are already conservative; even under a strict RAM-backed `W, C` model adding `+1` load/store to every `C[0..2]`/`W[5]` metadata access adds at most `+247` steps, yielding `14,290 ≤ 14,500`, `14,500 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 896` Bits (14 Words)

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words), inner `r` loops are unrolled/guarded on `k` (0 loop-counter registers), and every live variable fits strictly inside **14 signed 64-bit words = 896 bits** (`896 ≪ 2³²`): **6 packed basis/state/`M₁` words (`W[0..5]`)** + **3 packed GS-cache words (`C[0..2]`)** + **5 working registers (`R[0..4]`)**:

| Execution Site | Persistent (`9` words) | Explicit Working Register Assignment (`R[0..4]`, `≤ 5` words) | Total Words |
| :--- | :---: | :--- | :---: |
| Setup & `j = 1` (`SelfDot`, `Dot`, `RDiv1`, `VSM1`, `SwapCols`, `1 → 2`) | `W[0..5], C[0..2]` (`9`) | `R[0]=st/G10/mu10/M1, R[1]=G00/M0, R[2]=q/G11, R[3..4]=scratch` (`5`) | **`14`** |
| `j = 2` full (`P1 q1`, `P2 q0+VSM2`, `P3 early+Lov2`, `2 → 3` full) | `W[0..5], C[0..2]` (`9`) | P1/P2: `R[0]=G20/q0, R[1]=G21/q1, R[2..4]=scratch`; `2→3`: `R[0]=rnew_2, R[1]=G20/M1, R[2]=G21/mu21, R[3..4]=scratch` (`5`) | **`14`** |
| `j = 2` fast (`state == -2`) & `2 → 3` fast | `W[0..5], C[0..2]` (`9`) | `R[0]=G22/rnew_2, R[1]=M1, R[2]=M0/mu21/term, R[3]=mu20/tmp, R[4]=tmp` (`5`) | **`14`** |
| `j = 3` Phase 1 (`q2`) | `W[0..5], C[0..2]` (`9`) | `R[0]=s0/q2, R[1]=s1/M2, R[2]=s2/tmp, R[3..4]=Dot/MulQ30 scratch` (`5`) | **`14`** |
| `j = 3` Phase 2 (`q1`) & Phase 3 (`q0`, `VSM3`) | `W[0..5], C[0..2]` (`9`) | `R[0]=q2` (live), `R[1]=G30'/q1` (live in P3), `R[2]=G31'/G30''/q0`, `R[3..4]=scratch` (`5`) | **`14`** |
| `j = 3` Phase 4 (early stop, `mu30, mu31`, Lovász `j = 3`, swap) | `W[0..5], C[0..2]` (`9`) | `R[0]=G33/rnew_3, R[1]=G30/M1, R[2]=M0/G31/mu31, R[3]=mu30/tmp, R[4]=tmp` (`5`; `C[1]` pre-packs `mu30`) | **`14`** |
| Any early exit or normal exit (`C[0..2]` dead) | `W[0..5]` (`6`) | `R[0..3]=v[0..k-1]` (`≤ 4`) | **`10`** |

Peak working space is strictly **14 signed 64-bit words = 896 bits**.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `14,500` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `896` bits (`14 × 64-bit` words)
- **Length multiplier `γ`**: `65,536 / 1` (`2¹⁶`)
- **Success probability**: `1` (deterministic `≥ 99%`)
