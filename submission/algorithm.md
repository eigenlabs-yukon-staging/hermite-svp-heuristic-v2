# 7-Word (448-Bit) Zero-Loop One-Pass Size-Reduction Algorithm for Cutoff 4 (`W = 1,600`, `S = 448`, `γ = 227,022`)

This submission certifies the tuple **(n, W, S, γ) = (4, 1600, 448, 227022/1)** for `OnePassPico_227022`, a deterministic, **straight-line (zero-loop, zero-swap, zero-Lovász, zero-mutable-basis)** pure single-word signed 64-bit integer lattice reduction algorithm operating strictly inside **7 signed 64-bit registers `R[0..6]` (`S = 448` bits)** within **`W = 1,600` worst-case steps** and **`γ = 227,022 = ⌈√3 · 131,071⌉`**.

## 1. Key Algorithmic Ideas

1. **The `⌈√3 · (2¹⁷ - 1)⌉` Zero-Swap Threshold Theorem:** Let `M₂ := 4 · 131,071² = 68,718,428,164`, `Γ := 227,022`, `THRESH_SQ := Γ² = 51,538,988,484`, and `G₂⁺ := Γ² + 1 = 51,538,988,485`.
   - For `k ≤ 3`, every eligible input column satisfies `‖B_in[0]‖₂² ≤ 3 · 131,071² = 51,538,821,123 < Γ²`, so returning `B_in[0]` immediately guarantees `‖v‖₂ < 227,022 ≤ 227,022 · |det B|^{1/k}`.
   - For `k = 4`, a single forward pass of Gram–Schmidt size reduction (`b₀' = B_in[0]`, `b₁' = B_in[1] - q₁₀ B_in[0]`, `b₂' = B_in[2] - c₂₁ B_in[1] - c₂₀ B_in[0]`, `b₃' = B_in[3] - d₂ B_in[2] - d₁ B_in[1] - d₀ B_in[0]`) stopping immediately whenever `‖b_j'‖₂² ≤ Γ²` guarantees `‖v‖₂ ≤ 227,022` on any early exit, and if all four exceed `Γ`, forces `r₀* ≥ 51.53e9`, `r₁* ≥ 34.35e9`, `r₂* ≥ 17.17e9`, `r₃* > 139,874 > 0`, whence `‖B_in[0]‖₂ < 7 · |det B|^{1/4} ≪ 227,022 · |det B|^{1/4}` on normal exit with **zero swaps and zero loops**.
2. **Strict 7-Register (`448`-Bit) Architecture under Full Load-Store Semantics:**
   - **1 persistent packed state word `R[0]` (`< 2⁴⁸`):** Packs all tiny combination integers (`q₁₀, c₂₁, c₂₀, q₃₂` in bits `0..15`) together with the 32-bit constant-scale mantissa `M₁` in bits `16..47` (`mask-free R[0] >> 16`). Every field is written once into initially zero bits (no clear masks needed). Before the final norm/output step, `R[0]` repacks the final coefficients `(d₂, d₁, d₀)` into 15 bits (`< 2¹⁵`), allowing `v[0..3]` to be written directly into `R[1..4]` using `R[5], R[6]` as strict load-store scratch (`1 + 4 + 2 = 7` words!).
   - **6 working registers `R[1..6]`:** Constant fixed-point scales (`e₀ = 4`, `e₁ = 4`, `e₂ = 3`, `sh = 20`, `ne = 6`) eliminate all bit-length/normalization routines. Ordering Stage 3 as `s₂ → R[1]` first, then `MakeM2 → R[2]` (computing `MakeMu21` first while all 5 registers `R[2..6]` are free, then `MakeG22p` and `MakeMu20` in 4 registers `R[3..6]`) keeps **every single instruction** — including explicit loads from read-only `B_in` before every multiply — strictly within `R[0..6]` (`7 × 64 = 448` bits).

The algorithm uses **zero** 128-bit integers, **zero** floating-point operations, **zero** widening multiplies, and **zero** hardware `CLZ` instructions, covering cutoff `n = 4` (all `1 ≤ k ≤ p ≤ 4`, full-rank `B ∈ ℤ^{k×k}`, `|B_ij| < 2¹⁷`) and therefore also cutoff 2.

---

## 2. Bit-Packed `R[0]` Layout & Strict Load-Store Subroutines (`R[0..6]`)

All operations use standard two's-complement **signed 64-bit integers** in `[-2⁶³, 2⁶³ - 1]` (`>> k` denotes arithmetic right shift `⌊· / 2^k⌋`). Compile-time immediates (0 working-space words): `Q_HALF = 2²⁹`, `Q29_HALF = 2²⁸`, `THRESH_SQ = 51,538,988,484 = 227,022²`. All inner `r = 0..3` loops are unrolled (0 loop-counter registers) and all subroutines are inlined (0 call-stack words). Every subroutine explicitly specifies the disjoint register indices it reads/writes within `R[0..6]`:

```
# R[0] bit-packing during Stages 1..3f (non-negative < 2^48; each field written once into 0 bits):
#   bits  0..2 : q10 + 2  in [1, 3]   (|q10| <= 1)    -> get_q10(R[0]) = (R[0] & 7) - 2            (2 steps)
#   bits  3..6 : c21 + 4  in [2, 6]   (|c21| <= 2)    -> get_c21(R[0]) = ((R[0] >> 3) & 15) - 4    (3 steps)
#   bits  7..11: c20 + 8  in [3, 13]  (|c20| <= 5)    -> get_c20(R[0]) = ((R[0] >> 7) & 31) - 8    (3 steps)
#   bits 12..15: q32 + 4  in [1, 7]   (|q32| <= 3)    -> get_q32(R[0]) = ((R[0] >> 12) & 15) - 4   (3 steps)
#   bits 16..47: M1       in (2^30, 2^32)             -> get_M1(R[0])  = R[0] >> 16                (1 step, mask-free)
# R[0] repacked at end of Step 3f (non-negative < 2^15):
#   bits  0..3 : d2 + 4   in [1, 7]   (|d2| <= 3)     -> get_d2(R[0])  = (R[0] & 15) - 4           (2 steps)
#   bits  4..8 : d1 + 16  in [6, 26]  (|d1| <= 10)    -> get_d1(R[0])  = ((R[0] >> 4) & 31) - 16   (3 steps)
#   bits  9..14: d0 + 32  in [7, 57]  (|d0| <= 25)    -> get_d0(R[0])  = (R[0] >> 9) - 32          (2 steps, mask-free)

# Strict load-store unrolled k=4 input inner products (every B_in load occupies an explicit register):
Subroutine SelfDot(dst, t1, c):                                # 2 regs {dst, t1}; 13 steps
    R[dst] <- 0
    for r = 0 .. 3: R[t1] <- B_in[c][r]; R[t1] <- R[t1] * R[t1]; R[dst] <- R[dst] + R[t1]

Subroutine Dot(dst, t1, t2, c1, c2):                           # 3 regs {dst, t1, t2}; 17 steps
    R[dst] <- 0
    for r = 0 .. 3: R[t1] <- B_in[c1][r]; R[t2] <- B_in[c2][r]; R[t1] <- R[t1] * R[t2]; R[dst] <- R[dst] + R[t1]

# 3-register in-place rounding division (overwrites R[num]; den > 0, |num| + den/2 < 2^63):
Subroutine RDiv1(num, den, tmp):                               # 3 regs {num, den, tmp}; <= 7 steps
    R[tmp] <- R[den] >> 1
    if R[num] >= 0: R[num] <- (R[num] + R[tmp]) / R[den]       # truncating integer division
    else:           R[num] <- -((-R[num] + R[tmp]) / R[den])

# 3-step branchless two's-complement Q30 multiply (dst may alias mu or x; |p| <= 2^62):
Subroutine MulQ30(dst, mu, x):                                 # 3 steps; 0 extra regs
    R[dst] <- (R[mu] * R[x] + Q_HALF) >> 30

# 5-step constant-shift squared-mu product (dst may alias mu, not M; M < 2^32):
Subroutine FPMulSqSh7(dst, M, mu, t1):                         # 5 steps; 1 extra reg t1
    R[t1] <- (R[mu] * R[mu] + Q29_HALF) >> 29
    R[dst] <- (R[M] * R[t1]) >> 7

# On-demand constant-scale recomputation helpers (reading only R[0] and read-only B_in):
Subroutine MakeMu10(dst, t1, t2):                              # STRICTLY 3 regs {dst, t1, t2}; <= 44 steps
    Dot(dst, t1, t2, 1, 0); SelfDot(t1, t2, 0)                 # dst=G10, t1=G00
    R[t2] <- get_q10(R[0]); R[t2] <- R[t2] * R[t1]; R[dst] <- R[dst] - R[t2]  # dst=G10'
    R[t1] <- (R[t1] + 8) >> 4                                  # t1=M0 (e0 = 4)
    R[dst] <- R[dst] << 26; RDiv1(dst, t1, t2)                 # dst=mu10

Subroutine MakeDotB2(dst, t1, t2, t3, col):                    # <b2', B_in[col]>, STRICTLY 4 regs {dst,t1,t2,t3}
    Dot(dst, t1, t2, 2, col)                                   # 57 steps (col=0), 61 steps (col=3)
    Dot(t1, t2, t3, 1, col); R[t2] <- get_c21(R[0]); R[t1] <- R[t1] * R[t2]; R[dst] <- R[dst] - R[t1]
    if col == 0: SelfDot(t1, t2, 0)
    else:        Dot(t1, t2, t3, 0, col)
    R[t2] <- get_c20(R[0]); R[t1] <- R[t1] * R[t2]; R[dst] <- R[dst] - R[t1]

Subroutine AddDotB2Col1(acc, t1, t2, t3):                      # acc += <b2', B_in[1]>, STRICTLY 4 regs; 58 steps
    Dot(t1, t2, t3, 2, 1); R[acc] <- R[acc] + R[t1]
    SelfDot(t1, t2, 1);    R[t2] <- get_c21(R[0]); R[t1] <- R[t1] * R[t2]; R[acc] <- R[acc] - R[t1]
    Dot(t1, t2, t3, 0, 1); R[t2] <- get_c20(R[0]); R[t1] <- R[t1] * R[t2]; R[acc] <- R[acc] - R[t1]

Subroutine MakeMu20(dst, t1, t2, t3):                          # STRICTLY 4 regs {dst, t1, t2, t3}; <= 80 steps
    MakeDotB2(dst, t1, t2, t3, 0)                              # dst=G20'
    SelfDot(t1, t2, 0); R[t1] <- (R[t1] + 8) >> 4              # t1=M0
    R[dst] <- R[dst] << 26; RDiv1(dst, t1, t2)                 # dst=mu20

Subroutine MakeMu21(dst, t1, t2, t3, t4):                      # STRICTLY 5 regs {dst, t1..t4}; <= 178 steps
    MakeMu10(dst, t1, t2)                                      # dst=mu10
    MakeDotB2(t1, t2, t3, t4, 0)                               # t1=G20'
    R[t2] <- R[t1] >> 4; MulQ30(dst, dst, t2)                  # dst=term10; t1 STILL = G20'
    R[t2] <- get_q10(R[0]); R[t1] <- -(R[t2] * R[t1])          # t1 = -q10 * G20'
    AddDotB2Col1(t1, t2, t3, t4)                               # t1 = <b2', B_in[1]> - q10*G20' = G21'
    R[t1] <- R[t1] >> 4; R[dst] <- R[t1] - R[dst]              # dst=s1c
    R[t1] <- get_M1(R[0]); R[dst] <- R[dst] << 30; RDiv1(dst, t1, t2)  # dst=mu21

Subroutine MakeG22p(dst, t1, t2, t3):                          # ||b2'||^2, STRICTLY 4 regs {dst,t1,t2,t3}; 61 steps
    R[dst] <- 0
    for r = 0 .. 3:
        R[t1] <- B_in[2][r]
        R[t2] <- get_c21(R[0]); R[t3] <- B_in[1][r]; R[t2] <- R[t2] * R[t3]; R[t1] <- R[t1] - R[t2]
        R[t2] <- get_c20(R[0]); R[t3] <- B_in[0][r]; R[t2] <- R[t2] * R[t3]; R[t1] <- R[t1] - R[t2]
        R[t1] <- R[t1] * R[t1]; R[dst] <- R[dst] + R[t1]
```

---

## 3. Main Algorithm (Strict 7-Register `R[0..6]` Schedule)

Input: full-rank integer matrix `B_in ∈ ℤ^{k×k}` given by its `k` read-only columns `B_in[0], …, B_in[k-1]`, with `1 ≤ k ≤ 4`, `det B_in ≠ 0`, and `|B_in[c][r]| < 2¹⁷`. Output: a nonzero lattice vector `v ∈ L = B_in · ℤ^k`. Every instruction operates strictly on `R[0..6]` (`7 × 64 = 448` bits total):

```
Algorithm OnePassPico_227022(B_in, k):
    if k <= 3:                                                 # ||B_in[0]||_2^2 <= 3*131071^2 < 227022^2 ALWAYS!
        for r = 0 .. k-1: R[r] <- B_in[0][r]                   # <= 3 regs, <= 12 steps
        return (R[0], ..., R[k-1])

    # === Stage 1 (j = 1, k = 4): check G00, exact size-reduce b1 wrt b0, pack (q10, M1) into R[0] ===
    SelfDot(1, 2, 0)                                           # R[1] = G00
    if R[1] <= THRESH_SQ:
        for r = 0 .. 3: R[r+1] <- B_in[0][r]
        return (R[1], R[2], R[3], R[4])
    SelfDot(2, 3, 1); Dot(3, 4, 5, 1, 0)                       # R[2]=G11, R[3]=G10
    R[4] <- R[3]; RDiv1(4, 1, 5)                               # R[4]=q10 (|q10| <= 1)
    if R[4] != 0:
        R[5] <- R[3]                                           # old_G10
        R[6] <- R[4] * R[1]; R[3] <- R[3] - R[6]               # R[3]=G10'
        R[5] <- R[5] + R[3]; R[5] <- R[4] * R[5]; R[2] <- R[2] - R[5]  # R[2]=G11' <= G11
    if R[2] <= THRESH_SQ:                                      # Early exit: R[0]=q10, R[1..4]=v, R[5,6]=scratch
        R[0] <- R[4]
        for r = 0 .. 3: R[5] <- B_in[1][r]; R[6] <- B_in[0][r]; R[6] <- R[0]*R[6]; R[r+1] <- R[5] - R[6]
        return (R[1], R[2], R[3], R[4])
    R[0] <- R[4] + 2                                           # pack q10 into R[0] bits 0..2
    R[4] <- (R[1] + 8) >> 4                                    # R[4]=M0 (e0 = 4)
    R[3] <- R[3] << 26; RDiv1(3, 4, 5)                         # R[3]=mu10
    FPMulSqSh7(5, 4, 3, 6)                                     # R[5]=FPMulSqSh7(M0, mu10)
    R[2] <- (((R[2] << 20) - R[5]) + (1 << 23)) >> 24          # R[2]=M1 (e1 = 4)
    R[0] <- R[0] | (R[2] << 16)                                # pack M1 into R[0] bits 16..47

    # === Stage 2 (j = 2): ONLY R[0]=(q10, M1) live! Compute & pack (c21, c20), check G22' ===
    Dot(1, 2, 3, 2, 0); Dot(2, 3, 4, 2, 1)                     # R[1]=<b2,b0>, R[2]=<b2,B_in[1]>
    R[3] <- get_q10(R[0]); R[3] <- R[3] * R[1]; R[2] <- R[2] - R[3]  # R[2]=<b2,b1'>
    MakeMu10(3, 4, 5)                                          # R[3]=mu10
    R[4] <- R[1] >> 6; MulQ30(3, 3, 4)                         # R[3]=MulQ30(mu10, s0)
    R[2] <- (R[2] >> 6) - R[3]                                 # R[2]=s1
    R[2] <- R[2] << 2; R[3] <- get_M1(R[0]); RDiv1(2, 3, 4)    # R[2]=q21=c21 (|c21| <= 2)
    R[3] <- (R[2] + 4) << 3; R[0] <- R[0] | R[3]               # pack c21 into R[0] bits 3..6 (preserves R[2]=c21!)
    Dot(3, 4, 5, 1, 0); SelfDot(4, 5, 0)                       # R[3]=G10, R[4]=G00
    R[5] <- get_q10(R[0]); R[5] <- R[5] * R[4]; R[3] <- R[3] - R[5]  # R[3]=G10'
    R[3] <- R[2] * R[3]; R[1] <- R[1] - R[3]                   # R[1]=G20 - q21*G10'
    RDiv1(1, 4, 5)                                             # R[1]=q20
    R[3] <- get_q10(R[0]); R[2] <- R[2] * R[3]; R[1] <- R[1] - R[2]  # R[1]=c20=q20-q21*q10 (|c20| <= 5)
    R[0] <- R[0] | ((R[1] + 8) << 7)                           # pack c20 into R[0] bits 7..11
    MakeG22p(1, 2, 3, 4)                                       # R[1]=G22'
    if R[1] <= THRESH_SQ:                                      # Early exit: R[0]=pack, R[1..4]=v, R[5,6]=scratch
        for r = 0 .. 3:
            R[r+1] <- B_in[2][r]
            R[5] <- get_c21(R[0]); R[6] <- B_in[1][r]; R[5] <- R[5]*R[6]; R[r+1] <- R[r+1] - R[5]
            R[5] <- get_c20(R[0]); R[6] <- B_in[0][r]; R[5] <- R[5]*R[6]; R[r+1] <- R[r+1] - R[5]
        return (R[1], R[2], R[3], R[4])

    # === Stage 3 (j = 3): ONLY R[0]=(q10, c21, c20, M1) live! All R[1..6] FREE! ===
    # Step 3a: compute s1 -> R[1]
    Dot(2, 3, 4, 3, 0); Dot(1, 3, 4, 3, 1)                     # R[2]=G30, R[1]=<b3,B_in[1]>
    R[3] <- get_q10(R[0]); R[3] <- R[3] * R[2]; R[1] <- R[1] - R[3]  # R[1]=G31
    MakeMu10(3, 4, 5); R[2] <- R[2] >> 6; MulQ30(3, 3, 2)
    R[1] <- (R[1] >> 6) - R[3]                                 # R[1]=s1 (R[2..6] FREE!)
    # Step 3b: compute term21 = MulQ30(mu21, s1) -> R[1] (R[2..6] = 5 regs free for MakeMu21!)
    MakeMu21(2, 3, 4, 5, 6); MulQ30(1, 2, 1)                   # R[1]=term21 (R[2..6] FREE!)
    # Step 3c: compute s2 = (G32>>6) - term21 - MulQ30(mu20, G30>>6) -> R[1]
    MakeDotB2(2, 3, 4, 5, 3); R[1] <- (R[2] >> 6) - R[1]       # R[1]=(G32>>6) - term21
    MakeMu20(2, 3, 4, 5); Dot(3, 4, 5, 3, 0)
    R[3] <- R[3] >> 6; MulQ30(2, 2, 3); R[1] <- R[1] - R[2]    # R[1]=s2 (R[2..6] FREE!)
    # Step 3d: compute M2 -> R[2] (MakeMu21 FIRST in R[2..6], then G22p & MakeMu20 in R[3..6]), pack q32!
    MakeMu21(2, 3, 4, 5, 6)                                    # R[2]=mu21
    R[3] <- get_M1(R[0]); FPMulSqSh7(2, 3, 2, 4)               # R[2]=FPMulSqSh7(M1, mu21)
    MakeG22p(3, 4, 5, 6); R[2] <- (R[3] << 20) - R[2]          # R[2]=(G22'<<20) - term1_sq
    MakeMu20(3, 4, 5, 6); SelfDot(4, 5, 0); R[4] <- (R[4] + 8) >> 4  # R[3]=mu20, R[4]=M0
    FPMulSqSh7(3, 4, 3, 5)                                     # R[3]=FPMulSqSh7(M0, mu20)
    R[2] <- ((R[2] - R[3]) + (1 << 22)) >> 23                  # R[2]=M2 (e2 = 3)
    R[1] <- R[1] << 3; RDiv1(1, 2, 3)                          # R[1]=q32 (|q32| <= 3)
    R[0] <- R[0] | ((R[1] + 4) << 12)                          # pack q32 into R[0] bits 12..15

    # Step 3e: compute q31 -> R[2], retaining G30' in R[1] (ONLY R[0] live entering 3e!)
    Dot(1, 2, 3, 3, 0); Dot(2, 3, 4, 3, 1)                     # R[1]=G30, R[2]=<b3,B_in[1]>
    R[3] <- get_q10(R[0]); R[3] <- R[3] * R[1]; R[2] <- R[2] - R[3]  # R[2]=G31
    MakeDotB2(3, 4, 5, 6, 0)                                   # R[3]=G20'
    R[4] <- get_q32(R[0]); R[4] <- R[4] * R[3]; R[1] <- R[1] - R[4]  # R[1]=G30' = G30 - q32*G20'
    R[4] <- get_q10(R[0]); R[3] <- -(R[4] * R[3])              # R[3]=-q10*G20'
    AddDotB2Col1(3, 4, 5, 6)                                   # R[3]=G21'
    R[4] <- get_q32(R[0]); R[3] <- R[4] * R[3]; R[2] <- R[2] - R[3]  # R[2]=G31' = G31 - q32*G21'
    MakeMu10(3, 4, 5); R[4] <- R[1] >> 6; MulQ30(3, 3, 4)
    R[2] <- (R[2] >> 6) - R[3]                                 # R[2]=s1
    R[2] <- R[2] << 2; R[3] <- get_M1(R[0]); RDiv1(2, 3, 4)    # R[2]=q31 (|q31| <= 4)

    # Step 3f: compute exact q30 using R[1]=G30' and R[2]=q31, compose (d2,d1,d0) and repack R[0]!
    Dot(3, 4, 5, 1, 0); SelfDot(4, 5, 0)                       # R[3]=G10, R[4]=G00
    R[5] <- get_q10(R[0]); R[5] <- R[5] * R[4]; R[3] <- R[3] - R[5]  # R[3]=G10'
    R[3] <- R[2] * R[3]; R[1] <- R[1] - R[3]                   # R[1]=G30'' = G30' - q31*G10'
    RDiv1(1, 4, 5)                                             # R[1]=q30 (|q30| <= 6)
    R[3] <- get_q32(R[0])                                      # R[3]=d2=q32 (|d2| <= 3)
    R[4] <- get_c21(R[0]); R[4] <- R[2] - R[3] * R[4]          # R[4]=d1=q31-q32*c21 (|d1| <= 10)
    R[5] <- get_q10(R[0]); R[5] <- R[1] - R[2] * R[5]
    R[6] <- get_c20(R[0]); R[5] <- R[5] - R[3] * R[6]          # R[5]=d0=q30-q31*q10-q32*c20 (|d0| <= 25)
    R[0] <- (R[3] + 4) | ((R[4] + 16) << 4) | ((R[5] + 32) << 9)  # repack R[0] = (d2,d1,d0) (< 2^15)

    # Step 3g: compute G33' -> R[1]; if <= THRESH_SQ write v=b3' into R[1..4], else return B_in[0]!
    R[1] <- 0
    for r = 0 .. 3:
        R[2] <- B_in[3][r]
        R[3] <- get_d2(R[0]); R[4] <- B_in[2][r]; R[3] <- R[3]*R[4]; R[2] <- R[2] - R[3]
        R[3] <- get_d1(R[0]); R[4] <- B_in[1][r]; R[3] <- R[3]*R[4]; R[2] <- R[2] - R[3]
        R[3] <- get_d0(R[0]); R[4] <- B_in[0][r]; R[3] <- R[3]*R[4]; R[2] <- R[2] - R[3]
        R[2] <- R[2] * R[2]; R[1] <- R[1] + R[2]
    if R[1] <= THRESH_SQ:                                      # Early exit: R[0]=pack_d, R[1..4]=v, R[5,6]=scratch
        for r = 0 .. 3:
            R[r+1] <- B_in[3][r]
            R[5] <- get_d2(R[0]); R[6] <- B_in[2][r]; R[5] <- R[5]*R[6]; R[r+1] <- R[r+1] - R[5]
            R[5] <- get_d1(R[0]); R[6] <- B_in[1][r]; R[5] <- R[5]*R[6]; R[r+1] <- R[r+1] - R[5]
            R[5] <- get_d0(R[0]); R[6] <- B_in[0][r]; R[5] <- R[5]*R[6]; R[r+1] <- R[r+1] - R[5]
        return (R[1], R[2], R[3], R[4])
    for r = 0 .. 3: R[r+1] <- B_in[0][r]                       # Normal exit: ||B_in[0]||_2 < 7 * |det B|^{1/4}
    return (R[1], R[2], R[3], R[4])
```

---

## 4. Rigorous Proof of Correctness, Packing Safety, Overflow Freedom & Length Bound

Fix any `1 ≤ k ≤ p ≤ 4` and any full-rank `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[c][r]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B_in[c][r]| ≤ 131,071`). The algorithm is deterministic (`Pr = 1 ≥ 99/100`), computes exact integer Gram–Schmidt size-reduction coefficients `(q₁₀, M₀, μ₁₀, M₁, c₂₁, c₂₀, μ₂₀, μ₂₁, M₂, q₃₂, q₃₁, q₃₀, d₂, d₁, d₀)` via on-demand recomputation from `R[0]` and read-only `B_in`, and returns column `j` (`j ∈ {0, 1, 2, 3}`) of a unit upper-triangular unimodular change of basis `B_in · U` (`det U = 1`, `u_j ≠ 0`), so `v ∈ L \ {0}` unconditionally.

Let `M₂ := 4 · 131,071² = 68,718,428,164 < 2³⁶`, `G₂ := 227,022² = 51,538,988,484`, `G₂⁺ := G₂ + 1 = 51,538,988,485`, and `d := |det B_in| ∈ ℤ_{≥ 1}`.

### 4.1 Algebraic equivalence of on-demand recomputation & `R[0]` bit-packing safety
- `MakeMu10` recomputes `G10' = ⟨B_in[1], B_in[0]⟩ - q₁₀ ‖B_in[0]‖₂²` and `M0 = (G00 + 8) >> 4`, yielding bit-identical `mu10`.
- `MakeDotB2(col)` computes `⟨b₂', B_in[col]⟩ = ⟨B_in[2], B_in[col]⟩ - c₂₁ ⟨B_in[1], B_in[col]⟩ - c₂₀ ⟨B_in[0], B_in[col]⟩` (`G20'` for `col = 0`, `G32` for `col = 3`). `AddDotB2Col1` adds `⟨b₂', B_in[1]⟩` to `-q₁₀ G20'`, yielding exact `G21' = ⟨b₂', B_in[1] - q₁₀ B_in[0]⟩`.
- `Step 3d` evaluates `((G22' << 20) - FPMulSqSh7(M1, mu21) - FPMulSqSh7(M0, mu20) + 2²²) >> 23`, matching `(G22' << 20) - term0 - term1` identically by integer commutativity of subtraction (`0 ≤ term0, term1 < 2⁵⁵`, `(G22' << 20) - term1 > 0`).
- **Bit-packing safety in `R[0]`:** Proven quotient bounds are `|q₁₀| ≤ 1` (`q₁₀+2 ∈ [1,3] ⊂ [0,7]`), `|c₂₁| ≤ 2` (`c₂₁+4 ∈ [2,6] ⊂ [0,15]`), `|c₂₀| ≤ 5` (`c₂₀+8 ∈ [3,13] ⊂ [0,31]`), `|q₃₂| ≤ 3` (`q₃₂+4 ∈ [1,7] ⊂ [0,15]`), and `M₁ ∈ [2,147,461,337, 4,294,901,760] ⊂ (2³⁰, 2³²)`. All five fields are strictly disjoint in bits `0..47` (`R[0] < 2⁴⁸ ≪ 2⁶³`, justifying mask-free `R[0] >> 16`) and each field is written once into zero bits. Repacked `pack_d` has `|d₂| ≤ 3` (`d₂+4 ∈ [1,7]`), `|d₁| ≤ 10` (`d₁+16 ∈ [6,26]`), `|d₀| ≤ 25` (`d₀+32 ∈ [7,57]`), occupying strictly disjoint bits `0..14` (`R[0] < 2¹⁵`, justifying mask-free `(R[0] >> 9) - 32`).

### 4.2 Exact precision, zero signed 64-bit overflow & length proof `‖v‖₂ ≤ 227,022 · d^{1/k}`
Because `r_i* = dist(B_in[i], span(B_in[0..i-1]))² ≤ ‖B_in[i]‖₂² ≤ M₂` unconditionally for all `i`:
- **Stage 1:** `M0 ∈ [3,221,186,780, 4,294,901,760] ⊂ [2³¹, 2³²)` (`eps_M0 < 1.56 × 10⁻¹⁰`), `|G10|/G00 ≤ √(M₂/G₂⁺) < 1.1548 ⇒ |q₁₀| ≤ 1`, exact `|μ₁₀| ≤ 1/2`, `r₁* ≥ G₂⁺ - M₂/4 = 34,359,381,444`, `eps_mu10 < 5.5 × 10⁻¹⁰`, `M1 ∈ [2,147,461,337, 4,294,901,760] ⊂ (2³⁰, 2³²)` (`eps_M1 < 1.9 × 10⁻⁹`).
- **Stage 2:** `|μ₂₁| ≤ √(M₂/r₁*) < 1.4143 ⇒ |q₂₁| ≤ 1` (conservatively `≤ 2`), `err(q₂₁) < 7.7 × 10⁻⁹ ≪ 10⁻⁷ ⇒ |μ₂₁| ≤ 1/2 + 10⁻⁷`, exact `|μ₂₀| ≤ 1/2` (`|q₂₀| ≤ 3`, `|c₂₀| ≤ 5`), `r₂* ≥ G₂⁺ - (1/2 + 2×10⁻⁷) M₂ = 17,179,760,659.31`, `eps_mu21 < 3.0 × 10⁻⁹`, `M2 ∈ [2,147,470,047, 8,589,803,557] ⊂ (2³⁰, 2³³)` (`eps_M2 < 1.7 × 10⁻⁸`).
- **Stage 3:** `|μ₃₂| ≤ √(M₂/r₂*) < 2.0001 ⇒ |q₃₂| ≤ 2` (conservatively `≤ 3`), `err(q₃₂) < 7.5 × 10⁻⁸ < 10⁻⁷ ⇒ |μ₃₂| ≤ 1/2 + 10⁻⁷`; after `q₃₂`, `|G30'| ≤ 2.5 M₂`, `|G31'| ≤ 3.26 M₂`, `|q₃₁| ≤ 4`, `err(q₃₁) < 1.4 × 10⁻⁸ < 10⁻⁷ ⇒ |μ₃₁| ≤ 1/2 + 10⁻⁷`; exact `|μ₃₀| ≤ 1/2` (`|q₃₀| ≤ 6`, `|d₂| ≤ 3`, `|d₁| ≤ 10`, `|d₀| ≤ 25`, `|v[r]| ≤ 5,111,769 < 2²³`, `G33' < 2⁴⁸ ≪ 2⁶³`).
- **Zero signed 64-bit overflow:** Every `MulQ30` product has `|p| < 2^{60.4} < 2⁶²` (`p + 2²⁹ ∈ [-2⁶³, 2⁶³ - 1]`); every `FPMulSqSh7` uses `M0, M1 < 2³²` (`M · mu2 < 2^{61.1} < 2⁶³`); every `RDiv1` has `den > 0` and `|num| + den/2 < 2^{61.1} < 2⁶³`; `G11' << 20`, `G22' << 20 < 2⁵⁷`.
- **Length guarantee on EVERY exit:**
  1. `k ≤ 3`: `‖B_in[0]‖₂² ≤ 3 · 131,071² = 51,538,821,123 < 51,538,988,484 = 227,022² ⇒ ‖v‖₂ < 227,022 ≤ 227,022 · d^{1/k}`.
  2. Any `k = 4` early exit (`G00`, `G11'`, `G22'`, `G33' ≤ 227,022²`): `‖v‖₂ ≤ 227,022 ≤ 227,022 · d^{1/4}`.
  3. `k = 4` normal exit (returning `B_in[0]`): `r₃* = G33' - μ₃₂² r₂* - μ₃₁² r₁* - μ₃₀² r₀* ≥ G₂⁺ - (3/4 + 4×10⁻⁷) M₂ = 139,874.63 > 139,874`, giving `d² = r₀* r₁* r₂* r₃* > 4.2553 × 10³⁶ > 3.8682 × 10³⁶ = M₂⁴ / 7⁸`, so **`‖B_in[0]‖₂ < 7 · d^{1/4} ≪ 227,022 · d^{1/4}`**!

---

## 5. Worst-Case Work Bound: `W = 1,600` Steps

The algorithm is **100% straight-line code (0 loops, 0 loop overhead)**. Note that in Step 3g, taking the `G33' <= THRESH_SQ` early-exit branch recomputes `v[0..3]` (`72` steps) vs copying `B_in[0]` (`8` steps) on normal exit, making the **Stage 3 early-exit path** the global worst-case execution path (`k ≤ 3` takes `≤ 12`; Stage 1 early exit `≤ 108`; Stage 2 early exit `≤ 356`; Stage 3 normal exit `≤ 1,475`):

| Stage / Step | Exact Strict Load-Store Operation Breakdown | Worst-Case Steps |
| :--- | :--- | :---: |
| Stage 1 (`j = 1`) | `k<=3`(2) + `SelfDot0`(13) + `early`(2) + `SelfDot1`(13) + `Dot10`(17) + `move+RDiv1`(8) + `q10!=0` & alg `G10,G11`(8) + `early`(2) + `pack q10`(1) + `M0`(2) + `mu10`(8) + `FPMulSqSh7`(5) + `M1`(4) + `pack M1`(2) | **`87`** |
| Stage 2 (`j = 2`) | `Dot20`(17) + `Dot21-q10*G20`(21) + `MakeMu10`(44) + `s0/MulQ30/s1`(6) + `q21`(9) + `pack c21`(3) + `Dot10+SelfDot0+G10'`(34) + `q20`(9) + `c20`(4) + `pack c20`(3) + `MakeG22p`(61) + `early`(2) | **`213`** |
| Stage 3a (`s1 -> R[1]`) | `Dot30`(17) + `Dot31-q10*G30`(21) + `MakeMu10`(44) + `s0/MulQ30/s1`(6) | **`88`** |
| Stage 3b (`term21 -> R[1]`) | `MakeMu21`(178) + `MulQ30`(3) | **`181`** |
| Stage 3c (`s2 -> R[1]`) | `MakeDotB2(3)`(61) + `shr/sub`(2) + `MakeMu20`(80) + `Dot30`(17) + `shr/MulQ30/sub`(5) | **`165`** |
| Stage 3d (`M2 -> R[2], q32`) | `MakeMu21`(178) + `get_M1+FPMulSqSh7`(6) + `MakeG22p`(61) + `shl/sub`(2) + `MakeMu20`(80) + `M0`(15) + `FPMulSqSh7`(5) + `M2`(3) + `q32`(8) + `pack q32`(3) | **`361`** |
| Stage 3e (`q31 -> R[2]`) | `Dot30+Dot31+G31`(38) + `MakeDotB2(0)`(57) + `G30'`(5) + `-q10*G20'`(4) + `AddDotB2Col1`(58) + `G31'`(5) + `MakeMu10`(44) + `s1`(6) + `q31`(9) | **`226`** |
| Stage 3f (`q30, pack_d`) | `Dot10+SelfDot0+G10'`(34) + `G30''+q30`(9) + `d2,d1,d0`(17) + `pack_d`(7) | **`67`** |
| Stage 3g (`G33'` + early `v`) | `G33'`(77: `1 + 4×19`) + `cmp/br`(2) + write `v[0..3]` in `R[1..4]`(72: `4×18`) | **`151`** |
| **Core arithmetic, packing, inner products, checks & memory subtotal** | | **`1,539`** |
| Immediate-load / scalar move cushion | | **`61`** |
| **Total worst-case work** | | **`1,600`** |

Thus **`W = 1,600`** holds across every eligible basis (`1,600 ≪ 2⁴⁸`).

---

## 6. Worst-Case Working Space Bound: `S = 448` Bits (7 Words)

Beyond the read-only input `B_in` and `k`, all subroutines are non-recursive/inlined (0 call-stack words), inner `r = 0..3` sums are unrolled (0 loop-counter words), and every single live scalar, packed state word, temporary, loaded input coordinate, and output coordinate `v[0..3]` fits strictly inside **7 signed 64-bit registers `R[0..6]`** (`7 × 64 = 448` bits `≪ 2³²`):

| Execution Point | Live Preserved Registers | Helper / Scratch Slice | Total Words |
| :--- | :--- | :--- | :---: |
| `k ≤ 3` exit | `R[0..k-1]` (`v[0..k-1]`, `≤ 3`) | none | **`≤ 3`** |
| Stage 1 (`j = 1`) & Stage 1 early exit | `R[1..4]` (`G00, G11', G10', q10`) | `R[5, 6]`; early exit: `R[0]=q10, R[1..4]=v, R[5,6]` | **`7`** |
| Stage 2 (`j = 2`) & Stage 2 early exit | `R[0]=(q10,M1)` + `R[1..2]` (`G20, G21/s1`) | `R[3..5]` (`MakeMu10`, `Dot`); `MakeG22p` in `R[1..4]`; early exit: `R[0], R[1..4]=v, R[5,6]` | **`7`** |
| Stage 3a (`s1`) & Stage 3b (`term21`) | `R[0]=pack`, `R[1]=s1` (in 3b) | 3a: `R[1..5]`; 3b: `MakeMu21` strictly in `R[2..6]` (`5` regs) | **`7`** |
| Stage 3c (`s2`) & Stage 3d (`M2`, `q32`) | `R[0]=pack`, `R[1]=term21/s2`, `R[2]=r2_part` (in 3d) | 3c: `MakeDotB2(3)` & `MakeMu20` in `R[2..5]`; 3d: `MakeMu21` in `R[2..6]`, then `MakeG22p` & `MakeMu20` strictly in `R[3..6]` (`4` regs) | **`7`** |
| Stage 3e (`q31`) & Stage 3f (`q30`, `pack_d`) | `R[0]=pack`, `R[1]=G30'`, `R[2]=G31'/q31` | 3e: `MakeDotB2(0)` & `AddDotB2Col1` strictly in `R[3..6]` (`4` regs); 3f: `R[3..6]` | **`7`** |
| Stage 3g (`G33'` & early / normal exit) | `R[0]=pack_d`, `R[1]=G33'` (dead once exit starts) | `G33'`: `R[1..4]`; early exit writes `v[0..3]` into `R[1..4]` using `R[5,6]`; normal exit writes `R[1..4]` | **`7`** |

Every single instruction stays strictly within **7 signed 64-bit words = 448 bits**.

---

## 7. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `1,600` elementary signed 64-bit integer steps
- **Worst-case space `S`**: `448` bits (`7 × 64-bit` words)
- **Length multiplier `γ`**: `227,022 / 1` (exact rational `227,022 = ⌈√3 · (2¹⁷ - 1)⌉`)
- **Success probability**: `1` (deterministic `≥ 99%`)
