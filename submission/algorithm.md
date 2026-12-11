# Original-Frame One-Pass Gram–Schmidt Reduction (`PureMuOnePass227k`) — Certificate `(4, 360, 384, 227022/1)`

This submission certifies the tuple **`(n, W, S, γ) = (4, 360, 384, 227022/1)`** for the
deterministic, straight-line, pure integer algorithm **`PureMuOnePass227k`**. It covers
every eligible integer basis through cutoff `n = 4` (every actual dimension `k` and
precision `p` with `1 ≤ k ≤ p ≤ 4`, `det(B) ≠ 0`, `|B[i, j]| < 2^{⌈p/4⌉+16} = 131,072`)
and therefore also covers cutoff `n = 2`.

## Architectural Overview

For every eligible basis with `k ∈ {1, 2, 3}`, the first column already satisfies
`‖B_in[0]‖₂ ≤ √3 · 131,071 = 227,021.65 < 227,022 ≤ 227,022 · |det B_in|^{1/k}`. For
`k = 4`, whenever `|det B_in| ≥ 2`, the first column likewise satisfies
`‖B_in[0]‖₂ ≤ 2 · 131,071 = 262,142 < 227,022 · 2^{1/4} = 269,976.18`. Thus the *only*
nontrivial case is a `4 × 4` unimodular basis (`|det B_in| = 1`) whose first column
exceeds `227,022` (`‖B_in[0]‖₂² > T = 227,022² = 51,538,988,484 > 0.75 D₁`, where
`D₁ = 4 · 131,071² = 68,718,428,164`).

`PureMuOnePass227k` resolves this case in a single straight-line pass (zero loops, zero
swaps, zero working basis or Gram matrix stored in memory) using **at most `384` bits of
working space** (`6 × 64`-bit slots, verified line-by-line) and **at most `345 ≤ 360`
elementary steps**:

1. **Invariance of the orthogonal frame `(b₀*, b₁*, b₂*)`:** Size-reducing `b₁` against `b₀`
   and `b₂` against `(b₁', b₀)` does not change `(b₀*, b₁*, b₂*)` or the lattice spanned by
   `(B_in[0], B_in[1], B_in[2])`. Computing raw Gram–Schmidt coefficients
   `(μ₁₀, μ₂₀, μ₂₁)` in Q27 (`MU_SH = 27`) directly against the read-only input columns
   `B_in[0..2]` allows `B_in[3]` to be reduced directly to
   `v = B_in[3] - c₂ B_in[2] - c₁ B_in[1] - c₀ B_in[0]` with zero intermediate column
   buffers and zero basis-change back-substitution.
2. **2-step in-place truncating `FracQ27(S, R) = (S << 27) / R` & exact `√rᵢ` cancellation:**
   Because `D₁ · 2²⁷ = 9,223,231,299,903,291,392 < 2⁶³ - 1 = 9,223,372,036,854,775,807`
   (by `1.407 × 10¹⁴` units!), truncating division `(S << 27) / R` runs **in-place** in a
   single 64-bit register `r5` (zero `den >> 1` temporary!), achieves `e_μ = 2⁻²⁷ = 7.451 × 10⁻⁹`
   in only `2` steps, and every `MulQ27` cancels `√rᵢ` identically
   (`|μ · S| ≤ 9.223232 × 10¹⁸ < 2⁶³ - 1` with `> 1.404 × 10¹⁴` units slack!).
3. **3-word persistent state (`192` bits) across steps (`384`-bit peak):** Packing
   `((G₀₀ - T) >> 9, μ₂₁)` (`25 + 29 = 54` bits), `(R₁ >> 8, R₂ >> 8)` (`28 + 28 = 56` bits),
   and `(μ₁₀, μ₂₀)` (`29 + 29 = 58` bits) into three 64-bit words leaves `192` bits of
   scratch registers free at every step, keeping peak working space strictly `≤ 384` bits
   at **every single instruction** while proving `‖b₃'''‖₂² ≤ 51,538,925,604 < 51,538,988,484 = T`
   (`+62,880` integer margin) whenever `|det B_in| = 1`.

---

## 1. Fixed-Point Primitives and Sub-Register Helpers

All 64-bit registers (`r0..r5`) are signed two's-complement integers (`[-2⁶³, 2⁶³ - 1]`);
32-bit sub-registers (`int32`, `[-2³¹, 2³¹ - 1]`) and 8-bit scalars (`int8`, `[-128, 127]`)
occupy explicit sub-slices of the 384-bit budget. Shifts `<<`, `>>` are 64-bit (or 32-bit
for `int32`) two's-complement register shifts (left-shift mod `2⁶⁴` reinterpreted signed;
arithmetic right-shift); `/` is integer division toward zero. Constants:
- `T = 227,022² = 51,538,988,484`, `T_S = T >> 8 = 201,324,173`,
- `MU_SH = 27` (`2²⁷ = 134,217,728`, `HALF_Q27 = 2²⁶ = 67,108,864`),
- `MASK28 = (1 << 28) - 1`, `MASK29 = (1 << 29) - 1`.

```
Primitive FracQ27(S, R -> r_dst):         # In-place in r_dst (zero extra reg!); |S << 27| < 2^63, R > 0; 2 steps
    r_dst <- S << 27
    r_dst <- r_dst / R                    # Truncation toward zero: |r_dst/2^27 - S/R| < 2^-27

Primitive MulQ27(mu, S -> r_dst):         # |mu * S| < 2^63; 2 steps
    r_dst <- (mu * S) >> 27

Primitive MulQ27_32(a32, b32 -> r5):      # Both operands fit in int32 (r5_lo, r5_hi = 64b); widening mul overwrites r5; 2 steps
    r5 <- ((int64)a32 * (int64)b32) >> 27

Primitive RoundQ27(mu):                   # Nearest integer (half-up); |mu/2^27 - q| <= 0.5; 2 steps
    return (mu + 67108864) >> 27

Primitive Sext32(x, w):                   # Sign-extend low w bits (w <= 29) into an int32 sub-register; 2 steps
    return ((int32)x << (32 - w)) >> (32 - w)

Primitive CDivRound32(num32, den32):      # All 3 vals (num32, den32, den32>>1) fit in int32 (96b <= 128b); <= 7 steps
    if num32 >= 0: return (num32 + (den32 >> 1)) / den32
    else:          return -((-num32 + (den32 >> 1)) / den32)

Primitive CDivRound64(num, den):          # den > 0; |num| + den/2 < 2^63; <= 7 steps (used only when >= 3 regs free)
    if num >= 0: return (num + (den >> 1)) / den
    else:        return -((-num + (den >> 1)) / den)

Helper Dot4(B_in, a, b -> r_dst):         # Unrolled 4-coord dot product using r5 as (t0:int32, t1:int32) -> prod:int64
    # a == b: 4 loads + 4 mul + 3 add = 11 steps; a != b: 8 loads + 4 mul + 3 add = 15 steps
    r_dst <- (int64)B_in[a][0] * (int64)B_in[b][0]
    r_dst <- r_dst + (int64)B_in[a][i] * (int64)B_in[b][i]   for i = 1, 2, 3 (unrolled)
```

---

## 2. Complete Straight-Line Algorithm `PureMuOnePass227k(B_in, k)`

**Input (read-only):** Dimension `k ∈ {1, 2, 3, 4}` and eligible full-rank integer basis
`B_in ∈ ℤ^{k×k}` with `|B_in[c][r]| ≤ 131,071`.
**Output:** Nonzero lattice vector `v ∈ L = B_in · ℤ^k` with `‖v‖₂ ≤ 227,022 · |det B_in|^{1/k}`.
**Working registers (peak `384` bits):** Six 64-bit register slots `r0..r5` (`384` bits total),
with `r5` (and `r4` when dead) partitioned into standard `int32` / `int8` sub-registers where
noted. Every instruction below is explicitly verified to fit within `384` bits.

```
Algorithm PureMuOnePass227k(B_in, k):
    # --- Dimension fast path (k in {1, 2, 3}) ---
    if k <= 3:
        return B_in[0]                    # ||B_in[0]||_2 <= sqrt(3)*131071 < 227022 <= 227022 * d^(1/k)

    # --- Step 0: Check column 0 (k == 4) ---
    Dot4(B_in, 0, 0 -> r0)                # r0 = G00
    if r0 <= T:
        return B_in[0]                    # ||B_in[0]||_2 <= 227022 <= 227022 * d^(1/4)

    # --- Step 1: Original-frame GS (mu10, R1) and exact check of b1' = B1 - q10*B0 ---
    Dot4(B_in, 1, 0 -> r1)                # r1 = G10
    Dot4(B_in, 1, 1 -> r2)                # r2 = G11
    FracQ27(r1, r0 -> r3)                 # r3 = mu10_raw (in-place in r3; 29-bit signed)
    MulQ27(r3, r1 -> r4)                  # r4 = MulQ27(mu10_raw, G10)
    r4 <- r2 - r4                         # r4 = R1
    r5 <- RoundQ27(r3)                    # r5 = q10 in {-1, 0, +1}
    # In-place exact G11' = G11 - 2*q10*G10 + q10^2*G00 (overwrites r1 = G10; ZERO 7th register!):
    if r5 > 0:
        r1 <- r1 << 1; r2 <- r2 - r1; r2 <- r2 + r0
    else if r5 < 0:
        r1 <- r1 << 1; r2 <- r2 + r1; r2 <- r2 + r0
    if r2 <= T:                           # Exact integer ||B1 - q10*B0||_2^2 <= T
        return [B_in[1][i] - r5 * B_in[0][i] for i = 0..3]
    r1 <- r4; r2 <- r3                    # Live: r0 = G00, r1 = R1, r2 = mu10_raw; Free: r3, r4, r5

    # --- Step 2: Original-frame GS (mu20, mu21, R2) and exact check of b2'' = B2 - q21*B1 - q20*B0 ---
    Dot4(B_in, 2, 0 -> r3)                # r3 = G20
    Dot4(B_in, 2, 1 -> r4)                # r4 = G21
    MulQ27(r2, r3 -> r5)                  # r5 = MulQ27(mu10_raw, G20)
    r4 <- r4 - r5                         # r4 = s21 = <B2, b1*>
    FracQ27(r3, r0 -> r5)                 # In-place in r5 (ZERO 7th reg!): r5 = mu20_raw (29-bit signed)
    MulQ27(r5, r3 -> r3)                  # r3 = MulQ27(mu20_raw, G20) (G20 dies)
    r2 <- (r2 << 29) | (r5 & MASK29)      # r2 = (mu10_raw [29b], mu20_raw [29b]) [58b <= 64b]
    FracQ27(r4, r1 -> r5)                 # In-place in r5 (ZERO 7th reg!): r5 = mu21_raw (29-bit signed)
    MulQ27(r5, r4 -> r4)                  # r4 = MulQ27(mu21_raw, s21) (s21 dies)
    r3 <- r3 + r4                         # r3 = mu20_raw*G20 + mu21_raw*s21
    r0 <- (((r0 - T) >> 9) << 29) | (r5 & MASK29)
                                          # r0 = (g00_off [25b unsigned], mu21_raw [29b signed]) [54b <= 64b]
    Dot4(B_in, 2, 2 -> r4)                # r4 = G22 (r4, r5 free)
    r3 <- r4 - r3                         # r3 = R2
    r1 <- ((r1 >> 8) << 28) | ((r3 >> 8) & MASK28)
                                          # r1 = (R1_s [28b unsigned], R2_s [28b unsigned]) [56b <= 64b]
    # Live persistent: r0, r1, r2 (192 bits). Free: 192 bits (holds int8 q21, q20 + int64 nv2 + 64b scratch = 336b <= 384b):
    q21: int8 <- RoundQ27(Sext32(r0, 29)) # |q21| <= 1
    q20: int8 <- RoundQ27(Sext32(r2, 29) - q21 * (int32)(r2 >> 29))   # |q20| <= 2
    nv2: int64 <- 0
    for i = 0, 1, 2, 3 (unrolled):        # Exact integer ||B2 - q21*B1 - q20*B0||_2^2
        t0: int32 <- B_in[2][i] - q21 * B_in[1][i] - q20 * B_in[0][i]  # |t0| <= 4*M < 2^20; uses t1:int32 for load
        nv2 <- nv2 + (int64)t0 * (int64)t0                              # Widening int64 square overwrites (t0, t1)
    if nv2 <= T:                          # Early exit: r0, r1, r2 dead; emit v2[0..3]
        return [B_in[2][i] - q21 * B_in[1][i] - q20 * B_in[0][i] for i = 0..3]

    # --- Step 3: Direct original-frame GS reduction of B3 against (B2, B1, B0) ---
    # Live persistent: r0=(g00_off, mu21_raw), r1=(R1_s, R2_s), r2=(mu10_raw, mu20_raw). Free: r3, r4, r5
    Dot4(B_in, 3, 0 -> r3)                # r3 = g30
    Dot4(B_in, 3, 1 -> r4)                # r4 = g31
    MulQ27(r2 >> 29, r3 -> r5)            # r5 = MulQ27(mu10_raw, g30)
    r4 <- r4 - r5                         # r4 = s31 = <B3, b1*>
    r3 <- ((r3 >> 8) << 29) | ((r4 >> 8) & MASK29)
                                          # r3 = (g30_s [29b signed], s31_s [29b signed]) [58b <= 64b]
    Dot4(B_in, 3, 2 -> r4)                # r4 = g32
    r4 <- r4 >> 8                         # r4 = g32_s (fits in int32)
    # 32-bit sub-register multiplies in r5 = (r5_lo: int32, r5_hi: int32) -> int64 result in r5:
    r5_hi: int32 <- (int32)(r3 >> 29); r5_lo: int32 <- Sext32(r2, 29)
    MulQ27_32(r5_lo, r5_hi -> r5)         # MulQ27(mu20_raw, g30_s)
    r4 <- r4 - r5
    r5_lo: int32 <- Sext32(r0, 29); r5_hi: int32 <- Sext32(r3, 29)
    MulQ27_32(r5_lo, r5_hi -> r5)         # MulQ27(mu21_raw, s31_s)
    r4 <- r4 - r5                         # r4 = s32_s (|s32_s| < 2^29.1, fits in int32!)
    # CDivRound32 uses 3 x int32 (96b <= 128b in dead r4 + r5):
    c2: int8 <- CDivRound32((int32)r4, (int32)(r1 & MASK28))   # |c2| <= 2; R2_s now dies
    r1 <- r1 >> 28                        # r1 = R1_s (fits in int32)
    r5_lo: int32 <- Sext32(r0, 29); r5_hi: int32 <- (int32)r1  # Explicit mov to r5_hi counted!
    MulQ27_32(r5_lo, r5_hi -> r5)         # <B2, b1*> >> 8 = mu21_raw * R1_s >> 27 (fits in int32)
    r5 <- (int64)Sext32(r3, 29) - (int64)c2 * r5   # s31_s' (|s31_s'| < 2^30.1, fits in int32!)
    c1: int8 <- CDivRound32((int32)r5, (int32)r1)  # |c1| <= 4; R1_s, mu21_raw, s31_s now die
    r1 <- T_S + ((r0 >> 29) << 1)         # r1 = G00_s (r0 now dies!)
    r3 <- r3 >> 29                        # r3 = g30_s
    r5_lo: int32 <- Sext32(r2, 29); r5_hi: int32 <- (int32)r1  # Explicit mov to r5_hi counted!
    MulQ27_32(r5_lo, r5_hi -> r5)         # <B2, b0> >> 8
    r3 <- r3 - (int64)c2 * r5
    r5_lo: int32 <- (int32)(r2 >> 29); r5_hi: int32 <- (int32)r1 # Explicit mov to r5_hi counted!
    MulQ27_32(r5_lo, r5_hi -> r5)         # <B1, b0> >> 8
    r3 <- r3 - (int64)c1 * r5             # r3 = g30_s''
    c0: int8 <- CDivRound64(r3, r1)       # |c0| <= 8; r0, r4, r5 free; r1, r2, r3 now all die!

    # Live: c2, c1, c0 (3 x int8 = 24b), v[0..3] (4 x int32 = 128b), nv (int64 = 64b), scratch t0,t1 (128b) = 344b
    nv: int64 <- 0
    for i = 0, 1, 2, 3 (unrolled):
        v[i]: int32 <- B_in[3][i] - c2 * B_in[2][i] - c1 * B_in[1][i] - c0 * B_in[0][i]
        nv <- nv + (int64)v[i] * (int64)v[i]
    if nv <= T:
        return v[0..3]                    # ||v||_2 <= 227022 <= 227022 * d^(1/4)
    else:
        return B_in[0]                    # Guaranteed |det B_in| >= 2 => ||B_in[0]||_2 <= 262142 < 227022 * 2^(1/4)
```

---

## 3. Correctness, Overflow Safety, Precision, and `γ = 227,022` Guarantee

Fix any eligible basis `B_in ∈ ℤ^{k×k}` with `1 ≤ k ≤ p ≤ 4`, `det(B_in) ≠ 0`, and
`|B_in[c][r]| ≤ M = 131,071`. Let `d = |det B_in| ≥ 1`, `D₁ = 4 M² = 68,718,428,164`, and
`T = 227,022² = 51,538,988,484 = 0.75 D₁ + 167,361`. The algorithm is purely deterministic
(success probability `1 ≥ 99/100`) and covers cutoff `2` by inclusion.

### 3.1 Lattice Membership and Nonzeroness
Every exit returns one of `B_in[0]`, `B_in[1] - q₁₀ B_in[0]`,
`B_in[2] - q₂₁ B_in[1] - q₂₀ B_in[0]`, or `B_in[3] - c₂ B_in[2] - c₁ B_in[1] - c₀ B_in[0]`
with integer coefficients and a unit coefficient (`1`) on a column of `B_in`. Because
`B_in` has full rank (`det(B_in) ≠ 0`), every returned vector is a **nonzero** element of
`L = B_in · ℤ^k`.

### 3.2 Large Prefix Floors (`r₀, r₁, r₂`), Exact `√rᵢ` Cancellation, and Zero Overflow
Let `b₀*, b₁*, b₂*, b₃*` be the exact Gram–Schmidt orthogonalization of `(B_in[0..3])`
with squared norms `rᵢ = ‖bᵢ*‖₂² ≤ D₁` and `r₀ r₁ r₂ r₃ = d²`. Because `FracQ27(S, R) = (S << 27) / R`
truncates toward zero, `|FracQ27(S, R) / 2²⁷ - S / R| < e_μ = 2⁻²⁷ = 7.451 × 10⁻⁹` and
`|FracQ27(S, R)| ≤ (|S| / R) · 2²⁷` strictly.

1. **Step 0 & Step 1 floors (`r₀, r₁`):** If Step 0 does not exit,
   `r₀ = G₀₀ ≥ T + 1 = 51,538,988,485 > 0.75 D₁`.
   Because `|G₁₀| ≤ √(D₁ r₀) ≤ D₁`, `FracQ27(G₁₀, G₀₀)` computes `μ₁₀_raw` with
   `|μ₁₀_raw/2²⁷ - μ₁₀_ex| < e_μ` (`|μ₁₀_ex| ≤ √(D₁/r₀) < 1.155`), so `q₁₀ ∈ {-1, 0, +1}`
   and `b₁' = B_in[1] - q₁₀ B_in[0]` satisfies `|μ₁₀'| ≤ 0.5 + e_μ`. If Step 1 does not
   exit, exact `G₁₁' = r₁ + (μ₁₀')² r₀ ≥ T + 1`, yielding
   - `r₁ ≥ (T + 1) - (0.5 + e_μ)² D₁ = 34,359,380,932 > 0.50 D₁`.
   Moreover, `|R₁ - r₁| ≤ e_μ D₁ + 1 ≤ 513.0` (`|R₁ - r₁| / r₁ ≤ 1.493 × 10⁻⁸`).
2. **Step 2 floor (`r₂`):**
   - `|s₂₁ - s₂₁_ex| ≤ e_μ D₁ + 1 ≤ 513.0`; `|μ₂₀_raw/2²⁷ - μ₂₀_ex| < e_μ` (`|μ₂₀_ex| < 1.155`).
   - With `|s₂₁_ex / r₁| ≤ √(D₁ / r₁) < 1.41422`,
     `|μ₂₁_raw/2²⁷ - μ₂₁_ex| ≤ e_μ + (513/r₁ + 1.41422 · 1.493 × 10⁻⁸)/(1 - 1.493 × 10⁻⁸) ≤ 4.350 × 10⁻⁸`.
   - `|R₂ - r₂| ≤ (e_μ D₁ + 1) + (4.350 × 10⁻⁸ D₁ + 1.4143 · 513 + 1) ≤ 4,228.4`.
   - For `b₂'' = B_in[2] - q₂₁ B_in[1] - q₂₀ B_in[0]`, `|q₂₁| ≤ 1` and `|q₂₀| ≤ 2`, while
     its exact GS coordinates satisfy `|μ₂₁''| ≤ 0.5 + 4.350 × 10⁻⁸` and
     `|μ₂₀''| ≤ 0.5 + 2 e_μ`. If Step 2's exact norm check `nv2 ≤ T` does not exit, then
     `r₂ + (μ₂₁'')² r₁ + (μ₂₀'')² r₀ ≥ T + 1`, yielding
     - `r₂ ≥ (T + 1) - ((0.5 + 4.350 × 10⁻⁸)² + (0.5 + 2 e_μ)²) D₁ = 17,179,770,390 > 0.25 D₁`.
   In particular, `R₁ > 3.43 × 10¹⁰`, `R₂ > 1.71 × 10¹⁰`, `R₁_s > 1.34 × 10⁸`,
   `R₂_s > 6.71 × 10⁷`, and `G₀₀_s > 2.01 × 10⁸` are all **strictly positive** (`den > 0`
   on every division).
3. **Zero 64-bit / 32-bit signed overflow & exact bit-field ranges:**
   - **`FracQ27` shift:** `|G₁₀|, |G₂₀| ≤ D₁` and `|s₂₁| ≤ √(D₁ r₁) + 513 ≤ D₁ + 513`, so
     `|S << 27| ≤ (D₁ + 513) · 2²⁷ = 9,223,231,368,756,985,856 < 9,223,372,036,854,775,807 = 2⁶³ - 1`
     (**`1.406 × 10¹⁴` units below `2⁶³ - 1`!**).
   - **Exact `√rᵢ` cancellation in `MulQ27`:** Because truncating division satisfies
     `|FracQ27(S, R)| ≤ (|S| / R) · 2²⁷` strictly, every `MulQ27` call cancels `√rᵢ`
     identically:
     - `|μ₁₀_raw · G₁₀|, |μ₁₀_raw · G₂₀|, |μ₂₀_raw · G₂₀|, |μ₁₀_raw · g₃₀| ≤ D₁ · 2²⁷ = 9,223,231,299,903,291,392 < 2⁶³ - 1` (`1.407 × 10¹⁴` slack),
     - `|μ₂₁_raw · s₂₁| ≤ ((√(D₁ r₁_min) + 513)² / (r₁_min - 513)) · 2²⁷ = 9,223,231,632,357,201,920 < 2⁶³ - 1` (`1.404 × 10¹⁴` slack),
     - All Step 3 `MulQ27_32` products are scaled by `>> 8`, hence `< 2⁵⁵ ≪ 2⁶³`.
   - **Bit-field & sub-register ranges (zero wraparound):**
     - `μ₁₀_raw, μ₂₀_raw`: magnitude `< 1.155 · 2²⁷ = 155,021,476 < 2²⁸`; `μ₂₁_raw`:
       magnitude `< 1.415 · 2²⁷ = 189,918,085 < 2²⁸` — all strictly inside **29-bit signed**
       (`[-2²⁸, 2²⁸ - 1]`, also strictly `int32`).
     - `r2` (`29 + 29 = 58 ≤ 64` bits) and `r0` (`25 + 29 = 54 ≤ 64` bits) pack and sign-extend
       losslessly.
     - `R₁_s = R₁ >> 8`, `R₂_s = R₂ >> 8`: in `(0, (D₁ + 4,229) >> 8] = (0, 268,431,376]`,
       strictly inside **28-bit unsigned** (`[0, 2²⁸ - 1]`, margin `4,079`, also `int32`).
     - `g00_off = (G₀₀ - T) >> 9`: in `[0, 33,553,593]`, strictly inside **25-bit unsigned**
       (`margin 838`).
     - `g30_s = g30 >> 8`, `s31_s = s31 >> 8`: magnitude `≤ 268,431,362 < 2²⁸`, strictly
       inside **29-bit signed** (`[-2²⁸, 2²⁸ - 1]`, margin `4,093`, also `int32`).
     - `CDivRound32` operands: `|s32_s| + (R2_s >> 1) < 2²⁹·¹ + 2²⁷ < 6.8 × 10⁸ < 2³¹`, and
       `|s31_s'| + (R1_s >> 1) < 4.25 · 2²⁸ + 2²⁷ < 1.28 × 10⁹ < 2³¹` — strictly `int32`!
     - `q₂₁, q₂₀, c₂, c₁, c₀`: `|q₂₁| ≤ 1`, `|q₂₀| ≤ 2`, `|c₂| ≤ 2`, `|c₁| ≤ 4`, `|c₀| ≤ 8`,
       all strictly inside `int8` (`[-128, 127]`).
     - `t0` in Step 2 (`|t0| ≤ 4 M < 2²⁰`) and `v[i]` in Step 3 (`|v[i]| ≤ 15 M < 2²¹`)
       fit strictly inside `int32`, and `nv2, nv < 2⁴⁵ ≪ 2⁶³`.

### 3.3 Proof of `‖v‖₂ ≤ 227,022 · d^{1/k}` on Every Exit Path
- **`k ∈ {1, 2, 3}`:** `‖B_in[0]‖₂ ≤ √k · M ≤ √3 · 131,071 = 227,021.65 < 227,022 ≤ 227,022 · d^{1/k}`.
- **Step 0 / Step 1 / Step 2 / Step 3 `≤ T` exits (`k = 4`):** Exact integer squared norm is
  `≤ T = 227,022²`, so `‖v‖₂ ≤ 227,022 ≤ 227,022 · d^{1/4}` since `d ≥ 1`.
- **Step 3 fallback exit (`nv > T`):** Suppose for contradiction that `d = |det B_in| = 1`.
  From Steps 0–2, `r₀ r₁ r₂ > (0.75)(0.50)(0.25) D₁³ = 3.04 × 10³¹`, so
  `r₃ = 1 / (r₀ r₁ r₂) < 3.3 × 10⁻³²`. Because `T & 255 = 196`, `G₀₀ - 256 · G₀₀_s ∈ [196, 707]`,
  giving `|R₂_s · 256 - r₂| / r₂ ≤ (4,228.4 + 255) / r₂_min = 2.610 × 10⁻⁷`,
  `|R₁_s · 256 - r₁| / r₁ ≤ (513 + 255) / r₁_min = 2.235 × 10⁻⁸`, and
  `|G₀₀_s · 256 - r₀| / r₀ ≤ 707 / r₀_min = 1.372 × 10⁻⁸`.
  Propagating the `>> 8` truncation (`≤ 255`) and `MulQ27_32` rounding (`≤ 256` at scaled
  level) directly through `s32_s / R2_s`, `s31_s' / R1_s` (`|s31'/r₁| ≤ 3√2 = 4.243`),
  and `g30_s'' / G00_s` (`|g30''/r₀| ≤ 7 · 1.155 = 8.085`, `|c₂| ≤ 2, |c₁| ≤ 4`) yields:
  - `|μ₃₂'''| ≤ 0.5 + 8.508 × 10⁻⁷`,
  - `|μ₃₁'''| ≤ 0.5 + 3.693 × 10⁻⁷`,
  - `|μ₃₀'''| ≤ 0.5 + 3.003 × 10⁻⁷`.
  Therefore, when `d = 1`, the exact squared norm of `v` satisfies
  `nv = r₃ + (μ₃₂''')² r₂ + (μ₃₁''')² r₁ + (μ₃₀''')² r₀`
  `≤ 3.3 × 10⁻³² + ((0.5 + 8.508 × 10⁻⁷)² + (0.5 + 3.693 × 10⁻⁷)² + (0.5 + 3.003 × 10⁻⁷)²) D₁`
  `= 51,538,925,604 < 51,538,988,484 = T` (**`+62,880` integer slack!**),
  contradicting `nv > T`. Hence `nv > T` **guarantees `d ≥ 2`**, and returning `B_in[0]`
  achieves `‖B_in[0]‖₂ ≤ 2 M = 262,142 < 269,976.18 = 227,022 · 2^{1/4} ≤ 227,022 · d^{1/4}`.

---

## 4. Worst-Case Work Bound: `W = 360` Steps

Every elementary word-sized operation (`load` from read-only `B_in`, `add, sub, mul, div,
shl, shr, and, or, cmp, br, mov, return`) — including separate `cmp` and `br` steps and
every explicit `r5_hi <- (int32)r1` copy — is counted explicitly on the longest
straight-line execution path (`k = 4`, falling through Steps 0, 1, 2 to Step 3 fallback):

| Phase | Exact Separate-`cmp`/`br` & Explicit-Load/Move Formula | Steps |
| :--- | :--- | ---: |
| Dispatch (`k ≤ 3`) | `cmp`, `br` | `2` |
| Step 0 (`G₀₀`) | `Dot4(0,0)` (`11`) `+ cmp, br` (`2`) | `13` |
| Step 1 (`b₁'`) | `Dot4(1,0)` (`15`) `+ Dot4(1,1)` (`11`) `+ FracQ27` (`2`) `+ MulQ27` (`2`) `+ sub` (`1`) `+ RoundQ27` (`2`) `+ G₁₁' q₁₀-branch` (`2 cmp, 2 br, shl, 2 add = 7`) `+ cmp, br` (`2`) `+ 2 mov` (`2`) | `44` |
| Step 2 (`b₂''` + exact `nv2`) | `Dot4(2,0)` (`15`) `+ Dot4(2,1)` (`15`) `+ MulQ27+sub` (`3`) `+ FracQ27+MulQ27+pack r2` (`7`) `+ FracQ27+MulQ27+add+pack r0` (`10`) `+ Dot4(2,2)+sub+pack r1` (`17`) `+ q₂₁` (`4`) `+ q₂₀` (`7`) `+ exact nv2` (`4×9-1=35`) `+ cmp, br` (`2`) | `115` |
| Step 3 (`b₃'''` + `nv` + exit) | `Dot4(3,0)+Dot4(3,1)+s₃₁+pack r3` (`39`) `+ Dot4(3,2)+s₃₂_s` (`29`) `+ c₂` (`8`) `+ c₁` (`17`, incl. `mov r5_hi<-r1`) `+ G₀₀_s` (`3`) `+ c₀` (`21`, incl. `2 × mov r5_hi<-r1`) `+ v[0..3] & nv` (`4×12-1=47`) `+ cmp, br, 4 loads B_in[0], ret` (`7`) | `171` |
| **Exact Worst-Case Total** | **All phases summed (zero loops, zero omitted loads/moves/branches)** | **`345`** |

All early exits terminate strictly sooner (`k ≤ 3`: `≤ 6`; Step 0: `20`; Step 1: `74`; Step 2:
`203`; Step 3 `nv ≤ T`: `341`). Thus **`345 ≤ W = 360`** (`+15` steps cushion, well within
`[1, 2⁴⁸]`).

---

## 5. Worst-Case Working-Space Bound: `S = 384` Bits

Beyond the read-only input `(B_in, k)`, live working state at **every single instruction**
fits strictly within **`384` bits**:

| Program Point | Simultaneously Live Variables | Peak Bits |
| :--- | :--- | :---: |
| Step 1 `G₁₁'` branch | `r0=G00, r1=G10<<1, r2=G11, r3=mu10, r4=R1, r5=q10` (`6 × int64`; in-place `r1<<1`, zero 7th reg!) | **`384`** |
| Step 2 `FracQ27(r3, r0 -> r5)` & `FracQ27(r4, r1 -> r5)` | `r0..r4` (`5 × int64 = 320b`) `+ r5` (`64b`, in-place `S << 27` then `/ R`, zero `den >> 1` temporary!) | **`384`** |
| Step 2 `q₂₁, q₂₀` & exact `nv2` loop | `r0, r1, r2` (`192b`) `+ q21, q20` (`2 × int8 = 16b`) `+ nv2` (`64b`) `+ (t0: int32, t1: int32)` (`64b`, overwritten by widening `t0*t0: int64`) | `336` |
| Step 3 `MulQ27_32` (lines `s32_s`) | `r0..r4` (`5 × int64 = 320b`) `+ r5 = (r5_lo: int32, r5_hi: int32)` (`64b`, overwritten by widening `int64` product) | **`384`** |
| Step 3 `CDivRound32` (`c₂`) | `r0..r3` (`4 × int64 = 256b`) `+ 3 × int32` (`num32, den32, den32>>1 = 96b` inside dead `r4 + r5`) | `352` |
| Step 3 `c₁`, `c₀` | At `c₁`: `r0, r1, r2, r3` (`256b`) `+ c2` (`8b`) `+ 3 × int32` (`96b`) = `360b`; at `c₀`: `r0` dead (`r1, r2, r3` + `c2, c1` + `2 × int64` = `336b`) | `360` |
| Step 3 `v[0..3]` & `nv` loop | `c2, c1, c0` (`3 × int8 = 24b`) `+ v[0..3]` (`4 × int32 = 128b`) `+ nv` (`64b`) `+ t0, t1` (`2 × int64 = 128b`) | `344` |
| **Global Peak Working Space** | **Maximum across EVERY instruction (including output buffer `v[0..3]`)** | **`384`** |

Peak working space is strictly **`384 ≤ S = 384` bits**, well within `[1, 2³²]`.

## 6. Certificate Summary

- **Cutoff:** `n = 4` (implies cutoff `2`)
- **Work:** `W = 360` elementary word-sized steps (`345` exact worst-case)
- **Space:** `S = 384` bits (`6 × 64`-bit slots peak, verified at every instruction)
- **Length multiplier:** `γ = 227,022 / 1` (`227,022`)
- **Success probability:** `1.0` (`100% ≥ 99%`, deterministic)
