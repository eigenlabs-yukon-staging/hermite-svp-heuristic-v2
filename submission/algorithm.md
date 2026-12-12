# Zero-GS-Cache 8-Word (`S = 512` Bits) Pure Block-2 Gauss-L² at `γ = 2` (`ZeroCache512_G2`), Cutoff 4

This submission certifies the Hermite-SVP tuple **`(n, W, S, γ) = (4, 352000, 512, 2/1)`** through cutoff **`n = 4`** (covering every actual dimension `k` and precision `p` with `1 ≤ k ≤ p ≤ 4` and every full-rank integer basis `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[i, j]| < 2^{⌈p/4⌉+16} = 131,072`, and therefore also covering cutoff **`2`**), with **100% deterministic correctness (`Pr_ω = 1 ≥ 99/100`)** at the global integer minimum Hermite multiplier **`γ = 2`** (since `√γ₄ = 2^{1/4} ≈ 1.1892 > 1` on `D₄`).

By eliminating **both** persistent Gram–Schmidt caching (0 bits of GS cache between states) **and** 4D enumeration (achieving `h₄ = 1.9635 < 2` directly via exact integer 2D Gauss `c₁ = 3/4` plus Lovász parameters `δ₂ = 1/2, δ₃ = 7/16`), `ZeroCache512_G2` breaks the `γ = 2` working-space barrier down to **8 signed 64-bit registers (`S = 512` bits total)**.

---

## 1. Cost Model, 8-Register Architecture (`S = 512` Bits), and Arithmetic Semantics

- **Read-only input:** Full-rank integer matrix `B_in ∈ ℤ^{k×k}` (`|B_in[i, j]| ≤ M = 131,071 = 2¹⁷ − 1` for all `1 ≤ k ≤ p ≤ 4`) and dimension `k ∈ {1, 2, 3, 4}`.
- **Working memory (`S = 512` bits total = `8 × int64`, zero hidden temporaries):**
  - `w0, w1, w2, w3, w4` (`5 × int64 = 320` bits): contiguous `16 × int20` packed basis `B[0..3][0..3]`, placing entry `idx = 4c + r` (`20`-bit signed two's-complement, exact range `[-524288, 524287]`) at bit offset `20 · idx`. The `4` word-crossing entries lie on **four distinct rows**:
    - `(c=0, r=3)` at `w0[60..63] | w1[0..15]` (`lo_b = 4, hi_b = 16`)
    - `(c=1, r=2)` at `w1[56..63] | w2[0..11]` (`lo_b = 8, hi_b = 12`)
    - `(c=2, r=1)` at `w2[52..63] | w3[0..7]` (`lo_b = 12, hi_b = 8`)
    - `(c=3, r=0)` at `w3[48..63] | w4[0..3]` (`lo_b = 16, hi_b = 4`)
    All other `12` entries lie strictly within a single 64-bit word (`off ≤ 44`). Thus for any two distinct columns `a ≠ b` on any row `r`, **at most one entry crosses a word boundary**.
  - `t0, t1, t2` (`3 × int64 = 192` bits): three full 64-bit registers holding transient staged-GS values and scratch. Whenever `t2` is free as a 64-bit scratch register (including during packed dot/shear primitives, `FP21_Decode`, `FP21_SqDiv`, and `sub30_20`), `t2` may be partitioned into its two 32-bit signed halves `(t2_lo, t2_hi)` (`32 + 32 = 64` bits), with widening 64-bit product `t2 <- (int64)t2_lo * (int64)t2_hi` overwriting `t2` in place. On `return`, the `k` signed `int32` output coordinates of the returned column `B[c][0..k-1]` are unpacked into `(t0_lo, t0_hi, t1_lo, t1_hi)` (`≤ 128` bits inside `{t0, t1}`), requiring zero extra output buffer.
  - **Total allocated and peak live working memory:** `320 + 192 = 512` bits (`≤ S = 512`).
- **Elementary step accounting (`rules.md` §2):** Every single word-sized integer operation (`add`, `sub`, `mul`, `tdiv` truncating integer division toward zero, `<<` signed two's-complement left shift, `>>` arithmetic right shift `sar`, `>>>` logical unsigned right shift `shr`, `&`, `|`, `mov`, `load`, `cmp`, `br_*`, `jmp`, `return`) counts as **`1` step**; each conditional branch (`cmp` + `br_*`) costs **`2` steps**. All loops over `r = 0..k-1`, column pairs, and `k ∈ {1, 2, 3, 4}` are statically unrolled and specialized (zero loop counters, zero call/ret stack).
- **Bitmasks:** `MASK15 = 2¹⁵−1`, `MASK20 = 2²⁰−1`, `MASK21 = 2²¹−1`, `MASK22 = 2²²−1`, `MASK36 = 2³⁶−1`, `MASK42 = 2⁴²−1`, `MASK43 = 2⁴³−1`.

---

## 2. Zero-Hidden-Temp Primitives (Strictly Inside `{w0..w4, t0, t1, t2}`)

Every primitive below uses strictly the stated registers with zero hidden temporaries (worst-case `k = 4` counts shown):

1. **`UnpackCrossing(c, r) -> t2_lo`** (`4` steps, uses `(t2_lo, t2_hi)`):
   `t2_lo <- (int32)(w_i >>> off); t2_hi <- (int32)(w_{i+1} << (32 - hi_b)); t2_hi <- t2_hi >> 12; t2_lo <- t2_lo | t2_hi`.
   *(Logical `>>>` zero-fills bits `lo_b..31` of `t2_lo`, avoiding bit-63 sign-extension; `w_{i+1} << (32 - hi_b)` places the `int20` sign bit at bit `31` of `int32 t2_hi`, and arithmetic `>> 12` places `hi_b` sign-extended bits at `lo_b..31` with `0..lo_b-1` zero.)*
2. **`UnpackNonCross(c, r) -> h`** (`3` steps, pure 32-bit into one 32-bit half `h ∈ {t2_lo, t2_hi, t0_lo, ...}`, never touching the other half):
   `h <- (int32)(w_i >>> off); h <- h << 12; h <- h >> 12`.
3. **`PackFromT1(c, r)`** (`4` steps non-crossing, `8` steps crossing; preserves `t0`, uses `t2` on crossing):
   - Non-crossing: `t1 <- (t1 & MASK20) << off; w_i <- (w_i & ~(MASK20 << off)) | t1`.
   - Crossing: `t2 <- (t1 & MASK_LOB) << off; w_i <- (w_i & ((1 << off) - 1)) | t2; t1 <- (t1 & MASK20) >>> lo_b; w_{i+1} <- (w_{i+1} & ~MASK_HIB) | t1`.
4. **`DotDiag(col, dst, add_mode, s)`** (`22` steps fresh `s=0`; `21` add `s=0`; `26` fresh `s>0`; `25` add `s>0`; `dst ∈ {t0, t1}`, scratch `t2`, preserves other of `{t0, t1}`):
   Unpacks `B[col][r]` into `t2_lo`, computes `t2 <- (int64)t2_lo * (int64)t2_lo`, optionally `t2 <- t2 << s`, adds into `dst`.
5. **`DotCross(a, b, dst, add_mode, s)`** (`35` fresh `s=0`; `34` add `s=0`; `39` fresh `s>0`; `38` add `s>0`; `a ≠ b`, `dst ∈ {t0, t1}`, scratch `t2`, preserves other of `{t0, t1}`):
   For each row `r`, unpacks the crossing column (if any) first into `t2_lo` (`4` steps), unpacks the guaranteed non-crossing column into `t2_hi` (`3` steps), computes `t2 <- (int64)t2_lo * (int64)t2_hi`, optionally `t2 <- t2 << s`, adds into `dst`.
6. **`DotCrossSubMul20(a, b, sh, bits)`** (`100` steps for `k = 4`; computes `t1 <- t1 - coeff · (B[a] · B[b])` where `coeff` (`21s` or `22s`) lives in `t0[sh .. sh+bits-1]`, preserving all of `t0` and `t1` using only `(t2_lo, t2_hi)`):
   Splits `coeff = (c_hi << 10) + c_lo` (`c_lo ∈ [0, 1023]`, `|c_hi| < 2^{11}`). On each row `r`, orders `(first, second)` so any crossing column is `first`:
   - *Lo limb:* unpack `B[first][r]` into `t2_lo`; `t2_hi <- (int32)((t0 >>> sh) & 0x3FF)` (`2`); `t2_lo <- t2_lo * t2_hi` (`1`, exact `int32`: `< 2^{29} ≪ 2^{31}`); unpack non-crossing `B[second][r]` into `t2_hi` (`3`); `t2 <- (int64)t2_lo * (int64)t2_hi` (`1`); `t1 <- t1 - t2` (`1`).
   - *Hi limb:* unpack `B[first][r]` into `t2_lo`; extract `c_hi` into `t2_hi` (`3` pure 32-bit ops); `t2_lo <- t2_lo * t2_hi` (`1`, exact `int32`: `< 2^{29} ≪ 2^{31}`); unpack `B[second][r]` into `t2_hi` (`3`); `t2 <- ((int64)t2_lo * (int64)t2_hi) << 10` (`2`); `t1 <- t1 - t2` (`1`).
   *(2 crossing rows × 26 + 2 non-crossing rows × 24 = 100 steps.)*
7. **`SwapCols(a, b)`** (`70` steps for `k = 4`, `30` for `k = 2`; `t0, t1, t2` free): per row `r`, unpacks `B[a][r] -> t0`, `B[b][r] -> t1`, `PackFromT1(a, r)`, `t1 <- t0`, `PackFromT1(b, r)`.
8. **`Shear1(1, 0)`** (`58` steps for `k = 4`, `26` for `k = 2`; `q:21s` in `t0[43..63]`, preserves `R0` in `t0[0..35]`), **`Shear2(dst)`** (`87` steps; `t0 = (q1:21s@43..63 | q0:21s@0..20)`), **`Shear3()`** (`120` steps; `t0 = (q2:21s@43..63 | q1:21s@22..42 | q0:21s@0..20)`):
   Per row `r`, unpacks `B[dst][r] -> t1`, subtracts each `B[j][r] * q_j` by unpacking `B[j][r] -> t2_lo` (crossing-safe), extracting `q_j -> t2_hi` in pure 32-bit (`t0 >> 43` in `1` step; `(int32)(t0 >>> 22) << 11 >> 11` in `3` steps; `(int32)t0 << 11 >> 11` in `2` steps), `t2 <- (int64)t2_lo * (int64)t2_hi`, `t1 <- t1 - t2`, then `PackFromT1(dst, r)`.
9. **`FP21_Round()`** (`≤ 36` steps; input `X ∈ [2¹⁴, 2⁶²)` in `t1`, output `21u = (e:6u@15..20 | m:15u@0..14)` with `m ∈ [2¹⁴, 2¹⁵)` in `t1`, scratch `t2`, preserves `t0`):
   `t2 <- 0`; if `t1 < 2¹⁵` return `(0, t1)` exact; else six right-shift stages `sh ∈ {32, 16, 8, 4, 2, 1}` (`if t1 >= 2^{15+sh}: t1 >>= sh, t2 += sh`, keeping 1 guard bit); round-to-nearest `t1 <- (t1 + 1) >> 1; t2 <- t2 + 1`; carry fix `if t1 == 2¹⁵: t1 >>= 1, t2 += 1`; pack `t1 <- (t2 << 15) | t1`. Since `m ∈ [2¹⁴, 2¹⁵)` has 14 fractional bits below the leading 1 (and truncating right shifts discard `< 1` guard unit before `(t1 + 1) >> 1`), every input satisfies exact `|m · 2^e / X − 1| ≤ 2⁻¹⁵`.
10. **`FP21_Decode(sh)`** (`5` steps; decodes `t0[sh..sh+20]` into `t2` preserving `t0, t1`): `t2_lo <- (int32)((t0 >>> sh) & MASK15); t2_hi <- (int32)((t0 >>> (sh + 15)) & 0x3F); t2 <- (int64)t2_lo << t2_hi`.
11. **`FP21_SqDiv(0, den_sh)`** (`≤ 17` steps at its sole call site `num_sh = 0`; `18` for general `num_sh > 0`; computes `⌊(FP(num)² / FP(den))⌋` into `t1` from two `FP21` fields in `t0`, scratch `t2`, preserves `t0`):
    `t1 <- t0 & MASK15; t1 <- (t1 * t1) << 14; t2 <- (t0 >>> den_sh) & MASK15; t1 <- tdiv(t1, t2)`; `t2_lo <- (t0 >>> 15) & 0x3F; t2_hi <- (t0 >>> (den_sh+15)) & 0x3F; t2 <- (t2_lo << 1) - t2_hi - 14`; if `t2 >= 0` `t1 <- t1 << t2` else `t1 <- t1 >> (-t2)`. Relative error `≤ 3 · 2⁻¹⁵` (`-56 ≤ t2 ≤ 26`).
12. **`ExtractColReturn(c)`** (`15` steps for `k = 4`): unpacks `B[c][0..k-1]` into `(t0_lo, t0_hi, t1_lo, t1_hi)` using `t2`, and returns `(t0_lo, ..., k entries)`.

---

## 3. Algorithm (`ZeroCache512_G2`)

### 3.1 Shared Staged-GS Helpers (`ComputeMu10R1`, `ReduceAgainst01`, `ComputeR2FP`, `Lovasz2Check`)

```
# ComputeMu10R1() -> sets t0 = (mu10_Q27:28s@36..63 | R1_s:36u@0..35), dispatches band s in {0, 12, 24} (<= 154 steps):
    DotDiag(0, t0); DotCross(1, 0, t1)                             # (22 + 35) t0=R0, t1=g10
    t2 <- tdiv(t1 << 27, t0); t0 <- t2 << 36                       # (3) mu10_Q27 in t0[36..63]
    t2 <- t0 >> 36; t1 <- -((t2 * t1) >> 27); DotDiag(1, t1, add)  # (4 + 21) t1 = r1_0
    cmp t1 > (1 << 23); br_le L_B12; t0 <- t0 | t1; [s = 0]        # (3) B0: s=0
L_B12:
    cmp t1 > (1 << 11); br_le L_B24                                # (2)
    # B1 (s = 12): DotCross(1,0,t1); t2 <- t0>>36; t1 <- -((t2*t1)>>15); DotDiag(1,t1,add,12); t0 <- t0|t1 (65)
L_B24:
    # B2 (s = 24): DotCross(1,0,t1); t2 <- t0>>36; t1 <- -((t2*t1)>>3);  DotDiag(1,t1,add,24); t0 <- t0|t1 (65)

# ReduceAgainst01(col) (<= 432 steps; exact 2-column reduction of B[col] against B[1], B[0]):
    s <- ComputeMu10R1()                                           # (<= 154) t0 = (mu10_Q27 | R1_s)
    DotCross(col, 0, t1); t2 <- t0 >> 36; t1 <- -((t2 * t1) >> (27 - s)) # (39)
    DotCross(col, 1, t1, add, s); t2 <- t0 & MASK36                # (39) t1 = S1_c << s, t2 = R1_s (t0 dead)
    RoundDiv(t1, t2, tmp=t0)                                       # (6) q1 in t1
    DotDiag(0, t0); t0 <- t0 | (t1 << 43)                          # (24) t0 = (q1@43..63 | R0@0..35)
    DotCross(1, 0, t1); t2 <- t0 >> 43; t1 <- -(t1 * t2)           # (38)
    DotCross(col, 0, t1, add)                                      # (34) t1 = g_c0 - q1*g10
    t2 <- (t0 & MASK36) >> 1; if t1 >= 0: t1 += t2 else t1 -= t2   # (6) exact RoundDiv reloading R0 from t0[0..35]
    t2 <- t0 & MASK36; t1 <- tdiv(t1, t2)                          # (2) exact q0 in t1
    t0 <- (t0 & ~MASK43) | (t1 & MASK21); Shear2(col)              # (3 + 87) [Total <= 432]

# ComputeR2FP() (<= 512 steps; sets t0 = (r2_fp:21u@43..63 | alpha20_Q20:22s@21..42 | mu21_Q20:21s@0..20)):
    DotDiag(0, t0); DotCross(2, 0, t1); t1 <- tdiv(t1 << 20, t0)   # (59) mu20_Q20
    t0 <- t0 | ((t1 & MASK21) << 36)                               # (3) (mu20@36..56 | R0@0..35)
    DotCross(1, 0, t1); t2 <- t0 & MASK36; t1 <- tdiv(t1 << 20, t2)# (38) mu10_Q20
    t2 <- (t0 << 7) >> 43; t0 <- ((t2 & MASK21) << 21) | (t1 & MASK21) # (6) (mu20@21..41 | mu10@0..20)
    DotCross(1, 0, t1); t2 <- (t0 << 43) >> 43; t1 <- -(t1 * t2)   # (39)
    DotDiag(1, t1, add, 20); FP21_Round()                          # (25 + 36) r1_fp
    t0 <- (t0 & MASK42) | (t1 << 42)                               # (3) (r1_fp@42..62 | mu20@21 | mu10@0)
    DotCross(2, 0, t1); t2 <- (t0 << 43) >> 43; t1 <- -(t1 * t2)   # (39)
    DotCross(2, 1, t1, add, 20)                                    # (38) S1_2_20
    t2 <- (t0 >>> 57) & 0x3F                                       # (2) e1
    if t2 <= 20: t2 <- 20 - t2; t1 <- t1 << t2 else t2 <- t2 - 20; t1 <- t1 >> t2 # (<= 5)
    t2 <- (t0 >>> 42) & MASK15; t1 <- tdiv(t1, t2)                 # (3) mu21_Q20
    t2 <- (t0 << 43) >> 43; t2 <- (t1 * t2) >> 20                  # (4) mu21 * mu10 in Q20
    t0 <- (t0 << 22) >> 43; t2 <- t0 - t2                          # (3) alpha20_Q20 (22s)
    t0 <- ((t2 & MASK22) << 21) | (t1 & MASK21)                    # (4) (alpha20@21..42 | mu21@0..20)
    DotCross(2, 1, t1); t2 <- (t0 << 43) >> 43; t1 <- -(t1 * t2)   # (39) -mu21*g21
    DotDiag(2, t1, add, 20); DotCrossSubMul20(2, 0, 21, 22)        # (25 + 100) r2_20
    FP21_Round(); t0 <- (t0 & MASK43) | (t1 << 43)                 # (36 + 3) [Total <= 512]

# Lovasz2Check() -> tests proj1_2_20 < (1/2) r1_20 (<= 200 steps, zero hidden temps):
    DotDiag(0, t0); DotCross(2, 0, t1); t2 <- tdiv(t1 << 20, t0)   # (59)
    t1 <- -(t1 * t2); DotDiag(2, t1, add, 20)                      # (27) proj1_2_20
    cmp t1 < (1 << 14); br_lt L_L2_FAIL                            # (2)
    FP21_Round(); t0 <- t0 | (t1 << 42)                            # (38) (proj1_2_fp@42..62 | R0@0..35)
    DotCross(1, 0, t1); t1 <- t1 << 20; t2 <- t0 & MASK36          # (37) lossless (|g10| < 2^35)
    t2 <- tdiv(t1, t2); t1 <- t1 >> 20                             # (2) mu10_Q20 in t2, exact g10 restored in t1
    t1 <- -(t1 * t2); DotDiag(1, t1, add, 20)                      # (27) r1_20
    FP21_Decode(42); t1 <- t1 >> 1; cmp t2 < t1; br_lt L_L2_FAIL   # (8) [Total <= 200]
```

### 3.2 Main Control Flow (`INIT`, `State 1`, `State 2`, `State 3`)

```
Algorithm ZeroCache512_G2(B_in, k):
    # Binary-tree dispatch on k in {1..4} (5) + load & pack k^2 entries into w0..w4 (k=4: 16 + 80 = 96):
    if k == 1: ExtractColReturn(0)                                 # Total k = 1: 15 steps
    DotDiag(0, t0); cmp t0 <= 4; br_le RET_B0                      # (24)
    DotDiag(1, t1); cmp t1 <= 4; br_le RET_B1                      # (24) [INIT(k=4) = 149]

L_ST1:                                      # Exact integer 2D Gauss (c1 = 0.75 exact)
    DotDiag(0, t0); DotCross(1, 0, t1)                             # (57) t0=R0, t1=g10
    t2 <- t0 >> 1; if t1 >= 0: t1 <- tdiv(t1+t2, t0) else t1 <- tdiv(t1-t2, t0) # (6) exact q
    t0 <- t0 | (t1 << 43); Shear1(1, 0); DotDiag(1, t1)            # (2 + 58 + 22) t1 = R1_new
    cmp t1 <= 4; br_le RET_B1                                      # (2) ST1_EARLY = 147 + 15 = 162
    t0 <- t0 & MASK36; cmp t1 >= t0; br_ge L_ST1_EXIT              # (3) ST1_DONE = 150
    SwapCols(0, 1); jmp L_ST1                                      # (71) ST1_SWAP = 221
L_ST1_EXIT:
    if k == 2: ExtractColReturn(0)                                 # k = 2 ends here (h2 = 1.075 < 2)

L_ST2:                                      # Reduce B[2] against (B[1], B[0]) + Lovasz-2 (delta2 = 1/2)
    ReduceAgainst01(2); DotDiag(2, t1)                             # (432 + 22)
    cmp t1 <= 4; br_le RET_B2                                      # (2) ST2_EARLY = 456 + 15 = 471
    Lovasz2Check() -> on L_L2_FAIL: SwapCols(1, 2); jmp L_ST1      # ST2_SWAP = 456 + 200 + 71 = 727
    if k == 3: ExtractColReturn(0)                                 # k = 3 ends here (h3 = 1.393 < 2)
    ReduceAgainst01(3)                                             # (432) pre-reduce B[3] against (B[1],B[0])
    # Fallthrough to L_ST3: ST2_ADV = 456 + 200 + 432 = 1,088 steps

L_ST3:                                      # Precondition: B[3] already reduced against (B[1], B[0])!
    # Pass 1 (and statically duplicated Pass 2 if |q2| > 64; fires <= 4 times globally):
L_ST3_PASS:
    ComputeR2FP()                                                  # (512) t0 = (r2_fp | alpha20 | mu21)
    DotCross(3, 1, t1); t2 <- (t0 << 43) >> 43; t1 <- -(t1 * t2)   # (39) -mu21*g31
    DotCross(3, 2, t1, add, 20); DotCrossSubMul20(3, 0, 21, 22)    # (38 + 100) S2_3_20
    FP21_Decode(43); t2 <- t2 >> 1; if t1 >= 0: t1 += t2 else t1 -= t2 # (10)
    FP21_Decode(43); t1 <- tdiv(t1, t2)                            # (6) q2 in t1
    t2 <- (t0 << 43) >> 43; t2 <- (-t1 * t2 + (1 << 19)) >> 20     # (6) q1_app in t2
    t0 <- (t0 << 21) >> 42; t0 <- (-t1 * t0 + (1 << 19)) >> 20     # (6) q0_app in t0
    t0 <- (t0 & MASK21) | ((t2 & MASK21) << 22) | (t1 << 43)       # (6) explicit 3-step pack via t2
    cmp t1 > 64; br_gt L_ST3_P2; cmp t1 < -64; br_lt L_ST3_P2      # (4) (omitted on Pass 2 copy)
    Shear3(); ReduceAgainst01(3)                                   # (120 + 432) [ST3_PASS <= 1,279]
    # L_ST3_P2: executes Shear3(); ReduceAgainst01(3); then executes Pass 2 copy (no second >64 branch).

    DotDiag(3, t1); cmp t1 <= 4; br_le RET_B3                      # (24) ST3_EARLY = 1,279 + 24 + 15 = 1,318

    # Lovasz-3 test: proj2_3_20 < (7/16) r2_20 (<= 1,105 steps, strictly 3 registers):
    ComputeR2FP(); t0 <- (t0 >>> 43) << 42                         # (514) r2_fp @ 42..62
    DotDiag(0, t1, scale=20); FP21_Round(); t0 <- t0 | (t1 << 21)  # (64) R0_fp @ 21..41
    DotCross(1, 0, t1); t2 <- (t0 >>> 36) & 0x3F                   # (37) e0
    if t2 <= 40: t2 <- 40 - t2; t1 <- t1 << t2 else t2 <- t2 - 40; t1 <- t1 >> t2 # (<= 5)
    t2 <- (t0 >>> 21) & MASK15; t1 <- tdiv(t1, t2)                 # (3) mu10_Q20
    t0 <- (t0 & ~MASK42) | (t1 & MASK21)                           # (3) (r2_fp@42 | mu10@0)
    DotCross(1, 0, t1); t2 <- (t0 << 43) >> 43; t1 <- -(t1 * t2)   # (39)
    DotDiag(1, t1, add, 20); FP21_Round(); t0 <- t0 | (t1 << 21)   # (63) (r2_fp@42 | r1_fp@21 | mu10@0)
    DotCross(3, 0, t1); t2 <- (t0 << 43) >> 43; t1 <- -(t1 * t2)   # (39)
    DotCross(3, 1, t1, add, 20)                                    # (38) S1_3_20
    if t1 < 0: t1 <- -t1                                           # (3)
    if t1 < (1 << 14): t1 <- 0 else: FP21_Round(); t0 <- (t0 & ~MASK21) | t1; FP21_SqDiv(0, 21) # (<= 57) sub31_20
    t1 <- -t1; DotDiag(3, t1, add, 20)                             # (26) (n3<<20) - sub31_20
    cmp t1 < (1 << 14); br_lt L_ST3_SWAP                           # (2)
    FP21_Round(); t0 <- (t0 & ~MASK42) | (t1 << 21)                # (39) (r2_fp@42 | rem_fp@21)
    DotDiag(0, t1, scale=20); FP21_Round(); t0 <- t0 | t1          # (63) (r2_fp@42 | rem_fp@21 | R0_fp@0)
    DotCross(3, 0, t1); cmp t1 == 0; br_eq L_S30_DONE              # (37)
    if t1 < 0: t1 <- -t1; t1 <- t1 << 20; FP21_Round()             # (40) t1 = (e_g@15..20 | m_g@0..14)
    # Zero-temp sub30_20 (18 steps exact, strictly inside {t0, t1, t2}, zero t2_hi hazard):
    t2_lo <- (int32)(t1 >>> 15)                                    # (1) e_g (6u)
    t1 <- t1 & MASK15; t1 <- t1 * t1; t1 <- t1 << 14               # (3) m_g^2 << 14 (< 2^44), unmasked
    t2_hi <- (int32)(t0 & MASK15)                                  # (1) m_0 (15u; t0[0..14] now dead)
    t0 <- t0 & ~MASK15; t0 <- t0 | (uint64)t2_lo                   # (2) stash e_g in dead t0[0..5] (t0[15..20]=e_0)
    t1 <- tdiv(t1, (int64)t2_hi)                                   # (1) q in [2^27, 2^30) in t1 (t2 completely free)
    t2_lo <- (int32)(t0 & 0x3F); t2_hi <- (int32)((t0 >>> 15) & 0x3F) # (3) e_g, e_0
    t2_lo <- (t2_lo << 1) - t2_hi - 14                             # (3) net_sh in [-44, 26] (exact int32)
    cmp t2_lo >= 0; br_lt L_S30_NEG; t1 <- t1 << t2_lo; jmp L_S30_DONE # (4) or L_S30_NEG: t2_lo <- 0-t2_lo; t1 <- t1>>t2_lo
L_S30_DONE:
    FP21_Decode(21); t1 <- t2 - t1                                 # (6) proj2_3_20
    FP21_Decode(42); t2 <- (t2 >> 4) * 7; cmp t1 >= t2; br_ge RET_B0 # (9) ST3_RET = 1,279 + 24 + 1,105 + 15 = 2,423

L_ST3_SWAP:
    SwapCols(2, 3)                                                 # (70) new B[3] = old B[2] (already 01-reduced!)
    Lovasz2Check() -> on L_L2_FAIL: SwapCols(1, 2); jmp L_ST1      # ST3_BREAK = 1,279+24+1,105+70+200+71 = 2,749
    jmp L_ST3                                                      # ST3_STAY  = 1,279+24+1,105+70+200+1  = 2,679
```

---

## 4. Correctness, Overflow Freedom, Error Closure, and Monotone-`R_max` Pass-2 Cap

Fix any eligible basis `B_in ∈ ℤ^{k×k}` (`1 ≤ k ≤ p ≤ 4`, `det(B_in) ≠ 0`, `|B_in[i, j]| ≤ M = 131,071`).

### 4.1 Lattice Membership, Nonzeroness, and Exact `int20` / `int64` Overflow Freedom
Every update is an exact unimodular integer shear or column swap preserving `L = B_in · ℤ^k` and `|det(B)| = d ≥ 1`, so every returned column satisfies `v ∈ L \ {0}`. Since every shear preserves Gram norms `r_i` and every Lovász swap replaces `(A, B)` by `(P, AB/P)` with `B ≤ P < A`, `R_max = max_i r_i ≤ 4 M² = 68,718,428,164 < 2³⁶` is monotonically non-increasing. With `η = 0.506`, `ε_lov = 2⁻¹¹`:
- `c₁ = 0.75`, `c₂ = 1/2 − η² − ε_lov = 0.243476`, `c₃ = 7/16 − η² − ε_lov = 0.180976`.
- Active norm floors (`R0 ≥ 5`): `r₁ ≥ 3.75`, `r₂ ≥ 0.91303`, `r₃ ≥ 0.16524`.
- **Coordinate bounds (`int20` range `[-524288, 524287]`):**
  - Every size-reduced column satisfies `‖B[c]‖₂ ≤ √(1 + 3 η²) · 2M = 348,571 < 2¹⁹`.
  - After `Step 3.0` (`ReduceAgainst01(3)` on entry from `State 2`, where `B[3]_in` is either an input column `≤ 4M²` or a former `B[2]` `≤ (1 + 2 η²) 4M²`), `‖B[3]_mid‖₂ ≤ √(1 + 4 η²) · 2M = 372,953 < 2¹⁹`.
  - Immediately after `Shear3(q2, q1_app, q0_app)` (before `ReduceAgainst01(3)` cleans up `B[3]`): because `B[3]_mid` was pre-reduced against `(B[1], B[0])`, the `√r_j` scaling cancels out across all scales: `|μ₃₂'| · √r₂ ≤ 0.506 √r₂ + 38.6` (with `|q2_hat − μ₃₂| · √r₂ ≤ 27.3` from `r2_fp` plus `≤ 11.3` from `S2_3_20`), `|μ₃₁'| · √r₁ ≤ 1.006 √r₁ + 13.1`, and `|μ₃₀'| · √r₀ ≤ 1.256 √r₀ + 17.2`, so `‖B[3]_post_Shear3‖₂ ≤ √(1 + 0.506² + 1.006² + 1.256²) · 2M + 69 = 514,136 < 524,288 = 2¹⁹`.
- **Quotient & `int64` bounds:** All quotients satisfy `|q|, |q₂|, |q₁|, |q₀| ≤ 391,000 < 2¹⁹ ≪ 2²⁰` (fitting in `21s`). Every `int64` product/shift stays strictly below `2^{62.42} < 2⁶³` (peak `|mu10_Q27 · g_c0| < 2^{62.41}` in `B0`; `g32 << 20 < 2^{56.81}`; `n3 << 20 < 2^{56.82}`). Every `FP21_Round(X)` call is guaranteed `X ∈ [2¹⁴, 2⁶²)` (all potentially tiny quantities `proj1_2_20`, `(n3<<20)−sub31_20`, `|S1_3_20|`, `|g30|` are explicitly guarded), and every `FP21_SqDiv` / `sub30_20` net shift satisfies `-56 ≤ net_sh ≤ 26`, avoiding all shift UB.

### 4.2 Fixed-Point Error Closure (`η = 0.506`, `ε_lov = 2⁻¹¹`) and Monotone-`U_i` Pass-2 Cap (`≤ 4`)
1. **`ReduceAgainst01` (`p0 = 27`, bands `s ∈ {0, 12, 24}`):** `R1_s < 2³⁶` in all 3 bands; `|μ_c1'| − 0.5 ≤ 0.000016` (`B0`), `0.001024` (`B1`), `0.005304 < 0.006` (`B2`, so `|μ_c1'| ≤ 0.5053 < 0.506`), and `q0` is exact integer `RoundDiv` (`|μ_c0'| ≤ 0.5`).
2. **`State 3` (`|q2| ≤ 64` or Pass 2, with exact `S1` cancellation):** Because `B[3]` is pre-reduced against `(B[1], B[0])` before every `State 3` pass (on entry from `State 2` via `ReduceAgainst01(3)`, and on `ST3_STAY` because `B[3]` is the former size-reduced `B[2]`), `|S1_3| ≤ 0.506 r₁` and `|g30| ≤ 0.501 r₀`. Under `FP21_Round` relative error `≤ 2⁻¹⁵`, `err(mu21_Q20) ≤ 1.74 × 10⁻⁵` and `err(alpha20_Q20) ≤ 1.11 × 10⁻⁵`. Crucially, by the exact algebraic identity `mu21_hat · g_{c1} + alpha20_hat · g_{c0} = mu21_hat · S1_c + (mu20_hat + trunc − mu21_hat · err(mu10)) · g_{c0}` (for `c ∈ {2, 3}`), the `err(mu21_Q20)` term multiplies `|S1_c| ≤ 0.506 r₁` rather than `|g_{c1}| ≤ 0.845 r₁`, while the `g_{c0}` coefficient error is only `≤ 2.506 · 2⁻²⁰`. Dividing by `r₂ ≥ c₂ r₁` yields `rel_err(r2_20) ≤ 4.27 × 10⁻⁵`, `rel_err(r2_fp) ≤ 2⁻¹⁵ + 4.27 × 10⁻⁵ = 7.32 × 10⁻⁵`, and `|err(S2_3_20)| / r₂ ≤ 4.27 × 10⁻⁵`. Whenever `|q2| ≤ 64`, `|μ₃₂'| ≤ 0.5 + 4.27 × 10⁻⁵ + 64.5(7.32 × 10⁻⁵) = 0.50477 < 0.506`. When `|q2| > 64`, Pass 1 leaves `|μ₃₂'| ≤ 0.5 + 28.58 = 29.08 < 64`, so Pass 2 closes `|μ₃₂''| ≤ 0.5022 < 0.506`.
3. **Monotone-`U_i` Pass-2 Cap (`≤ 4` globally):** Define the joint monotone upper bound `U_0 = 4 M²` initially and `U_i = r₂(t_i) / (c₁ c₂) = 5.476 r₂(t_i)` immediately after the `i`-th swapping Pass-2 hit at time `t_i`. Immediately after `Swap(2, 3)` at `t_i`, `r₃_new = r₂(t_i) · r₃ / proj2_3 ≤ r₂(t_i)`, so `R_max(t_i⁺) ≤ U_i`; moreover, the new `B[3](t_i⁺)` is the former `01`-reduced `B[2](t_i)`, so `‖B[3](t_i⁺)‖₂² ≤ (1 + 2 η²) U_i` — and since `R_max` is non-increasing and every future `State 2 / 3` swap leaves `B[3]` with norm `≤ (1 + 2 η²) U_i`, this bound persists across any intermediate `ST3_BREAK → ST1 → ST2` excursions until hit `t_{i+1}`. At hit `t_{i+1}` (`|q2| ≥ 65 ⇒ |μ₃₂| ≥ 64.4`), `64.4² r₂(t_{i+1}) ≤ (1 + 2 η²) U_i = 1.512 U_i ⇒ r₂(t_{i+1}) ≤ U_i / 2,743`, dropping `U_i` by `≥ 2,743 / 5.476 = 500.9×` per swapping hit. Starting from `U_0 = 6.872 × 10¹⁰`, successive hits satisfy `r₂(t₁) ≤ 2.505 × 10⁷`, `r₂(t₂) ≤ 50,006`, `r₂(t₃) ≤ 99.8`, `r₂(t₄) ≤ 0.200 < r₂_min = 0.91303` (impossible). Thus at most `3` swapping + `1` terminating = **`4` Pass-2 calls** ever occur globally.
4. **Lovász errors (`FP21_Round ≤ 2⁻¹⁵`):** `err_lov2 ≤ 0.5 · 2⁻¹⁵ + 2 × 10⁻⁶ = 1.73 × 10⁻⁵ ≪ ε_lov`; `err_lov3 ≤ 3.20×10⁻⁵ (r2_fp) + 1.42×10⁻⁴ (sub31_20) + 5.62×10⁻⁵ (rem_fp) + 1.28×10⁻⁴ (sub30_20) = 3.58 × 10⁻⁴ < 4.883 × 10⁻⁴ = 2⁻¹¹ = ε_lov` (conservative worst-case including `tdiv`/shift floors `≤ 3.74 × 10⁻⁴ < 2⁻¹¹`).

### 4.3 Deterministic Length Guarantee (`γ = 2`, Zero 4D Enumeration)
- Early exits (`‖v‖₂² ≤ 4`): `‖v‖₂ ≤ 2 ≤ 2 d^{1/k}` since `d ≥ 1`.
- Normal exits:
  - `k = 1`: `1 < 2`.
  - `k = 2`: `‖B[0]‖₂ ≤ c₁^{-1/4} d^{1/2} = 1.0746 d^{1/2} < 2 d^{1/2}`.
  - `k = 3`: `‖B[0]‖₂ ≤ (c₁² c₂)^{-1/6} d^{1/3} = 1.3929 d^{1/3} < 2 d^{1/3}`.
  - `k = 4`: `‖B[0]‖₂ ≤ (c₁³ c₂² c₃)^{-1/8} d^{1/4} = 1.9635 d^{1/4} < 2 d^{1/4}`.

---

## 5. Exact Worst-Case Work (`W = 352,000`) and Space (`S = 512`) Bounds

### 5.1 Swap Caps (`T = 4`, `r₀ ≥ 5`, `D₂_min = 18.75`, `D₃_min = 17.1194`)
- `State 1` (`3×` non-final drop): `s₁_A ≤ ⌊log₃(4 M² / 5)⌋ = 21`, `s₁_B ≤ 1 + s₂`.
- `Swap(1, 2)` (`δ₂_eff = 1/2 + 2⁻¹¹`): `s₂ ≤ ⌊log_{1/δ₂_eff}(16 M⁴ / 18.75)⌋ = 67` (`68` on `ST1_EARLY`).
- `Swap(2, 3)` (`δ₃_eff = 7/16 + 2⁻¹¹`): `s₃ ≤ ⌊log_{1/δ₃_eff}(64 M⁶ / 17.1194)⌋ = 87` (`88` on `ST1_EARLY, ST2_EARLY`).
- Global Pass-2 cap: `p₂ ≤ 4`.

### 5.2 Exact 4-Sink Kirchhoff Ledger (`k = 4`)
State worst-case costs: `INIT = 149`, `ST1_SWAP = 221`, `ST1_DONE = 150`, `ST1_EARLY = 162`, `ST2_SWAP = 727`, `ST2_ADV = 1,088`, `ST2_EARLY = 471`, `ST3_STAY = 2,679`, `ST3_BREAK = 2,749`, `ST3_RET = 2,423`, `ST3_EARLY = 1,318`, `PASS2 = 1,279`. Since `Δ = (ST2_ADV − ST2_SWAP) + (ST3_BREAK − ST3_STAY) = 361 + 70 = +431 > 0`, every sink is maximized at `s₂_3 = s₂`:
1. **`ST1_EARLY` (dominant):** `149 + 221(21+69) + 162 + 150(68) + 1,088(68) + 2,679(88−68) + 2,749(68) + 4(1,279) = 350,013`.
2. **`ST3_RET`:** `149 + 221(21+68) + 150(68) + 1,088(68) + 2,679(87−67) + 2,749(67) + 2,423 + 4(1,279) = 349,304`.
3. **`ST2_EARLY`:** `149 + 221(21+68) + 150(68) + 1,088(67) + 471 + 2,679(88−67) + 2,749(67) + 4(1,279) = 348,943`.
4. **`ST3_EARLY`:** `349,304 − 2,423 + 1,318 = 348,199`.

**Lower dimensions:** `k = 1`: `15`; `k = 2`: `51 + 109(21) + 86 = 2,426`; `k = 3`: `s₁_A ≤ 20, s₂ ≤ 66 (67 on ST1_EARLY) ⇒ ≤ 78,518`.

Global worst-case step count through cutoff `4`: **`350,013 ≤ W = 352,000`** (`+1,987` headroom, zero retries, zero random draws).

### 5.3 Exact Worst-Case Working Space Bound (`S = 512` Bits)
Peak live working memory beyond the read-only input `(B_in, k)` is strictly the static 8-register file `{w0, w1, w2, w3, w4, t0, t1, t2}` = **`8 × 64 = 512` bits `≤ S = 512`** at every instruction, including the returned output coordinates `(t0_lo, t0_hi, t1_lo, t1_hi)`.
