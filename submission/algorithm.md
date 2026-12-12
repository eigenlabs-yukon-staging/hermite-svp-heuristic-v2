# Nano640_G2: 10-Word (640-Bit) Asymmetric-Precision Three-Scratch Lazy-GS L² with Strict 10-Register First-Hit 4D Enumeration for Cutoff 4 (`γ = 2`)

This submission certifies the Hermite-SVP tuple **`(n, W, S, γ) = (4, 97000, 640, 2/1)`** through cutoff `n = 4` (and therefore also covers cutoff `2`).

The algorithm **`Nano640_G2`** is **100% deterministic** (success probability `1 ≥ 99/100`), operates strictly inside **`10` signed 64-bit registers (`S = 640` bits total — one full 64-bit word smaller than the `704`-bit `Nano704_G2` frontier)** with **zero hidden temporaries** in both Phase 2 and Phase 3, and combines:
1. **Contiguous 5-word (`320`-bit) `16 × int20` basis storage (`w0..w4`)** whose `4` word-crossing entries occupy **distinct rows** `(3, 2, 1, 0)` across columns `(0, 1, 2, 3)`, guaranteeing that no two columns ever share a crossing row during any dot product or swap;
2. **Asymmetric 2-word (`128`-bit) Gram-Schmidt state (`w5, w6`) freeing three full 64-bit scratch registers (`t0, t1, t2 = w7, w8, w9`)** inside `10` words (`640` bits): `mu10_Q27` (`28s`), `mu20_Q27` (`28s`), `R1_fp` (`31u`: `6e+25m`, rel. err `≤ 2^{-26}`), `mu21_Q19` (`20s`, split `8s@w5[56..63] | 12u@w6[52..63]`), and `R2_fp` (`21u`: `6e+15m`, rel. err `≤ 2^{-16}`). Because `|u₂|` is capped at `256` by a single `big_q2` Pass-2 guard while `|u₁|` is uncapped, placing extra precision into `(mu10, mu20, R1_fp)` achieves **full continuous analytical error closure (`|μ| < η = 0.515`) with ZERO `State 2` Pass-2 and ZERO `big_q1`/`D₂`-rational casework**, while `t0` carries exact 64-bit `proj2_Q25` directly across `Swap(2, 3)` into `State -2` (`M2_A = 10` steps);
3. **Monotone `R_max = max_i R_i` Pass-2 bound (`≤ 4` global hits)** proving that every swapping `big_q2` Pass-2 hit shrinks `R₂` by a factor `> 1,098.6`, allowing at most `3` swapping hits plus `1` terminating hit (`≤ 4` total, `≤ 1,784` steps);
4. **Pure-L² `k = 3` (`δ = (5/8, 7/16) ⇒ h₃ = 1.8858 < 2`, zero 3D enumeration)** and **strict 10-register `k = 4` first-hit tight-radius 4D enumeration (`RL = 8,192`, `SCALE = 5,389`, `Q15` `μ`, 32-bit `w6_hi` zigzag state, `t1` inner-loop state)** with an analytically proven convex-integral bound on `(N₃, N₂, N₁)` over the entire continuous 3-simplex (`N₃ ≤ 13, N₂ ≤ 45, N₁ ≤ 76`), returning the first nonzero vector with scaled norm `≤ 3.50 √d` (guaranteed `< 4 √d` and guaranteed hit on a shortest vector `‖v*‖₂² ≤ √2 √d`),

terminating strictly within **`96,225 ≤ W = 97,000` elementary word-sized steps** and **`S = 640` bits** of working space on every eligible basis through cutoff `4`.

---

## 1. Input Domain, Cost Model, and Working Space (`S = 640` Bits)

For cutoff `n = 4`, every eligible full-rank integer basis `B_in ∈ ℤ^{k×k}` satisfies `1 ≤ k ≤ p ≤ 4`, `d = |det(B_in)| ≥ 1`, and `|B_in[r, c]| ≤ M = 131,071 = 2^{17} − 1`. Constants:

```
M       = 131,071
D₁      = 4 · M²  = 68,718,428,164   (= 2^{36} − 2^{20} + 4)
D₂      = D₁²,    D₃ = D₁³
T       = 4       (early-exit squared-norm threshold: ||v||_2 <= 2 <= 2 * d^(1/k))
th      = 5       (active column squared-norm lower bound)
δ_k4    = (1/2, 3/8, 9/32);   δ_k3 = (5/8, 7/16);   δ_k2 = (1/2)
η       = 0.515,  ε_lov = 2^{-11} = 0.00048828125
c₁      = 1/2  − η²         = 0.23477500   (exact Lovász-1: ε_lov1 = 0)
c₂      = 3/8  − η² − ε_lov = 0.10928672
c₃      = 9/32 − η² − ε_lov = 0.01553672
r₁_min  = th · (1 − η² / (1/2)) = 2.347750
R₀*     = th / (c₂ c₁ + η²(1 + c₁)) = 14.158250
r₂_min  = c₂ c₁ R₀* = 0.363269
RL_ENUM = 8,192,  SCALE_NUM = 5,389  (B_enum = 8192/5389 = 1.520134),
R_ACC   = 18,862  (3.5001 * SCALE_NUM),  R0_FAST_PCT = 392  (3.92 * sqrt(d))
```

### Cost Model & Bit-Level Shift Semantics
Under `rules.md`, each elementary word-sized integer operation counts as **1 step**: `load` (from read-only `B_in`), `add`, `sub`, `mul` (`32×32→32` or `64×64→64`), `smull` (`32×32→64`), `tdiv` (truncating signed 64-bit division toward zero), `shl` (`<<`), arithmetic `sar` (`>>`, sign-extending), logical `shr` (`>>>`, zero-filling), `and`, `or`, `mov`, `return` (`1` step each); separate `cmp` + conditional `br` (`2` steps); unconditional `goto` (`1` step). All fixed-dimension loops (`r = 0..k−1`, `sh ∈ {32,16,8,4,2,1}`, 6 Newton steps, `c = 0..3`) are statically unrolled. Throughout the pseudocode:
- `>>` denotes signed arithmetic right shift (`sar`), and `>>>` denotes unsigned logical right shift (`shr` on the 64-bit or 32-bit operand before any widening/narrowing);
- every `MASK_b = ((uint64)1 << b) − 1` (and `hi_mask`, `lo_mask`, and shifts of `1` in 64-bit expressions) is a `uint64` constant so complements `~(...)` are 64-bit (whereas in pure 32-bit `w6_hi` operations, `~0x...` denotes a 32-bit constant);
- `sext_b(x)` on a 32-bit half-register denotes `(x << (32−b)) >> (32−b)` (`2` ops, or `3` ops including a shift into the half-register).

### Static Working Memory (`S = 640` Bits = `10 × 64`-Bit Registers)
Every register `r ∈ {w0..w6, t0, t1, t2}` is a 64-bit word with aliased signed/unsigned 32-bit halves (`r_lo = bits 0..31`, `r_hi = bits 32..63`):
- **`w0..w4`** (`5 × 64 = 320` bits): `16` signed `int20` basis entries `B[0..3][0..3]`, where entry `idx = 4·c + r` occupies bits `[20·idx .. 20·idx + 19]`. The `4` word-crossing entries sit on **distinct rows** `(c=0,r=3; c=1,r=2; c=2,r=1; c=3,r=0)`.
- **Phase 2 (`w5..w9` = `5 × 64 = 320` bits):**
  - **`w5`** (`64` bits): `mu10_Q27` (`28s @ 0..27`) | `mu20_Q27` (`28s @ 28..55`, temporarily `R0:36u @ 28..63` in `State 1, 2` and `State 3` Step 6) | `mu21_hi8` (`8s @ 56..63`).
  - **`w6`** (`64` bits): `R1_fp` (`31u @ 0..30`: `6e@25..30 | 25m@0..24`) | `R2_fp` (`21u @ 31..51`: `6e@46..51 | 15m@31..45`) | `mu21_lo12` (`12u @ 52..63`). Together `mu21_Q19` (`20s`) = `(w5 >> 56) << 12 | (w6 >>> 52)`.
  - **`t0, t1, t2`** (`w7, w8, w9`, `3 × 64 = 192` bits): three 64-bit scratch registers (also serving as the `k`-word output buffer `(t0_lo, t0_hi, t1_lo, t1_hi)`).
- **Phase 3 (`k = 4` enumeration, reusing `w5..w9` = `320` bits):**
  - **`w5`** (`64` bits): `mu10_Q15` (`16s @ 0..15`) | `mu20_Q15` (`16s @ 16..31`) | `mu30_Q15` (`16s @ 32..47`) | `mu21_Q15` (`16s @ 48..63`).
  - **`w6`** (`64` bits): `w6_lo = mu31_Q15` (`16s @ 0..15`) | `mu32_Q15` (`16s @ 16..31`); `w6_hi` (`31` bits live): `x3:5u@0..4 | x2:6s@5..10 | dx2:6s@11..16 | x1:6s@17..22 | dx1:6s@23..28 | f2:1u@29 | f1:1u@30`.
  - **`w7` (`t0`)** (`64` bits): scaled norms `r0e:18u@0..17 | r1e:16u@18..33 | r2e:15u@34..48 | r3e:14u@49..62` (`63` bits).
  - **`t1`** (`w8`, `64` bits): inner-loop live state (`t1_lo = rem2:14u@0..13 | partial3:14u@14..27`; `t1_hi = c1:21s`, temporarily holding `c0` during leaf check and restored if no hit).
  - **`t2`** (`w9`, `64` bits): free 64-bit scratch register.
- **Total peak working space at every instruction:** `320 + 320 = 640` bits (`S = 640`).

---

## 2. Concrete Algorithm (`Nano640_G2`)

### 2.1 Bit-Packed Basis, Asymmetric Float Norms (`Q25`), and Helper Primitives
- **`UnpackInto(c, r, dst_half, tmp_half)`**:
  - Non-crossing (`off + 20 ≤ 64`, `3` steps, zero temp): `dst_half <- (int32)(w_i >>> off); dst_half <- dst_half << 12; dst_half <- dst_half >> 12`.
  - Crossing (`lo_b = 64 − off, hi_b = 20 − lo_b`, `4` steps, clobbers `tmp_half`): `dst_half <- ((int32)w_{i+1}) << (32 − hi_b); dst_half <- dst_half >> 12; tmp_half <- (int32)(w_i >>> off); dst_half <- dst_half | tmp_half` (logical `>>>` zero-fills bits `lo_b..63` before the `OR`).
- **`PackFrom(c, r, val32, tmp64)`**:
  - Non-crossing (`4` steps): `tmp64 <- ((uint64)(val32 & MASK20)) << off; w_i <- (w_i & ~(((uint64)MASK20) << off)) | tmp64`.
  - Crossing (`7` steps, `hi_mask = ((uint64)1 << hi_b) − 1`, `lo_mask = (((uint64)1 << lo_b) − 1) << off`): `tmp64 <- ((uint64)(((uint32)val32) >>> lo_b)) & hi_mask; w_{i+1} <- (w_{i+1} & ~hi_mask) | tmp64; tmp64 <- ((uint64)(uint32)val32) << off; w_i <- (w_i & ~lo_mask) | tmp64`.
- **`DotDiag(c, dst, tmp)`** (`k = 4: 20` steps), **`DotCross(c1, c2, dst, tmp)`** (`k = 4: 33` steps, unpacking the crossing entry first on any crossing row into `tmp_lo` using `tmp_hi` as temp, then the non-crossing entry into `tmp_hi`), **`Swap(c1, c2, s0, s1)`** (`k = 4: 64` steps using ONLY `s0, s1`, preserving the third scratch register), and **`UnpackCol(c)` + `return`** (`k = 4: 14` steps, unpacking any crossing row `r* < k` first into its canonical output slot).
- **`DotDiagAddSh25(c, dst, tmp)`** (`k = 4: 25` steps) & **`DotCrossAddSh25(c1, c2, dst, tmp)`** (`k = 4: 38` steps): for `r = 0..k−1`, unpacks and adds `(smull(...) << 25)` directly into `dst`.
- **`UnpackMu21(dst)` (`5` steps, single register `dst`)**: `dst_lo <- (int32)(w6 >>> 52); dst_hi <- ((int32)(w5 >> 56)) << 12; dst_lo <- dst_lo | dst_hi; dst <- (int64)dst_lo`.
- **`PackMu21(src, tmp)` (`8` steps)**: `tmp <- ((uint64)(src & MASK12)) << 52; w6 <- (w6 & MASK52) | tmp; tmp <- (((uint64)src) >>> 12) << 56; w5 <- (w5 & MASK56) | tmp`.
- **`EncodeFP31_Round(src, tmp)` (`39` steps worst)** & **`DecodeFP31(w6[0..30], dst)` (`5` steps)**:
  - Encodes `Q25` `src ∈ [2^{25}, 2^{62} − 2^{36})` into `31u` `(e:6u @ 25..30 | m:25u @ 0..24)` (rel. err `≤ 2^{-26}`); clamps `src < 2^{25}` (`R₁ < 1.0`) to `0`:
    `if src < ((int64)1 << 25): tmp_lo <- 0; return`; `if src < ((int64)1 << 26): tmp_lo <- (int32)(src & MASK25); return` (`e = 0`, exact);
    `tmp_lo <- 0`; for `sh in (32, 16, 8, 4, 2, 1)`: `if src >= ((int64)1 << (26 + sh)): src <- src >> sh; tmp_lo <- tmp_lo + sh`;
    `src <- (src + 1) >> 1; tmp_lo <- tmp_lo + 1`; `if src >= ((int64)1 << 26): src <- src >> 1; tmp_lo <- tmp_lo + 1`;
    `tmp_lo <- (tmp_lo << 25) | (src_lo & (int32)MASK25)` (`e ∈ [0, 37] < 64`).
  - Decode (`5` steps): `dst_lo <- (int32)(w6 >>> 25) & 63; dst_hi <- ((int32)w6 & (int32)MASK25) | (1 << 25); dst <- ((int64)dst_hi) << dst_lo`. (On every active `State 2`/`State 3`, `R₁ ≥ 2.348 ⇒ R1_Q25 > 2^{26} ⇒ e ≥ 1`, so `DecodeFP31` is ALWAYS even.)
- **`EncodeFP21_Round(src, tmp)` (`37` steps worst)** & **`DecodeFP21(w6[31..51], dst)` (`7` steps)**:
  - Encodes `Q25` `src ∈ [2^{22}, 2^{62} − 2^{46})` into `21u` `(e:6u @ 15..20 | m:15u @ 0..14)` (rel. err `≤ 2^{-16}`); clamps `src < 2^{22}` (`R₂ < 0.125`) to `0`:
    `if src < ((int64)1 << 22): tmp_lo <- 0; return`; `src <- src >> 6; tmp_lo <- 0`;
    for `sh in (32, 16, 8, 4, 2, 1)`: `if src >= ((int64)1 << (16 + sh)): src <- src >> sh; tmp_lo <- tmp_lo + sh`;
    `src <- (src + 1) >> 1`; `if src >= ((int64)1 << 16): src <- src >> 1; tmp_lo <- tmp_lo + 1`;
    `tmp_lo <- (tmp_lo << 15) | (src_lo & (int32)MASK15)` (`e ∈ [0, 40] < 64`).
  - Decode (`7` steps): `dst_lo <- ((int32)(w6 >>> 46) & 63) + 7; dst_hi <- ((int32)(w6 >>> 31) & (int32)MASK15) | (1 << 15); dst <- ((int64)dst_hi) << dst_lo` (always a multiple of `128`).
- **`SubMu21SqR1(m_reg, dst, tmp)` (`12` steps worst)**: computes `dst <- (((m_reg * m_reg) >> 13) * M₁) << (e₁ − 25)` (`>> (25 − e₁)` if `e₁ < 25`) in `Q25` directly from `R1_fp`'s `M₁ = (w6 & MASK25) | ((uint64)1 << 25)` and `e₁ = (w6 >>> 25) & 63` (max product `< 2^{50} ≪ 2^{63}`).
- **`RoundDiv64_Even(num, den)`** (`7` steps worst, zero extra reg; requires even `den > 0`) & **`RoundDiv64_Tmp(num, den, tmp)`** (`7` steps worst): round-to-nearest integer division (`num_lo` or `tmp_lo`).
- **`Norm15(src, out)` (`28` steps worst)**: for `src ≥ 2^{14}`, sets `out_lo <- 0`, shifts `src` via `(32, 16, 8, 4, 2, 1)` (`if src >= ((int64)1 << (14+sh)): src <- src >> sh; out_lo <- out_lo + sh`) into `[2^{14}, 2^{15})`, and sets `out_lo <- (out_lo << 15) | (src_lo & (int32)MASK15)` (`21u`, `src ≈ m · 2^e`).
- **`ISqrt64_2Reg(P_reg, x_reg)` (`26` steps worst, strictly 2 registers `P_reg` & `x_reg`!)**: for `P ∈ [2^{56}, 2^{61})`, sets `x_lo <- (1 << 30)` if `P >= ((int64)1 << 58)` else `(1 << 29)` (`4` ops); runs `6` Newton iterations `x_hi <- (int32)tdiv(P, (int64)x_lo); x_lo <- (int32)(((uint32)x_lo + (uint32)x_hi) >>> 1)` (`18` ops — note `0 < x_lo, x_hi < 2^{31}` and `(uint32)x_lo + (uint32)x_hi < 3·2^{30} < 2^{32}`, so pure 32-bit unsigned addition never wraps!); then performs exact division correction `x_hi <- (int32)tdiv(P, (int64)x_lo); if x_lo > x_hi: x_lo <- x_lo - 1` (`4` ops, zero `smull` spill), returning exact `⌊√P⌋ ∈ [2^{28}, 2^{30.5})`.

### 2.2 Lazy-GS L² State Machine (`k = 1, 2, 3, 4`)

```
Algorithm Nano640_G2(B_in, k):
  # --- INIT (k=4: 116 steps; k=1: 4 steps) ---
  if k == 1: t0_lo <- B_in[0, 0]; return (t0_lo)
  for c = 0 .. k-1, r = 0 .. k-1: t0_lo <- B_in[r, c]; PackFrom(c, r, t0_lo, t1)
  DotDiag(0, t0, t1)
  if t0 <= 4: UnpackCol(0 -> t0, t1); return B[0][0..k-1]

state_1:  # (w5, w6, t0, t1, t2 all free!) [k=4: ST1_E = 163, ST1_S = 220, ST1_A = 200]
  DotDiag(0, t1, t2); DotCross(1, 0, t0, t2)                        # t1=R0, t0=g10 [53]
  RoundDiv64_Tmp(t0, t1, t2)                                        # t2_lo=q0 [7]
  w5 <- ((int64)t2_lo) * t1; t0 <- t0 - w5                          # g10_new in t0 [2]
  w5 <- t0 << 27; w5 <- tdiv(w5, t1)                                # m10_Q27 (28s) [2]
  w6 <- (w5 * t0) >> 2                                              # sub1_Q25 in w6 [2]
  t0_lo <- t2_lo; t2 <- t1 << 28; w5 <- (w5 & MASK28) | t2          # q0 in t0_lo, R0 in w5[28..63] [4]
  # 64-bit Shear1(q0 in t0_lo) on B[1] [57]:
  for r = 0 .. k-1:
    UnpackInto(1, r, t1_lo, t2_lo); t1 <- (int64)t1_lo
    UnpackInto(0, r, t2_lo, t2_hi); t2 <- smull(t2_lo, t0_lo); t1 <- t1 - t2
    PackFrom(1, r, t1_lo, t2)
  DotDiag(1, t0, t2)                                                # g11 in t0 [20]
  if t0 <= 4: UnpackCol(1); return B[1][0..k-1]                     # [2 + 14 -> ST1_E = 163]
  t1 <- w5 >>> 28                                                   # exact R0 in t1 [1]
  if (k == 3 ? (t0 << 3) < (t1 * 5) : (t0 << 1) < t1):              # Lovasz-1 (5/8 for k=3, 1/2 else) [5]
    Swap(0, 1, t0, t1); goto state_1                                # [65 -> ST1_S = 220]
  if k == 2: UnpackCol(0); return B[0][0..1]                        # [2]
  t0 <- (t0 << 25) - w6                                             # exact R1_Q25 [2]
  EncodeFP31_Round(t0, t1); w6 <- (uint64)(t1_lo & (int32)MASK31)   # R1_fp in w6[0..30] [41 -> ST1_A = 200]

state_2:  # (w5[0..27]=m10_Q27, w6[0..30]=R1_fp) [k=4: ST2_E = 231, ST2_S = 405, ST2_A = 412]
  DotDiag(0, t0, t2); t0 <- t0 << 28; w5 <- (w5 & MASK28) | t0      # exact 36u R0 in w5[28..63] [23]
  DotCross(2, 0, t1, t2); DotCross(2, 1, t0, t2)                    # t1=g20, t0=g21 [66]
  t2 <- (w5 << 36) >> 36; t2 <- (t2 * t1) >> 2; t0 <- (t0 << 25) - t2 # exact S1_2_Q25 in t0 [6]
  DecodeFP31(w6[0..30], t2); RoundDiv64_Even(t0, t2)                # q1 in t0_lo (R1_Q25>2^26 => even) [12]
  t2 <- w5 >>> 28; t1 <- tdiv(t1 << 26, t2)                         # exact u0_Q26 in t1 [3]
  t2 <- (w5 << 36) >> 36; t2 <- (((int64)t0_lo) * t2) >> 1; t1 <- t1 - t2 # [5]
  t0_hi <- (int32)((t1 + ((int64)1 << 25)) >> 26)                   # q0 in t0_hi (q1 live in t0_lo!) [2]
  # 64-bit Simultaneous Shear2(q1 in t0_lo, q0 in t0_hi; acc in t1; scratch t2) [78]:
  for r = 0 .. k-1:
    UnpackInto(2, r, t1_lo, t2_lo); t1 <- (int64)t1_lo
    UnpackInto(1, r, t2_lo, t2_hi); t2 <- smull(t2_lo, t0_lo); t1 <- t1 - t2
    UnpackInto(0, r, t2_lo, t2_hi); t2 <- smull(t2_lo, t0_hi); t1 <- t1 - t2
    PackFrom(2, r, t1_lo, t2)
  DotDiag(2, t0, t2)                                                # g22 in t0 [20]
  if t0 <= 4: UnpackCol(2); return B[2][0..k-1]                     # [2 + 14 -> ST2_E = 231]
  # Post-shear m20_Q27 & exact proj2_Q25 (t0), keeping exact g20_new in t1!
  DotCross(2, 0, t1, t2); t2 <- w5 >>> 28; t0 <- tdiv(t1 << 27, t2) # exact m20_Q27 in t0 [36]
  t2 <- (t0 & MASK28) << 28; w5 <- (w5 & MASK28) | t2               # pack m20_Q27 in w5[28..55] [4]
  t0 <- -((t0 * t1) >> 2); DotDiagAddSh25(2, t0, t2)                # exact proj2_Q25 in t0 (t1=g20_new!) [28]
  DecodeFP31(w6[0..30], t2)                                         # R1_Q25 in t2 [5]
  if (k == 3 ? t0 < ((t2 >> 4) * 7) : t0 < ((t2 * 3) >> 3)):        # Overflow-safe Lovasz-2 (7/16 or 3/8) [6]
    EncodeFP31_Round(t0, t1); w6 <- (uint64)(t1_lo & (int32)MASK31); w5 <- (w5 >>> 28) & MASK28 # m10 <- m20 [42]
    Swap(1, 2, t0, t1); goto state_m1                               # [65 -> ST2_S <= 405]
  if k == 3: UnpackCol(0); return B[0][0..2]                        # [2]
  # Advance to State 3 (t0=exact proj2_Q25, t1=exact g20_new):
  t2 <- (w5 << 36) >> 36; t1 <- -((t1 * t2) >> 2); DotCrossAddSh25(2, 1, t1, t2) # exact S1_2_new_Q25 [43]
  t2_lo <- (int32)(w6 >>> 25) & 63; t1 <- (t1 >> t2_lo) << 19       # mantissa div for m21_Q19 [4]
  t2 <- (w6 & MASK25) | ((uint64)1 << 25); t1 <- tdiv(t1, t2)       # exact m21_Q19 in t1 [3]
  PackMu21(t1, t2); SubMu21SqR1(t1, t1, t2); t0 <- t0 - t1          # exact R2_Q25 in t0 [21]
  EncodeFP21_Round(t0, t1); t1 <- ((uint64)(t1_lo & MASK21)) << 31  # [39]
  w6 <- (w6 & ~(((uint64)MASK21) << 31)) | t1                       # R2_fp in w6[31..51] [2 -> ST2_A <= 412]

state_3:  # (w5=(m10|m20|m21_hi8), w6=(R1_fp|R2_fp|m21_lo12)) [ST3_E=512, ST3_S=778, ST3_R=672, ST3_P2=446]
  # 0. big_q2 check: (g33 << 9) > R2_Q25  <=>  ||B[3]||_2 > 256 * sqrt(r2) [30]:
  DotDiag(3, t0, t2); DecodeFP21(w6[31..51], t1)
  if (t0 << 9) > t1: call State3_ShearPass()                        # Pass-1 shear (<= 4 times globally!)
  call State3_ShearPass()                                           # Main (or Pass-2) shear pass [<= 446]
  # 5. Early exit check ||B[3]||^2 <= 4 [22]:
  DotDiag(3, t0, t2)
  if t0 <= 4: UnpackCol(3); return B[3][0..3]                       # [2 + 14 -> ST3_E <= 512]
  # 6. Exact m30_Q27, m31_Q19, exact proj2_Q25 (t0), exact proj3_Q25 (t1) [162]:
  DotDiag(0, t0, t2); t0 <- t0 << 28; w5 <- (w5 & MASK28) | t0      # R0 in w5[28..63] [23]
  DotCross(3, 0, t1, t2); t2 <- w5 >>> 28; t0 <- tdiv(t1 << 27, t2) # exact m30_Q27 in t0 [36]
  t2 <- (t0 & MASK28) << 28; w5 <- (w5 & MASK28) | t2               # m30_Q27 -> w5[28..55] [4]
  t0 <- -((t0 * t1) >> 2); DotDiagAddSh25(3, t0, t2)                # exact proj2_Q25 in t0 (t1=g30_new!) [28]
  t2 <- (w5 << 36) >> 36; t1 <- -((t1 * t2) >> 2); DotCrossAddSh25(3, 1, t1, t2) # exact S1_3_new_Q25 [43]
  t2_lo <- (int32)(w6 >>> 25) & 63; t1 <- (t1 >> t2_lo) << 19       # mantissa div for m31_Q19 [4]
  t2 <- (w6 & MASK25) | ((uint64)1 << 25); t1 <- tdiv(t1, t2)       # exact m31_Q19 in t1 [3]
  PackMu21(t1, t2); SubMu21SqR1(t1, t1, t2); t1 <- t0 - t1          # exact proj3_Q25 in t1 (t0=proj2!) [21]
  # 7. Overflow-safe & bit-exact Lovasz-3 (9/32; DecodeFP21 is a multiple of 128!) [11 + 106 swap]:
  DecodeFP21(w6[31..51], t2)                                        # R2_Q25 in t2 [7]
  if t1 < ((t2 >> 5) * 9):                                          # NEVER overflows int64! [4]
    EncodeFP21_Round(t1, t2); t2 <- ((uint64)(t2_lo & MASK21)) << 31 # [39]
    w6 <- (w6 & ~(((uint64)MASK21) << 31)) | t2                     # R2_fp in w6[31..51] [2]
    Swap(2, 3, t1, t2); goto state_m2                               # t0 = exact proj2_Q25 UNTOUCHED! [65 -> ST3_S<=778]
  goto phase_3                                                      # t1 = exact proj3_Q25 [ST3_R <= 672]

Subroutine State3_ShearPass():  # [exact 445 <= 446 steps worst, strictly 10 regs, ZERO spills!]
  # 1. q2 via Q22 -> t0[0..20] [138]:
  DotCross(3, 2, t0, t2); t0 <- t0 << 22
  DotCross(3, 1, t1, t2); UnpackMu21(t2); t1 <- (t1 * t2) << 3; t0 <- t0 - t1
  DotCross(3, 0, t1, t2)
  t2_lo <- (int32)(w6 >>> 52); t2_hi <- ((int32)(w5 >> 56)) << 12; t2_lo <- t2_lo | t2_hi  # m21_Q19 in t2_lo
  t2_hi <- (((int32)w5) << 4) >> 11; t2 <- smull(t2_lo, t2_hi) >> 19                       # (m21*m10)>>19 in t2_lo
  t2_hi <- (w5_hi << 8) >> 11; t2 <- (int64)(t2_hi - t2_lo)                                # pure 32b m20_Q20 -> alpha20_Q20!
  t1 <- (t1 * t2) << 2; t0 <- t0 - t1                                                      # S2_3_Q22 in t0
  DecodeFP21(w6[31..51], t1); t1 <- t1 >> 3; RoundDiv64_Tmp(t0, t1, t2); t0 <- (uint64)(t2_lo & MASK21)
  # 2. q1 via Q25 (t0=q2 untouched!) -> pack into t0[21..41] [96]:
  DotCross(3, 0, t1, t2); t2 <- (w5 << 36) >> 36; t1 <- -((t1 * t2) >> 2); DotCrossAddSh25(3, 1, t1, t2)
  t2_lo <- (int32)(w6 >>> 25) & 63; t1 <- (t1 >> t2_lo) << 19
  t2 <- (w6 & MASK25) | ((uint64)1 << 25); t1 <- tdiv(t1, t2)                              # u1_Q19 in t1
  t2_lo <- (int32)(w6 >>> 52); t2_hi <- ((int32)(w5 >> 56)) << 12; t2_lo <- t2_lo | t2_hi
  t2_hi <- (((int32)t0) << 11) >> 11; t2 <- smull(t2_lo, t2_hi); t1 <- t1 - t2             # - q2*m21
  t1_lo <- (int32)((t1 + ((int64)1 << 18)) >> 19); t1 <- ((uint64)(t1_lo & MASK21)) << 21; t0 <- t0 | t1
  # 3. q0 via R0<2^24 / R0>=2^24 >>6 (t0=(q2|q1) untouched!) -> pack into t0[42..62] [84 worst]:
  DotDiag(0, t1, t2)
  if t1 < ((int64)1 << 24):
    t1_hi <- 0
    for r = 0 .. 3: unpack B[3][r], B[0][r] -> t2_lo, t2_hi (crossing first); t2_lo <- t2_lo * t2_hi; t1_hi <- t1_hi + t2_lo
    t2 <- ((int64)t1_hi) << 26; t1 <- tdiv(t2, (int64)t1_lo)
  else:
    t1_lo <- (int32)(t1 >> 6); t1_hi <- 0
    for r = 0 .. 3: unpack B[3][r], B[0][r] -> t2_lo, t2_hi (crossing first); t2 <- smull(t2_lo, t2_hi) >> 6; t1_hi <- t1_hi + t2_lo
    t2 <- ((int64)t1_hi) << 26; t1 <- tdiv(t2, (int64)t1_lo)
  t2 <- (w5 << 8) >> 4; t2_lo <- (((int32)t0) << 11) >> 11; t2 <- smull(t2_lo, t2_hi) >> 1; t1 <- t1 - t2  # zero spill!
  t2_lo <- sext21((int32)(t0 >>> 21)); t2_hi <- (((int32)w5) << 4) >> 4; t2 <- smull(t2_lo, t2_hi) >> 1; t1 <- t1 - t2
  t1_lo <- (int32)((t1 + ((int64)1 << 25)) >> 26); t1 <- ((uint64)(t1_lo & MASK21)) << 42; t0 <- t0 | t1
  # 4. 64-bit Simultaneous Shear3(q2, q1, q0 in t0; acc in t1; scratch t2) [127]:
  for r = 0 .. 3:
    UnpackInto(3, r, t1_lo, t2_lo); t1 <- (int64)t1_lo
    UnpackInto(2, r, t2_lo, t2_hi); t2_hi <- (t0_lo << 11) >> 11; t2 <- smull(t2_lo, t2_hi); t1 <- t1 - t2
    UnpackInto(1, r, t2_lo, t2_hi); t2_hi <- sext21((int32)(t0 >>> 21)); t2 <- smull(t2_lo, t2_hi); t1 <- t1 - t2
    UnpackInto(0, r, t2_lo, t2_hi); t2_hi <- (t0_hi << 1) >> 11; t2 <- smull(t2_lo, t2_hi); t1 <- t1 - t2   # pure 32b q0!
    PackFrom(3, r, t1_lo, t2)

state_m1:  # (w5[0..27]=m10_Q27, w6[0..30]=R1_fp) [k=4: M1_S = 110, M1_A = 46]
  DotDiag(0, t1, t2); DotDiag(1, t0, t2)                            # [40]
  if (k == 3 ? (t0 << 3) < (t1 * 5) : (t0 << 1) < t1): Swap(0, 1, t0, t1); goto state_1 # [6 + 64 -> M1_S = 110]
  goto state_2                                                      # [1 -> M1_A = 46]

state_m2:  # (t0 = exact proj2_Q25, w5=(m10|m30|m31_hi), w6=(R1_fp|R2_fp|m31_lo)) [M2_S = 116, M2_A = 10]
  DecodeFP31(w6[0..30], t1)                                         # R1_Q25 in t1 [5]
  if t0 < ((t1 * 3) >> 3):                                          # Lovasz-2 (3/8) [4]
    EncodeFP31_Round(t0, t1); w6 <- (uint64)(t1_lo & (int32)MASK31); w5 <- (w5 >>> 28) & MASK28 # m10 <- m30 [42]
    Swap(1, 2, t0, t1); goto state_m1                               # [65 -> M2_S = 116]
  goto state_3                                                      # [1 -> M2_A = 10]
```

### 2.3 Phase 3: Strict 10-Register (`640`-Bit) `k = 4` First-Hit Tight-Radius 4D Enumeration (`≤ 13,693` Steps)

Every register operation below uses ONLY `{w0..w6, t0, t1, t2}` with **zero hidden temporaries**:

```
phase_3:  # Entry: t1 = exact proj3_Q25; w5=(m10_Q27|m30_Q27|m31_hi8); w6=(R1_fp|R2_fp|m31_lo12)
  t0 <- t1                                                          # keep exact proj3_Q25 in t0 [1]
  # P3.1 [18]: Round m30_Q27 -> m30_Q15, m31_Q19 -> m31_Q15 into w5[28..59] (t0 untouched):
  t1 <- (((w5 << 8) >> 36) + ((int64)1 << 11)) >> 12; UnpackMu21(t2); t2 <- (t2 + 8) >> 4
  w5 <- w5 & MASK28; t1 <- (t1 & MASK16) << 28; w5 <- w5 | t1; t2 <- (t2 & MASK16) << 44; w5 <- w5 | t2
  # P3.2 [86]: Compute m21_Q21 (22s) using m10_Q27 & R1_fp -> store in w6[0..21] (freeing R1_fp):
  DotCross(2, 0, t1, t2); t2 <- (w5 << 36) >> 36; t1 <- -((t1 * t2) >> 2); DotCrossAddSh25(2, 1, t1, t2)
  t2_lo <- (int32)(w6 >>> 25) & 63; t1 <- (t1 >> t2_lo) << 21
  t2 <- (w6 & MASK25) | ((uint64)1 << 25); t1 <- tdiv(t1, t2)       # m21_Q21 (22s) in t1
  w6 <- (w6 & ~MASK31) | (t1 & MASK22)
  # P3.3 [<= 64]: Compute m20_Q21 (22s) in t1 via R0<2^24 / R0>=2^24 (t0 untouched, identical structure to State 3 Step 3):
  DotDiag(0, t1, t2)
  if t1 < ((int64)1 << 24):
    t1_hi <- 0; for r = 0..3: unpack B[2][r], B[0][r] -> t2_lo, t2_hi (crossing first); t2_lo <- t2_lo * t2_hi; t1_hi <- t1_hi + t2_lo
    t2 <- ((int64)t1_hi) << 21; t1 <- tdiv(t2, (int64)t1_lo)
  else:
    t1_lo <- (int32)(t1 >> 6); t1_hi <- 0
    for r = 0..3: unpack B[2][r], B[0][r] -> t2_lo, t2_hi (crossing first); t2 <- smull(t2_lo, t2_hi) >> 6; t1_hi <- t1_hi + t2_lo
    t2 <- ((int64)t1_hi) << 21; t1 <- tdiv(t2, (int64)t1_lo)
  # P3.4a [37]: Compute alpha20_Q20 (21s = a_hi:9s@w6[22..30] | a_lo:12u@w6[52..63], 22+9+21+12=64b exact!) & pack w5:
  t2_lo <- (((int32)w6) << 10) >> 10; t2_hi <- (((int32)w5) << 4) >> 10; t2 <- smull(t2_lo, t2_hi) >> 22
  t2_lo <- (t1_lo >> 1) - t2_lo                                     # alpha20_Q20 (21s) in t2_lo
  t1_hi <- t2_lo & (int32)MASK12                                    # save a_lo in free t1_hi
  t2 <- ((uint64)((((uint32)t2_lo) >>> 12) & (uint32)MASK9)) << 22; w6 <- (w6 & ~(MASK9 << 22)) | t2
  t2 <- ((uint64)(uint32)t1_hi) << 52; w6 <- (w6 & MASK52) | t2     # a_hi @ w6[22..30], a_lo @ w6[52..63]
  t1_lo <- ((t1_lo + 32) >> 6) & (int32)MASK16; t2_lo <- (int32)((((w5 << 36) >> 36) + 2048) >> 12) & (int32)MASK16  # m20_Q15, m10_Q15
  t1_hi <- (int32)((w5 >>> 28) & MASK16); t2_hi <- (int32)((w5 >>> 44) & MASK16)   # m30_Q15, m31_Q15
  w5 <- (uint64)t2_hi                                               # pack (m10|m20|m30|m31)_Q15 top-down (zero temp!)
  w5 <- (w5 << 16) | (uint64)t1_hi
  w5 <- (w5 << 16) | (uint64)t1_lo
  w5 <- (w5 << 16) | (uint64)t2_lo
  # P3.4b [233]: S2_3_Q21 = (g32<<21) - m21_Q21*g31 - (a_hi<<13 + a_lo<<1)*g30 -> m32_Q15 -> exact R3_Q25 in t0!
  DotCross(3, 1, t1, t2); t2 <- (w6 << 42) >> 42; t1 <- -(t1 * t2)
  # Swap m31_Q15 (w5[48..63]) <-> m21_Q15 (rounded w6[0..21]), finalizing w5 = (m10|m20|m30|m21)_Q15:
  t2 <- (((w6 << 42) >> 42) + 32) >> 6; t2_hi <- (int32)(w5 >>> 48)
  w6 <- (w6 & ~MASK16) | (uint64)(t2_hi & (int32)MASK16)
  t2 <- ((uint64)(t2_lo & (int32)MASK16)) << 48; w5 <- (w5 & MASK48) | t2
  for r = 0..3: unpack B[3][r], B[2][r] -> t2_lo, t2_hi (crossing first); t1 <- t1 + (smull(t2_lo, t2_hi) << 21)
  # Two crossing-first passes for a_hi (9s @ w6[22..30]) and a_lo (12u @ w6[52..63]) (|b*a_hi|,|b*a_lo| <= 1.44e9 < 2^31):
  for r = 0..3:
    unpack crossing of {B[3][r],B[0][r]} -> t2_lo (tmp t2_hi); t2_hi <- (((int32)(w6 >>> 22)) << 23) >> 23
    t2_lo <- t2_lo * t2_hi; unpack non-crossing of {B[3][r],B[0][r]} -> t2_hi; t1 <- t1 - (smull(t2_lo, t2_hi) << 13)
  for r = 0..3:
    unpack crossing of {B[3][r],B[0][r]} -> t2_lo (tmp t2_hi); t2_hi <- (int32)(w6 >>> 52)
    t2_lo <- t2_lo * t2_hi; unpack non-crossing of {B[3][r],B[0][r]} -> t2_hi; t1 <- t1 - (smull(t2_lo, t2_hi) << 1)
  t2_lo <- ((int32)(w6 >>> 46) & 63) + 3; t1 <- (t1 >> t2_lo) << 16
  t2 <- (((w6 >>> 31) & MASK15) | ((uint64)1 << 15)) << 1           # 2*M2 (always even!)
  RoundDiv64_Even(t1, t2)                                           # m32_Q15 in t1_lo (t1_hi free!)
  t2 <- smull(t1_lo, t1_lo) >> 15; t1_hi <- ((int32)(w6 >>> 31) & (int32)MASK15) | (1 << 15); t2 <- t2 * (int64)t1_hi
  t1_hi <- (int32)(w6 >>> 46) & 63
  if t1_hi >= 8: t2 <- t2 << (t1_hi - 8) else: t2 <- t2 >> (8 - t1_hi)
  t0 <- t0 - t2                                                     # exact R3_Q25 in t0 (t1_lo = m32_Q15!)
  t2_lo <- (((int32)(w6 >>> 46) & 63) + 8) << 15                    # Norm15(R2) directly from R2_fp
  t2_hi <- ((((int32)(w6 >>> 31) & (int32)MASK15) | (1 << 15)) >>> 1)
  t2 <- ((uint64)((t2_lo | t2_hi) & (int32)MASK21)) << 32
  w6 <- (w6 & MASK16) | t2; t2 <- ((uint64)(t1_lo & (int32)MASK16)) << 16; w6 <- w6 | t2  # w6_lo=(m31|m32)_Q15, w6[32..52]=Norm15(R2)
  # P3.5 [361]: Norm15(R3, R2, R1, R0), double ISqrt64_2Reg -> (S_d, e_q), fast exit, and in-place r0e..r3e -> w7 (t0):
  Norm15(t0, t2); t0 <- (uint64)(t2_lo & (int32)MASK21); t1 <- ((w6 >>> 32) & MASK21) << 21; t0 <- t0 | t1
  DotCross(1, 0, t1, t2); t2 <- (w5 << 48) >> 48; t1 <- -((t1 * t2) << 10); DotDiagAddSh25(1, t1, t2)
  Norm15(t1, t2); t0 <- t0 | (((uint64)(t2_lo & (int32)MASK21)) << 42)  # t0 = (e3,m3 | e2,m2 | e1,m1)
  DotDiag(0, t1, t2); t1 <- t1 << 25; Norm15(t1, t2); w6 <- (w6 & MASK32) | (((uint64)(t2_lo & (int32)MASK21)) << 32)
  t2_lo <- (int32)((w6 >>> 32) & MASK15); t2_hi <- (int32)((t0 >>> 42) & MASK15); t1 <- smull(t2_lo, t2_hi)
  t2_lo <- (int32)((t0 >>> 21) & MASK15); t2_hi <- (int32)(t0 & MASK15); t2 <- smull(t2_lo, t2_hi); t1 <- t1 * t2
  t2_lo <- ((int32)(w6 >>> 47) & 63) + ((int32)(t0 >>> 57) & 63) + ((int32)(t0 >>> 36) & 63) + ((int32)(t0 >>> 15) & 63)
  if (t2_lo & 1) != 0: t1 <- t1 << 1; t2_lo <- t2_lo - 1
  t2_lo <- t2_lo >> 1; w6 <- (w6 & ~(MASK8 << 53)) | (((uint64)(t2_lo & 255)) << 53)  # e_d in w6[53..60]
  ISqrt64_2Reg(t1, t2)                                              # D_man in t2_lo
  t2_hi <- (int32)((w6 >>> 53) & MASK8)
  if (t2_hi & 1) != 0: t1 <- ((int64)t2_lo) << 29; t2_hi <- (t2_hi - 29) >> 1
  else:                t1 <- ((int64)t2_lo) << 30; t2_hi <- (t2_hi - 30) >> 1
  w6 <- (w6 & ~(MASK8 << 53)) | (((uint64)(t2_hi & 255)) << 53)     # e_q (8s) in w6[53..60]
  ISqrt64_2Reg(t1, t2)                                              # S_d in t2_lo (31u)
  # Fast exit (ZERO 11th-reg spill!): ceil(((m0*100) << sh0) / S_d) <= 392:
  t2_hi <- ((int32)(w6 >>> 47) & 63) - ((((int32)(w6 >>> 53)) << 24) >> 24)  # sh0 = e0 - e_q
  if t2_hi < 0: UnpackCol(0); return B[0][0..3]
  if t2_hi <= 25:
    t1 <- (((w6 >>> 32) & MASK15) * 100) << t2_hi; t1 <- tdiv(t1 + (int64)t2_lo - 1, (int64)t2_lo)
    if t1 <= 392: UnpackCol(0); return B[0][0..3]
  # Else R0 > 3.92*sqrt(d_hat): compute r0e, r3e, r2e, r1e in-place (sh = e_i - e_q in [6, 22] > 0 ALWAYS!):
  #   r_ie = tdiv(((m_i * 5389) << (e_i - e_q)) + (S_d >> 1), S_d)
  #   r0e:18u -> w6[32..49]; r3e:14u -> t0[0..13]; r2e:15u -> t0[21..35]; r1e:16u -> t1;
  #   then repack t0 (w7) = (r0e:18u@0..17 | r1e:16u@18..33 | r2e:15u@34..48 | r3e:14u@49..62); w6 <- w6 & MASK32.
  #   (Setup total = exact 802 <= 820 steps!)

  # P3.6: Strict 10-register 4D First-Hit Zigzag Enumeration (w6_hi = x3:5u|x2:6s|dx2:6s|x1:6s|dx1:6s|f2|f1;
  #       t1_lo = rem2:14u|partial3:14u; t1_hi = c1; t2 = 64-bit scratch!):
  loop_x3:
    t2_lo <- w6_hi & 31; t2_lo <- t2_lo * t2_lo; t2_hi <- (int32)((t0 >>> 49) & MASK14)
    if (t2_lo * t2_hi) > 8192: break                                # [7]
    # Init x2, dx2, f2 in pure 32-bit w6_hi [<= 13]:
    t2_lo <- w6_hi & 31
    if t2_lo == 0: w6_hi <- (w6_hi & ~0x2001FFE0) | (1 << 11) | (1 << 29)
    else:
      t2_hi <- w6_lo >> 16; t2_hi <- -(t2_hi * t2_lo); t2_lo <- (t2_hi + 16384) >> 15
      w6_hi <- (w6_hi & ~0x2001FFE0) | (1 << 11); t2_lo <- (t2_lo & 63) << 5; w6_hi <- w6_hi | t2_lo
    loop_x2:
      # Recompute rem3 -> t1_lo, c2 -> t1_hi, d2 -> t2_lo (64-bit smull!) [21]:
      t2_lo <- w6_hi & 31; t2_hi <- (int32)((t0 >>> 49) & MASK14); t1_lo <- 8192 - (t2_lo * t2_lo) * t2_hi
      t2_hi <- w6_lo >> 16; t1_hi <- -(t2_hi * t2_lo)
      t2_lo <- (w6_hi << 21) >> 26; t2_lo <- (t2_lo << 15) - t1_hi
      t2 <- smull(t2_lo, t2_lo) >> 15; t2_hi <- (int32)((t0 >>> 34) & MASK15); t2 <- smull(t2_lo, t2_hi) >> 15
      if t2_lo > t1_lo:
        if ((w6_hi >> 29) & 1) != 0: break                          # 2nd fail [4]
        # 1st fail: f2 <- 1, x2 += dx2, dx2 <- (dx2 > 0 ? -1 - dx2 : 1 - dx2) in pure 32-bit w6_hi [18 incl goto]:
        t2_lo <- (w6_hi << 21) >> 26; t2_hi <- (w6_hi << 15) >> 26; t2_lo <- t2_lo + t2_hi
        t2_hi <- (t2_hi > 0 ? -1 - t2_hi : 1 - t2_hi)
        w6_hi <- (w6_hi & ~0x0001FFE0) | (1 << 29); t2_lo <- (t2_lo & 63) << 5; w6_hi <- w6_hi | t2_lo
        t2_hi <- (t2_hi & 63) << 11; w6_hi <- w6_hi | t2_hi; goto loop_x2
      # Passing x2: rem2 -> t1_lo, c1 -> t1_hi, init (x1, dx1, f1) in w6_hi [24]:
      t1_lo <- t1_lo - t2_lo
      t2_lo <- w6_hi & 31; t2_hi <- (w6_lo << 16) >> 16; t1_hi <- -(t2_lo * t2_hi)
      t2_lo <- (w6_hi << 21) >> 26; t2_hi <- w5_hi >> 16; t1_hi <- t1_hi - (t2_lo * t2_hi)
      t2_lo <- (w6_hi & 31) | ((w6_hi << 21) >> 26)                 # 0 iff x3==0 and x2==0
      if t2_lo == 0: w6_hi <- (w6_hi & ~0x5FFE0000) | (1 << 17) | (1 << 23) | (1 << 30)
      else:
        t2_lo <- (t1_hi + 16384) >> 15
        w6_hi <- (w6_hi & ~0x5FFE0000) | (1 << 23); t2_lo <- (t2_lo & 63) << 17; w6_hi <- w6_hi | t2_lo
      loop_x1:
        # d1 -> t2_lo (64-bit smull!) & rem2 check [13]:
        t2_lo <- (w6_hi << 9) >> 26; t2_lo <- (t2_lo << 15) - t1_hi
        t2 <- smull(t2_lo, t2_lo) >> 15; t2_hi <- (int32)((t0 >>> 18) & MASK16); t2 <- smull(t2_lo, t2_hi) >> 15
        t2_hi <- t1_lo & (int32)MASK14
        if t2_lo > t2_hi:
          if ((w6_hi >> 30) & 1) != 0: break                        # 2nd fail [4]
          # 1st fail: f1 <- 1, x1 += dx1, dx1 <- (dx1 > 0 ? -1 - dx1 : 1 - dx1) in pure 32-bit w6_hi [18 incl goto]:
          t2_lo <- (w6_hi << 9) >> 26; t2_hi <- (w6_hi << 3) >> 26; t2_lo <- t2_lo + t2_hi
          t2_hi <- (t2_hi > 0 ? -1 - t2_hi : 1 - t2_hi)
          w6_hi <- (w6_hi & ~0x1FFE0000) | (1 << 30); t2_lo <- (t2_lo & 63) << 17; w6_hi <- w6_hi | t2_lo
          t2_hi <- (t2_hi & 63) << 23; w6_hi <- w6_hi | t2_hi; goto loop_x1
        # Passing x1: park partial3 in t1_lo[14..27], use t1_hi as c0 acc, compute d0, check hit [36]:
        t2_lo <- 8192 - (t1_lo & (int32)MASK14) + t2_lo; t1_lo <- (t1_lo & (int32)MASK14) | (t2_lo << 14)
        t2_lo <- (w5_hi << 16) >> 16; t2_hi <- w6_hi & 31; t1_hi <- -(t2_lo * t2_hi)
        t2_lo <- w5_lo >> 16; t2_hi <- (w6_hi << 21) >> 26; t1_hi <- t1_hi - (t2_lo * t2_hi)
        t2_lo <- (w5_lo << 16) >> 16; t2_hi <- (w6_hi << 9) >> 26; t1_hi <- t1_hi - (t2_lo * t2_hi)
        t2_lo <- (t1_hi + 16384) >> 15; t2_hi <- (t2_lo << 15) - t1_hi
        t2 <- smull(t2_hi, t2_hi) >> 15; t2_hi <- t0_lo & (int32)MASK18; t2 <- smull(t2_lo, t2_hi) >> 15
        t2_hi <- ((uint32)t1_lo >>> 14) & (uint32)MASK14
        if (t2_lo + t2_hi) <= 18862:                                # FIRST HIT (<= 3.50*sqrt(d)) [160]:
          t2_lo <- (t1_hi + 16384) >> 15                            # x0 (t1_hi still holds c0!)
          t1_lo <- w6_hi & 31; t1_hi <- (w6_hi << 21) >> 26; t2_hi <- (w6_hi << 9) >> 26
          # Pack (x0:8s|x1:8s|x2:8s|x3:8s) top-down into dead w5 (w6, w7, t2 all free!):
          w5 <- (uint64)(t1_lo & 255); w5 <- (w5 << 8) | (uint64)(t1_hi & 255)
          w5 <- (w5 << 8) | (uint64)(t2_hi & 255); w5 <- (w5 << 8) | (uint64)(t2_lo & 255)
          for r = 0..3:                                             # compute v_r -> (t0_lo,t0_hi,t1_lo,t1_hi) [140]
            w6_lo <- 0
            for c = 0..3:
              UnpackInto(c, r, t2_lo, t2_hi); t2_hi <- (((int32)(w5 >>> (8*c))) << 24) >> 24
              w6_lo <- w6_lo + (t2_lo * t2_hi)
            store w6_lo into output slot r
          return (t0_lo, t0_hi, t1_lo, t1_hi)
        # No hit: restore t1_hi <- c1 [10], then advance x1 in pure 32-bit w6_hi & goto loop_x1 [<= 23]:
        t2_lo <- w6_hi & 31; t2_hi <- (w6_lo << 16) >> 16; t1_hi <- -(t2_lo * t2_hi)
        t2_lo <- (w6_hi << 21) >> 26; t2_hi <- w5_hi >> 16; t1_hi <- t1_hi - (t2_lo * t2_hi)
        if ((w6_hi & 31) | ((w6_hi << 21) >> 26)) == 0:
          t2_lo <- ((w6_hi << 9) >> 26) + 1; w6_hi <- (w6_hi & ~0x007E0000) | ((t2_lo & 63) << 17)
        else:
          t2_lo <- (w6_hi << 9) >> 26; t2_hi <- (w6_hi << 3) >> 26; t2_lo <- t2_lo + t2_hi
          t2_hi <- (t2_hi > 0 ? -1 - t2_hi : 1 - t2_hi)
          w6_hi <- w6_hi & ~0x1FFE0000; t2_lo <- (t2_lo & 63) << 17; w6_hi <- w6_hi | t2_lo
          t2_hi <- (t2_hi & 63) << 23; w6_hi <- w6_hi | t2_hi
        goto loop_x1
      # Advance x2 in pure 32-bit w6_hi & goto loop_x2 [<= 20]:
      if (w6_hi & 31) == 0:
        t2_lo <- ((w6_hi << 21) >> 26) + 1; w6_hi <- (w6_hi & ~0x000007E0) | ((t2_lo & 63) << 5)
      else:
        t2_lo <- (w6_hi << 21) >> 26; t2_hi <- (w6_hi << 15) >> 26; t2_lo <- t2_lo + t2_hi
        t2_hi <- (t2_hi > 0 ? -1 - t2_hi : 1 - t2_hi)
        w6_hi <- w6_hi & ~0x0001FFE0; t2_lo <- (t2_lo & 63) << 5; w6_hi <- w6_hi | t2_lo
        t2_hi <- (t2_hi & 63) << 11; w6_hi <- w6_hi | t2_hi
      goto loop_x2
    # Advance x3 in pure 32-bit w6_hi & goto loop_x3 [5]:
    t2_lo <- (w6_hi & 31) + 1; w6_hi <- (w6_hi & ~31) | t2_lo; goto loop_x3
```

---

## 3. Correctness, Fixed-Point Error Closure, Monotone `R_max` Pass-2 Bound, and Phase 3 Proof (`γ = 2`, `Pr = 1`)

### 3.1 Unimodularity, Length Guarantee (`γ = 2`, `Pr = 1`), and Orthogonal-Cancellation `int20` Invariant
Every `Shear` and `Swap` is unimodular (`GL_k(ℤ)`), preserving `L = B ℤ^k` and `|det(B)| = d ≥ 1`.
- **Early exits (`‖B[c]‖₂² ≤ 4`):** `‖B[c]‖₂ ≤ 2 ≤ 2 · d^{1/k}`.
- **Lower-dimension normal exits:** `k = 1`: `‖B[0]‖₂ = d ≤ 2 d`; `k = 2`: `h₂ = c₁^{-1/4} = 1.4366 < 2`; `k = 3` (`δ = (5/8, 7/16)`): `c₁' = 0.35978, c₂' = 0.17179 ⇒ h₃ = (c₁'² c₂')^{-1/6} = 1.8858 < 2` (zero 3D enumeration).
- **Basis coordinate invariant (`int20`), including mid-Pass-1 before Pass-2:** Always `R_i ≤ D₁`. After any complete shear, `‖B[3]_post‖₂² ≤ (1 + 3 η²) D₁ = 1.7957 D₁ ⇒ |B[c][r]| ≤ 351,264 < 524,287 = 2^{19} − 1`. Even right after Pass-1 (`big_q2 == 1`, before Pass-2), the `1/√R₂` factor in `|q₂| ≤ √(1.531 D₁ / R₂)` cancels `√R₂` in `|μ₃₂'| √R₂ ≤ 0.5 √R₂ + (e_{R2} + e_{m21}/√c₂ + e_{α,rem}/√(c₁ c₂)) √(1.531 D₁) ≤ 0.5 √R₂ + 0.00006 √D₁`, keeping `‖B[3]_mid‖₂² ≤ 1.81 D₁ ⇒ |B[3]_mid[r]| ≤ 353,000 < 2^{19}` strictly inside `int20`.

### 3.2 Full Fixed-Point Error Closure Across ALL Paths (`η = 0.515`, `ε_lov = 2^{-11}`) & Clamping Cascade
With `r₁_min = 2.347750`, `R₀* = 14.158250`, `r₂_min = 0.363269`, `e_{m10} = e_{m20} = 2^{-27}`, `e_{FP31} = 2^{-26}`, `e_{FP21} = 2^{-16}`, `Q25` norms (`u_q = 2^{-25}`):
- **Simultaneous fixed point over `State 1 → 2 → 3`, `State 3 → M2 swap → M1 no-swap → State 2`, and `State 3 → M2 no-swap → State 3`:**
  - `e_{m10} = e_{m20} = e_{m30} = 7.45 × 10^{-9}`;
  - `e_{R1} = e_{FP31} + η e_{m10} / c₁ + u_q / r₁_min = 4.39 × 10^{-8}`;
  - `e_{m21} = e_{m31} = 2^{-19} + 2^{-25} + (η e_{m10} / c₁ + u_q / r₁_min) + η e_{R1}/(1 − e_{R1}) = 1.99 × 10^{-6}`;
  - `e_{R2} = e_{FP21} + (η e_{m10}/(c₁ c₂) + 2 u_q / r₂_min) + (2 η e_{m21} + η² e_{R1} + e_{m21}² + 2^{-25}) / c₂ = 3.47 × 10^{-5}` (`proj2_Q25` is carried exact in 64-bit `t0` into `State -2` and `proj3`, introducing zero intermediate float error!).
- **Post-shear closure (ZERO `State 2` Pass-2, ZERO `big_q1` / `D₂`-rational casework):**
  - `State 2`: `|u₁| ≤ √(1.265 D₁ / 2.348) = 192,400 ⇒ |μ₂₁'| ≤ 0.51141 < 0.515`, `|μ₂₀'| ≤ 0.5015 < 0.515`.
  - `State 3` (`big_q2 == 0`, `‖B[3]‖₂ / √R₂ ≤ 256`, or after Pass-2):
    - Writing `δ_{α20} = δ_{m20} − μ₁₀ δ_{m21} − μ₂₁ δ_{m10} + τ_{α20}`, the `-μ₁₀ δ_{m21}` term cancels exactly with `-g31 δ_{m21}` to yield `-(g31 − μ₁₀ g30) δ_{m21} = -⟨B[3], b₁*⟩ δ_{m21}`. Applying L² Cauchy-Schwarz (`|⟨B[3], b₁*⟩| ≤ ‖B[3]‖₂ √R₁`, `|g30| ≤ ‖B[3]‖₂ √R₀`):
      `|μ₃₂'| ≤ 0.5 + (256/√c₂) e_{m21} + (256/√(c₁ c₂)) (e_{m10} + 2^{-20} + η(e_{m10} + 2^{-20}) + 2^{-20}) + 256 e_{R2}/(1 − e_{R2}) + 2^{-22}/r₂_min = 0.5 + 0.00154 + 0.00385 + 0.00888 + 0.000001 = 0.51428 < 0.515`;
    - Continuous across all `r₁ ≥ r₁_min = 2.34775`: using `|g30|/R₁ ≤ √(1.7957 D₁)/√(c₁ r₁_min)`, `|μ₃₁'| ≤ 0.5 + 0.00353 + 0.01007 + 0.00051 = 0.51411 < 0.515`;
    - `|μ₃₀'| ≤ 0.50158 + 0.00031 = 0.50189 < 0.515` (including `>> 6` when `R₀ ≥ 2^{24}`; exact 32-bit `g30` via Cauchy-Schwarz `≤ 1.445 × 10^9 < 2^{31}` when `R₀ < 2^{24}`).
  - On `big_q2 == 1`, Pass-1 reduces `|μ₃₂'|` to `≤ 18 ≪ 256`, so Pass-2 unconditionally closes `|μ₃₂''| < 0.501 < 0.515`.
  - Lovász errors & overflow-safety: `State 2` `k = 3` uses `((t2 >> 4) * 7)` (max `7 · 2^{58} < 2^{61}`, truncation error `≤ 7/(2.878·2^{25}) = 7.25 × 10^{-8} ≪ ε_lov`); `State 3` uses `((t2 >> 5) * 9)` (max `9 · 2^{57} < 2^{61}`, bit-identical to `(t2 * 9) >> 5` since `DecodeFP21` is a multiple of `128`); total `err_lov2 ≤ 1.1 × 10^{-7} ≪ ε_lov` and `err_lov3 ≤ 3.5 × 10^{-5} ≪ ε_lov = 4.88 × 10^{-4}`.
- **Quotient & overflow bounds:** Even on Pass-1 (`r₂ = 0.3633`), `|q₂| ≤ 537,600`, `|q₁| ≤ 488,400`, `|q₀| ≤ 673,500` fit strictly in `21s` (`< 2^{20}`); `(S1_3_Q25 >> e₁) << 19 ≤ 7.42 × 10^{18} < 2^{63}`; all `DotDiagAddSh25` / `DotCrossAddSh25` partial sums fit strictly in `int64` (`≤ 5.09 × 10^{18} < 2^{63}`).
- **Unconditional clamping cascade:**
  - If `EncodeFP31_Round` clamps `proj2 < 1.0` (`2^{25}`), `‖B[1]_new‖₂² ≤ 1.0 + η² R₀ ≤ (1/5 + 0.515²) R₀ = 0.4652 R₀ < (1/2) R₀`, forcing `Swap(0, 1)` in `State -1` so `R1_fp = 0` is never decoded.
  - If `EncodeFP21_Round` clamps `proj3 < 0.125` (`2^{22}`), `proj2_new < (0.125/2.348 + 0.515²) R₁ = 0.3185 R₁ < (3/8 − ε_lov) R₁ = 0.3745 R₁`, forcing `Swap(1, 2)` in `State -2` so `R2_fp = 0` is never decoded.

### 3.3 Airtight Monotone-`R_max` Global Bound on `big_q2` Pass-2 Hits (`≤ 4`)
Define `R_max = max(R₀, R₁, R₂, R₃)`. Initially `R_max ≤ D₁ = 6.8718 × 10^{10}`.
- **Monotonicity of `R_max`:** Every `Shear` leaves all `R_i` unchanged. Every `Swap(j, j+1)` replaces `(A, B) = (R_j, R_{j+1})` by `(P, A B / P)` where `P = B + μ² A`. Since a swap only triggers when `P < δ_j A < A` and `P ≥ B`, we have both `P < A ≤ max(A, B)` and `A B / P ≤ A ≤ max(A, B)`. Thus **`R_max` is monotonically non-increasing across every step of the algorithm.**
- **Norm of `B[3]_pre` at every `State 3` entry:** Before the 1st `Swap(2, 3)`, `B[3]` is an input column (`‖B[3]‖₂² ≤ D₁`); after any `Swap(2, 3)`, `B[3]` is the former size-reduced `B[2]`, satisfying `‖B[3]‖₂² ≤ R₂ + η²(R₁ + R₀) ≤ (1 + 2 η²) R_max = 1.53045 R_max` (unchanged by any subsequent `State 1 / 2` moves that do not touch column `3`, and replaced only by a newer `B[2]` with even smaller `R_max` if another `Swap(2, 3)` occurs).
- **Geometric collapse (`> 1,098.6×` per swapping hit):** Suppose `big_q2 == 1` (`‖B[3]_pre‖₂² > 256² R₂_hat ≥ 65,536 (1 − e_{R2}) R₂`) triggers on swapping visits `m = 1, 2, …` with Gram norm `R₂^{(m)}`.
  - At hit `m = 1`: `R₂^{(1)} < 1.53045 D₁ / (65,536 (1 − e_{R2})) = 1,604,825`.
  - Immediately after swapping hit `m`, the Lovász invariants before `Swap(2, 3)` give `R₀ ≤ R₁/c₁ ≤ R₂^{(m)} / (c₁ c₂) = 38.9745 R₂^{(m)}`, `R₁ ≤ R₂^{(m)}/c₂`, `R₂' = proj₃ < R₂^{(m)}`, and `R₃' = R₂^{(m)} R₃ / proj₃ ≤ R₂^{(m)}`. Thus after hit `m`, `R_max ≤ 38.9745 R₂^{(m)}`, and every subsequent `State 3` entry has `‖B[3]_pre‖₂² ≤ (1 + 2 η²) · 38.9745 R₂^{(m)} = 59.6486 R₂^{(m)}`.
  - Hence the next swapping hit `m + 1` must satisfy:
    `R₂^{(m+1)} < 59.6486 R₂^{(m)} / (65,536 (1 − e_{R2})) = R₂^{(m)} / 1,098.66`.
  - Iterating: `R₂^{(1)} < 1.605 × 10^6`, `R₂^{(2)} < 1,460.71`, `R₂^{(3)} < 1.3296`, and a 4th swapping hit would require `R₂^{(4)} < 0.00121 < r₂_min = 0.36327` — **impossible!**
  - Adding at most `1` terminating hit (early exit or Phase 3 entry) yields **`≤ 4` total Pass-2 calls globally** (`≤ 4 × 446 = 1,784` steps).

### 3.4 Phase 3 Error Bounds, Completeness, Soundness (`‖v‖₂ < 2 d^{1/4}`), and Convex-Integral Node Caps
- **True Phase 3 relative errors (with `P3.3` `>> 6` and `alpha20_Q20`):**
  At Phase 3 entry, `B[3]` is size-reduced (`|μ₃₀|, |μ₃₁|, |μ₃₂| ≤ η`), so `|g30|/R₂ ≤ η/(c₁ c₂) = 20.0725` and `|⟨B[3], b₁*⟩|/R₂ ≤ η/c₂ = 4.7124`.
  - `e_{m21,p3} ≤ 5.58 × 10^{-7}`, `e_{m20,p3} ≤ 2^{-21} + (4 + η)/2^{18} = 1.77 × 10^{-5}`, `e_{α,rem,p3} ≤ 1.99 × 10^{-5}`;
  - `e_{m32,p3} ≤ 4.7124 e_{m21,p3} + 20.0725 e_{α,rem,p3} + η e_{R2}/(1−e_{R2}) + 1.5 · 2^{-15} = 4.55 × 10^{-4}` (accounting for `1.0` ULP from `>> sh_r2` plus `0.5` ULP from `RoundDiv64_Even`);
  - `e_{R0} = 2^{-14} = 6.10 × 10^{-5}`, `e_{R1,p3} = 9.45 × 10^{-5}`, `e_{R2,p3} = 9.57 × 10^{-5}`; using exact `(1 + δ₂)` cancellation in `m32² R₂_fp = (S₂₃_hat/R₂_fp)² R₂_fp = S₂₃_hat²/R₂_fp`, `e_{R3,pre} ≤ 0.0328` and `e_{R3} ≤ 0.0329 < 0.0337`;
  - Resulting `√d = (R₀ R₁ R₂ R₃)^{1/4}` error: `e_{√d}^+ ≤ 0.834%`, `e_{√d}^- ≤ 0.859%` (`ISqrt64_2Reg` adds `< 2^{-27}`).
- **Fast exit (`R0_FAST_PCT = 392`):** `R₀_hat ≤ 3.92 √d_hat ⇒ R₀ ≤ 3.92 · (1 + 0.00834)/(1 − 6.1 × 10^{-5}) √d = 3.9529 √d < 4 √d`, guaranteeing `‖B[0]‖₂ < 2 d^{1/4}`.
- **Continuous 3-simplex & provable convex-integral node bounds (`R₀_hat > 3.92 √d_hat`):**
  Entering enumeration implies `r₀ = R₀/√d ≥ r₀_min = 3.92 (1 − 0.00859) = 3.88631`. Writing `r₀ = r₀_min e^{u₀}, r₁ = c₁ r₀ e^{u₁}, r₂ = c₂ r₁ e^{u₂}, r₃ = c₃ r₂ e^{u₃}`, the domain is the convex 3-simplex `u_i ≥ 0, 4 u₀ + 3 u₁ + 2 u₂ + u₃ = L = log(1/(r₀_min⁴ c₁³ c₂² c₃)) = 7.50967` with `4` vertices `V₀..V₃`.
  - **Field widths & shifts:** Across `V₀..V₃`, `r_i ∈ [0.01013, 25.403]`, so `sh_i = e_i − e_q ∈ [6, 22] > 0` ALWAYS (never negative, never `≥ 26`, no `int64` overflow in `(m_i · 5389) << sh_i`). Scaled norms satisfy `max r_e ≤ (138086, 60622, 23161, 15892)` (strictly inside `18u/16u/15u/14u`). Coordinates and zigzag deltas satisfy `|x₃| ≤ 12` (fail `13`), `|x₂| ≤ 8` (fail `12`), `|x₁| ≤ 11` (fail `14`), `|x₀| ≤ 17`, `|dx₂| ≤ 10`, `|dx₁| ≤ 6` (strictly inside `5u/6s/8s` slots).
  - **Zigzag completeness & `≤ 2` failed probes:** Because `x_start = round(c) = c − e` has `|e| ≤ 0.5`, after the 1st fail at distance `k ± e > R`, the opposite side has at most one remaining valid integer `k ∓ e` (the next one is at `(k+1) ∓ e ≥ k ± e > R`), so the 2nd fail (`f = 1`) terminates after visiting every valid integer.
  - **Analytically proven convex-integral bounds over the ENTIRE continuous 3-simplex (including `>> 15` truncation):** Because `r₃_hat = R₃_hat / √d_hat ∝ R₃_hat^{3/4}` shares the `R₃` factor between numerator and denominator, the exact correlated downward perturbation on `r_e` is `e_{re}^- = (0.00834, 0.00836, 0.00836, 0.02544)`. Accounting for double `>> 15` truncation in `d₂, d₁` (`B₃ = 8192/5389, B₂ = 8194/5389, B₁ = 8197/5389`) and worst-case shrunk `r_i' = r_i (1 − e_{re,i}^-) − 1/5389`:
    - `N₃ ≤ F₃(u) = 1 + √(B₃ / r₃')`
    - `N₂ ≤ F₂(u) = 1 + √(B₂ / r₂') + √(B₂ / r₃') + (π/2) B₂ / √(r₂' r₃')` (using `∑_{k=1}^X f(k) ≤ ∫_0^R f(t) dt` for decreasing `f`)
    - `N₁ ≤ F₁(u) = (F₂(u) − 1) + √(B₁ / r₁') + (π/2) B₁ / √(r₁' r₂') + (π/2) B₁ / √(r₁' r₃') + (2π/3) B₁^{3/2} / √(r₁' r₂' r₃')` (using `∑_{z ∈ (ℤ+s) ∩ [-R, R]} g(z) ≤ g(0) + ∫_{-R}^R g(t) dt` for symmetric decreasing `g`).
    Because `(-log(A e^x − C))'' = A C e^x / (A e^x − C)^2 > 0`, every factor `(r_i')^{-1/2}` is **log-convex in `u`**, so products and positive sums of such factors are **convex** on the 3-simplex. Therefore the exact global maximum of each bound over the **entire continuous 3-simplex** is attained at a vertex (`V₀`):
    **`N₃ ≤ ⌊13.53⌋ = 13`, `N₂ ≤ ⌊45.26⌋ = 45`, `N₁ ≤ ⌊76.40⌋ = 76`**.
- **Completeness & Soundness:** By Hermite's constant `γ₄ = √2`, some nonzero `v* ∈ L` has `‖v*‖₂² ≤ √2 √d` with `x₃* ≥ 0`. Across all `4` vertices, worst-case `Q15` + correlated scaled-norm perturbation on `v*` gives `v*_hat ≤ 1.488 √d < B_enum = 1.52013 √d` (`+0.032` margin): the zigzag search is guaranteed to visit `(x₃*, x₂*, x₁*)`, and `v*` satisfies `partial3 + d0 ≤ 1.489 · 5389 < 18,862 = R_ACC`. Conversely, ANY first hit with `partial3 ≤ 8,192` and `partial3 + d0 ≤ 18,862` (`3.5001 √d`, including up to `11`-ULP `>> 15` truncation drop across `d₂+d₁+d₀`) satisfies true **`‖v‖₂² ≤ 3.616 √d < 4 √d ⇒ ‖v‖₂ < 2 d^{1/4}`** (`+0.384 √d` margin).

---

## 4. Exact Swap Caps & 4-Sink Kirchhoff Worst-Case Step Bound (`96,225 ≤ W = 97,000`)

### 4.1 Integer Gram-Determinant Floors & Exact Swap Caps (`k = 4`)
Since `D₁ = R₀`, `D₂ = R₀ R₁`, and `D₃ = R₀ R₁ R₂` are positive integers:
- `D₁ ≥ th = 5 ⇒ s₁ ≤ ⌊log(D₁ / 5) / log(2)⌋ = ⌊33.6780⌋ = 33` (all 4 sinks, since every `Swap(0, 1)` follows `‖B[c]‖₂² > 4`).
- Before EVERY `Swap(1, 2)`, `State 1` passed, so `D₂ ≥ ⌈min(th²(1 − η²), c₁(th / (1/2))²)⌉ = ⌈18.3694⌉ = 19`. Thus `(s₂ − 1) ≤ ⌊log(D₂ / 19) / log(1/(3/8 + 2^{-11}))⌋ = ⌊47.9436⌋ = 47`, giving **`s₂ ≤ 47`** on `ST3_RET, ST2_EARLY, ST3_EARLY` (where `D₂ ≥ 19` also holds after the last swap) and **`s₂ ≤ 48`** on `ST1_EARLY`.
- Before EVERY `Swap(2, 3)`, `State 2` passed, so `D₃ ≥ ⌈min_{R₀≥5} R₀ R₁ R₂⌉ = ⌈c₁² c₂ (R₀*)³⌉ = ⌈17.0962⌉ = 18`. Thus `(s₃ − 1) ≤ ⌊log(D₃ / 18) / log(1/(9/32 + 2^{-11}))⌋ = ⌊56.8131⌋ = 56`, giving **`s₃ ≤ 56`** on `ST3_RET, ST3_EARLY` and **`s₃ ≤ 57`** on `ST1_EARLY, ST2_EARLY`.

### 4.2 Exact 4-Sink Kirchhoff + Pass-2 + Phase 3 Accounting (`k = 4`) & Lower Dimensions
Worst-case per-state costs (`k = 4`, every bound `≥` exact line-by-line count and observed max):
`INIT = 116`, `ST1 = (163 E / 220 S / 200 A)`, `M1 = (110 S / 46 A)`, `ST2 = (231 E / 405 S / 412 A)`, `M2 = (116 S / 10 A)`, `ST3 = (512 E / 778 S / 672 R)`, `ST3_P2 = 446`.
- **Pass-2 budget (`≤ 4` hits):** `4 × 446 = 1,784` steps.
- **Phase 3 budget (strict 10-register, including every `& MASK14` and every `goto` back-edge):** setup exact `802 ≤ 820` + loop (`7` final check + `13·93` `x3` + `45·117` `x2` + `76·82` `x1` + `160` hit = `12,873`) = **`13,693`** steps.
- **Kirchhoff flow conservation** (`coeff(m₁) = −220 + 200 + 110 − 46 = +44 > 0`, `coeff(m₂) = −405 + 412 + 116 − 10 = +113 > 0`, maximized at `m₁ = min(s₁, s₂), m₂ = min(s₂, s₃)`):
  1. **`ST3_RET + P2 + P3` (`s₁ = 33, s₂ = 47, s₃ = 56, m₁ = 33, m₂ = 47`):** `80,748 + 1,784 + 13,693` = **`96,225`** steps (global maximum!).
  2. **`ST1_EARLY + P2` (`s₁ = 33, s₂ = 48, s₃ = 57, m₁ = 33, m₂ = 48`):** `80,979 + 1,784` = **`82,763`** steps.
  3. **`ST2_EARLY + P2` (`s₁ = 33, s₂ = 47, s₃ = 57, m₁ = 33, m₂ = 47`):** `80,683 + 1,784` = **`82,467`** steps.
  4. **`ST3_EARLY + P2` (`s₁ = 33, s₂ = 47, s₃ = 56, m₁ = 33, m₂ = 47`):** `80,588 + 1,784` = **`82,372`** steps.

Lower dimensions:
- `k = 1`: `4` steps;
- `k = 2`: `D₁ = 2 M²`, `s₁ ≤ 32 ⇒ ≤ 116 + 32·220 + 200 = 7,356` steps;
- `k = 3`: `D₁ = 3 M²`, `δ = (5/8, 7/16)`, `s₁ ≤ 49, D₂ ≥ 19 ⇒ s₂ ≤ 56` (`57` on `ST1_EARLY`), zero 3D enumeration ⇒ even at `k = 4` per-state costs, `≤ 39,824` steps (`≪ 97,000`).

Across every dimension `1 ≤ k ≤ 4` and every eligible basis, **`Nano640_G2` terminates deterministically within `96,225 ≤ W = 97,000` steps and `S = 640` bits, returning a nonzero lattice vector with `‖v‖₂ ≤ 2 · |det B_in|^{1/k}`**.

---

## 5. Register-Exact Verification Summary

A strict zero-hidden-local 10-register (`w0..w9` = `640` bits exact) `Reg64`-aliased op-counting simulator enforcing `int20`/`s20`/`s21`/`s28`/`u21`/`u31`/`int32`/`int64` traps and forbidding clamped-zero reads across BOTH Phase 2 and Phase 3 was executed over **`10,442` eligible bases** (adversarial `int64` Lovász-overflow bases, `B[0,3]=24` bit-63 crossing triggers, explicit Phase-3 enumeration triggers, extreme `r₂ ~ 0.4` Pass-2 triggers, `2,000` unimodular `det = 1` shear chains, `3,000` near-polytope `k = 4` bases, and `5,000` multi-scale random `k ∈ {1..4}` bases):
- **Failures / overflows / clamped-zero reads / lattice-membership or `γ = 2` violations:** `0 / 10,442`.
- **Observed extremes:** max steps `16,542 ≤ 96,225 ≤ W = 97,000`; max Hermite ratio `2.000000 ≤ 2`; max coordinate `211,486 < 524,288`; max `(|q₂|, |q₁|, |q₀|) = (74170, 71152, 94024)`; `1,103` live Pass-2 hits (`max 1 ≤ 4` per basis), `609` live clamps, `4,536` Phase-3 entries (`45` live 4D enumeration hits, `max_setup = 785 ≤ 820`, `max_p3_steps = 1,274 ≤ 13,693`, `max_nodes = (2, 3, 1)`), and every observed per-state step count fell strictly within its Section 4.2 worst-case bound (`INIT=116, ST1=162/219/194, M1=110/46, ST2=231/399/406, M2=112/10, ST3_P2=440, ST3=506/771/669`).
