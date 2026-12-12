# `DetGatedL2_G4k`: Determinant-Gated Single-Band `Q22` Exact-2D-Gauss Algebraic L² — Certificate `(4, 2800, 1024, 4096/1)`

This submission certifies the tuple **`(n, W, S, γ) = (4, 2800, 1024, 4096/1)`** through cutoff **`n = 4`** (covering every actual dimension `k` and precision setting `p` with `1 ≤ k ≤ p ≤ 4` and every full-rank integer basis `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[r, c]| < 2^{⌈p/4⌉+16} = 131,072`, and therefore also covering cutoff **`2`**). The algorithm is **100% deterministic** (`Pr_ω = 1 ≥ 99/100`), requires **zero bit-packing**, **zero multi-band dispatch**, **zero clamping**, and **zero hidden temporary registers**, and proves all length, overflow, work, and space bounds analytically on every eligible basis.

---

## 1. Core Idea: Determinant-Gated Threshold Compression (`TH ≥ 2^{32}`)

Let `M = 2^{17} − 1 = 131,071`, `R_max = 4 M² = 68,718,428,164 < 2^{36}`, and `d = |det(B_in)| ≥ 1`. Every eligible basis satisfies `‖B_in[:, c]‖₂ ≤ √k · M`, and by Cramer's adjugate identity `B_in · adj(B_in) = det(B_in) · I_k`, the vector `d · e_0 = (d, 0, …, 0)^T = B_in · (sgn(det(B_in)) · adj(B_in) · e_0)` is always a nonzero vector in `L = B_in · ℤ^k` of length `d`.

1. **Dimensions `k ∈ {1, 2, 3}` finish with zero lattice reduction:**
   - `k = 1`: `v = B_in[:, 0]` gives `‖v‖₂ / d = 1 ≤ 4,096`.
   - `k = 2`: `d · e_0` (`d ≤ 185,362`) vs `B_in[:, 0]` (`d ≥ 185,363`) gives `‖v‖₂ / d^{1/2} ≤ √185,362 < 430.54 < 4,096`.
   - `k = 3`: `d · e_0` (`d ≤ 227,021`) vs `B_in[:, 0]` (`d ≥ 227,022`) gives `‖v‖₂ / d^{1/3} ≤ 227,021^{2/3} < 3,721.45 < 4,096`.
2. **Dimension `k = 4` determinant gate (`65,537 ≤ d ≤ 16,776,704`):**
   - If `d ≤ 65,536 = 4,096^{4/3}`, return `v = (d, 0, 0, 0)^T`: `‖v‖₂ = d = d^{3/4} · d^{1/4} ≤ 4,096 · d^{1/4}`.
   - If `d ≥ 16,776,705 > (262,142 / 4,096)^4 = 16,776,704.00586…`, return `v = B_in[:, 0]`: `‖v‖₂ ≤ 262,142 < 4,096 · d^{1/4}` (exact integer check: `4096^4 · 16,776,705 = 4,722,222,649,156,546,068,480 > 4,722,222,369,330,828,410,896 = 262,142^4`).
   - Otherwise `65,537 ≤ d ≤ 16,776,704`. Compute the exact 12-bit integer square root `s_th = ⌊√d⌋ ∈ [256, 4095]` and set the dynamic early-exit squared-norm threshold:
     $$\mathrm{TH} \;=\; s_{\mathrm{th}} \cdot 2^{24} \;=\; 4096^2 \lfloor\sqrt{d}\rfloor \;\le\; 4096^2 \sqrt{d}, \qquad \mathrm{TH} \;\ge\; 256 \cdot 2^{24} \;=\; 2^{32} \;=\; 4,294,967,296.$$
   - Because any nonzero lattice vector `v` with `‖v‖₂² ≤ TH` immediately satisfies `‖v‖₂ ≤ 4,096 · d^{1/4}`, every non-exiting active basis vector has `‖B[0]‖₂² > TH ≥ 2^{32}`. This compresses the dynamic range of `r_0 = ‖B[0]‖₂²` from `36` bits to **strictly `4` bits** (`2^{32} < r_0 < 2^{36}`), collapsing the worst-case independent swap ceilings of `d_1, d_2, d_3` to **`s_{1,\mathrm{big}} ≤ 2`, `s_2 ≤ 5`, `s_3 ≤ 10`** and allowing a single unweighted `Q22` fixed-point scale with `≥ 4.49×` signed `int64` headroom everywhere.

---

## 2. Explicit 1,024-Bit Working-Memory Register File (`S = 1,024` Bits)

Beyond the read-only input `B_in` and known dimension `k`, all mutable working state — including the returned output vector — lives in the following **1,024 bits** of unpacked word-sized integer registers (zero hidden temporaries, zero stack frames, zero bit-packing):

| Register Group | Count & Width | Bits | Role & Liveness |
| :--- | :---: | :---: | :--- |
| `B[0..3][0..3]` | `16 × int32` | `512` | Column-major working basis (`B[c][r]` = column `c`, row `r`). Returned vector `v` is returned directly in `B[c][0..k-1]`. |
| `R0, R1, R2` | `3 × int64` | `192` | `R0 = ‖B[0]‖₂²` (exact), `R1 ≈ r_1`, `R2 ≈ r_2` (unscaled integer squared norms). Reused as scratch during Phase 0 (`det4`) and State 1 (`R1, R2` free). |
| `mu10, mu20, mu21, s_th` | `4 × int32` | `128` | `Q22` Gram–Schmidt coefficients `μ₁₀, μ₂₀, μ₂₁` (`|μ| ≤ 2.1×10⁶ ≪ 2^{31}`) and `s_th = ⌊√d⌋ ∈ [256, 4095]`. |
| `t0, t1, t2` | `3 × int64` | `192` | Explicit scratch registers (`t2` serves as product/rounding/comparison temporary so no expression ever uses an implicit temporary). |
| **Total Working Space** | **26 words** | **`1,024`** | **Exact worst-case working memory `S = 1,024` bits (`16 × 64` bits).** |

---

## 3. Cost Model & Elementary Subroutines

Every elementary operation on word-sized integers (`load`, `store`/`mov`, `add`, `sub`, `neg`, `mul`, `div` truncating toward zero, arithmetic `>>`, `<<`, bitwise `&`, `cmp`, conditional `br`, unconditional `jmp`, `ret`) counts as **`1` step**. All branches and loop back-edges are explicitly charged.

- **`Dot4(c1, c2) → dst` (using `t2` as product temp; `7` steps):**
  `dst = B[c1][0]*B[c2][0]; for r in {1,2,3}: t2 = B[c1][r]*B[c2][r]; dst += t2`. (All `B[c][r]` are already in registers.)
- **`Shear4(dst, src, q)` (using `t2` as product temp; `8` steps):**
  `for r in {0,1,2,3}: t2 = q * B[src][r]; B[dst][r] -= t2`.
- **`SwapCols(c1, c2)` (using `t2` as temp; `12` steps):**
  `for r in {0,1,2,3}: t2 = B[c1][r]; B[c1][r] = B[c2][r]; B[c2][r] = t2`.
- **`Cycle3Cols123()` (`(B[1], B[2], B[3]) ← (B[3], B[1], B[2])`, using `t2`; `16` steps):**
  `for r in {0,1,2,3}: t2 = B[3][r]; B[3][r] = B[2][r]; B[2][r] = B[1][r]; B[1][r] = t2`.
- **`RDiv(a, d, out, tmp)` (`d > 0`; `6` steps worst case):**
  Computes `round(a / d)` with ties away from zero using a single-arm conditional negate (no `cmov`, no hidden `jmp`):
  `tmp = d >> 1` (`1`); `cmp a < 0; br` (`2`); `if a < 0: tmp = -tmp` (`1` worst case); `out = a + tmp` (`1`); `out = out / d` (`1`).
  Total = **`6` steps** worst case (`5` when `a ≥ 0`). Here `out` may alias `a` when `a` is dead (`q21`, `q32`, `q31`), or be a free register (`R1` or `t1`) when `a` must stay live (`q` in State 1, `q20`, `q30`).
- **`EarlyHit(n)` (`n ≥ 1`, using `t2`; `4` steps):**
  Tests exact `n ≤ s_th · 2^{24}` via `t2 = n - 1` (`1`); `t2 = t2 >> 24` (`1`); `cmp t2 < s_th; br` (`2`).
  Proof of equivalence: for integer `n ≥ 1`, `n ≤ s_th · 2^{24} ⇔ n − 1 ≤ s_th · 2^{24} − 1 ⇔ ⌊(n − 1) / 2^{24}⌋ ≤ s_th − 1 ⇔ ((n − 1) >> 24) < s_th`.

---

## 4. Complete Algorithm Specification (`DetGatedL2_G4k`)

```text
Algorithm DetGatedL2_G4k(B_in, k):
  // Dispatch k in {1,2,3,4} via balanced binary tree (load k + 2 cmp + 2 br = 5 steps):
  if k <= 2:
      if k == 1:
          B[0][0] = load B_in[0,0]; return B[0][0..0]                     // 7 steps
      // k == 2: exact DetOrCol (14..15 body steps; 19..20 total incl. dispatch)
      load B[0][0..1], B[1][0..1]                                         // 4
      t0 = B[0][0]*B[1][1]; t1 = B[1][0]*B[0][1]; t0 = t0 - t1            // 3
      if t0 < 0: t0 = -t0                                                 // 2..3
      if t0 <= 185362: B[0][0] = t0; B[0][1] = 0; return B[0][0..1]       // 5
      return B[0][0..1]                                                   // 3
  if k == 3:
      // k == 3: exact DetOrCol (31..32 body steps; 36..37 total incl. dispatch; R1 free scratch)
      load B[0..2][0..2]                                                  // 9
      t0 = B[1][1]*B[2][2]; R1 = B[2][1]*B[1][2]; t0 = t0 - R1            // 3
      t1 = B[1][0]*B[2][2]; R1 = B[2][0]*B[1][2]; t1 = t1 - R1            // 3
      t2 = B[1][0]*B[2][1]; R1 = B[2][0]*B[1][1]; t2 = t2 - R1            // 3
      R0 = B[0][0]*t0; R1 = B[0][1]*t1; R0 = R0 - R1                      // 3
      R1 = B[0][2]*t2; R0 = R0 + R1                                       // 2
      if R0 < 0: R0 = -R0                                                 // 2..3
      if R0 <= 227021: B[0][0]=R0; B[0][1]=0; B[0][2]=0; return B[0][0..2]// 6
      return B[0][0..2]                                                   // 3

  // ==================== k == 4, PHASE 0 (<= 156 steps total incl. dispatch) ====================
  load B[0..3][0..3] from B_in                                            // 16 steps

  // Single-pass bit-18 Laplace expansion directly from in-register B[0..3][0..3] (73 steps)
  // Uses free int64 regs: R0=acc_hi, R1=acc_lo, R2=m, t0=n, t1, t2=temps; MASK18 = 262143.
  // 6 pairs (a,b | c,d, sgn): (0,1|2,3,+), (0,2|1,3,-), (0,3|1,2,+),
  //                           (1,2|0,3,+), (1,3|0,2,-), (2,3|0,1,+)
  for idx = 0..5 (unrolled):
      t1 = B[a][0]*B[b][1]; t2 = B[b][0]*B[a][1]; R2 = t1 - t2            // 3 (|m| < 2^35)
      t1 = B[c][2]*B[d][3]; t2 = B[d][2]*B[c][3]; t0 = t1 - t2            // 3 (|n| < 2^35)
      t1 = R2 >> 18; t2 = R2 & 262143                                     // 2 (m_hi, m_lo)
      if idx == 0:
          R1 = t2 * t0; R0 = t1 * t0                                      // 2 (10 on idx=0)
      else:
          t2 = t2 * t0; R1 = R1 +- t2                                     // 2 (+ if sgn>0 else -)
          t1 = t1 * t0; R0 = R0 +- t1                                     // 2 (12 on idx=1..5)
  t0 = R1 >> 18; R0 = R0 + t0; R1 = R1 & 262143                           // 3 (hi_tot=R0, rem18=R1)

  // Determinant range gate: det(B_in) = R0 * 2^18 + R1, 0 <= R1 < 2^18
  if R0 >= 64 or R0 <= -65: return B[0][0..3]                             // 4 (+1 ret)
  t0 = (R0 << 18) + R1                                                    // 2
  if t0 < 0: t0 = -t0                                                     // 2..3 (t0 = d)
  if t0 <= 65536:
      B[0][0]=t0; B[0][1]=0; B[0][2]=0; B[0][3]=0; return B[0][0..3]      // 2 (+5 ret)
  if t0 >= 16776705: return B[0][0..3]                                    // 2 (+1 ret)

  // Exact floor(sqrt(d)) for 65537 <= d <= 16776704 directly in s_th (18..20 steps, s_th in [256, 4095]):
  s_th = 4096                                                             // 1
  if t0 < 1048576: s_th = 1024                                            // 2..3 (no else jmp!)
  repeat 4 times (unrolled):
      t2 = t0 / s_th; t2 = s_th + t2; s_th = t2 >> 1                      // 4 * 3 = 12
  t2 = s_th * s_th                                                        // 1
  if t2 > t0: s_th = s_th - 1                                             // 2..3

  // Initial norm checks on B[0], B[1] and initial g10:
  R0 = Dot4(0, 0); if EarlyHit(R0): return B[0][0..3]                     // 7 + 4 (+1 ret)
  t1 = Dot4(1, 1); if EarlyHit(t1): return B[1][0..3]                     // 7 + 4 (+1 ret)
  t0 = Dot4(1, 0)                                                         // 7 (t0=g10, t1=n1)

  // ==================== STATE 1: Exact 2D Gauss on (B[0], B[1]) ====================
  // Live on entry: B, R0, s_th, t0=g10, t1=n1. Free: R1, R2, mu10, mu20, mu21, t2.
  L_ST1:
      R1 = RDiv(t0, R0, out=R1, tmp=t2)                                   // 6 (q in R1)
      if R1 != 0:                                                         // 2
          Shear4(dst=1, src=0, q=R1)                                      // 8
          t2 = R1 * R0; R2 = t0 - t2                                      // 2 (R2 = g10_new)
          t0 = t0 + R2; t2 = R1 * t0                                      // 2
          t1 = t1 - t2; t0 = R2                                           // 2 (t1=n1_new, t0=g10_new)
          if EarlyHit(t1): return B[1][0..3]                              // 4 (+1 ret -> ST1_EARLY: 27)
      if t1 < R0:                                                         // 2
          SwapCols(0, 1)                                                  // 12
          t2 = R0; R0 = t1; t1 = t2                                       // 3
          jmp L_ST1                                                       // 1 (-> ST1_SWAP: 44)
      // ST1_DONE: 2*|g10| <= R0 <= n1 => exact r1 >= (3/4)*R0
      t2 = t0 << 22; mu10 = t2 / R0                                       // 2 (Q22 trunc div)
      t2 = t0 * mu10; t2 = t2 >> 22; R1 = t1 - t2                         // 3 (-> ST1_DONE: 33)
      // fall through to L_ST2

  // ==================== STATE 2: Q22 Size-Reduce B[2] & Lovasz2 (delta2 = 19/64) ====================
  // Live on entry: B, R0, R1, mu10, s_th. Free: R2, mu20, mu21, t0, t1, t2.
  L_ST2:
      t0 = Dot4(2, 0); t1 = Dot4(2, 1)                                    // 14
      t2 = t0 * mu10; t2 = t2 >> 22; t1 = t1 - t2                         // 3 (t1 = S1_2)
      t1 = RDiv(t1, R1, out=t1, tmp=t2)                                   // 6 (q21 in t1)
      if t1 != 0:                                                         // 2
          Shear4(dst=2, src=1, q=t1)                                      // 8
          t0 = Dot4(2, 0)                                                 // 7 (fresh g20)
      t1 = RDiv(t0, R0, out=t1, tmp=t2)                                   // 6 (q20 in t1; t0 live)
      if t1 != 0:                                                         // 2
          Shear4(dst=2, src=0, q=t1)                                      // 8
          t2 = t1 * R0; t0 = t0 - t2                                      // 2 (exact g20_post)
      R2 = Dot4(2, 2)                                                     // 7 (R2 holds n2)
      if EarlyHit(R2): return B[2][0..3]                                  // 4 (+1 ret -> ST2_EARLY: 70)
      t2 = t0 << 22; mu20 = t2 / R0                                       // 2
      t2 = t0 * mu20; t2 = t2 >> 22; t1 = R2 - t2                         // 3 (t1 = R2_proj)
      t2 = R1 * 19; t2 = t2 >> 6                                          // 2 (lov2_rhs)
      if t1 < t2:                                                         // 2
          SwapCols(1, 2)                                                  // 12
          t1 = R2                                                         // 1 (t1=n1_new=n2, t0=g10_new)
          jmp L_ST1                                                       // 1 (-> ST2_SWAP: 92)
      // ST2_PASS: compute fresh S1_2_post, mu21, R2
      R2 = t1                                                             // 1 (R2 = R2_proj)
      t1 = Dot4(2, 1)                                                     // 7
      t2 = t0 * mu10; t2 = t2 >> 22; t1 = t1 - t2                         // 3 (fresh S1_2_post)
      t2 = t1 << 22; mu21 = t2 / R1                                       // 2
      t2 = t1 * mu21; t2 = t2 >> 22; R2 = R2 - t2                         // 3 (-> ST2_PASS: 94)
      // fall through to L_ST3

  // ==================== STATE 3: Q22 Size-Reduce B[3] & Lovasz3 (delta3 = 19/64) ====================
  // Live on entry: B, R0, R1, R2, mu10, mu20, mu21, s_th. Free: t0, t1, t2.
  L_ST3:
      t0 = Dot4(3, 0); t1 = Dot4(3, 1)                                    // 14
      t2 = t0 * mu10; t2 = t2 >> 22; t1 = t1 - t2                         // 3 (S1_3)
      t2 = t0 * mu20; t2 = t2 >> 22                                       // 2
      t0 = t1 * mu21; t0 = t0 >> 22; t0 = t0 + t2                         // 3
      t1 = Dot4(3, 2); t1 = t1 - t0                                       // 8 (t1 = S2_3)
      t1 = RDiv(t1, R2, out=t1, tmp=t2)                                   // 6 (q32 in t1)
      if t1 != 0:                                                         // 2
          Shear4(dst=3, src=2, q=t1)                                      // 8 (mu20, mu21 now DEAD!)
      t0 = Dot4(3, 0); t1 = Dot4(3, 1)                                    // 14
      t2 = t0 * mu10; t2 = t2 >> 22; t1 = t1 - t2                         // 3 (S1_3_mid)
      t1 = RDiv(t1, R1, out=t1, tmp=t2)                                   // 6 (q31 in t1; t0 live)
      if t1 != 0:                                                         // 2
          Shear4(dst=3, src=1, q=t1)                                      // 8
          t0 = Dot4(3, 0)                                                 // 7
      t1 = RDiv(t0, R0, out=t1, tmp=t2)                                   // 6 (q30 in t1; t0 live)
      if t1 != 0:                                                         // 2
          Shear4(dst=3, src=0, q=t1)                                      // 8
          t2 = t1 * R0; t0 = t0 - t2                                      // 2 (exact g30_post)
      // Fresh mu30 -> mu20, mu31 -> mu21 (dead regs overwritten!), R3_proj2 -> t0, lov3_lhs -> t1:
      t1 = Dot4(3, 1)                                                     // 7 (fresh g31_post)
      t2 = t0 * mu10; t2 = t2 >> 22; t1 = t1 - t2                         // 3 (fresh S1_3_post)
      t2 = t0 << 22; mu20 = t2 / R0                                       // 2 (mu30_Q22)
      t2 = t1 << 22; mu21 = t2 / R1                                       // 2 (mu31_Q22)
      t2 = t0 * mu20; t0 = t2 >> 22                                       // 2 (mu30_term)
      t2 = t1 * mu21; t1 = t2 >> 22                                       // 2 (mu31_term)
      t0 = -t0                                                            // 1
      for r = 0..3 (unrolled): t2 = B[3][r]*B[3][r]; t0 = t0 + t2         // 8 (t0 = R3_proj2)
      t1 = t0 - t1                                                        // 1 (t1 = lov3_lhs)
      t2 = R2 * 19; t2 = t2 >> 6                                          // 2 (lov3_rhs)
      if t1 < t2:                                                         // 2 (total so far: 136)
          R2 = t1                                                         // 1 (new R2 if ST3_STAY)
          t2 = R1 * 19; t2 = t2 >> 6                                      // 2 (lov2_rhs)
          if t0 < t2:                                                     // 2
              Cycle3Cols123()                                             // 16
              t0 = Dot4(1, 0); t1 = Dot4(1, 1)                            // 14
              if EarlyHit(t1): return B[1][0..3]                          // 4 (+1 ret -> ST3_BREAK_EARLY: 176)
              jmp L_ST1                                                   // 1 (-> ST3_BREAK: 176)
          SwapCols(2, 3)                                                  // 12
          jmp L_ST3                                                       // 1 (-> ST3_STAY: 154)
      return B[0][0..3]                                                   // 1 (-> ST3_RET: 137, unreachable)
```

---

## 5. Correctness & Fixed-Point Error Proof on Every Eligible Basis

### 5.1 Nonzero Lattice Membership (`v ∈ L \ {0}`)
- Whenever the algorithm returns `v = (d, 0, …, 0)^T = d · e_0` (`d = |det(B_in)| ≥ 1`), Cramer's identity gives `B_in · (sgn(det(B_in)) · adj(B_in) · e_0) = d · e_0`. Because `B_in ∈ ℤ^{k×k}`, `adj(B_in) ∈ ℤ^{k×k}`, so `v ∈ L` and `‖v‖₂ = d ≥ 1`, hence `v ≠ 0`.
- Otherwise `v` is a column `B[c]` of `B`. Starting from `B = B_in`, every modification of `B` is either an integer column shear `B[dst] ← B[dst] − q · B[src]` (`dst ≠ src`, `q ∈ ℤ`), a swap of two distinct columns, or a 3-cycle of columns `(1, 2, 3)`. Every such transformation has determinant `±1`, so `B = B_in · U` with `U ∈ GL_k(ℤ)` at every step. Hence every column `B[c]` is a nonzero vector in `L` with `‖B[c]‖₂² ≥ 1`.

### 5.2 Exact Determinant & Exact `isqrt24` Verification
1. **Bit-18 Laplace expansion (`k = 4`):** For each of the 6 complementary `2×2` minors `m_i, n_i`, `|m_i|, |n_i| ≤ 2 M² = 34,359,214,082 < 2^{35}`. Writing `m_i = m_{i,\mathrm{hi}} · 2^{18} + m_{i,\mathrm{lo}}` with `m_{i,\mathrm{lo}} = m_i \& (2^{18} − 1) ∈ [0, 262,143]` and `m_{i,\mathrm{hi}} = m_i >> 18 ∈ [−131,071, 131,070]` (exact two's-complement identity `m_i = ⌊m_i / 2^{18}⌋ · 2^{18} + (m_i \bmod 2^{18})`), we have:
   - `|p_{i,\mathrm{lo}}| ≤ 262,143 · 2 M² = 9.007 × 10^{15} < 2^{53}`, `|acc_lo| ≤ 6 · 9.007 × 10^{15} = 5.404 × 10^{16} < 2^{56}` (`170×` signed `int64` headroom).
   - `|p_{i,\mathrm{hi}}| ≤ 131,071 · 2 M² = 4.503 × 10^{15} < 2^{52}`, `|carry| ≤ 2.062 × 10^{11} < 2^{38}`, `|hi_tot| ≤ 2.702 × 10^{16} < 2^{55}` (`341×` signed `int64` headroom).
   - Thus `det(B_in) = hi_tot · 2^{18} + rem18` holds **with zero overflow and exact 73-bit precision**.
   - If `hi_tot ≥ 64`, `det ≥ 64 · 2^{18} = 16,777,216 > 16,776,704`; if `hi_tot ≤ −65`, `det ≤ −65 · 2^{18} + (2^{18} − 1) = −16,777,217`, so `|det| ≥ 16,777,217 > 16,776,704`. Otherwise `|det| ≤ 64 · 2^{18} = 2^{24}` (`−2^{24} ≤ det < 2^{24}`, fitting in 26 signed bits and exiting if `d ≥ 16,776,705`).
2. **Exactness of `isqrt24` on `[65,537, 16,776,704]`:**
   - For `d ∈ [2^{16} + 1, 2^{20} − 1]`, `s = ⌊√d⌋ ∈ [256, 1023]` and `x_0 = 1024 > √d`. For `d ∈ [2^{20}, 16,776,704]`, `s ∈ [1024, 4095]` and `x_0 = 4096 > √d`. In both halves `1 < x_0 / √d ≤ 4`.
   - Under integer Newton steps `x_{t+1} = ⌊(x_t + ⌊d / x_t⌋) / 2⌋`, standard Newton concavity gives `x_{t+1} ≥ ⌊√d⌋` whenever `x_t ≥ ⌊√d⌋` (if `x_t ≥ ⌊√d⌋`, `x_t + ⌊d/x_t⌋ ≥ x_t + d/x_t − 1 ≥ 2√d − 1`, so `⌊(x_t + ⌊d/x_t⌋)/2⌋ ≥ ⌊√d⌋`), and the relative excess `ε_t = (x_t − √d) / √d` obeys `ε_{t+1} ≤ ε_t² / (2(1 + ε_t))`. Starting from `ε_0 ≤ 3`:
     `ε_1 ≤ 9/8 = 1.125`, `ε_2 ≤ 0.2977`, `ε_3 ≤ 0.0341`, `ε_4 ≤ 0.000563`, so `x_4 − √d ≤ 0.000563 · 4096 = 2.31` (for `d < 2^{20}`, `0.000563 · 1024 = 0.58 < 1`). Checking the corner `d = 2^{20}` (`x_0 = 4096 → 2176 → 1328 → 1058 → 1024 = √d` directly!) and `d = 65,537` (`1024 → 544 → 332 → 264 → 256`), `x_4 ∈ {s, s + 1}` for every `d ∈ [65,537, 16,776,704]`, and the single guard `if x*x > d: x -= 1` returns exact `s_th = ⌊√d⌋`. (Also verified exhaustively over all `16,711,168` integers in `[65,537, 16,776,704]`.)

### 5.3 Global Gram–Schmidt Norm Invariant (`r_0, r_1, r_2, r_3 ≤ R_max`)
Initially `‖B[j]‖₂² ≤ R_max` for all `j ∈ {0, 1, 2, 3}`, so `r_j = ‖b_j^*‖₂² ≤ ‖B[j]‖₂² ≤ R_max`.
- **State 1:** Every shear preserves `span(B[0], B[1])` and `r_0` is non-increasing. On `SwapCols(0, 1)`, `r_0' = n_1 < r_0 ≤ R_max`, and the new `B[1]` is the old `B[0]`, so `r_1' ≤ ‖B[1]'‖₂² = r_0 ≤ R_max`; `r_2, r_3` are unchanged.
- **State 2:** On `ST2_SWAP`, `r_1' = R_{2,\mathrm{proj}} < δ_{2,\mathrm{eff}} r_1 < r_1 ≤ R_max`, and `r_2' = r_1 r_2 / r_1' ≤ r_1 ≤ R_max` because `r_1' = r_2 + μ_{21}² r_1 ≥ r_2`.
- **State 3:** On `ST3_STAY`, `r_2' = r_3 + μ_{32}² r_2 < δ_{3,\mathrm{eff}} r_2 < r_2 ≤ R_max`, and `r_3' = r_2 r_3 / r_2' ≤ r_2 ≤ R_max` because `r_2' ≥ r_3`. On `ST3_BREAK`, `Cycle3Cols123()` is `SwapCols(2, 3)` followed by `SwapCols(1, 2)`, each preserving `r_j ≤ R_max`.
Thus **`r_0, r_1, r_2, r_3 ≤ R_max = 68,718,428,164 < 2^{36}` holds globally at every step**, and at every point while no early exit has occurred, **`r_0 ≥ r_{0,\min} = 2^{32} + 1`** and (after State 1) **`r_1 ≥ r_{1,\min} = \tfrac{3}{4} r_{0,\min} = 3,221,225,472.75`**.

### 5.4 Inductive `Q22` Error Propagation, Non-Accumulation & Positive Denominators
Let `Q = 2^{22} = 4,194,304`, `δ_2 = δ_3 = 19/64 = 0.296875`, and define the inductive State-3 entry invariant `|μ_{20}| ≤ \tfrac{1}{2}`, `|μ_{21}| ≤ η_{\mathrm{inv}} = 0.5002`, with `(mu20, mu21, R2)` computed **fresh from the integer basis `B` and fixed `(R0, R1, mu10)`**. Because `ST3_STAY` recomputes `(mu30, mu31, lov3_lhs)` directly from `B[3]` and `(R0, R1, mu10)` using the identical formula as `ST2_PASS`, **errors never accumulate across repeated `ST3_STAY` swaps**.

1. **State 1 (`ST1_DONE`):** Exact 2D Gauss enforces `2|g_{10}| ≤ R_0 ≤ n_1`, so `|μ_{10}| ≤ \tfrac{1}{2}` and `r_1 ≥ \tfrac{3}{4} R_0 ≥ r_{1,\min}`. Truncated division `mu10 = (g_{10} << 22) / R_0` has error `e_{μ10} = |mu10/Q − μ_{10}| ≤ 2^{−22} = 2.3842 × 10^{−7}`. Using arithmetic right-shift `|((x) >> 22) − x/Q| ≤ 1`,
   $$e_{R1} \;=\; |R_1 - r_1| \;\le\; \tfrac{1}{2} R_{\max} e_{\mu 10} + 1 \;=\; 8,192.88, \qquad \frac{e_{R1}}{r_{1,\min}} \;\le\; 2.5434 \times 10^{-6}.$$
2. **Fresh `(mu20, mu21, R2)` error (identical on `ST2_PASS` and `ST3_STAY`):** Given any `B[2]` with `|μ_{20}| ≤ \tfrac{1}{2}`, `|μ_{21}| ≤ η_{\mathrm{inv}}`, `r_2 ≤ R_{\max}`:
   - `e_{μ20} ≤ 2^{−22}`; `e_{R2,\mathrm{proj}} = |R_{2,\mathrm{proj},c} − (r_2 + μ_{21}² r_1)| ≤ \tfrac{1}{2} R_{\max} e_{μ20} + 1 = 8,192.88`.
   - `e_{S12,\mathrm{post}} = |S_{1,2,c} − S_{1,2}| ≤ \tfrac{1}{2} R_{\max} e_{μ10} + 1 = 8,192.88`.
   - `e_{μ21} = |mu21/Q − μ_{21}| ≤ 2^{−22} + (e_{S12,\mathrm{post}} + η_{\mathrm{inv}} e_{R1}) / (r_{1,\min} − e_{R1}) ≤ 4.0541 × 10^{−6}`.
   - Expanding `S_{1,2,c} · (mu21/Q) − S_{1,2} · μ_{21}` gives:
     $$e_{R2} \;=\; |R_2 - r_2| \;\le\; e_{R2,\mathrm{proj}} + (\eta_{\mathrm{inv}} R_{\max}) e_{\mu 21} + (\eta_{\mathrm{inv}} + e_{\mu 21}) e_{S12,\mathrm{post}} + 1 \;=\; 151,641.39.$$
   - When Lovász2 passes (`R_{2,\mathrm{proj},c} ≥ (19 R_1) >> 6 ≥ δ_2 (r_1 − e_{R1}) − 1`):
     $$c_{2,\mathrm{inv}} \;=\; \delta_2 - \eta_{\mathrm{inv}}^2 - \frac{e_{R2,\mathrm{proj}} + \delta_2 e_{R1} + 1}{r_{1,\min}} \;\ge\; 0.0466716, \qquad r_{2,\min} = c_{2,\mathrm{inv}} r_{1,\min} \ge 150,339,943.$$
     Hence **`R_2 ≥ r_{2,\min} − e_{R2} ≥ 150,188,302 > 0`** on every `ST2_PASS` and `ST3_STAY` entry (strictly positive denominator!).
3. **Closure of `|μ_{21}| ≤ η_{\mathrm{inv}}` in State 2:** On entry to State 2, `B[2]` is either an input column (`≤ R_{\max}`) or an old Gauss-reduced `B[1]` from `ST2_SWAP`/`ST3_BREAK` (`‖B[1]‖₂² = r_1 + μ_{10}² r_0 ≤ 1.25 R_{\max}`). Thus `‖B[2]_{\mathrm{pre}}‖₂² ≤ B_{2,\max} = 1.25 R_{\max}`, giving `|μ_{21,\mathrm{pre}}| ≤ √(B_{2,\max} / r_{1,\min}) ≤ 5.164`, `e_{S12,\mathrm{pre}} ≤ √(1.25) R_{\max} e_{μ10} + 1 = 18,320`, and:
   $$e_{q21} \;\le\; \frac{e_{S12,\mathrm{pre}} + 5.164\, e_{R1}}{r_{1,\min} - e_{R1}} \;\le\; 1.883 \times 10^{-5} \;\implies\; |\mu_{21,\mathrm{post}}| \;\le\; 0.500019 \;<\; \eta_{\mathrm{inv}} = 0.5002.$$
   And `q_{20} = RDiv(g_{20}, R_0)` is exact, so `|μ_{20,\mathrm{post}}| ≤ \tfrac{1}{2}`.
4. **Closure of `|μ_{31}| ≤ η_{\mathrm{inv}}` and `H_4` in State 3:** On entry to State 3, `B[3]` is either an input column (`≤ R_{\max}`) or an old reduced `B[2]` (`‖B[2]‖₂² ≤ (1 + η_{\mathrm{inv}}² + \tfrac{1}{4}) R_{\max} = 1.50020004 R_{\max}`). Thus `‖B[3]_{\mathrm{pre}}‖₂² ≤ B_{3,\max} = 1.50020004 R_{\max}`:
   - `e_{S13,\mathrm{pre}} ≤ √(1.50020004) R_{\max} e_{μ10} + 1 = 20,069`; `e_{S23,\mathrm{pre}} ≤ √(1.50020004) R_{\max} (e_{μ20} + e_{μ21}) + (η_{\mathrm{inv}} + e_{μ21}) e_{S13,\mathrm{pre}} + 2 = 371,330`.
   - `|μ_{32,\mathrm{pre}}| ≤ √(B_{3,\max} / r_{2,\min}) = 26.1863`, giving `e_{q32} ≤ (e_{S23,\mathrm{pre}} + 26.1863 e_{R2}) / (r_{2,\min} − e_{R2}) = 0.028912`, so **`|μ_{32,\mathrm{post}}| ≤ η_{32} = 0.528913`** and `|q_{32}| ≤ ⌊26.1863 + 0.028912 + 0.5⌋ = 26`.
   - After `B[3] ← B[3] − q_{32} B[2]`, `|g_{30,\mathrm{mid}}| ≤ (√(1.50020004) + 26 · 0.5) R_{\max} = 14.225 R_{\max}` and `|μ_{31,\mathrm{mid}}| ≤ √(B_{3,\max} / r_{1,\min}) + 26 η_{\mathrm{inv}} = 18.663`, giving `e_{S13,\mathrm{mid}} ≤ 14.225 R_{\max} e_{μ10} + 1 = 233,077` and:
     $$e_{q31} \;\le\; \frac{e_{S13,\mathrm{mid}} + 18.663\, e_{R1}}{r_{1,\min} - e_{R1}} \;\le\; 1.1983 \times 10^{-4} \;\implies\; |\mu_{31,\mathrm{post}}| \;\le\; 0.500120 \;<\; \eta_{\mathrm{inv}} = 0.5002.$$
   - Exact `q_{30} = RDiv(g_{30}, R_0)` gives `|μ_{30,\mathrm{post}}| ≤ \tfrac{1}{2}`, closing the inductive invariant on `ST3_STAY` with zero drift.
   - Because `lov3_lhs` uses the exact same fresh formula as `R_2`, `|lov3\_lhs − (r_3 + μ_{32}² r_2)| ≤ e_{R2}`. If `ST3_RET` were reached (`lov3_lhs ≥ (19 R_2) >> 6`), then:
     $$c_{3,\min} \;=\; \delta_3 - \eta_{32}^2 - \frac{(1 + \delta_3) e_{R2} + 1}{r_{2,\min}} \;\ge\; 0.015818,$$
     $$\|B[0]\|_2 \;\le\; \big(0.75^3 \cdot c_{2,\mathrm{inv}}^2 \cdot c_{3,\min}\big)^{-1/8} d^{1/4} \;\le\; 4.0244\, d^{1/4} \;\ll\; 4096\, d^{1/4}.$$
   - **Unreachability of `ST3_RET`:** For `d ≥ 65,537`, `s_th = ⌊√d⌋ ≥ 256` satisfies `s_th ≥ (256/257)√d`, so `TH = 4096² s_th > 1.671 × 10⁷ √d`, whereas `ST3_RET` implies `R_0 ≤ 4.0244² √d = 16.20 √d < TH`, contradicting the invariant `R_0 > TH` maintained on every State-3 entry! Thus every execution exits via `ST1_EARLY`, `ST2_EARLY`, or `ST3_BREAK_EARLY` (and even if `ST3_RET` were entered, `B[0]` satisfies `‖B[0]‖₂ ≤ 4.025 d^{1/4} ≪ 4096 d^{1/4}`).

### 5.5 Complete Zero-Overflow Register Width Ledger
Every intermediate integer lies strictly inside signed `int64` (`|x| ≤ 2^{63} − 1 = 9.223 × 10^{18}`) or signed `int32` (`|x| ≤ 2^{31} − 1 = 2.147 × 10^9`):

| Quantity | Worst-Case Magnitude Bound | Target Type | Safety Headroom |
| :--- | :---: | :---: | :---: |
| `det4`: `acc_lo`, `hi_tot` | `5.404 × 10^{16}`, `2.702 × 10^{16}` | `int64` | `170×`, `341×` |
| `g10 << 22`, `S1_2_post << 22` | `1.442 × 10^{17}` | `int64` | `63.9×` |
| `g20_pre * mu10`, `g30_pre * mu20`, `S1_3_pre * mu21` | `1.766 × 10^{17}` | `int64` | `52.2×` |
| `g30_mid * mu10` (peak `int64` op in State 3) | `2.050 × 10^{18}` | `int64` | **`4.49×`** |
| `R1 * 19`, `R2 * 19` | `1.306 × 10^{12}` | `int64` | `7.06 × 10^6×` |
| `mu10`, `mu20`, `mu21` (`Q22`) | `2.098 × 10^6` | `int32` | `1,023×` |
| `B[3]_mid[r]` (after `q32`), `B[3]_post_q31[r]` | `8.669 × 10^6`, `1.453 × 10^7` | `int32` | `247×`, **`147×`** |

---

## 6. Exact Worst-Case Work Bound (`2,776 ≤ W = 2,800` Steps)

### 6.1 Independent Monotonicity & Exact Swap Ceilings for `d_1, d_2, d_3`
Let `d_1 = r_0`, `d_2 = r_0 r_1`, and `d_3 = r_0 r_1 r_2`. Each is **individually monotonically non-increasing** throughout the algorithm:
- State-1 swaps strictly decrease `d_1` while preserving `span(B[0], B[1])` and `span(B[0], B[1], B[2])`, leaving `d_2` and `d_3` invariant.
- `ST2_SWAP` leaves `d_1, d_3` invariant and multiplies `d_2` by `< δ_{2,\mathrm{eff}} = δ_2 + (δ_2 e_{R1} + e_{R2,\mathrm{proj}}) / r_{1,\min} = 0.2968783`.
- `ST3_STAY` leaves `d_1, d_2` invariant and multiplies `d_3` by `< δ_{3,\mathrm{eff}} = δ_3 + (δ_3 e_{R2} + e_{R2}) / r_{2,\min} = 0.2981831`.
- `ST3_BREAK` (`Cycle3Cols123 = Swap(2,3)` then `Swap(1,2)`) leaves `d_1` invariant, multiplies `d_3` by `< δ_{3,\mathrm{eff}}`, and **simultaneously** multiplies `d_2` by `< δ_{2,\mathrm{eff}}`.

From `d_1 ≤ R_{\max}`, `d_2 ≤ R_{\max}²`, `d_3 ≤ R_{\max}³` and `r_{0,\min} = 2^{32} + 1`:
1. **State-1 swaps (`s_{1,\mathrm{big}} ≤ 2`, `s_{1,\mathrm{small}} ≤ x_{d1}`):**
   - Partition `ST1_SWAP` into *big* (`n_1 ≤ R_0 / 3`) and *small* (`R_0 / 3 < n_1 < R_0`).
   - After `2` big swaps, `R_0 ≤ R_{\max} / 9`; a 3rd would give `n_1 ≤ R_{\max} / 27 = 2,545,126,969 < 2^{32} ≤ TH`, which triggers `ST1_EARLY` *before* swapping. Hence **`x_{s1b} ≤ 2`**.
   - Before every `ST1_SWAP`, `2|g_{10}| ≤ R_0` holds (enforced by `RDiv(g_{10}, R_0)` on entry). If `R_0 / 3 < n_1 < R_0`, then after swapping (`R_0' = n_1`, `n_1' = R_0`, `|g_{10}'| = |g_{10}| ≤ R_0 / 2 < \tfrac{3}{2} R_0'`), the next iteration has `|q'| ∈ {0, 1}`: if `q' = 0`, `n_1' = R_0 > R_0' > TH`; if `|q'| = 1`, `n_1'' = R_0 − 2|g_{10}| + n_1 ≥ n_1 = R_0' > TH`. In both cases the very next iteration **cannot exit early and must execute `ST1_DONE`**. Hence **`x_{s1s} ≤ x_{d1}`**.
2. **`d_2`-decreasing events (`x_{s2} + x_{\mathrm{brk}} + e_{3b}`):**
   - Whenever `d_2 ≤ \tfrac{3}{4} TH²`, the next State-1 completion (preserving `d_2`) would give `R_0² ≤ \tfrac{4}{3} d_2 ≤ TH² ⇒ R_0 ≤ TH`, forcing `ST1_EARLY` (or `ST3_BREAK_EARLY` immediately before State 1).
   - Because `(R_{\max}² / (\tfrac{3}{4} r_{0,\min}²)) · δ_{2,\mathrm{eff}}^5 = 341.3229 · 0.0023062 = 0.7872 < 1`, at most **4** `d_2`-drops can be followed by `ST1_DONE`, and at most **5** `d_2`-drops can occur in total (`≤ 4` on sink `ST2_EARLY`, `≤ 5` on `ST1_EARLY` and `ST3_BREAK_EARLY`).
3. **`d_3`-decreasing events (`x_{\mathrm{stay}} + x_{\mathrm{brk}} + e_{3b}`):**
   - Whenever `d_3 ≤ 0.75² c_{2,\mathrm{inv}} TH³`, any subsequent State 1 + State 2 pass (preserving `d_3`) would give `R_0³ ≤ d_3 / (0.75² c_{2,\mathrm{inv}}) ≤ TH³ ⇒ R_0 ≤ TH`, forcing early exit. Moreover, `ST3_STAY` (which loops directly to `L_ST3` without returning to States 1–2) requires `R3_proj2 ≥ (19 R_1) >> 6`, which directly implies `r_2' ≥ c_{2,\mathrm{inv}} r_1 ≥ 0.75 c_{2,\mathrm{inv}} R_0` and hence `d_3' = R_0 r_1 r_2' ≥ 0.75² c_{2,\mathrm{inv}} R_0³ > 0.75² c_{2,\mathrm{inv}} TH³`; therefore `ST3_STAY` can never produce `d_3' ≤ 0.75² c_{2,\mathrm{inv}} TH³` (so the 10th `d_3`-drop cannot be `ST3_STAY` and must be `ST3_BREAK` or `ST3_BREAK_EARLY`, after which `ST2_PASS` is impossible).
   - Because `(R_{\max}³ / (0.75² c_{2,\mathrm{inv}} r_{0,\min}³)) · δ_{3,\mathrm{eff}}^{10} = 156,014.25 · 5.5569 × 10^{−6} = 0.8670 < 1`, at most **10** `d_3`-drops (`x_{\mathrm{stay}} + x_{\mathrm{brk}} + e_{3b} ≤ 10`) can occur in total.

### 6.2 Exact 3-Sink Kirchhoff Worst-Case Step Ceiling
With exact literal per-transition costs (including `6`-step `RDiv` without `cmov`, `4`-step `s_th` branch, and `+1` step for every `jmp`/back-edge):
`P_0 ≤ 156`, `ST1_SWAP = 44`, `ST1_DONE = 33`, `ST1_EARLY = 27`, `ST2_EARLY = 70`, `ST2_SWAP = 92`, `ST2_PASS = 94`, `ST3_STAY = 154`, `ST3_BREAK = 176`, `ST3_BREAK_EARLY = 176`.

Flow conservation across States 1, 2, 3 (`e_1 + e_2 + e_{3b} = 1`, `ST3_RET` unreachable):
- State 1: `x_{d1} = 1 + x_{s2} + x_{\mathrm{brk}} − e_1`
- State 2: `x_{p2} = x_{d1} − x_{s2} − e_2 = 1 + x_{\mathrm{brk}} − e_1 − e_2`
- State 3: `x_{p2} = x_{\mathrm{brk}} + e_{3b}` (consistent since `e_1 + e_2 + e_{3b} = 1`)

Maximizing total steps over all integer `(x_{\mathrm{brk}}, x_{s2}, x_{\mathrm{stay}})` satisfying `x_{s2} + x_{\mathrm{brk}} + e_{3b} ≤ d_{2,\lim}` (`4` on `ST2_EARLY`, `5` otherwise), `x_{\mathrm{stay}} + x_{\mathrm{brk}} + e_{3b} ≤ 10`, `x_{s1b} ≤ 2`, `x_{s1s} ≤ x_{d1}`:

| Terminal Sink | Maximizing Flow `(x_{s1b}, x_{s1s}, x_{d1}, x_{s2}, x_{p2}, x_{\mathrm{stay}}, x_{\mathrm{brk}}, e_{3b})` | Exact Worst-Case Steps |
| :--- | :---: | :---: |
| **`ST1_EARLY`** (`e_1 = 1`) | `(2, 5, 5, 0, 5, 5, 5, 0)` | **`2,776`** |
| `ST3_BREAK_EARLY` (`e_{3b} = 1`) | `(2, 5, 5, 0, 5, 5, 4, 1)` | `2,749` |
| `ST2_EARLY` (`e_2 = 1`) | `(2, 5, 5, 0, 4, 6, 4, 0)` | `2,703` |
| Lower dimensions (`k = 1, 2, 3`) | Straight-line `DetOrCol` (`k=1: 7`, `k=2: 20`, `k=3: 37`) | `≤ 37` |

Adding a `+24`-step safety margin (comfortably covering any extra return-move or bookkeeping steps), the certified worst-case bound **`W = 2,800`** holds on every eligible basis through cutoff `4` (`2,776 ≤ 2,800 ≪ 2^{48}`), with exact working space **`S = 1,024` bits** (`≪ 2^{32}`) and deterministic length multiplier **`γ = 4,096 / 1`**.
