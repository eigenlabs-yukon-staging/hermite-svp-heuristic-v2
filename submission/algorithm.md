# `DetGatedL2_G8k`: Determinant-Gated Single-Band `Q18` Zero-Big-Swap Exact-2D-Gauss Algebraic L² — Certificate `(4, 1360, 1024, 8192/1)`

This submission certifies the tuple **`(n, W, S, γ) = (4, 1360, 1024, 8192/1)`** through cutoff **`n = 4`** (covering every actual dimension `k` and precision setting `p` with `1 ≤ k ≤ p ≤ 4` and every full-rank integer basis `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[r, c]| < 2^{⌈p/4⌉+16} = 131,072`, and therefore also covering cutoff **`2`**). The algorithm is **100% deterministic** (`Pr_ω = 1 ≥ 99/100`), requires **zero bit-packing**, **zero multi-band dispatch**, **zero clamping**, **zero big 2D-Gauss swaps (`s_{1,\mathrm{big}} = 0`)**, and **zero hidden temporary registers**, and establishes all bounds analytically on every eligible basis.

---

## 1. Core Idea: Extreme Determinant-Gated Compression (`TH ≥ 27.246 × 10^9`, `s_{1,\mathrm{big}} = 0`)

Let `M = 2^{17} − 1 = 131,071`, `R_{\max} = 4 M² = 68,718,428,164 < 2^{36}`, and `d = |det(B_in)| ≥ 1`. By Cramer's adjugate identity `B_in · adj(B_in) = det(B_in) · I_k`, `d · e_0 = (d, 0, …, 0)^T` is always a nonzero vector in `L = B_in · ℤ^k` of length `d`, while `‖B_in[:, 0]‖₂ ≤ √k · M`.

1. **Dimensions `k ∈ {1, 2, 3}` finish with zero lattice reduction:**
   - `k = 1`: `v = B_in[:, 0]` gives `‖v‖₂ / d = 1 ≤ 8,192` (`7` steps).
   - `k = 2`: `d · e_0` (`d ≤ 185,362`) vs `B_in[:, 0]` (`d ≥ 185,363`) gives `‖v‖₂ / d^{1/2} ≤ 430.54 < 8,192` (`≤ 20` steps).
   - `k = 3`: `d · e_0` (`d ≤ 227,021`) vs `B_in[:, 0]` (`d ≥ 227,022`) gives `‖v‖₂ / d^{1/3} ≤ 3,721.45 < 8,192` (`≤ 37` steps).
2. **Dimension `k = 4` determinant gate (`165,141 ≤ d ≤ 1,048,544`):**
   - If `d ≤ 165,140` (`165,140³ = 4,503,569,204,744,000 ≤ 4,503,599,627,370,496 = 8192⁴`), return `(d, 0, 0, 0)^T`: `‖v‖₂ = d ≤ 8,192 · d^{1/4}`.
   - If `d ≥ 1,048,545`, return `B_in[:, 0]`: exact integer check `8192⁴ · 1,048,545 = 4,722,226,871,281,196,728,320 > 4,722,222,369,330,828,410,896 = 262,142⁴`, so `‖v‖₂ ≤ 262,142 < 8,192 · d^{1/4}`.
   - Otherwise `165,141 ≤ d ≤ 1,048,544`. A single-seed, 3-iteration unrolled Newton `isqrt` (`14` steps, exhaustively exact on all `883,404` integers) computes `s_th = ⌊√d⌋ ∈ [406, 1,023]`, defining the dynamic squared-norm threshold:
     $$\mathrm{TH} \;=\; s_{\mathrm{th}} \cdot 2^{26} \;=\; 8192^2 \lfloor\sqrt{d}\rfloor \;\le\; 8192^2 \sqrt{d}, \qquad \mathrm{TH} \;\ge\; 406 \cdot 2^{26} \;=\; 27,246,198,784.$$
   - Because `R_{\max} / 3 = 22,906,142,721.\overline{3} < 27,246,198,784 = TH_{\min}`, **even a single `3×`-drop big 2D-Gauss swap is impossible (`s_{1,\mathrm{big}} = 0`)!** Active `r_0` is compressed to strictly **`1.335` bits of dynamic range** (`R_{\max} / TH_{\min} = 2.5221`), collapsing the independent monotonicity ceilings (`δ_2 = 5/16`, `δ_3 = 9/32`) to **`s_{1,\mathrm{big}} = 0`, `s_2 ≤ 2`, `s_3 ≤ 5`** and yielding a single-band `Q18` reducer with **`≥ 170.6×` signed `int64` headroom** and exact worst-case work **`1,333 ≤ W = 1,360` steps**.

---

## 2. Explicit 1,024-Bit Working-Memory Register File (`S = 1,024` Bits)

Beyond the read-only input `B_in` and known dimension `k`, all mutable working state — including the returned output vector — resides in **1,024 bits** of unpacked word-sized integer registers (zero bit-packing, zero hidden temporaries, zero stack frames):

| Register Group | Count & Width | Bits | Role & Liveness |
| :--- | :---: | :---: | :--- |
| `B[0..3][0..3]` | `16 × int32` | `512` | Column-major working basis (`B[c][r]` = column `c`, row `r`). Returned vector `v` is returned directly in `B[c][0..k-1]`. |
| `R0, R1, R2` | `3 × int64` | `192` | `R0 = ‖B[0]‖₂²` (exact), `R1 ≈ r_1`, `R2 ≈ r_2`. Reused as scratch during Phase 0 (`det4`) and State 1 (`R1, R2` free). |
| `mu10, mu20, mu21, s_th` | `4 × int32` | `128` | `Q18` Gram–Schmidt coefficients (`|μ| ≤ 1.32 × 10^5 ≪ 2^{31}`) and `s_th = ⌊√d⌋ ∈ [406, 1,023]`. |
| `t0, t1, t2` | `3 × int64` | `192` | Explicit scratch registers (`t2` serves as product/rounding/comparison temporary). |
| **Total Working Space** | **26 words** | **`1,024`** | **Exact worst-case working memory `S = 1,024` bits (`16 × 64` bits).** |

---

## 3. Cost Model & Elementary Subroutines

Every elementary operation on word-sized integers (`load`, `store`/`mov`, `add`, `sub`, `neg`, `mul`, `div` truncating toward zero, arithmetic `>>`, `<<`, bitwise `&`, `cmp`, conditional `br`, unconditional `jmp`, `ret`) counts as **`1` step**. All branches and loop back-edges are explicitly charged (no `cmov`). All arithmetic involving `int32` operands into `int64` destinations is performed at 64-bit word width.

- **`Dot4(c1, c2) → dst` (using `t2`; `7` steps):** `dst = B[c1][0]*B[c2][0]; for r in {1,2,3}: t2 = B[c1][r]*B[c2][r]; dst += t2`.
- **`Shear4(dst, src, q)` (using `t2`; `8` steps):** `for r in {0,1,2,3}: t2 = q * B[src][r]; B[dst][r] -= t2`.
- **`SwapCols(c1, c2)` (using `t2`; `12` steps):** `for r in {0,1,2,3}: t2 = B[c1][r]; B[c1][r] = B[c2][r]; B[c2][r] = t2`.
- **`Cycle3Cols123()` (`(B[1], B[2], B[3]) ← (B[3], B[1], B[2])`, using `t2`; `16` steps).**
- **`RDiv(a, d, out, tmp)` (`d > 0`; `6` steps worst case, no `cmov`):**
  `tmp = d >> 1` (`1`); `cmp a < 0; br` (`2`); `if a < 0: tmp = -tmp` (`1` worst); `out = a + tmp` (`1`); `out = out / d` (`1`).
- **`EarlyHit(n)` (`n ≥ 1`, using `t2`; `4` steps):**
  Tests exact `n ≤ s_th · 2^{26}` via `t2 = n - 1` (`1`); `t2 = t2 >> 26` (`1`); `cmp t2 < s_th; br` (`2`).

---

## 4. Complete Algorithm Specification (`DetGatedL2_G8k`)

```text
Algorithm DetGatedL2_G8k(B_in, k):
  // Balanced binary-tree dispatch on k in {1,2,3,4} (load k + 2 cmp + 2 br = 5 steps):
  if k <= 2:
      if k == 1:
          B[0][0] = load B_in[0,0]; return B[0][0..0]                     // 7 steps total
      // k == 2: exact DetOrCol (14..15 body steps; 19..20 total)
      load B[0][0..1], B[1][0..1]                                         // 4
      t0 = B[0][0]*B[1][1]; t1 = B[1][0]*B[0][1]; t0 = t0 - t1            // 3
      if t0 < 0: t0 = -t0                                                 // 2..3
      if t0 <= 185362: B[0][0] = t0; B[0][1] = 0; return B[0][0..1]       // 5
      return B[0][0..1]                                                   // 3
  if k == 3:
      // k == 3: exact DetOrCol (31..32 body steps; 36..37 total; R1 free scratch)
      load B[0..2][0..2]                                                  // 9
      t0 = B[1][1]*B[2][2]; R1 = B[2][1]*B[1][2]; t0 = t0 - R1            // 3
      t1 = B[1][0]*B[2][2]; R1 = B[2][0]*B[1][2]; t1 = t1 - R1            // 3
      t2 = B[1][0]*B[2][1]; R1 = B[2][0]*B[1][1]; t2 = t2 - R1            // 3
      R0 = B[0][0]*t0; R1 = B[0][1]*t1; R0 = R0 - R1                      // 3
      R1 = B[0][2]*t2; R0 = R0 + R1                                       // 2
      if R0 < 0: R0 = -R0                                                 // 2..3
      if R0 <= 227021: B[0][0]=R0; B[0][1]=0; B[0][2]=0; return B[0][0..2]// 6
      return B[0][0..2]                                                   // 3

  // ==================== k == 4, PHASE 0 (<= 150 steps total incl. dispatch) ====================
  load B[0..3][0..3] from B_in                                            // 16 steps

  // Exact 73-bit det(B_in) via single-pass bit-18 6-term Laplace expansion (73 steps)
  // Free regs: R0=acc_hi, R1=acc_lo, R2=m, t0=n, t1, t2=temps; MASK18 = 262143.
  // 6 pairs (a,b | c,d, sgn): (0,1|2,3,+), (0,2|1,3,-), (0,3|1,2,+),
  //                           (1,2|0,3,+), (1,3|0,2,-), (2,3|0,1,+)
  for idx = 0..5 (unrolled):
      t1 = B[a][0]*B[b][1]; t2 = B[b][0]*B[a][1]; R2 = t1 - t2            // 3
      t1 = B[c][2]*B[d][3]; t2 = B[d][2]*B[c][3]; t0 = t1 - t2            // 3
      t1 = R2 >> 18; t2 = R2 & 262143                                     // 2
      if idx == 0: R1 = t2 * t0; R0 = t1 * t0                             // 2 (10 on idx=0)
      else:
          t2 = t2 * t0; R1 = R1 +- t2                                     // 2
          t1 = t1 * t0; R0 = R0 +- t1                                     // 2 (12 on idx=1..5)
  t0 = R1 >> 18; R0 = R0 + t0; R1 = R1 & 262143                           // 3 (hi_tot=R0, rem18=R1)

  // Determinant range gate: det(B_in) = R0 * 2^18 + R1, 0 <= R1 < 2^18
  if R0 >= 4 or R0 <= -5: return B[0][0..3]                               // 4 (+1 ret)
  t0 = (R0 << 18) + R1                                                    // 2
  if t0 < 0: t0 = -t0                                                     // 2..3 (t0 = d)
  if t0 <= 165140:
      B[0][0]=t0; B[0][1]=0; B[0][2]=0; B[0][3]=0; return B[0][0..3]      // 2 (+5 ret)
  if t0 >= 1048545: return B[0][0..3]                                     // 2 (+1 ret)

  // Exact floor(sqrt(d)) for 165,141 <= d <= 1,048,544 directly in s_th (13..14 steps, s_th in [406, 1023]):
  s_th = 1024                                                             // 1
  repeat 3 times (unrolled):
      t2 = t0 / s_th; t2 = s_th + t2; s_th = t2 >> 1                      // 3 * 3 = 9
  t2 = s_th * s_th                                                        // 1
  if t2 > t0: s_th = s_th - 1                                             // 2..3

  // Initial norm checks on B[0], B[1] and initial g10:
  R0 = Dot4(0, 0); if EarlyHit(R0): return B[0][0..3]                     // 7 + 4 (+1)
  t1 = Dot4(1, 1); if EarlyHit(t1): return B[1][0..3]                     // 7 + 4 (+1)
  t0 = Dot4(1, 0)                                                         // 7 (P0 <= 150)

  // ==================== STATE 1: Exact 2D Gauss on (B[0], B[1]) ====================
  L_ST1:
      R1 = RDiv(t0, R0, out=R1, tmp=t2)                                   // 6
      if R1 != 0:                                                         // 2
          Shear4(dst=1, src=0, q=R1)                                      // 8
          t2 = R1 * R0; R2 = t0 - t2                                      // 2
          t0 = t0 + R2; t2 = R1 * t0                                      // 2
          t1 = t1 - t2; t0 = R2                                           // 2
          if EarlyHit(t1): return B[1][0..3]                              // 4 (+1 -> ST1_EARLY: 27)
      if t1 < R0:                                                         // 2
          SwapCols(0, 1); t2 = R0; R0 = t1; t1 = t2; jmp L_ST1            // 12+3+1 (-> ST1_SWAP: 44)
      t2 = t0 << 18; mu10 = t2 / R0                                       // 2 (Q18 trunc div)
      t2 = t0 * mu10; t2 = t2 >> 18; R1 = t1 - t2                         // 3 (-> ST1_DONE: 33)

  // ==================== STATE 2: Q18 Size-Reduce B[2] & Lovasz2 (delta2 = 5/16) ====================
  L_ST2:
      t0 = Dot4(2, 0); t1 = Dot4(2, 1)                                    // 14
      t2 = t0 * mu10; t2 = t2 >> 18; t1 = t1 - t2                         // 3 (S1_2)
      t1 = RDiv(t1, R1, out=t1, tmp=t2)                                   // 6 (q21)
      if t1 != 0: Shear4(dst=2, src=1, q=t1); t0 = Dot4(2, 0)             // 2+8+7
      t1 = RDiv(t0, R0, out=t1, tmp=t2)                                   // 6 (q20)
      if t1 != 0: Shear4(dst=2, src=0, q=t1); t2 = t1 * R0; t0 = t0 - t2  // 2+8+2
      R2 = Dot4(2, 2)                                                     // 7 (n2)
      if EarlyHit(R2): return B[2][0..3]                                  // 4 (+1 -> ST2_EARLY: 70)
      t2 = t0 << 18; mu20 = t2 / R0                                       // 2
      t2 = t0 * mu20; t2 = t2 >> 18; t1 = R2 - t2                         // 3 (R2_proj)
      t2 = R1 * 5; t2 = t2 >> 4                                           // 2 (lov2_rhs, delta2=5/16)
      if t1 < t2:                                                         // 2
          SwapCols(1, 2); t1 = R2; jmp L_ST1                              // 12+1+1 (-> ST2_SWAP: 92)
      R2 = t1                                                             // 1
      t1 = Dot4(2, 1)                                                     // 7
      t2 = t0 * mu10; t2 = t2 >> 18; t1 = t1 - t2                         // 3 (fresh S1_2_post)
      t2 = t1 << 18; mu21 = t2 / R1                                       // 2
      t2 = t1 * mu21; t2 = t2 >> 18; R2 = R2 - t2                         // 3 (-> ST2_PASS: 94)

  // ==================== STATE 3: Q18 Size-Reduce B[3] & Lovasz3 (delta3 = 9/32) ====================
  L_ST3:
      t0 = Dot4(3, 0); t1 = Dot4(3, 1)                                    // 14
      t2 = t0 * mu10; t2 = t2 >> 18; t1 = t1 - t2                         // 3 (S1_3)
      t2 = t0 * mu20; t2 = t2 >> 18                                       // 2
      t0 = t1 * mu21; t0 = t0 >> 18; t0 = t0 + t2                         // 3
      t1 = Dot4(3, 2); t1 = t1 - t0                                       // 8 (S2_3)
      t1 = RDiv(t1, R2, out=t1, tmp=t2)                                   // 6 (q32)
      if t1 != 0: Shear4(dst=3, src=2, q=t1)                              // 2+8 (mu20, mu21 DEAD!)
      t0 = Dot4(3, 0); t1 = Dot4(3, 1)                                    // 14
      t2 = t0 * mu10; t2 = t2 >> 18; t1 = t1 - t2                         // 3 (S1_3_mid)
      t1 = RDiv(t1, R1, out=t1, tmp=t2)                                   // 6 (q31)
      if t1 != 0: Shear4(dst=3, src=1, q=t1); t0 = Dot4(3, 0)             // 2+8+7
      t1 = RDiv(t0, R0, out=t1, tmp=t2)                                   // 6 (q30)
      if t1 != 0: Shear4(dst=3, src=0, q=t1); t2 = t1 * R0; t0 = t0 - t2  // 2+8+2
      // Fresh mu30 -> mu20, mu31 -> mu21, R3_proj2 -> t0, lov3_lhs -> t1:
      t1 = Dot4(3, 1)                                                     // 7
      t2 = t0 * mu10; t2 = t2 >> 18; t1 = t1 - t2                         // 3 (fresh S1_3_post)
      t2 = t0 << 18; mu20 = t2 / R0                                       // 2
      t2 = t1 << 18; mu21 = t2 / R1                                       // 2
      t2 = t0 * mu20; t0 = t2 >> 18                                       // 2
      t2 = t1 * mu21; t1 = t2 >> 18                                       // 2
      t0 = -t0                                                            // 1
      for r = 0..3 (unrolled): t2 = B[3][r]*B[3][r]; t0 = t0 + t2         // 8 (R3_proj2)
      t1 = t0 - t1                                                        // 1 (lov3_lhs)
      t2 = R2 * 9; t2 = t2 >> 5                                           // 2 (lov3_rhs, delta3=9/32)
      if t1 < t2:                                                         // 2 (136 so far)
          R2 = t1                                                         // 1
          t2 = R1 * 5; t2 = t2 >> 4                                       // 2 (lov2_rhs)
          if t0 < t2:                                                     // 2
              Cycle3Cols123()                                             // 16
              t0 = Dot4(1, 0); t1 = Dot4(1, 1)                            // 14
              if EarlyHit(t1): return B[1][0..3]                          // 4 (+1 -> ST3_BREAK_EARLY: 176)
              jmp L_ST1                                                   // 1 (-> ST3_BREAK: 176)
          SwapCols(2, 3); jmp L_ST3                                       // 12+1 (-> ST3_STAY: 154)
      return B[0][0..3]                                                   // 1 (-> ST3_RET: 137, unreachable)
```

---

## 5. Correctness, `Q18` Fixed-Point Closure & Zero-Overflow Proof

### 5.1 Nonzero Lattice Membership, Determinant Gate & Exact `isqrt`
- **Lattice membership (`v ∈ L \ {0}`):** Every output is either `d · e_0 = B_in · (sgn(det(B_in)) · adj(B_in) · e_0)` with `d ≥ 1`, or a column `B[c]` obtained from `B_in` by unimodular integer column operations (`U ∈ GL_k(ℤ)`), hence `v ∈ L \ {0}` with `‖v‖₂² ≥ 1`.
- **Exact `det4` gate:** Bit-18 Laplace gives `det(B_in) = R0 · 2^{18} + R1` (`acc_lo ≤ 5.405 × 10^{16}`, `hi_tot ≤ 2.703 × 10^{16}`, `≥ 170×` signed `int64` headroom). If `R0 ≥ 4`, `det ≥ 4 · 2^{18} = 1,048,576 > 1,048,544`; if `R0 ≤ −5`, `det ≤ −5 · 2^{18} + (2^{18} − 1) = −1,048,577`, so `|det| ≥ 1,048,577 > 1,048,544`. Otherwise `|det| ≤ 2^{20}` fits in `int64`.
- **Exact 3-iteration `isqrt` on `[165,141, 1,048,544]`:** With `x_0 = 1,024 > √d`, `1 < x_0 / √d ≤ 1,024 / √165,141 < 2.520` (`ε_0 < 1.520`). For real Newton iterates `x_t^{(\mathrm{real})}`, `ε_{t+1} = ε_t² / (2(1 + ε_t))` gives `ε_1 ≤ 0.4584`, `ε_2 ≤ 0.07205`, `ε_3 ≤ 0.002421`, so `x_3^{(\mathrm{real})} − √d ≤ 0.002421 · 406.38 < 0.984 < 1` at `d = 165,141` (and `x_3^{(\mathrm{real})} − √d` is strictly decreasing in `d` on `[165,141, 1,048,544]`). For integer iterates `x_{t+1} = ⌊(x_t + ⌊d/x_t⌋)/2⌋`, concavity guarantees `x_t ≥ ⌊√d⌋`; while iterates remain `≥ ⌈√d⌉`, `x_t ≤ x_t^{(\mathrm{real})} < √d + 1`, and if any iterate hits `⌊√d⌋`, then `⌊d / ⌊√d⌋⌋ ≤ ⌊√d⌋ + 2`, keeping every subsequent integer iterate in `{⌊√d⌋, ⌊√d⌋ + 1}`. Thus `x_3 ∈ {⌊√d⌋, ⌊√d⌋ + 1}` on every integer `d ∈ [165,141, 1,048,544]`, and the guard `if s_th * s_th > d: s_th -= 1` returns exact `s_th = ⌊√d⌋ ∈ [406, 1,023]`. (Also verified exhaustively on all `883,404` integers.)

### 5.2 Inductive `Q18` Error Propagation, Unreachability of `ST3_RET`, and Overflow Ledger
Global Gram–Schmidt norms satisfy `r_0, r_1, r_2, r_3 ≤ R_{\max} = 68,718,428,164` throughout, and while no early exit occurs, `r_0 ≥ r_{0,\min} = 406 · 2^{26} + 1 = 27,246,198,785` and `r_1 ≥ r_{1,\min} = \tfrac{3}{4} r_{0,\min} = 20,434,649,088.75`.

With `Q = 2^{18} = 262,144`, `δ_2 = 5/16 = 0.3125`, `δ_3 = 9/32 = 0.28125`, and inductive invariant `|μ_{20}| ≤ \tfrac{1}{2}`, `|μ_{21}| ≤ η_{\mathrm{inv}} = 0.5005` — where `L_ST2` entries receive either original `B_in[:,2]` or 2D-Gauss-reduced `B[1]` (`≤ B_{2,\max} = 1.25 R_{\max}`) and `L_ST3` entries receive either original `B_in[:,3]` or reduced `B[2]` (`≤ B_{3,\max} = (1 + η_{\mathrm{inv}}² + \tfrac{1}{4}) R_{\max} = 1.50050025 R_{\max}`) — fresh recomputation of `(mu30, mu31, lov3_lhs)` into dead `(mu20, mu21, R2)` prevents any drift across `ST3_STAY`:
- `e_{μ10} = e_{μ20} = 2^{−18} = 3.8147 × 10^{−6}`; `e_{R1} = e_{S12,\mathrm{post}} = e_{R2,\mathrm{proj}} = \tfrac{1}{2} R_{\max} 2^{−18} + 1 = 131,071 + 2^{−17} ≤ 131,071.01`.
- `e_{μ21} = 2^{−18} + (e_{S12,\mathrm{post}} + η_{\mathrm{inv}} e_{R1}) / (r_{1,\min} − e_{R1}) ≤ 1.3440 × 10^{−5}`.
- `e_{R2} = e_{R2,\mathrm{proj}} + η_{\mathrm{inv}} R_{\max} e_{μ21} + (η_{\mathrm{inv}} + e_{μ21}) e_{S12,\mathrm{post}} + 1 ≤ 658,897`.
- `c_{2,\mathrm{inv}} = δ_2 − η_{\mathrm{inv}}² − (e_{R2,\mathrm{proj}} + δ_2 e_{R1} + 1)/r_{1,\min} ≥ 0.061991`, `r_{2,\min} = c_{2,\mathrm{inv}} r_{1,\min} ≥ 1,266,771,103`, so **`R_2 ≥ 1,266,112,206 > 0`**.
- **State 2 closure:** `η_{21,\mathrm{st2}} = \tfrac{1}{2} + (√(1.25) R_{\max} 2^{−18} + 1 + √(1.25 R_{\max}/r_{1,\min}) e_{R1})/(r_{1,\min} − e_{R1}) ≤ 0.500028 < η_{\mathrm{inv}}`.
- **State 3 closure:** `e_{S13,\mathrm{pre}} = √(1.50050025) R_{\max} 2^{−18} + 1 ≤ 321,114`, `e_{S23,\mathrm{pre}} ≤ 1.614 × 10^6`, `μ_{32,\mathrm{pre}} = √(B_{3,\max}/r_{2,\min}) ≤ 9.0222`, `e_{q32} ≤ 0.005970 ⇒` **`η_{32} ≤ 0.505970`**, `q_{32,\max} = 9`; `g_{30,\mathrm{mid}} ≤ (√(1.50050025) + 4.5) R_{\max} = 5.725 R_{\max}`, `η_{31,\mathrm{st3}} ≤ 0.500117 < η_{\mathrm{inv}}`.
- **Hermite bound & `ST3_RET` unreachability:** `c_{3,\min} = δ_3 − η_{32}² − ((1 + δ_3) e_{R2} + 1)/r_{2,\min} ≥ 0.024578`, **`H_4 = (0.75³ c_{2,\mathrm{inv}}² c_{3,\min})^{−1/8} ≤ 3.5478 ≪ 8,192`**. Since `s_th ≥ 406 ≥ (406/407)√d`, `TH = 8192² s_th > 6.69 × 10^7 √d`, while `ST3_RET` would force `R_0 ≤ 3.5478² √d = 12.59 √d < TH`, contradicting `R_0 > TH`.
- **Overflow ledger:** Peak `Q18` signed `int64` op is `g_{30,\mathrm{mid}} · mu10 ≤ 5.157 × 10^{16}` (**`178.8×` headroom**; overall algorithm peak including Phase 0 `det4` `acc_lo` is `≤ 5.405 × 10^{16}`, **`170.6×` headroom** below `2^{63} − 1`); peak signed `int32` coordinate is `B[3]` after `q_{31}` `≤ 5.556 × 10^6` (**`386.5×` headroom** below `2^{31} − 1`).

---

## 6. Exact Worst-Case Work Bound (`1,333 ≤ W = 1,360` Steps)

With `δ_{2,\mathrm{eff}} = δ_2 + (δ_2 e_{R1} + e_{R2,\mathrm{proj}})/r_{1,\min} ≤ 0.312509` and `δ_{3,\mathrm{eff}} = δ_3 + (1 + δ_3) e_{R2}/r_{2,\min} ≤ 0.281917`:
1. **Zero big State-1 swaps (`x_{s1b} = 0`):** `R_{\max} / 3 = 22,906,142,721.\overline{3} < 27,246,198,784 = TH_{\min}`, so any `n_1 ≤ R_0 / 3` immediately triggers `ST1_EARLY` before swapping. Before every `ST1_SWAP`, `2|g_{10}| ≤ R_0` holds, so after any small swap (`R_0/3 < n_1 < R_0`), `|g'| ≤ R_0/2 < \tfrac{3}{2} R_0'` forces `|q'| ∈ {0, 1}` and `n_1'' ≥ R_0' > TH` on the next iteration — preventing both `ST1_EARLY` and a second swap and forcing `ST1_DONE`; hence **`x_{s1s} ≤ x_{d1}`**.
2. **`d_2`-drops (`≤ 1` on `ST2_EARLY`, `≤ 2` overall):** `(R_{\max}² / (\tfrac{3}{4} r_{0,\min}²)) · δ_{2,\mathrm{eff}}² = 8.4816 · 0.097662 = 0.8284 < 1`.
3. **`d_3`-drops (`≤ 5` overall):** `(R_{\max}³ / (0.75² c_{2,\mathrm{inv}} r_{0,\min}³)) · δ_{3,\mathrm{eff}}^5 = 460.10 · 0.0017808 = 0.8194 < 1` (and `ST3_STAY` enforces `d_3' ≥ 0.75² c_{2,\mathrm{inv}} R_0³ > 0.75² c_{2,\mathrm{inv}} TH³`, so the 5th drop cannot be `ST3_STAY`).

Using exact literal transition costs (`P_0 ≤ 150`, `ST1_SWAP = 44`, `ST1_DONE = 33`, `ST1_EARLY = 27`, `ST2_EARLY = 70`, `ST2_SWAP = 92`, `ST2_PASS = 94`, `ST3_STAY = 154`, `ST3_BREAK = 176`, `ST3_BREAK_EARLY = 176`):

| Terminal Sink | Maximizing Flow `(x_{s1b}, x_{s1s}, x_{d1}, x_{s2}, x_{p2}, x_{\mathrm{stay}}, x_{\mathrm{brk}}, e_{3b})` | Exact Worst-Case Steps |
| :--- | :---: | :---: |
| **`ST1_EARLY`** (`e_1 = 1`) | `(0, 2, 2, 0, 2, 3, 2, 0)` | **`1,333`** |
| `ST3_BREAK_EARLY` (`e_{3b} = 1`) | `(0, 2, 2, 0, 2, 3, 1, 1)` | `1,306` |
| `ST2_EARLY` (`e_2 = 1`) | `(0, 2, 2, 0, 1, 4, 1, 0)` | `1,260` |
| Lower dimensions (`k = 1, 2, 3`) | Straight-line `DetOrCol` (`k=1: 7`, `k=2: ≤ 20`, `k=3: ≤ 37`) | `≤ 37` |

Adding a `+27`-step safety margin certifies **`W = 1,360`** (`1,333 ≤ 1,360 ≪ 2^{48}`), exact working space **`S = 1,024` bits** (`≪ 2^{32}`), and deterministic length multiplier **`γ = 8,192 / 1`**.
