# `DetGatedL2_G1k`: Determinant-Gated Two-Band `Q25`/`Q23` Exact-2D-Gauss Algebraic L² — Certificate `(4, 5620, 1024, 1024/1)`

This submission certifies the tuple **`(n, W, S, γ) = (4, 5620, 1024, 1024/1)`** through cutoff **`n = 4`** (covering every actual dimension `k` and precision setting `p` with `1 ≤ k ≤ p ≤ 4` and every full-rank integer basis `B_in ∈ ℤ^{k×k}` with `det(B_in) ≠ 0` and `|B_in[r, c]| < 2^{⌈p/4⌉+16} = 131,072`, and therefore also covering cutoff **`2`**). The algorithm is **100% deterministic** (`Pr_ω = 1 ≥ 99/100`), requires **zero bit-packing**, **zero clamping**, and **zero hidden temporary registers**, and proves all length, overflow, work, and space bounds analytically on every eligible basis.

---

## 1. Core Idea: Determinant-Gated Dynamic Threshold + PC-Encoded Two-Band `Q25`/`Q23` L²

Let `M = 2^{17} − 1 = 131,071`, `R_{\max,4} = 4 M² = 68,718,428,164 < 2^{36}`, `R_{\max,3} = 3 M² = 51,538,821,123`, and `d = |det(B_in)| ≥ 1`. By Cramer's adjugate identity `B_in · adj(B_in) = det(B_in) · I_k`, `d · e_0 = (d, 0, …, 0)^T` is always a nonzero vector in `L = B_in · ℤ^k` of Euclidean length `d`, while `‖B_in[:, 0]‖₂ ≤ √k · M`.

1. **Dimensions `k ∈ {1, 2}` finish with zero lattice reduction:**
   - `k = 1`: `v = B_in[:, 0]` gives `‖v‖₂ / d = 1 ≤ 1,024` (`7` steps).
   - `k = 2`: `d · e_0` (`d ≤ 185,362`) vs `B_in[:, 0]` (`d ≥ 185,363`) gives `‖v‖₂ / d^{1/2} ≤ √185,362 < 430.54 < 1,024` (`≤ 20` steps).
2. **Dimension `k = 3` determinant gate + static threshold `TH_3 = 2^{30}` (zero cube root):**
   - If `d ≤ 32,768 = 1024^{3/2}` (`32,768² = 1,073,741,824 = 1024³`), return `(d, 0, 0)^T`: `‖v‖₂ = d ≤ 1,024 · d^{1/3}`.
   - If `d ≥ 10,896,873`, return `B_in[:, 0]`: exact integer check `1024^6 · 10,896,873² = 136,900,022,190,875,745,829,635,860,987,904 > 136,899,997,872,733,578,756,698,599,587,867 = (3 M²)³`, so `‖v‖₂ ≤ √3 · M < 1,024 · d^{1/3}`.
   - Otherwise `32,769 ≤ d ≤ 10,896,872`, so `1024² · d^{2/3} > 1024² · 1024 = 2^{30} = 1,073,741,824 = TH_3`. Any nonzero lattice vector with `‖v‖₂² ≤ TH_3` satisfies `‖v‖₂ < 1,024 · d^{1/3}`. Single-band `Q22` 3D L² (`δ_2 = 21/64`) completes in **`≤ 1,316` steps** (`≪ 5,620`).
3. **Dimension `k = 4` determinant gate (`10,322 ≤ d ≤ 4,294,836,225`) + dynamic `TH = 1024² ⌊√d⌋ ≥ 101 · 2^{20}`:**
   - If `d ≤ 10,321` (`10,321³ = 1,099,424,306,161 ≤ 1,099,511,627,776 = 1024⁴`), return `(d, 0, 0, 0)^T`: `‖v‖₂ = d ≤ 1,024 · d^{1/4}`.
   - If `d ≥ 4,294,836,226`, return `B_in[:, 0]`: exact integer check `1024⁴ · 4,294,836,226 = 4,722,222,369,880,592,613,376 > 4,722,222,369,330,828,410,896 = 262,142⁴`, so `‖v‖₂ ≤ 262,142 < 1,024 · d^{1/4}`.
   - Otherwise `10,322 ≤ d ≤ 4,294,836,225 < 2^{32}`. A 4-bucket, 5-iteration unrolled Newton `isqrt32` computes exact `s_th = ⌊√d⌋ ∈ [101, 65,535]`, setting `TH = s_th · 2^{20} = 1024² ⌊√d⌋ ≤ 1024² √d` with **`TH ≥ 101 · 2^{20} = 105,906,176`**.
   - Compressing `r_0` to `(105.9 × 10^6, 68.7 × 10^9)` (`9.34` bits of range) collapses the worst-case swap ceilings (`δ_2 = 21/64`, `δ_3 = 18/64`) to **`s_{1,\mathrm{big}} ≤ 5`, `s_2 ≤ 12`, `s_3 ≤ 18`**, while a 2-band PC-encoded dispatch on `R_1 < 2^{31}` (`B0: Q25`, `B1: Q23`) keeps `≥ 2.33×` signed `int64` headroom and `≥ 29.7×` signed `int32` headroom with **zero band-state register** (`S = 1,024` bits exact).

---

## 2. Explicit 1,024-Bit Working-Memory Register File (`S = 1,024` Bits)

Beyond the read-only input `B_in` and known dimension `k`, all mutable working state — including the returned output vector — resides in **1,024 bits** of unpacked word-sized integer registers (zero bit-packing, zero hidden temporaries, zero stack frames):

| Register Group | Count & Width | Bits | Role & Liveness |
| :--- | :---: | :---: | :--- |
| `B[0..3][0..3]` | `16 × int32` | `512` | Column-major working basis (`B[c][r]` = column `c`, row `r`). Returned vector `v` is returned directly in `B[c][0..k-1]`. |
| `R0, R1, R2` | `3 × int64` | `192` | `R0 = ‖B[0]‖₂²` (exact), `R1 ≈ r_1`, `R2 ≈ r_2`. Reused as scratch during Phase 0 (`det4`) and State 1 (`R1, R2` free). |
| `mu10, mu20, mu21, s_th` | `4 × int32` | `128` | `Q25`/`Q23` Gram–Schmidt coefficients (`|μ| ≤ 1.68 × 10^7 ≪ 2^{31}`) and `s_th = ⌊√d⌋ ∈ [101, 65,535]`. |
| `t0, t1, t2` | `3 × int64` | `192` | Explicit scratch registers (`t2` serves as product/rounding/comparison temporary). |
| **Total Working Space** | **26 words** | **`1,024`** | **Exact worst-case working memory `S = 1,024` bits (`16 × 64` bits).** |

Band selection (`B0: Q = 25` vs `B1: Q = 23`) is encoded purely in the control-flow target (`L_ST2_B0 / L_ST3_B0` vs `L_ST2_B1 / L_ST3_B1`), consuming `0` bits of working memory.

---

## 3. Cost Model & Elementary Subroutines

Every elementary operation on word-sized integers (`load`, `store`/`mov`, `add`, `sub`, `neg`, `mul`, `div` truncating toward zero, arithmetic `>>`, `<<`, bitwise `&`, `cmp`, conditional `br`, unconditional `jmp`, `ret`) counts as **`1` step**. All branches and loop back-edges are explicitly charged (no `cmov`). All arithmetic involving `int32` operands into `int64` destinations (such as `t2 = s_th * s_th`, `Dotk`, and `det4`) is performed at 64-bit word width.

- **`Dotk(c1, c2, k) → dst` (using `t2` as product temp; `2k − 1` steps: `5` for `k = 3`, `7` for `k = 4`):**
  `dst = B[c1][0]*B[c2][0]; for r = 1..k-1: t2 = B[c1][r]*B[c2][r]; dst += t2`.
- **`Sheark(dst, src, q, k)` (using `t2` as product temp; `2k` steps: `6` for `k = 3`, `8` for `k = 4`):**
  `for r = 0..k-1: t2 = q * B[src][r]; B[dst][r] -= t2`.
- **`Swapk(c1, c2, k)` (using `t2`; `3k` steps: `9` for `k = 3`, `12` for `k = 4`):**
  `for r = 0..k-1: t2 = B[c1][r]; B[c1][r] = B[c2][r]; B[c2][r] = t2`.
- **`Cycle3Cols123()` (`(B[1], B[2], B[3]) ← (B[3], B[1], B[2])`, using `t2`; `16` steps).**
- **`RDiv(a, d, out, tmp)` (`d > 0`; `6` steps worst case, no `cmov`):**
  `tmp = d >> 1` (`1`); `cmp a < 0; br` (`2`); `if a < 0: tmp = -tmp` (`1` worst); `out = a + tmp` (`1`); `out = out / d` (`1`).
- **`EarlyHit4(n)` (`n ≥ 1`, using `t2`; `4` steps):**
  Tests exact `n ≤ s_th · 2^{20}` via `t2 = n - 1` (`1`); `t2 = t2 >> 20` (`1`); `cmp t2 < s_th; br` (`2`).

---

## 4. Complete Algorithm Specification (`DetGatedL2_G1k`)

```text
Algorithm DetGatedL2_G1k(B_in, k):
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
      // ==================== k == 3: DetOrCol Gate + Static TH_3 = 2^30 Q22 3D L2 ====================
      load B[0..2][0..2]                                                  // 9
      t0 = B[1][1]*B[2][2]; R1 = B[2][1]*B[1][2]; t0 = t0 - R1            // 3
      t1 = B[1][0]*B[2][2]; R1 = B[2][0]*B[1][2]; t1 = t1 - R1            // 3
      t2 = B[1][0]*B[2][1]; R1 = B[2][0]*B[1][1]; t2 = t2 - R1            // 3
      R0 = B[0][0]*t0; R1 = B[0][1]*t1; R0 = R0 - R1                      // 3
      R1 = B[0][2]*t2; R0 = R0 + R1                                       // 2
      if R0 < 0: R0 = -R0                                                 // 2..3 (R0 = d)
      if R0 <= 32768: B[0][0]=R0; B[0][1]=0; B[0][2]=0; return B[0][0..2] // 6
      if R0 >= 10896873: return B[0][0..2]                                // 3
      // Active window 32,769 <= d <= 10,896,872: static TH_3 = 1,073,741,824 = 2^30
      R0 = Dotk(0, 0, 3); if R0 <= 1073741824: return B[0][0..2]          // 5 + 2 (+1)
      t1 = Dotk(1, 1, 3); if t1 <= 1073741824: return B[1][0..2]          // 5 + 2 (+1)
      t0 = Dotk(1, 0, 3)                                                  // 5 (P0_3 <= 54)
      L_K3_ST1:
          R1 = RDiv(t0, R0, out=R1, tmp=t2)                               // 6
          if R1 != 0:                                                     // 2
              Sheark(1, 0, R1, 3)                                         // 6
              t2 = R1 * R0; R2 = t0 - t2; t0 = t0 + R2; t2 = R1 * t0      // 4
              t1 = t1 - t2; t0 = R2                                       // 2
              if t1 <= 1073741824: return B[1][0..2]                      // 2 (+1 -> 23)
          if t1 < R0:                                                     // 2
              Swapk(0, 1, 3); t2 = R0; R0 = t1; t1 = t2; jmp L_K3_ST1     // 9+3+1 (-> 37)
          t2 = t0 << 22; mu10 = t2 / R0                                   // 2
          t2 = t0 * mu10; t2 = t2 >> 22; R1 = t1 - t2                     // 3 (-> 29)
      L_K3_ST2:
          t0 = Dotk(2, 0, 3); t1 = Dotk(2, 1, 3)                          // 10
          t2 = t0 * mu10; t2 = t2 >> 22; t1 = t1 - t2                     // 3
          t1 = RDiv(t1, R1, out=t1, tmp=t2)                               // 6
          if t1 != 0: Sheark(2, 1, t1, 3); t0 = Dotk(2, 0, 3)             // 2+6+5
          t1 = RDiv(t0, R0, out=t1, tmp=t2)                               // 6
          if t1 != 0: Sheark(2, 0, t1, 3); t2 = t1 * R0; t0 = t0 - t2     // 2+6+2
          R2 = Dotk(2, 2, 3); if R2 <= 1073741824: return B[2][0..2]      // 5+2 (+1 -> 56)
          t2 = t0 << 22; mu20 = t2 / R0                                   // 2
          t2 = t0 * mu20; t2 = t2 >> 22; t1 = R2 - t2                     // 3
          t2 = R1 * 21; t2 = t2 >> 6                                      // 2
          if t1 < t2: Swapk(1, 2, 3); t1 = R2; jmp L_K3_ST1               // 2+9+1+1 (-> 75)
          return B[0][0..2]                                               // 1 (unreachable)

  // ==================== k == 4, PHASE 0 (<= 161 steps total incl. dispatch) ====================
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
  if R0 >= 16384 or R0 <= -16385: return B[0][0..3]                       // 4 (+1 ret)
  t0 = (R0 << 18) + R1                                                    // 2
  if t0 < 0: t0 = -t0                                                     // 2..3 (t0 = d)
  if t0 <= 10321:
      B[0][0]=t0; B[0][1]=0; B[0][2]=0; B[0][3]=0; return B[0][0..3]      // 2 (+5 ret)
  if t0 >= 4294836226: return B[0][0..3]                                  // 2 (+1 ret)

  // Exact floor(sqrt(d)) for 10,322 <= d <= 4,294,836,225 directly in s_th (<= 25 steps):
  // 4-bucket balanced tree (<= 6 steps incl. branch-skip jmp):
  if t0 < 8388608:                                                        // 2 (2^23)
      if t0 < 262144: s_th = 512; jmp L_SQ                                // 4 (2^18)
      s_th = 2897; jmp L_SQ                                               // 2
  if t0 < 268435456: s_th = 16384; jmp L_SQ                               // 4 (2^28)
  s_th = 65536                                                            // 1
  L_SQ:
  repeat 5 times (unrolled):
      t2 = t0 / s_th; t2 = s_th + t2; s_th = t2 >> 1                      // 5 * 3 = 15
  t2 = s_th * s_th                                                        // 1
  if t2 > t0: s_th = s_th - 1                                             // 2..3 (s_th in [101, 65535])

  // Initial norm checks on B[0], B[1] and initial g10:
  R0 = Dotk(0, 0, 4); if EarlyHit4(R0): return B[0][0..3]                 // 7 + 4 (+1)
  t1 = Dotk(1, 1, 4); if EarlyHit4(t1): return B[1][0..3]                 // 7 + 4 (+1)
  t0 = Dotk(1, 0, 4)                                                      // 7 (P0 <= 161)

  // ==================== STATE 1: Exact 2D Gauss on (B[0], B[1]) ====================
  L_ST1:
      R1 = RDiv(t0, R0, out=R1, tmp=t2)                                   // 6
      if R1 != 0:                                                         // 2
          Sheark(1, 0, R1, 4)                                             // 8
          t2 = R1 * R0; R2 = t0 - t2                                      // 2
          t0 = t0 + R2; t2 = R1 * t0                                      // 2
          t1 = t1 - t2; t0 = R2                                           // 2
          if EarlyHit4(t1): return B[1][0..3]                             // 4 (+1 -> ST1_EARLY: 27)
      if t1 < R0:                                                         // 2
          Swapk(0, 1, 4); t2 = R0; R0 = t1; t1 = t2; jmp L_ST1            // 12+3+1 (-> ST1_SWAP: 44)
      // ST1_DONE: compute Q23 first, dispatch B0 (R1 < 2^31 -> Q25) vs B1 (R1 >= 2^31 -> Q23):
      t2 = t0 << 23; mu10 = t2 / R0                                       // 2
      t2 = t0 * mu10; t2 = t2 >> 23; R1 = t1 - t2                         // 3 (33 so far)
      if R1 < 2147483648:                                                 // 2 (2^31)
          t2 = t0 << 25; mu10 = t2 / R0                                   // 2 (B0: Q25)
          t2 = t0 * mu10; t2 = t2 >> 25; R1 = t1 - t2                     // 3 (ST1_DONE_B0: 40)
          // fall through to L_ST2_B0 (instantiated with Q = 25)
      else:
          // branch to L_ST2_B1 (instantiated with Q = 23; ST1_DONE_B1: 35)

  // ==================== STATES 2 & 3 (Instantiated for Band Bm: Q = 25 in B0, Q = 23 in B1) ====================
  // Identical code for m in {0, 1} with compile-time shift constant Q in {25, 23}:
  L_ST2_Bm:
      t0 = Dotk(2, 0, 4); t1 = Dotk(2, 1, 4)                              // 14
      t2 = t0 * mu10; t2 = t2 >> Q; t1 = t1 - t2                          // 3 (S1_2)
      t1 = RDiv(t1, R1, out=t1, tmp=t2)                                   // 6 (q21)
      if t1 != 0: Sheark(2, 1, t1, 4); t0 = Dotk(2, 0, 4)                 // 2+8+7
      t1 = RDiv(t0, R0, out=t1, tmp=t2)                                   // 6 (q20)
      if t1 != 0: Sheark(2, 0, t1, 4); t2 = t1 * R0; t0 = t0 - t2         // 2+8+2
      R2 = Dotk(2, 2, 4)                                                  // 7 (n2)
      if EarlyHit4(R2): return B[2][0..3]                                 // 4 (+1 -> ST2_EARLY: 70)
      t2 = t0 << Q; mu20 = t2 / R0                                        // 2
      t2 = t0 * mu20; t2 = t2 >> Q; t1 = R2 - t2                          // 3 (R2_proj)
      t2 = R1 * 21; t2 = t2 >> 6                                          // 2 (lov2_rhs, delta2=21/64)
      if t1 < t2:                                                         // 2
          Swapk(1, 2, 4); t1 = R2; jmp L_ST1                              // 12+1+1 (-> ST2_SWAP: 92)
      R2 = t1                                                             // 1
      t1 = Dotk(2, 1, 4)                                                  // 7
      t2 = t0 * mu10; t2 = t2 >> Q; t1 = t1 - t2                          // 3 (fresh S1_2_post)
      t2 = t1 << Q; mu21 = t2 / R1                                        // 2
      t2 = t1 * mu21; t2 = t2 >> Q; R2 = R2 - t2                          // 3 (-> ST2_PASS: 94)

  L_ST3_Bm:
      t0 = Dotk(3, 0, 4); t1 = Dotk(3, 1, 4)                              // 14
      t2 = t0 * mu10; t2 = t2 >> Q; t1 = t1 - t2                          // 3 (S1_3)
      t2 = t0 * mu20; t2 = t2 >> Q                                        // 2
      t0 = t1 * mu21; t0 = t0 >> Q; t0 = t0 + t2                          // 3
      t1 = Dotk(3, 2, 4); t1 = t1 - t0                                    // 8 (S2_3)
      t1 = RDiv(t1, R2, out=t1, tmp=t2)                                   // 6 (q32)
      if t1 != 0: Sheark(3, 2, t1, 4)                                     // 2+8 (mu20, mu21 now DEAD!)
      t0 = Dotk(3, 0, 4); t1 = Dotk(3, 1, 4)                              // 14
      t2 = t0 * mu10; t2 = t2 >> Q; t1 = t1 - t2                          // 3 (S1_3_mid)
      t1 = RDiv(t1, R1, out=t1, tmp=t2)                                   // 6 (q31)
      if t1 != 0: Sheark(3, 1, t1, 4); t0 = Dotk(3, 0, 4)                 // 2+8+7
      t1 = RDiv(t0, R0, out=t1, tmp=t2)                                   // 6 (q30)
      if t1 != 0: Sheark(3, 0, t1, 4); t2 = t1 * R0; t0 = t0 - t2         // 2+8+2
      // Fresh mu30 -> mu20, mu31 -> mu21, R3_proj2 -> t0, lov3_lhs -> t1:
      t1 = Dotk(3, 1, 4)                                                  // 7
      t2 = t0 * mu10; t2 = t2 >> Q; t1 = t1 - t2                          // 3 (fresh S1_3_post)
      t2 = t0 << Q; mu20 = t2 / R0                                        // 2
      t2 = t1 << Q; mu21 = t2 / R1                                        // 2
      t2 = t0 * mu20; t0 = t2 >> Q                                        // 2
      t2 = t1 * mu21; t1 = t2 >> Q                                        // 2
      t0 = -t0                                                            // 1
      for r = 0..3 (unrolled): t2 = B[3][r]*B[3][r]; t0 = t0 + t2         // 8 (R3_proj2)
      t1 = t0 - t1                                                        // 1 (lov3_lhs)
      t2 = R2 * 9; t2 = t2 >> 5                                           // 2 (lov3_rhs, delta3=18/64=9/32)
      if t1 < t2:                                                         // 2 (136 so far)
          R2 = t1                                                         // 1
          t2 = R1 * 21; t2 = t2 >> 6                                      // 2 (lov2_rhs)
          if t0 < t2:                                                     // 2
              Cycle3Cols123()                                             // 16
              t0 = Dotk(1, 0, 4); t1 = Dotk(1, 1, 4)                      // 14
              if EarlyHit4(t1): return B[1][0..3]                         // 4 (+1 -> ST3_BREAK_EARLY: 176)
              jmp L_ST1                                                   // 1 (-> ST3_BREAK: 176)
          Swapk(2, 3, 4); jmp L_ST3_Bm                                    // 12+1 (-> ST3_STAY: 154)
      return B[0][0..3]                                                   // 1 (-> ST3_RET: 137, unreachable)
```

---

## 5. Correctness, Fixed-Point Closure & Overflow Proof

### 5.1 Nonzero Lattice Membership (`v ∈ L \ {0}`)
Every returned vector is either `d · e_0 = B_in · (sgn(det(B_in)) · adj(B_in) · e_0)` with `d = |det(B_in)| ≥ 1` (nonzero integer combination of columns of `B_in`), or a column `B[c]` obtained from `B_in` by unimodular integer column shears, column swaps, and 3-cycles (`U ∈ GL_k(ℤ)`), hence `v ∈ L \ {0}` with `‖v‖₂² ≥ 1`.

### 5.2 Exact Determinant Gate & Exact `isqrt32` Proof
1. **Bit-18 Laplace (`k = 4`):** Identical to the 73-bit exact split (`acc_lo ≤ 5.405 × 10^{16}`, `hi_tot ≤ 2.703 × 10^{16}`, `≥ 170×` signed `int64` headroom). If `R0 ≥ 16,384`, `det ≥ 16,384 · 2^{18} = 2^{32} > 4,294,836,225`; if `R0 ≤ −16,385`, `det ≤ −16,385 · 2^{18} + (2^{18} − 1) = −2^{32} − 1`, so `|det| > 2^{32} > 4,294,836,225`. Otherwise `|det| ≤ 2^{32}` fits in `int64`, and the active range `10,322 ≤ d ≤ 4,294,836,225` satisfies `101 ≤ ⌊√d⌋ ≤ 65,535`.
2. **Exactness of `isqrt32` on `[10,322, 4,294,836,225]`:** Across the 4 buckets (`[10,322, 2^{18}−1] → 512`, `[2^{18}, 2^{23}−1] → 2,897`, `[2^{23}, 2^{28}−1] → 16,384`, `[2^{28}, 4,294,836,225] → 65,536`), every seed satisfies `1 < x_0 / √d ≤ 5.659`. Under integer Newton `x_{t+1} = ⌊(x_t + ⌊d / x_t⌋)/2⌋`, concavity ensures `x_t ≥ ⌊√d⌋`, while the continuous excess `ε_t = (x_t − √d)/√d` obeys `ε_{t+1} ≤ ε_t² / (2(1 + ε_t))`. After 5 iterations across all 4 buckets, `max_d (x_5 − √d) ≤ 0.0627 < 1.0` (`B0: 0.00053`, `B1: 0.0112`, `B2: 0.0627`, `B3: 0.00261`). Therefore `x_5 ∈ {⌊√d⌋, ⌊√d⌋ + 1}` for every single integer `d ∈ [10,322, 4,294,836,225]`, and the guard `if s_th * s_th > d: s_th -= 1` returns exact `s_th = ⌊√d⌋`.

### 5.3 Dimension `k = 3` Correctness & Work (`≤ 1,316` Steps)
On `32,769 ≤ d ≤ 10,896,872`, `TH_3 = 2^{30} < 1024² d^{2/3}` (`r_{0,\min} = 2^{30} + 1`, `r_{1,\min} = \tfrac{3}{4} r_{0,\min} = 805,306,368.75`). With `Q22` and `δ_2 = 21/64`: `e_{R1} ≤ \tfrac{1}{2} R_{\max,3} 2^{−22} + 1 = 6,144.91`, `η_{21} ≤ 0.500086`, `c_{2,\min} ≥ 0.07803`, `H_3 = (0.75² c_{2,\min})^{−1/6} ≤ 1.6838`, so `ST2_PASS` would force `R_0 ≤ 1.6838² · 10,896,872^{2/3} = 139,353 ≪ 2^{30} = TH_3`, proving `ST2_PASS` unreachable. Global `R_{\max,3} / 3^4 = 6.36 × 10^8 < TH_3 ⇒ s_{1,\mathrm{big}} ≤ 3`, and `d_{2,\mathrm{ratio}} · δ_{2,\mathrm{eff}}^8 = 3071.91 · 0.328136^8 = 0.413 < 1 ⇒ s_2 ≤ 8`, giving worst-case `k = 3` steps `≤ 54 + 11 · 37 + 8 · 29 + 23 + 8 · 75 = 1,316 ≪ 5,620`.

### 5.4 Dimension `k = 4` Inductive Two-Band `Q25`/`Q23` Closure & Zero-Overflow Ledger
As in the global Gram–Schmidt norm invariant, `r_0, r_1, r_2, r_3 ≤ R_{\max,4} = 68,718,428,164` holds at every step, and while no early exit occurs, `r_0 ≥ r_{0,\min} = 101 · 2^{20} + 1 = 105,906,177` and `r_1 ≥ \tfrac{3}{4} r_{0,\min} = 79,429,632.75`.

In `ST1_DONE`, `R_1` is first evaluated at `Q23` with `|R_{1,Q23} − r_1| ≤ \tfrac{1}{2} R_{\max,4} 2^{−23} + 1 = 4,096.94 < 5,000`. Comparing `R_{1,Q23} < 2^{31}` therefore guarantees:
- **Band `B0` (`Q = 25`):** `r_1 ∈ [79,429,632.75, 2^{31} + 5,000]`, and exact 2D Gauss (`r_0 ≤ \tfrac{4}{3} r_1`) guarantees `r_0 ≤ \tfrac{4}{3}(2^{31} + 5,000) = 2,863,318,197.33`.
- **Band `B1` (`Q = 23`):** `r_1 ∈ [2^{31} − 5,000, R_{\max,4}]`, `r_0 ≤ R_{\max,4}`.

Set `δ_2 = 21/64 = 0.328125`, `δ_3 = 18/64 = 9/32 = 0.28125`, and inductive invariant `|μ_{20}| ≤ \tfrac{1}{2}`, `|μ_{21}| ≤ η_{\mathrm{inv}} = 0.5015`. Because `ST3_STAY` recomputes `(mu30, mu31, lov3_lhs)` directly from `B[3]` and fixed `(R0, R1, mu10)` into dead `(mu20, mu21, R2)` using the exact same formula as `ST2_PASS`, **errors never accumulate across repeated `ST3_STAY` swaps**. In each band (`B_{2,\max} = 1.25 R_{\max,4}`, `B_{3,\max} = (1 + η_{\mathrm{inv}}² + \tfrac{1}{4}) R_{\max,4} = 1.50150225 R_{\max,4}`), the closed-form error bounds are:
- `e_{μ10} = e_{μ20} = 2^{−Q}`, `e_{R1} = e_{S12,\mathrm{post}} = e_{R2,\mathrm{proj}} = \tfrac{1}{2} r_{0,\mathrm{hi}} 2^{−Q} + 1`, `e_{μ21} = 2^{−Q} + (e_{S12,\mathrm{post}} + η_{\mathrm{inv}} e_{R1}) / (r_{1,\mathrm{lo}} − e_{R1})`, `e_{R2} = e_{R2,\mathrm{proj}} + η_{\mathrm{inv}} r_{1,\mathrm{hi}} e_{μ21} + (η_{\mathrm{inv}} + e_{μ21}) e_{S12,\mathrm{post}} + 1`, `c_{2,\mathrm{inv}} = δ_2 − η_{\mathrm{inv}}² − (e_{R2,\mathrm{proj}} + δ_2 e_{R1} + 1)/r_{1,\mathrm{lo}}`, `r_{2,\min} = c_{2,\mathrm{inv}} r_{1,\mathrm{lo}}`;
- `η_{21,\mathrm{st2}} = \tfrac{1}{2} + (√(B_{2,\max} r_{0,\mathrm{hi}}) 2^{−Q} + 1 + √(B_{2,\max}/r_{1,\mathrm{lo}}) e_{R1}) / (r_{1,\mathrm{lo}} − e_{R1})`;
- `e_{S13,\mathrm{pre}} = √(B_{3,\max} r_{0,\mathrm{hi}}) 2^{−Q} + 1`, `e_{S23,\mathrm{pre}} = √(B_{3,\max} r_{0,\mathrm{hi}}) 2^{−Q} + √(B_{3,\max} r_{1,\mathrm{hi}}) e_{μ21} + (η_{\mathrm{inv}} + e_{μ21}) e_{S13,\mathrm{pre}} + 2`, `μ_{32,\mathrm{pre}} = √(B_{3,\max}/r_{2,\min})`, `η_{32} = \tfrac{1}{2} + (e_{S23,\mathrm{pre}} + μ_{32,\mathrm{pre}} e_{R2}) / (r_{2,\min} − e_{R2})`, `q_{32,\max} = ⌊μ_{32,\mathrm{pre}} + η_{32}⌋`;
- `g_{30,\mathrm{mid}} ≤ √(B_{3,\max} r_{0,\mathrm{hi}}) + \tfrac{1}{2} q_{32,\max} r_{0,\mathrm{hi}}`, `η_{31,\mathrm{st3}} = \tfrac{1}{2} + (g_{30,\mathrm{mid}} 2^{−Q} + 1 + (√(B_{3,\max}/r_{1,\mathrm{lo}}) + q_{32,\max} η_{\mathrm{inv}}) e_{R1}) / (r_{1,\mathrm{lo}} − e_{R1})`;
- `c_{3,\min} = δ_3 − η_{32}² − ((1 + δ_3) e_{R2} + 1)/r_{2,\min}`, `H_4 = (0.75³ c_{2,\mathrm{inv}}² c_{3,\min})^{−1/8}`, `δ_{2,\mathrm{eff}} = δ_2 + (δ_2 e_{R1} + e_{R2,\mathrm{proj}})/r_{1,\mathrm{lo}}`, `δ_{3,\mathrm{eff}} = δ_3 + (1 + δ_3) e_{R2}/r_{2,\min}`:

| Quantity | Band `B0` (`Q = 25`, `r_1 ≤ 2^{31}+5000`) | Band `B1` (`Q = 23`, `r_1 ≥ 2^{31}−5000`) | Status |
| :--- | :---: | :---: | :---: |
| `e_{R1}` / `e_{R2}` | `43.67` / `987.65` | `4,096.94` / `108,979.81` | Exact upper bounds |
| `c_{2,\mathrm{inv}}` / `r_{2,\min}` | `≥ 0.076621` / `≥ 6,086,057` | `≥ 0.076619` / `≥ 164,540,277` | `R_2 ≥ 6.085×10^6 > 0` |
| `η_{21,\mathrm{st2}}` / `η_{31,\mathrm{st3}}` | `0.500024` / `0.500132` | `0.500017` / `0.500090` | **Both `< η_{\mathrm{inv}} = 0.5015`** |
| `|μ_{32,\mathrm{pre}}|` / `q_{32,\max}` / `η_{32}` | `130.21` / `130` / `0.523352` | `25.05` / `25` / `0.518216` | Zero clamping |
| `c_{3,\min}` / `H_4` | `≥ 0.007144` / `≤ 3.9267` | `≥ 0.011853` / `≤ 3.6859` | **`H_4 ≤ 3.927 ≪ 1,024`** |
| `δ_{2,\mathrm{eff}}` / `δ_{3,\mathrm{eff}}` | `0.3281257` / `0.2814579` | `0.3281275` / `0.2820986` | Worst: `0.328128` / `0.282099` |
| Peak `int64` (`g30_mid * mu10`) | `3.411 × 10^{18}` (**`2.70×`** headroom) | `3.956 × 10^{18}` (**`2.33×`** headroom) | Zero `int64` overflow |
| Peak `int32` (`B[3]` after `q31`) | `7.227 × 10^7` (**`29.7×`** headroom) | `1.451 × 10^7` (**`148.0×`** headroom) | Zero `int32` overflow |

**Unreachability of `ST3_RET`:** For `d ≥ 10,322`, `s_th = ⌊√d⌋ ≥ 101` satisfies `s_th ≥ (101/102)√d`, so `TH = 1024² s_th > 1.038 × 10^6 √d`. If `ST3_RET` occurred, `R_0 ≤ 3.9267² √d = 15.42 √d < TH`, contradicting `R_0 > TH`. Thus every `k = 4` execution exits via `ST1_EARLY`, `ST2_EARLY`, or `ST3_BREAK_EARLY` (and `ST3_RET` still returns `B[0]` with `‖B[0]‖₂ ≤ 3.93 d^{1/4} ≪ 1024 d^{1/4}`).

---

## 6. Exact Worst-Case Work Bound (`5,580 ≤ W = 5,620` Steps)

### 6.1 Independent Monotonicity & Exact Swap Ceilings (`s_{1,\mathrm{big}} ≤ 5`, `s_2 ≤ 12`, `s_3 ≤ 18`)
Each of `d_1 = r_0`, `d_2 = r_0 r_1`, `d_3 = r_0 r_1 r_2` is monotonically non-increasing across both bands (with global worst-case `c_{2,\min} = 0.076619`, `δ_{2,\mathrm{eff}} ≤ 0.328128`, `δ_{3,\mathrm{eff}} ≤ 0.282099`):
1. **State-1 swaps:** `R_{\max,4} / 3^6 = 94,263,962 < 105,906,176 = TH_{\min} ⇒` **`x_{s1b} ≤ 5`**. Because `2|g_{10}| ≤ R_0` holds before every `ST1_SWAP`, every small swap (`R_0/3 < n_1 < R_0`) forces `|q'| ∈ {0, 1}` and `n_1'' ≥ R_0' > TH` on the next iteration, which must execute `ST1_DONE`; hence **`x_{s1s} ≤ x_{d1}`**.
2. **`d_2`-decreasing events (`x_{s2} + x_{\mathrm{brk}} + e_{3b}`):** Whenever `d_2 ≤ \tfrac{3}{4} TH²`, the next State-1 pass must exit early. Since `(R_{\max,4}² / (\tfrac{3}{4} r_{0,\min}²)) · δ_{2,\mathrm{eff}}^{12} = 561,361.5 · 1.5578 × 10^{−6} = 0.8745 < 1`, at most **11** `d_2`-drops can precede `ST1_DONE` (`≤ 11` on `ST2_EARLY`), and at most **12** `d_2`-drops can occur in total.
3. **`d_3`-decreasing events (`x_{\mathrm{stay}} + x_{\mathrm{brk}} + e_{3b}`):** Whenever `d_3 ≤ 0.75² c_{2,\min} TH³`, no subsequent `ST2_PASS` can occur; moreover `ST3_STAY` requires `R3_proj2 ≥ (21 R_1) >> 6`, guaranteeing `d_3' ≥ 0.75² c_{2,\min} R_0³ > 0.75² c_{2,\min} TH³`, so `ST3_STAY` can never produce `d_3' ≤ 0.75² c_{2,\min} TH³`. Since `(R_{\max,4}³ / (0.75² c_{2,\min} r_{0,\min}³)) · δ_{3,\mathrm{eff}}^{18} = 6.3386 × 10^9 · 1.2801 × 10^{−10} = 0.8114 < 1`, at most **18** `d_3`-drops can occur in total.

### 6.2 Exact 3-Sink Kirchhoff Worst-Case Step Ceiling
Using worst-case literal per-transition costs (`P_0 ≤ 161`, `ST1_SWAP = 44`, `ST1_DONE ≤ 40` [Band `B0`], `ST1_EARLY = 27`, `ST2_EARLY = 70`, `ST2_SWAP = 92`, `ST2_PASS = 94`, `ST3_STAY = 154`, `ST3_BREAK = 176`, `ST3_BREAK_EARLY = 176`), maximizing over all integer `(x_{\mathrm{brk}}, x_{s2}, x_{\mathrm{stay}})` satisfying flow conservation (`x_{d1} = 1 + x_{s2} + x_{\mathrm{brk}} − e_1`, `x_{p2} = x_{\mathrm{brk}} + e_{3b}`, `x_{s1b} ≤ 5`, `x_{s1s} ≤ x_{d1}`, `x_{s2} + x_{\mathrm{brk}} + e_{3b} ≤ 11` on `ST2_EARLY` / `12` otherwise, `x_{\mathrm{stay}} + x_{\mathrm{brk}} + e_{3b} ≤ 18`):

| Terminal Sink | Maximizing Flow `(x_{s1b}, x_{s1s}, x_{d1}, x_{s2}, x_{p2}, x_{\mathrm{stay}}, x_{\mathrm{brk}}, e_{3b})` | Exact Worst-Case Steps |
| :--- | :---: | :---: |
| **`ST1_EARLY`** (`e_1 = 1`) | `(5, 12, 12, 0, 12, 6, 12, 0)` | **`5,580`** |
| `ST3_BREAK_EARLY` (`e_{3b} = 1`) | `(5, 12, 12, 0, 12, 6, 11, 1)` | `5,553` |
| `ST2_EARLY` (`e_2 = 1`) | `(5, 12, 12, 0, 11, 7, 11, 0)` | `5,507` |
| Lower dimensions (`k = 1, 2, 3`) | `k=1: 7`, `k=2: ≤ 20`, `k=3: ≤ 1,316` | `≤ 1,316` |

Adding a `+40`-step safety margin yields the certified worst-case work bound **`W = 5,620`** (`5,580 ≤ 5,620 ≪ 2^{48}`), exact working space **`S = 1,024` bits** (`≪ 2^{32}`), and deterministic length multiplier **`γ = 1,024 / 1`**.
