# `DetGatedL2_G4k_576`: Determinant-Gated 9-Register (`S = 576` Bits) Constant-Threshold `Q20` Exact-2D-Gauss L² Reduction

## 1. Certificate and Problem Statement

We certify the tuple
$$(n,\, W,\, S,\, \gamma) = (4,\; 16300,\; 576,\; 4096/1)$$
under the exact machine-independent cost model of `rules.md`.

For every actual dimension $k$ and precision setting $p$ with $1 \le k \le p \le 4$, and every full-rank integer basis $B_{\mathrm{in}} \in \mathbb{Z}^{k \times k}$ with $\det(B_{\mathrm{in}}) \ne 0$ and $|B_{\mathrm{in}}[r, c]| < 2^{\lceil p/4 \rceil + 16} = 131{,}072$ (so $|B_{\mathrm{in}}[r, c]| \le M := 131{,}071$, giving column squared-norm bound $R_{\max} := 4 M^2 = 68{,}718{,}428{,}164 < 2^{36}$), the deterministic algorithm `DetGatedL2_G4k_576` returns a nonzero lattice vector $v \in L = B_{\mathrm{in}}\mathbb{Z}^k$ satisfying
$$\|v\|_2 \le 4096 \cdot |\det(B_{\mathrm{in}})|^{1/k}$$
with probability $1$ ($\ge 99/100$), in at most $W = 16{,}300$ elementary word-sized integer steps (exact static 3-sink Kirchhoff worst-case ceiling $16{,}247 \le 16{,}300$ for $k = 4$, and $\le 38$ for $k \le 3$) and at most $S = 576$ bits of working space beyond the read-only input $B_{\mathrm{in}}$ (exactly $9$ signed/unsigned 64-bit registers `w0..w4`, `w5`, `t0..t2`, including the returned output vector and zero hidden temporaries). Because the guarantee holds for all $1 \le k \le p \le 4$, it also covers cutoff $2$.

### Architectural Highlights

1. **Zero-Reduction Fast Paths for $k \le 3$ and Determinant-Gated Constant Threshold $\mathrm{TH} = 2^{32}$ for $k = 4$:**
   For $k \in \{1, 2, 3\}$, either $d \cdot e_0$ (where $d = |\det(B_{\mathrm{in}})|$) or $B_{\mathrm{in}}[:, 0]$ immediately satisfies the $\gamma = 4096$ length bound in $\le 37$ steps without any basis reduction. For $k = 4$, Phase 0 computes the exact signed 73-bit determinant via 18-bit split $2 \times 2$ Laplace expansion (`121` steps), returns $d \cdot e_0$ whenever $d \le 65{,}536$, and returns $B_{\mathrm{in}}[:, 0]$ whenever $d \ge 16{,}776{,}705$. On the remaining active window $d \in [65{,}537,\, 16{,}776{,}704]$, we discard $d$ completely (zero stored bits, zero `isqrt`) and use the compile-time constant squared-norm threshold
   $$\mathrm{TH} := 2^{32} = 4{,}294{,}967{,}296 < 4096^2 \sqrt{65{,}537}.$$
   Raising the active floor from $4096^2 = 2^{24}$ to $\mathrm{TH} = 2^{32}$ ($256\times$ higher) compresses the potential ratio $R_{\max} / \mathrm{TH} < 16$ and collapses the worst-case swap ceilings to $s_{1,\mathrm{big}} \le 2$, $s_2 \le 5$, and $s_3 \le 9$.
2. **Contiguous 80-Bit-Per-Column `16 x int20` Basis Layout (`w0..w4`) with Word-Level Swaps:**
   Every active basis entry satisfies $|B[c][r]| \le 348{,}473 < 524{,}288 = 2^{19}$, fitting inside signed `int20` with zero clamping and zero Pass-2 fallback. Packing column $c \in \{0, 1, 2, 3\}$ contiguously into bits $[80c .. 80c+79]$ of `w0..w4` ($5 \times 64 = 320$ bits) yields at most one 64-bit word-boundary crossing per column (at distinct rows $r = 3 - c$) and direct word-level column swaps (`Swap01`: 15 steps, `Swap12`: 18 steps, `Swap23`: 15 steps) in strictly `{t0, t1, t2}`.
3. **Single-Word Packed Gram-Schmidt/Quotient Register `w5` + 3 Clean Scratch Registers `{t0, t1, t2}`:**
   The 9-register split `w0..w4` ($320$ bits) + `w5` ($64$ bits) + `t0, t1, t2` ($192$ bits) $= 576$ bits keeps all three scratch registers `{t0, t1, t2}` free for every dot product, fused multi-column shear, and word-level swap, while `w5` carries the exact $Q = 2^{20}$ fixed-point Gram-Schmidt state across state transitions without ever recomputing $R_2$ in Lovász-3 or recomputing $R_1$ after `Swap23`.

---

## 2. Working-Space Layout ($S = 576$ Bits Exact)

The algorithm uses read-only access to $(k, B_{\mathrm{in}})$ and **exactly 9 word-sized (64-bit) integer registers** totaling $9 \times 64 = 576$ bits. All arithmetic is standard 64-bit two's-complement integer arithmetic (with logical right shift `>>>` zero-filling top bits and arithmetic right shift `>>` sign-extending top bits). No stack, heap, hidden temporary, or carry flag is used.

| Register(s) | Bits | Role during Phase 0 (`det4`) | Role during States 1–3 (`k = 4`) | Role on Return |
|---|---:|---|---|---|
| `w0, w1, w2, w3, w4` | 320 | `acc_hi`, `acc_lo`, `m`, `n`, `tmp` | Packed basis $B[0..3][0..3]$ (`16 x int20`, bit offset `80*c + 20*r`) | Unused / intact |
| `w5` | 64 | Scratch (`det_val` / `d`) | Packed GS/quotient state (all bitfields strictly $\le 64$ bits; Table 2.2) | Output entry $v[r_{\mathrm{cross}}]$ |
| `t0, t1, t2` | 192 | Scratch (`m_hi`, `m_lo`, `p`) | 3 scratch registers (liveness verified per instruction) | Remaining 3 output entries |
| **Total** | **576** | **$\le 576$ bits** | **$= 576$ bits exact** | **$= 256 \le 576$ bits** |

### Table 2.1: Exact Bit Layout of `w0..w4` (`16 x int20`, `pos = 80*c + 20*r`)

Every column $c \in \{0, 1, 2, 3\}$ occupies bits $[80c .. 80c+79]$ (`wi = pos // 64`, `off = pos % 64`). Exactly four entries cross a 64-bit boundary, at **distinct rows $r = 3 - c$**:
- `(c=0, r=3)`: `pos=60`, `w0[60..63]` ($4$ low bits) $|$ `w1[0..15]` ($16$ high bits)
- `(c=1, r=2)`: `pos=120`, `w1[56..63]` ($8$ low bits) $|$ `w2[0..11]` ($12$ high bits)
- `(c=2, r=1)`: `pos=180`, `w2[52..63]` ($12$ low bits) $|$ `w3[0..7]` ($8$ high bits)
- `(c=3, r=0)`: `pos=240`, `w3[48..63]` ($16$ low bits) $|$ `w4[0..3]` ($4$ high bits)

All other 12 entries lie wholly within a single 64-bit word (`off + 20 <= 64`). Notice `(c=3, r=3)` has `pos=300`, `wi=4`, `off=44`, so `off + 20 = 64` (1-step arithmetic shift right `w4 >> 44`). Because the four crossing entries sit in distinct rows, for any $c_1 \ne c_2$ and any row $r \in \{0, 1, 2, 3\}$, **at most one** of $(c_1, r)$ and $(c_2, r)$ crosses a word boundary.

### Table 2.2: Complete Bit-Field Layouts of `w5` (and Packed `t0` in Steps 3.3 / 3.5)

Every live bit-packing across the entire algorithm fits strictly within 64 bits:

| Phase / Point | Register | Bit-Field Layout (LSB $\to$ MSB) | Total Bits |
|---|---|---|---:|
| State 1 | `w5` | `[0..35] R0:36u` | 36 |
| `ST1_DONE` $\to$ State 2 entry | `w5` | `[0..21] R1_hi22:22u \| [22..42] mu10:21s` | 43 |
| State 2 `FusedShear2` | `w5` | `[0..21] R1_hi22:22u \| [22..42] mu10:21s \| [43..49] q21:7s \| [50..56] q20:7s` | 57 |
| `ST2_PASS` $\to$ State 3 entry | `w5` | `[0..21] R1_hi22:22u \| [22..42] mu10:21s \| [43..63] mu20:21s` | 64 |
| State 3.1 (mid, computing $R_2$) | `w5` | `[0..20] mu21:21s \| [22..42] mu10:21s \| [43..63] mu20:21s` | 63 |
| State 3.2 (pre `g30`) | `w5` | `[0..20] mu21:21s \| [21..41] c0:21s \| [42..63] R2_hi22:22u` | 64 |
| State 3.2 (post `g30`) | `w5` | `[0..20] mu21:21s \| [21..41] term0_hi17:21s \| [42..63] R2_hi22:22u` | 64 |
| State 3.3 (computing `q31`) | `w5` | `[0..20] R2_hi21:21u \| [21..27] q32:7s \| [28..42] qm21:15s \| [43..63] mu10:21s` | 64 |
| State 3.3 & 3.5 (`R1_est` temp) | `t0` | `[0..37] S1_3:38s \| [38..62] mu10_term_hi10:25u` (bit 63 $= 0$) | 63 |
| State 3.3 `FusedShear3` | `w5` | `[0..20] R2_hi21:21u \| [21..41] mu10:21s \| [42..48] q32:7s \| [49..55] q31:7s \| [56..62] q30:7s` | 63 |
| State 3.5 (Lovász-3) | `w5` | `[0..20] R2_hi21:21u \| [21..41] mu10:21s \| [42..63] n3_hi15 (then R3_proj1_hi15):22u` | 64 |

---

## 3. Elementary Subroutines and Exact Static Step Counts

Under `rules.md`, every word-sized arithmetic, bitwise, shift, comparison, branch, jump, load, or return instruction costs **1 step**. We charge every branch and back-edge jump explicitly and never assume conditional-move (`cmov`) instructions.

### 3.1 Field Extraction, Packing, and `RDiv`

- **`ExtS(reg, lo, width)`** (signed extraction of bits `[lo..lo+width-1]`):
  - If `lo + width == 64`: `dst = reg >> lo` (**1 step**).
  - Otherwise: `dst = reg << (64 - lo - width); dst = dst >> (64 - width)` (**2 steps**).
- **`ExtU(reg, lo, width)`** (unsigned extraction of bits `[lo..lo+width-1]`):
  - If `lo == 0`: `dst = reg & ((1<<width)-1)` (**1 step**).
  - If `lo + width == 64`: `dst = reg >>> lo` (**1 step**).
  - Otherwise: `dst = reg >>> lo; dst = dst & ((1<<width)-1)` (**2 steps**).
- **`Unpack20(c, r) -> dst` (with 1 temp `tmp` when crossing):**
  - Non-crossing (`off + 20 <= 64`): if `off == 44` (`(3, 3)`), `dst = w[wi] >> 44` (**1 step**); else `dst = (w[wi] << (44 - off)) >> 44` (**2 steps**). Uses **0** extra temps.
  - Crossing (`lo_b = 64 - off`, `hi_b = 20 - lo_b`):
    `tmp = w[wi] >>> off` (logical unsigned shift right; top bits zero-filled, **1 step**);
    `dst = w[wi+1] << (64 - hi_b); dst = dst >> (64 - hi_b)` (**2 steps**);
    `dst = dst << lo_b; dst = dst | tmp` (**2 steps**). Total = **5 steps**, using `{dst, tmp}`.
- **`Pack20(c, r, val)` (with `val` in `src`, 1 temp `tmp` if non-crossing, 2 temps `{t1, t2}` if crossing):**
  - Non-crossing: `tmp = src & 0xFFFFF; tmp = tmp << off; w[wi] = w[wi] & ~(0xFFFFF << off); w[wi] = w[wi] | tmp` (**4 steps**; even for `off == 0` we conservatively charge 4).
  - Crossing (`lo_b = 64 - off`, `hi_b = 20 - lo_b`, `lo_m = (1<<lo_b)-1`, `hi_m = (1<<hi_b)-1`):
    `t1 = src & 0xFFFFF; t2 = t1 << off; w[wi] = w[wi] & ~(lo_m << off); w[wi] = w[wi] | t2; t1 = t1 >>> lo_b; w[wi+1] = w[wi+1] & ~hi_m; w[wi+1] = w[wi+1] | t1` (7 steps; we conservatively charge **8 steps**). Note that `t1 << off` shifts out all bits above `lo_b - 1` because `off + lo_b = 64`.
- **`RDiv(a, d) -> q`** (exact nearest-integer rounding for $d > 0$ using 1 temp `tmp`):
  ```text
  tmp = d >> 1             # 1 step
  if a < 0:                # 2 steps (cmp, br)
      tmp = -tmp           # 1 step (worst-case branch taken)
  a = a + tmp              # 1 step
  q = trunc_div(a, d)      # 1 step
  ```
  Worst-case cost = **6 steps** (`a < 0`). Because $d > 0$, writing $a = q_0 d + r$ with $0 \le r < d$ (and symmetrically for $a < 0$), $|a/d - \mathrm{RDiv}(a, d)| \le 1/2$ holds identically.

### 3.2 Vector Norms, Dot Products, Swaps, and Fused Shears

- **`DotDiag(c) -> acc` (strictly 2 registers `{acc, tmp}`!):**
  Process the unique crossing row $r_{\mathrm{cross}} = 3 - c$ **first**, while `acc` is not yet live: unpack $B[c][r_{\mathrm{cross}}]$ into `acc` using `tmp` (5 steps), set `acc = acc * acc` (1 step). Then for the 3 remaining non-crossing rows $r \ne r_{\mathrm{cross}}$, unpack $B[c][r]$ directly into `tmp` (1–2 steps, zero extra scratch), `tmp = tmp * tmp` (1 step), `acc = acc + tmp` (1 step).
  - Exact costs: `DotDiag(0) = 18`, `DotDiag(1) = 18`, `DotDiag(2) = 18`, `DotDiag(3) = 17` (since `(3,3)` has `off=44`, 1 step).
  - **Crucial liveness property:** `DotDiag` touches **only 2 scratch registers** (`{t1, t2}` or `{t0, t2}`), preserving a third live scratch register (`t0` or `t1`) AND `w5` completely intact.
- **`DotCross(c1, c2) -> t0` and `DotCrossAdd(c1, c2, t0) -> t0` (strictly `{t0, t1, t2}`, `w5` intact):**
  For each row $r = 0, 1, 2, 3$: because $c_1 \ne c_2$, at most one of $(c_1, r)$ and $(c_2, r)$ crosses a word boundary. Unpack the crossing entry (if any) **first** into `t1` using `t2` as scratch (5 steps), then unpack the non-crossing entry into `t2` (1–2 steps, no extra scratch); on row 0 of `DotCross` compute `t0 = t1 * t2` directly (1 step, zero `mov`), and on rows 1–3 of `DotCross` and all 4 rows of `DotCrossAdd` compute `t1 = t1 * t2; t0 = t0 + t1` (2 steps).
  - Exact costs: `DotCross(1,0) = DotCross(2,0) = DotCross(2,1) = 29`; `DotCross(3,0) = DotCross(3,1) = DotCross(3,2) = 28`. `DotCrossAdd(2,1) = DotCrossAdd(2,0) = 30`; `DotCrossAdd(3,1) = DotCrossAdd(3,2) = DotCrossAdd(3,0) = 29`.
- **`Swap01_Word`, `Swap12_Word`, `Swap23_Word` (strictly `{t0, t1, t2}`, `w5` intact):**
  Direct 80-bit column swaps on `w0..w4`:
  - `Swap01_Word` (**15 steps**):
    `t0 = w0; t1 = w1 & 0xFFFF; t2 = w1 >>> 16; w0 = w2 & 0xFFFF; w0 = w0 << 48; w0 = w0 | t2; t2 = w2 >>> 16; t2 = t2 & 0xFFFF; w1 = t0 << 16; w1 = w1 | t2; t0 = t0 >>> 48; t1 = t1 << 16; t0 = t0 | t1; w2 = w2 & ~0xFFFFFFFF; w2 = w2 | t0`.
  - `Swap12_Word` (**18 steps**):
    `t0 = w1 >>> 16; t1 = w2 & 0xFFFFFFFF; t2 = w2 >>> 32; w1 = w1 & 0xFFFF; t2 = t2 << 16; w1 = w1 | t2; t2 = w3 & 0xFFFF; t2 = t2 << 48; w1 = w1 | t2; t2 = w3 >>> 16; t2 = t2 & 0xFFFFFFFF; w2 = t0 << 32; w2 = w2 | t2; t0 = t0 >>> 32; t1 = t1 << 16; t0 = t0 | t1; w3 = w3 & ~0xFFFFFFFFFFFF; w3 = w3 | t0`.
  - `Swap23_Word` (**15 steps**):
    `t0 = w2 >>> 32; t1 = w3 & 0xFFFFFFFFFFFF; t2 = w3 >>> 48; w2 = w2 & 0xFFFFFFFF; t2 = t2 << 32; w2 = w2 | t2; t2 = w4 & 0xFFFF; t2 = t2 << 48; w2 = w2 | t2; t2 = w4 >>> 16; w3 = t0 << 48; w3 = w3 | t2; t0 = t0 >>> 16; t1 = t1 << 16; w4 = t0 | t1`.
- **`Shear1(q)`** (`t0 = q` live, `w5` intact, strictly `{t1, t2}` free):
  For $r \in \{0, 1\}$ (neither crosses): `t1 = Unpack20(1, r); t2 = Unpack20(0, r); t2 = t0 * t2; t1 = t1 - t2; Pack20(1, r, t1)`. For $r = 2$ (`(1,2)` crosses): unpack `(1,2)` first into `t1` using `t2`, unpack `(0,2)` into `t2`, `t2 = t0 * t2; t1 = t1 - t2; Pack20(1, 2, t1)` (using `t2` in-place via `t1 &= 0xFFFFF; t2 = t1 << 56; ...; t1 >>>= 8; ...`, charged 8). For $r = 3$ (`(0,3)` crosses): unpack `(0,3)` first into `t2` using `t1`, `t2 = t0 * t2`, unpack `(1,3)` into `t1`, `t1 = t1 - t2; Pack20(1, 3, t1)`.
  Exact cost: $4$ unpacks of col 1 ($11$) + $4$ unpacks of col 0 ($11$) + $4 \times 2$ arith ($8$) + $4$ packs of col 1 ($3 \times 4 + 8 = 20$) = **50 steps**.
- **`FusedShear2()`** (`w5` holds `q21:7s@[43..49]`, `q20:7s@[50..56]`; `t0 = acc`, `{t1, t2}` free):
  For $r = 0..3$: `t0 = Unpack20(2, r)` (using `{t1, t2}`); `t1 = Unpack20(1, r)` (using `t2`); `t2 = ExtS(w5, 43, 7)` (2); `t1 = t1 * t2; t0 = t0 - t1`; `t1 = Unpack20(0, r)` (using `t2`); `t2 = ExtS(w5, 50, 7)` (2); `t1 = t1 * t2; t0 = t0 - t1`; `Pack20(2, r, t0)` (using `{t1, t2}`).
  Exact cost: $11 + 11 + 11 + 4 \times 8 + 20 =$ **85 steps**.
- **`FusedShear3()`** (`w5` holds `q32:7s@[42..48]`, `q31:7s@[49..55]`, `q30:7s@[56..62]`; `t0 = acc`, `{t1, t2}` free):
  For $r = 0..3$: `t0 = Unpack20(3, r)`; for $(c, \mathrm{lo}) \in \{(2, 42), (1, 49), (0, 56)\}$: `t1 = Unpack20(c, r); t2 = ExtS(w5, lo, 7); t1 = t1 * t2; t0 = t0 - t1`; `Pack20(3, r, t0)`.
  Exact cost: $10 + 11 + 11 + 11 + 4 \times 12 + 20 =$ **111 steps**.
- **`ReturnCol(c)`** (`w0..w4` intact, `{w5, t0, t1, t2}` hold output vector):
  Unpack the crossing entry $r_{\mathrm{cross}} = 3 - c$ first into `w5` using `t0` (5 steps), then unpack the 3 non-crossing entries directly into `t0, t1, t2` (1–2 steps each, zero extra scratch), then return the 4-tuple from `{w5, t0, t1, t2}` (1 step).
  Exact costs: `ReturnCol(0) = ReturnCol(1) = ReturnCol(2) = 12` steps; `ReturnCol(3) = 11` steps.

---

## 4. Complete Algorithm Specification (`DetGatedL2_G4k_576`)

Constants: `Q = 20` ($2^{20} = 1{,}048{,}576$), `TH = 1 << 32` ($4{,}294{,}967{,}296$), `M18 = (1<<18)-1`, `M21 = (1<<21)-1`, `M22 = (1<<22)-1`, `M38 = (1<<38)-1`, `M42 = (1<<42)-1`, `M43 = (1<<43)-1`.

```text
ALGORITHM DetGatedL2_G4k_576(k, B_in):
  # ==================== DISPATCH (6 steps to k = 4: 3 x (cmp, br)) ====================
  if k == 1: return (B_in[0, 0])                                        # <= 4 steps
  if k == 2:                                                            # <= 19 steps
      d = abs(B_in[0,0]*B_in[1,1] - B_in[1,0]*B_in[0,1])
      if d <= 185362: return (d, 0)
      return (B_in[0,0], B_in[1,0])
  if k == 3:                                                            # <= 38 steps
      m0 = B_in[1,1]*B_in[2,2] - B_in[2,1]*B_in[1,2]
      m1 = B_in[1,0]*B_in[2,2] - B_in[2,0]*B_in[1,2]
      m2 = B_in[1,0]*B_in[2,1] - B_in[2,0]*B_in[1,1]
      d  = abs(B_in[0,0]*m0 - B_in[0,1]*m1 + B_in[0,2]*m2)
      if d <= 227021: return (d, 0, 0)
      return (B_in[0,0], B_in[1,0], B_in[2,0])

  # ==================== k = 4, PHASE 0: EXACT DET GATE & PACK ====================
  # 6-pair 18-bit split Laplace expansion (121 steps in w0..w4, t0..t2):
  # Pairs (a,b,c,d,sgn) in [(0,1,2,3,+1),(0,2,1,3,-1),(0,3,1,2,+1),
  #                         (1,2,0,3,+1),(1,3,0,2,-1),(2,3,0,1,+1)]
  # Pair 0 (18 steps): m = B_in[0,0]*B_in[1,1] - B_in[1,0]*B_in[0,1]
  #                    n = B_in[2,2]*B_in[3,3] - B_in[3,2]*B_in[2,3]
  #                    acc_lo = (m & M18) * n; acc_hi = (m >> 18) * n
  # Pairs 1..5 (20 steps each): acc_lo += sgn*(m & M18)*n; acc_hi += sgn*(m >> 18)*n
  # Carry (3 steps): hi_tot = acc_hi + (acc_lo >> 18); rem18 = acc_lo & M18
  if hi_tot >= 64 or hi_tot <= -65:                                     # 4 steps
      return (B_in[0,0], B_in[1,0], B_in[2,0], B_in[3,0])               # 5 steps
  det_val = (hi_tot << 18) + rem18                                      # 2 steps
  if det_val < 0: det_val = -det_val                                    # 3 steps (d := det_val in-place)
  if d <= 65536: return (d, 0, 0, 0)                                    # 2 (+5) steps
  if d >= 16776705: return (B_in[0,0], B_in[1,0], B_in[2,0], B_in[3,0]) # 2 (+5) steps

  # Active window d in [65537, 16776704]; discard d; pack B_in into w0..w4:
  w0 = 0; w1 = 0; w2 = 0; w3 = 0; w4 = 0                                # 5 steps
  for c = 0..3, r = 0..3: Pack20(c, r, B_in[r, c])                      # 16 loads + 80 pack = 96 steps
  w5 = DotDiag(0)                                                       # 18 steps (R0 -> w5)
  if w5 <= TH: return ReturnCol(0)                                      # 2 (+12) steps
  t0 = DotDiag(1)                                                       # 18 steps (n1 -> t0)
  if t0 <= TH: return ReturnCol(1)                                      # 2 (+12) steps
  # Enter State 1 with w5 = R0 (exact uint36). Phase 0 total = 281 steps.

  # ==================== STATE 1: EXACT 2D GAUSS ON (B[0], B[1]) ====================
  # Entry invariant: w5 = R0 (exact uint36); {t0, t1, t2} free.
STATE_1:
  t0 = DotCross(1, 0)                                                   # 29 steps (g10)
  t0 = RDiv(t0, w5)                                                     # 6 steps (q)
  if t0 != 0:                                                           # 2 steps
      Shear1(t0)                                                        # 50 steps (B[1] -= q*B[0])
      t0 = DotDiag(1)                                                   # 18 steps (n1)
      if t0 <= TH: return ReturnCol(1)                                  # 2 (+12) steps [ST1_EARLY: 119]
      # (+1 step jmp skipping else block)
  else:
      t0 = DotDiag(1)                                                   # 18 steps
  if t0 < w5:                                                           # 2 steps
      w5 = t0                                                           # 1 step (new R0)
      Swap01_Word()                                                     # 15 steps
      goto STATE_1                                                      # 1 step [ST1_SWAP: 127]
  # Gauss done: compute mu10_Q20 (int21) and R1_hi22 = R1 >> 14 (uint22) -> w5
  t0 = DotCross(1, 0)                                                   # 29 steps (g10_post)
  t2 = trunc_div(t0 << 20, w5)                                          # 2 steps (mu10_Q20)
  t1 = -((t0 * t2) >> 20)                                               # 3 steps (-term10)
  w5 = (t2 & M21) << 22                                                 # 2 steps (R0 dead; park mu10)
  t0 = DotDiag(1)                                                       # 18 steps (n1; {t0,t2}, t1 live)
  t0 = (t0 + t1) >>> 14                                                 # 2 steps (R1_hi22)
  w5 = w5 | t0                                                          # 1 step ([0..21]R1_hi22|[22..42]mu10)
  # Fall through to STATE_2 [ST1_DONE: 167]

  # ==================== STATE 2: FUSED SIZE-REDUCE B[2] & LOVASZ-2 (39/128) ====================
  # Entry invariant: w5 = [0..21] R1_hi22:22u | [22..42] mu10:21s; {t0, t1, t2} free.
STATE_2:
  # 2.1: S1_2 = g21 - ((g20 * mu10) >> 20); q21 = RDiv(S1_2 >> 14, R1_hi22)
  t0 = DotCross(2, 0)                                                   # 29 steps (g20)
  t1 = ExtS(w5, 22, 21)                                                 # 2 steps (mu10)
  t0 = -((t0 * t1) >> 20)                                               # 3 steps
  t0 = DotCrossAdd(2, 1, t0)                                            # 30 steps (S1_2)
  t1 = ExtU(w5, 0, 22)                                                  # 1 step (R1_hi22)
  t0 = t0 >> 14                                                         # 1 step
  t0 = RDiv(t0, t1)                                                     # 6 steps (q21)
  t1 = (t0 & 0x7F) << 43; w5 = (w5 & M43) | t1                          # 4 steps (park q21@[43..49])
  # 2.2: g20_mid = g20 - q21*g10; q20 = RDiv(g20_mid, R0); FusedShear2
  if t0 != 0:                                                           # 2 steps
      t0 = DotCross(1, 0)                                               # 29 steps (g10)
      t1 = ExtS(w5, 43, 7)                                              # 2 steps (q21)
      t0 = -(t1 * t0)                                                   # 2 steps
      t0 = DotCrossAdd(2, 0, t0)                                        # 30 steps (g20_mid; +1 jmp over else)
  else:
      t0 = DotCross(2, 0)                                               # 29 steps
  t1 = DotDiag(0)                                                       # 18 steps (R0; {t1,t2}, t0 live)
  t0 = RDiv(t0, t1)                                                     # 6 steps (q20)
  w5 = w5 | ((t0 & 0x7F) << 50)                                         # 3 steps (park q20@[50..56])
  if (w5 >>> 43) != 0:                                                  # 3 steps (bits 57..63 are 0)
      FusedShear2()                                                     # 85 steps
  # 2.3: Early exit on n2 <= TH
  t0 = DotDiag(2)                                                       # 18 steps (n2)
  if t0 <= TH: return ReturnCol(2)                                      # 2 (+12) steps [ST2_EARLY: 289]
  # 2.4: Lovasz-2 test (R2_proj >> 14) < (39 * R1_hi22) >> 7; park mu20@[43..63]
  t0 = DotCross(2, 0)                                                   # 29 steps (g20p)
  t1 = DotDiag(0)                                                       # 18 steps (R0; {t1,t2}, t0 live)
  t2 = trunc_div(t0 << 20, t1)                                          # 2 steps (mu20_Q20)
  t0 = -((t0 * t2) >> 20)                                               # 3 steps (-term20)
  w5 = (w5 & M43) | ((t2 & M21) << 43)                                  # 4 steps (park mu20@[43..63])
  t1 = DotDiag(2)                                                       # 18 steps (n2; {t1,t2}, t0 live)
  t0 = (t1 + t0) >> 14                                                  # 2 steps (R2_proj >> 14)
  t1 = ExtU(w5, 0, 22)                                                  # 1 step (R1_hi22)
  t1 = (t1 * 39) >> 7                                                   # 2 steps (lov2_hi)
  if t0 < t1:                                                           # 2 steps
      Swap12_Word()                                                     # 18 steps
      w5 = DotDiag(0)                                                   # 18 steps (R0 -> w5)
      goto STATE_1                                                      # 1 step [ST2_SWAP: 395]
  # Fall through to STATE_3 [ST2_PASS: 358]

  # ==================== STATE 3: FUSED SIZE-REDUCE B[3] & LOVASZ-3 (17/64) ====================
  # Entry invariant: w5 = [0..21] R1_hi22:22u | [22..42] mu10:21s | [43..63] mu20:21s.
STATE_3:
  # 3.1: mu21_Q20, exact R2 -> R2_hi22 (uint22), dual coeff c0 = mu20 - ((mu10*mu21)>>20)
  t0 = DotCross(2, 0)                                                   # 29 steps (g20p)
  t1 = ExtS(w5, 22, 21)                                                 # 2 steps (mu10)
  t0 = -((t0 * t1) >> 20)                                               # 3 steps
  t0 = DotCrossAdd(2, 1, t0)                                            # 30 steps (S1_2_post)
  t1 = ExtU(w5, 0, 22)                                                  # 1 step (R1_hi22)
  t2 = trunc_div(t0 << 6, t1)                                           # 2 steps (mu21_Q20)
  t0 = -((t0 * t2) >> 20)                                               # 3 steps (-term21)
  w5 = (w5 & ~M22) | (t2 & M21)                                         # 3 steps (replace R1_hi22 w/ mu21)
  t1 = DotDiag(0)                                                       # 18 steps (R0; {t1,t2}, t0 live)
  t2 = ExtS(w5, 43, 21)                                                 # 1 step (mu20 = w5 >> 43)
  t2 = (t2 * t2) >> 20                                                  # 2 steps
  t1 = (t1 * t2) >> 20                                                  # 2 steps (term20)
  t0 = t0 - t1                                                          # 1 step (-term21 - term20)
  t1 = DotDiag(2)                                                       # 18 steps (n2; {t1,t2}, t0 live)
  t0 = ((t1 + t0) >>> 14) << 42                                         # 3 steps (R2_hi22 << 42)
  t1 = ExtS(w5, 22, 21); t2 = ExtS(w5, 0, 21)                           # 4 steps (mu10, mu21)
  t1 = (t1 * t2) >> 20                                                  # 2 steps
  t2 = ExtS(w5, 43, 21)                                                 # 1 step (mu20)
  t1 = ((t2 - t1) & M21) << 21                                          # 3 steps (c0 << 21)
  w5 = (w5 & M21) | t1 | t0                                             # 3 steps ([0..20]mu21|[21..41]c0|[42..63]R2_hi22)

  # 3.2: S2_3 via dual b2* = B[2] - mu21*B[1] - c0*B[0]; q32 = RDiv(S2_3 >> 14, R2_hi22)
  t0 = DotCross(3, 0)                                                   # 28 steps (g30)
  t1 = ExtS(w5, 21, 21)                                                 # 2 steps (c0)
  t0 = (-((t0 * t1) >> 20)) >> 17                                       # 4 steps (term0_hi17: int21)
  w5 = (w5 & ~(M21 << 21)) | ((t0 & M21) << 21)                         # 4 steps (overwrite c0)
  t0 = DotCross(3, 1)                                                   # 28 steps (g31)
  t1 = ExtS(w5, 0, 21)                                                  # 2 steps (mu21)
  t0 = -((t0 * t1) >> 20)                                               # 3 steps
  t1 = ExtS(w5, 21, 21)                                                 # 2 steps (term0_hi17)
  t0 = t0 + (t1 << 17)                                                  # 2 steps
  t0 = DotCrossAdd(3, 2, t0)                                            # 29 steps (S2_3)
  t1 = ExtU(w5, 42, 22)                                                 # 1 step (R2_hi22 = w5 >>> 42)
  t0 = t0 >> 14                                                         # 1 step
  t0 = RDiv(t0, t1)                                                     # 6 steps (q32: int7)
  # Precompute qm21_Q10 = (q32 * mu21) >> 10 (int15) and drop R2_hi22 -> R2_hi21 = w5 >>> 43:
  t1 = ExtS(w5, 0, 21)                                                  # 2 steps (mu21)
  t1 = ((t0 * t1) >> 10) & 0x7FFF                                       # 3 steps (qm21)
  t1 = t1 << 28                                                         # 1 step
  t0 = (t0 & 0x7F) << 21                                                # 2 steps
  w5 = (w5 >>> 43) | t0 | t1                                            # 3 steps ([0..20]R2_hi21|[21..27]q32|[28..42]qm21)

  # 3.3: Restore mu10@[43..63]; compute q31 (Q10), q30 (Q12); FusedShear3
  t0 = DotCross(1, 0)                                                   # 29 steps (g10)
  t1 = DotDiag(0)                                                       # 18 steps (R0; {t1,t2}, t0 live)
  t0 = trunc_div(t0 << 20, t1)                                          # 2 steps (mu10_Q20)
  w5 = w5 | ((t0 & M21) << 43)                                          # 3 steps (w5 full 64 bits)
  t0 = DotCross(3, 0)                                                   # 28 steps (g30)
  t1 = ExtS(w5, 43, 21)                                                 # 1 step (mu10 = w5 >> 43)
  t0 = -((t0 * t1) >> 20)                                               # 3 steps
  t0 = DotCrossAdd(3, 1, t0)                                            # 29 steps (S1_3_pre: int38)
  t1 = DotDiag(0)                                                       # 18 steps (R0; {t1,t2}, t0 live)
  t2 = ExtS(w5, 43, 21)                                                 # 1 step (mu10)
  t2 = (t2 * t2) >> 20                                                  # 2 steps
  t1 = ((t1 * t2) >> 20) >>> 10                                         # 3 steps (mu10_term_hi10: uint25)
  t0 = (t0 & M38) | (t1 << 38)                                          # 3 steps (pack into t0; bit 63 = 0)
  t1 = DotDiag(1)                                                       # 18 steps (n1; {t1,t2}, t0 live)
  t2 = t0 >>> 38                                                        # 1 step (charged 2)
  t1 = t1 - (t2 << 10)                                                  # 2 steps (R1_est)
  t0 = ExtS(t0, 0, 38)                                                  # 2 steps (S1_3_pre)
  t0 = trunc_div(t0 << 10, t1)                                          # 2 steps (mu31_pre_Q10)
  t2 = ExtS(w5, 28, 15)                                                 # 2 steps (qm21_Q10)
  t0 = t0 - t2                                                          # 1 step (mu31_mid_Q10)
  t0 = RDiv(t0, 1024)                                                   # 6 steps (q31: int7)
  # Repack w5 = [0..20]R2_hi21 | [21..41]mu10 | [42..48]q32 | [49..55]q31 (12 steps; charged 13):
  t1 = ((w5 >> 43) & M21) << 21
  t2 = (ExtS(w5, 21, 7) & 0x7F) << 42
  t0 = (t0 & 0x7F) << 49
  w5 = (w5 & M21) | t1 | t2 | t0
  # Compute q30 = RDiv(((g30 - q32*g20) << 12)/R0 - q31*(mu10 >> 8), 4096):
  t1 = ExtS(w5, 42, 7)                                                  # 2 steps (q32)
  if t1 != 0:                                                           # 2 steps
      t0 = DotCross(2, 0)                                               # 29 steps (g20)
      t1 = ExtS(w5, 42, 7)                                              # 2 steps (q32)
      t0 = -(t1 * t0)                                                   # 2 steps
      t0 = DotCrossAdd(3, 0, t0)                                        # 29 steps (g30 - q32*g20; +1 jmp over else)
  else:
      t0 = DotCross(3, 0)                                               # 28 steps
  t1 = DotDiag(0)                                                       # 18 steps (R0; {t1,t2}, t0 live)
  t0 = trunc_div(t0 << 12, t1)                                          # 2 steps (mu30_m1_Q12)
  t1 = ExtS(w5, 49, 7); t2 = ExtS(w5, 21, 21)                           # 4 steps (q31, mu10)
  t0 = t0 - t1 * (t2 >> 8)                                              # 3 steps (mu30_mid_Q12)
  t0 = RDiv(t0, 4096)                                                   # 6 steps (q30: int7)
  w5 = w5 | ((t0 & 0x7F) << 56)                                         # 3 steps (park q30@[56..62]; bit 63 = 0)
  if (w5 >>> 42) != 0:                                                  # 3 steps
      FusedShear3()                                                     # 111 steps

  # 3.4: Early exit on n3 <= TH
  t0 = DotDiag(3)                                                       # 17 steps (n3)
  if t0 <= TH: return ReturnCol(3)                                      # 2 (+11) steps [ST3_EARLY: 689]

  # 3.5: Single-DotCross(3,0) Lovasz-3 test (ZERO R2 recomputation, ZERO post-swap R1 recomputation!)
  w5 = (w5 & M42) | ((t0 >>> 15) << 42)                                 # 4 steps (park n3_hi15@[42..63])
  t0 = DotCross(3, 0)                                                   # 28 steps (g30p, computed ONCE)
  t1 = DotDiag(0)                                                       # 18 steps (R0; {t1,t2}, t0 live)
  t2 = trunc_div(t0 << 20, t1)                                          # 2 steps (mu30p)
  t1 = (t0 * t2) >> 35                                                  # 2 steps (term30_hi15)
  t2 = (w5 >>> 42) - t1                                                 # 2 steps (R3_proj1_hi15 >= 0)
  w5 = (w5 & M42) | (t2 << 42)                                          # 3 steps (update w5[42..63])
  t1 = ExtS(w5, 21, 21)                                                 # 2 steps (mu10; t0 still = g30p!)
  t0 = -((t0 * t1) >> 20)                                               # 3 steps
  t0 = DotCrossAdd(3, 1, t0)                                            # 29 steps (S1_3_post: int38)
  t1 = DotDiag(0)                                                       # 18 steps (R0; {t1,t2}, t0 live)
  t2 = ExtS(w5, 21, 21)                                                 # 2 steps (mu10)
  t2 = (t2 * t2) >> 20                                                  # 2 steps
  t1 = ((t1 * t2) >> 20) >>> 10                                         # 3 steps (mu10_term_hi10)
  t0 = (t0 & M38) | (t1 << 38)                                          # 3 steps
  t1 = DotDiag(1)                                                       # 18 steps (n1; {t1,t2}, t0 live)
  t2 = t0 >>> 38                                                        # 1 step (charged 2)
  t1 = t1 - (t2 << 10)                                                  # 2 steps (R1_est2, KEPT IN t1!)
  t0 = ExtS(t0, 0, 38)                                                  # 2 steps (S1_3_post)
  t2 = trunc_div(t0 << 20, t1)                                          # 2 steps (mu31p; t1 still = R1_est2!)
  t0 = (t0 * t2) >> 35                                                  # 2 steps (term31_hi15)
  t2 = w5 >>> 42                                                        # 1 step (R3_proj1_hi15)
  t0 = t2 - t0                                                          # 1 step (R3_proj2_hi15, signed)
  t2 = ((w5 & M21) * 17) >> 6                                           # 3 steps (lov3_hi15)
  if t0 < t2:                                                           # 2 steps
      t0 = (ExtS(w5, 21, 21) & M21) << 22                               # 4 steps (mu10@[22..42])
      w5 = (t1 >>> 14) | t0                                             # 2 steps (R1_hi22@[0..21] ready!)
      Swap23_Word()                                                     # 15 steps
      goto STATE_2                                                      # 1 step [ST3_SWAP: 856]
  return ReturnCol(0)                                                   # [ST3_RET: UNREACHABLE]
```

---

## 5. Correctness, Lattice Membership, and Length-Bound Proof

### 5.1 Nonzero Lattice Membership

- On any $d \cdot e_0$ return ($k \in \{2, 3, 4\}$), $d = |\det(B_{\mathrm{in}})| \ge 1$ because $\det(B_{\mathrm{in}}) \ne 0$, and by Cramer's rule $d \cdot e_0 = B_{\mathrm{in}} (\pm \operatorname{adj}(B_{\mathrm{in}}) e_0) \in B_{\mathrm{in}} \mathbb{Z}^k \setminus \{0\}$.
- On any $B_{\mathrm{in}}[:, 0]$ return, $B_{\mathrm{in}}[:, 0] = B_{\mathrm{in}} e_0 \in L \setminus \{0\}$ since $B_{\mathrm{in}}$ is nonsingular.
- During States 1–3 ($k = 4$), every mutation of the packed basis $B$ in `w0..w4` is either an elementary column swap (`Swap01_Word`, `Swap12_Word`, `Swap23_Word`) or an exact integer column shear (`Shear1`, `FusedShear2`, `FusedShear3`) — all unimodular right-multiplications in $\mathrm{GL}_4(\mathbb{Z})$. Because no entry overflows `int20` (proven in Section 5.4), $B$ remains an exact basis of $L$ throughout execution, so every `ReturnCol(c)` returns a nonzero vector in $L$.

### 5.2 Exact Determinant Computation and Gate Verification

- **$k = 1$:** $\|B_{\mathrm{in}}[0, 0]\|_2 = |\det(B_{\mathrm{in}})| \le 4096 \cdot |\det(B_{\mathrm{in}})|$.
- **$k = 2$:** $|B_{\mathrm{in}}[r, c]| \le M = 131{,}071$, so $|\det(B_{\mathrm{in}})| \le 2 M^2 = 34{,}359{,}214{,}082 < 2^{36} \ll 2^{63}$. If $d \le 185{,}362$, then $d \le 4096\sqrt{d}$ (since $185{,}362 \le 4096^2 = 16{,}777{,}216$). If $d \ge 185{,}363$, then $\|B_{\mathrm{in}}[:, 0]\|_2^2 \le 2 M^2 = 34{,}359{,}214{,}082 < 4096^2 \cdot 185{,}363 = 3{,}109{,}875{,}240{,}960$.
- **$k = 3$:** Each $2 \times 2$ minor satisfies $|m_i| \le 2 M^2$, so $|B_{\mathrm{in}}[0, i] m_i| \le 2 M^3 = 4.504 \times 10^{15}$ and $|d| \le 6 M^3 = 1.351 \times 10^{16} \ll 2^{63}$. If $d \le 227{,}021$, then $d^3 \le 4096^3 \cdot d$ (since $227{,}021^2 = 5.154 \times 10^{10} < 4096^3 = 6.872 \times 10^{10}$). If $d \ge 227{,}022$, then $\|B_{\mathrm{in}}[:, 0]\|_2^6 \le (3 M^2)^3 = 1.370 \times 10^{32} < 4096^6 \cdot 227{,}022^2 = 2.434 \times 10^{32}$.
- **$k = 4$, 73-bit Laplace expansion:** Each $2 \times 2$ minor satisfies $|m|, |n| \le 2 M^2 = 34{,}359{,}214{,}082 < 2^{35}$. Writing $m = 2^{18} m_{\mathrm{hi}} + m_{\mathrm{lo}}$ with $m_{\mathrm{lo}} \in [0, 2^{18}-1]$ and $|m_{\mathrm{hi}}| \le 2^{17}$ gives $|m_{\mathrm{lo}} n| < 2^{53}$ and $|m_{\mathrm{hi}} n| < 2^{52}$. Summing all 6 signed pairs satisfies $|\mathrm{acc\_lo}| < 6 \cdot 2^{53} < 2^{56} \ll 2^{63}$ and $|\mathrm{acc\_hi}| < 6 \cdot 2^{52} < 2^{55} \ll 2^{63}$, with exact identity $\det(B_{\mathrm{in}}) = 2^{18} \mathrm{hi\_tot} + \mathrm{rem18}$ and $\mathrm{rem18} \in [0, 2^{18}-1]$.
- **$k = 4$ Gate Exactness:**
  - If $\mathrm{hi\_tot} \ge 64$, then $\det(B_{\mathrm{in}}) \ge 64 \cdot 2^{18} = 16{,}777{,}216 \ge 16{,}776{,}705$. If $\mathrm{hi\_tot} \le -65$, then $\det(B_{\mathrm{in}}) \le -65 \cdot 2^{18} + (2^{18}-1) = -16{,}777{,}217$, so $d \ge 16{,}777{,}217 \ge 16{,}776{,}705$.
  - For $d \ge 16{,}776{,}705$: $\|B_{\mathrm{in}}[:, 0]\|_2^4 \le R_{\max}^2 = 4{,}722{,}222{,}369{,}330{,}828{,}410{,}896 \le 4096^4 \cdot 16{,}776{,}705 = 4{,}722{,}222{,}649{,}156{,}546{,}068{,}480$, so $\|B_{\mathrm{in}}[:, 0]\|_2 \le 4096 \cdot d^{1/4}$.
  - For $d \le 65{,}536$: $d^3 \le 65{,}536^3 = 281{,}474{,}976{,}710{,}656 = 4096^4$, so $d \le 4096 \cdot d^{1/4}$.
  - On the active window $d \in [65{,}537,\, 16{,}776{,}704]$, any column $v$ triggering early exit $\|v\|_2^2 \le \mathrm{TH} = 2^{32}$ satisfies
    $$\|v\|_2^4 \le \mathrm{TH}^2 = 18{,}446{,}744{,}073{,}709{,}551{,}616 < 4096^4 \cdot 65{,}537 = 18{,}447{,}025{,}548{,}686{,}262{,}272 \le 4096^4 \cdot d,$$
    so $\|v\|_2 < 4096 \cdot d^{1/4}$.

### 5.3 Exact $r_1$-Cancelled Fixed-Point Error Closure ($Q = 2^{20}$)

Let $r_j := \|b_j^*\|_2^2$ ($j \in \{0, 1, 2, 3\}$) and $\mu_{i,j} := \langle B[i], b_j^* \rangle / r_j$ denote the exact real Gram-Schmidt quantities of the current basis $B$. Notice that every adjacent swap $(j-1, j)$ preserves $r_{j-1} r_j$ and replaces $r_{j-1}$ with $r_{j-1}^{\mathrm{new}} = r_j + \mu_{j,j-1}^2 r_{j-1} \ge r_j$, and the swap condition ensures $r_{j-1}^{\mathrm{new}} < r_{j-1}$ ($\delta = 1$ in State 1, $\delta_2^{\mathrm{eff}} < 0.305$ in State 2, $\delta_3^{\mathrm{eff}} < 0.267$ in State 3), so $r_j^{\mathrm{new}} \le r_{j-1}$ and therefore $\max_j r_j$ is monotonically non-increasing: $r_j \le R_{\max}$ holds globally. Whenever execution is inside State 2 or State 3, early exit has not fired on $B[0]$ and State 1 has converged, so:
$$r_0 \ge r_{0,\min} := \mathrm{TH} + 1 = 4{,}294{,}967{,}297, \qquad r_1 \ge \tfrac{3}{4} r_0 \ge r_{1,\min} := 3{,}221{,}225{,}472.75, \qquad r_0 \le \tfrac{4}{3} r_1, \qquad \|B[1]\|_2^2 = r_1 + \mu_{1,0}^2 r_0 \le \tfrac{4}{3} r_1.$$

We establish the self-consistent size-reduction envelope $\eta_{1,0} = 0.5$, $\eta_{2,0} = 0.500001$, $\eta_{2,1} = 0.5001$, $\eta_{3,0} = 0.506$, $\eta_{3,1} = 0.503$, $\eta_{3,2} = 0.508$. Under this envelope (and since any column entering State 2 or State 3 was previously an input column, $B[1]$, $B[2]$, or $B[3]$), every column norm is bounded by:
$$\|B[0]\|_2 \le B_0 = 262{,}142.00,\quad \|B[1]\|_2 \le B_1 = 293{,}083.67,\quad \|B[2]\|_2 \le B_2 = 321{,}067.88,\quad \|B[3]\|_2 \le B_3 = 348{,}472.31,$$
with $B_3^2 \le 1.76711\, R_{\max} = 121{,}432{,}952{,}875$. Crucially, wherever $r_0$, $|g_{1,0}|$, $|g_{2,0}|$, or $|S_{1,2}|$ appears divided by $r_1$ or $r_2$, using $r_0 \le \frac{4}{3} r_1$ and $r_2 \ge c_2 r_1$ cancels $r_1$ directly rather than inflating by $R_{\max}/r_{1,\min}$:

1. **State 2 Entry Invariant ($\mu_{1,0}, R_{1,\mathrm{hi22}}$ on BOTH `ST1_DONE` and `ST3_SWAP`):**
   - **Via `ST1_DONE`:** Since $\mu_{1,0} = \mathrm{trunc}((g_{1,0} \ll 20) / r_0) / 2^{20}$ has $|\Delta \mu_{1,0}| \le 2^{-20} = 9.537 \times 10^{-7}$ and $|g_{1,0}| \le \frac{1}{2} r_0 \le \frac{2}{3} r_1$, the raw error $|R_1 - r_1| \le |g_{1,0}| 2^{-20} + 1 \le \frac{2}{3} 2^{-20} r_1 + 1$ (and absolutely $\le 32{,}769$, so $R_1 \le R_{\max} + 32{,}769 < 2^{36}$). Shifting right by $14$ drops at most $16{,}383$, giving relative error on $R_{1,\mathrm{hi22}} \cdot 2^{14}$:
     $$\rho_{R_1} := \frac{|R_{1,\mathrm{hi22}} \cdot 2^{14} - r_1|}{r_1} \le \frac{2/3}{2^{20}} + \frac{16{,}384}{r_{1,\min}} \le 5.723 \times 10^{-6}.$$
   - **Via `ST3_SWAP` (`R1_est2 >>> 14`):** Because $\mu_{1,0}^{\mathrm{Q20}}$ truncates toward zero ($|\mu_{1,0}^{\mathrm{Q20}}| \le 2^{20}|\mu_{1,0}|$) and every subsequent shift in $R_{1,\mathrm{est2}} = n_1 - ((((r_0 ((\mu_{1,0}^{\mathrm{Q20}})^2 \gg 20)) \gg 20) \ggg 10) \ll 10)$ floors a non-negative integer, the subtracted term never exceeds the exact $r_0 \mu_{1,0}^2$. Thus $R_{1,\mathrm{est2}} - r_1$ is strictly **one-sided non-negative**:
     $$0 \le R_{1,\mathrm{est2}} - r_1 \le r_0 (2|\mu_{1,0}| + 1) 2^{-20} + 1024 \le \frac{8}{3} 2^{-20} r_1 + 1024$$
     (and absolutely $\le 2 R_{\max} 2^{-20} + 1024 \le 132{,}096$, so $R_{1,\mathrm{est2}} \le R_{\max} + 132{,}096 < 2^{36}$ and $R_{1,\mathrm{est2}} \ggg 14 < 2^{22}$). Applying `>>> 14` subtracts a remainder in $[0, 16{,}383]$, so the two errors have **opposite signs** and cancel instead of adding:
     $$-16{,}383 \le (R_{1,\mathrm{est2}} \ggg 14) \cdot 2^{14} - r_1 \le \frac{8}{3} 2^{-20} r_1 + 1024,$$
     yielding relative error $\le \max\!\left(\frac{16{,}383}{r_{1,\min}},\, \frac{8/3}{2^{20}} + \frac{1024}{r_{1,\min}}\right) = 5.086 \times 10^{-6} < 5.723 \times 10^{-6} = \rho_{R_1}$. Hence $\rho_{R_1} \le 5.723 \times 10^{-6}$ and $R_{1,\mathrm{hi22}} < 2^{22}$ hold identically on every entry into State 2.
2. **State 2 ($q_{2,1}, q_{2,0}$, Lovász-2 with $\delta_2 = 39/128 = 0.3046875$):**
   Before `FusedShear2`, $\|B[2]\|_2 \le B_3$, so $|g_{2,0}| \le B_3 \sqrt{r_0} \le B_3 \sqrt{\frac{4}{3} r_1}$, giving $|S_{1,2}^{\mathrm{hat}} - S_{1,2}| / r_1 \le \frac{B_3 \sqrt{4/3}}{\sqrt{r_{1,\min}}} 2^{-20} + \frac{1}{r_{1,\min}} \le 6.762 \times 10^{-6}$. Dividing $(S_{1,2}^{\mathrm{hat}} \gg 14)$ by $R_{1,\mathrm{hi22}}$ via `RDiv` (with exact $|a/d - \mathrm{RDiv}(a, d)| \le 1/2$ and exact division error bound $\frac{|e_A|/D + |A/D|\rho}{1 - \rho}$) yields
   $$|\mu_{2,1}^{\mathrm{post}}| \le 0.5 + \frac{6.762 \times 10^{-6} + \frac{16{,}384}{r_{1,\min}} + \frac{B_3}{\sqrt{r_{1,\min}}} \rho_{R_1}}{1 - \rho_{R_1}} \le 0.500048 < 0.5001 = \eta_{2,1}.$$
   Quotient $q_{2,0} = \mathrm{RDiv}(g_{2,0} - q_{2,1} g_{1,0}, r_0)$ uses exact integer numerator and exact $r_0$, giving $|\mu_{2,0}^{\mathrm{post}}| \le 0.5 < 0.500001 = \eta_{2,0}$. Also $|q_{2,1}| \le \lceil B_3/\sqrt{r_{1,\min}} + \eta_{2,1} \rceil = 7 < 64$ and $|q_{2,0}| \le \lceil B_3/\sqrt{r_{0,\min}} + 7 \cdot 0.5 + \eta_{2,0} \rceil = 10 < 64$ (both strictly in `int7`).
   Post-shear, $|g_{2,0}'| \le \eta_{2,0} r_0 \le \frac{4}{3}\eta_{2,0} r_1$, so $|R_{2,\mathrm{proj}}^{\mathrm{hat}} - R_{2,\mathrm{proj}}| / r_1 \le \frac{4}{3}\eta_{2,0} 2^{-20} + \frac{1}{r_{1,\min}} \le 6.361 \times 10^{-7}$. Comparing $(R_{2,\mathrm{proj}}^{\mathrm{hat}} \gg 14) < (39 \cdot R_{1,\mathrm{hi22}}) \gg 7$ yields:
   - On `ST2_SWAP`: $R_{2,\mathrm{proj}} / r_1 < \delta_2^{\mathrm{eff}} := \delta_2 (1 + \rho_{R_1}) + \frac{16{,}383}{r_{1,\min}} + 6.361 \times 10^{-7} \le 0.304696$.
   - On `ST2_PASS`: $r_2 / r_1 \ge c_2 := \delta_2 (1 - \rho_{R_1}) - \eta_{2,1}^2 - \frac{16{,}256}{r_{1,\min}} - 6.361 \times 10^{-7} \ge 0.054580$, hence
     $$r_2 \ge r_{2,\min} := c_2 \cdot r_{1,\min} \ge 175{,}814{,}692.$$
3. **State 3.1 ($\mu_{2,1}, R_2, R_{2,\mathrm{hi22}}, R_{2,\mathrm{hi21}}, c_0$):**
   Post-shear $S_{1,2}'$ has error $/ r_1 \le 6.361 \times 10^{-7}$, so $\mu_{2,1}^{\mathrm{hat}} = \mathrm{trunc}((S_{1,2}' \ll 6) / R_{1,\mathrm{hi22}}) / 2^{20}$ has $|\Delta \mu_{2,1}| \le \frac{6.361 \times 10^{-7} + \eta_{2,1} \rho_{R_1}}{1 - \rho_{R_1}} + 2^{-20} \le 4.452 \times 10^{-6}$. Because $r_0 \le \frac{4}{3} r_1$, $|S_{1,2}'| \le \eta_{2,1} r_1$, and $r_2 \ge c_2 r_1$, the factor $r_1$ cancels in $R_2 = n_2 - \mathrm{term}_{2,0} - \mathrm{term}_{2,1}$:
   $$\frac{|R_2^{\mathrm{hat}} - r_2|}{r_2} \le \frac{\frac{4}{3}(2\eta_{2,0}+1) 2^{-20} + \eta_{2,1}|\Delta\mu_{2,1}| + 6.361\times 10^{-7}(\eta_{2,1}+|\Delta\mu_{2,1}|) + 2/r_{1,\min}}{c_2} \le 9.322 \times 10^{-5},$$
   and absolutely $|R_2^{\mathrm{hat}} - r_2| \le 300{,}470$ (using $r_0, r_1 \le R_{\max}$ directly), so $0 < R_2^{\mathrm{hat}} \le R_{\max} + 300{,}470 < 2^{36}$ (guaranteeing $R_{2,\mathrm{hi22}} = R_2^{\mathrm{hat}} \gg 14 < 2^{22}$ and $R_{2,\mathrm{hi21}} = R_2^{\mathrm{hat}} \gg 15 < 2^{21}$). Including the right-shift truncations ($\le 16{,}383$ and $\le 32{,}767$):
   $$\rho_{R_2,\mathrm{q32}} \le 1.865 \times 10^{-4}, \qquad \rho_{R_2,\mathrm{lov}} \le 2.796 \times 10^{-4}.$$
   The dual coefficient $c_0 = \mu_{2,0} - ((\mu_{1,0} \cdot \mu_{2,1}) \gg 20)$ satisfies $|\Delta c_0| \le 4.610 \times 10^{-6}$ and $|c_0| \le 0.750056$ (so $|c_{0,Q20}| \le 786{,}491 < 2^{20}$, strictly inside `int21`).
4. **State 3.2 ($S_{2,3}$ and $q_{3,2}$):**
   Using $b_2^* = B[2] - \mu_{2,1} B[1] - c_0 B[0]$, we have $|g_{3,0}| \le B_3\sqrt{r_0} \le B_3\sqrt{\frac{4}{3 c_2} r_2}$ and $|g_{3,1}| \le B_3 \|B[1]\|_2 \le B_3\sqrt{\frac{4}{3 c_2} r_2}$. Including the `>> 17` truncation on $\mathrm{term}_{0,\mathrm{hi17}}$ ($\le 131{,}071$) and two `>> 20` truncations:
   $$\frac{|S_{2,3}^{\mathrm{hat}} - S_{2,3}|}{r_2} \le \frac{B_3 \sqrt{4/(3 c_2)}}{\sqrt{r_{2,\min}}}(|\Delta c_0| + |\Delta \mu_{2,1}|) + \frac{131{,}073}{r_{2,\min}} \le 1.923 \times 10^{-3}.$$
   With $|S_{2,3}/r_2| \le B_3 / \sqrt{r_{2,\min}} \le 26.281$, `q32 = RDiv(S2_3 >> 14, R2_hi22)` yields
   $$|\mu_{3,2}^{\mathrm{post}}| \le 0.5 + \frac{1.923 \times 10^{-3} + \frac{16{,}384}{r_{2,\min}} + 26.281 \, \rho_{R_2,\mathrm{q32}}}{1 - \rho_{R_2,\mathrm{q32}}} \le 0.506919 < 0.508 = \eta_{3,2},$$
   and $|q_{3,2}| \le \lceil 26.281 + 0.507 \rceil = 27 < 64$ (strictly `int7`).
5. **State 3.3 ($q_{3,1}$ in `Q10`, $q_{3,0}$ in `Q12`):**
   Using $R_{1,\mathrm{est}} = n_1 - ((((r_0 \cdot ((\mu_{1,0}^2) \gg 20)) \gg 20) \gg 10) \ll 10)$, its relative error is $\rho_{R_1,\mathrm{est}} \le \frac{\frac{4}{3}(2)2^{-20} + 1024/r_{1,\min}}{1} \le 2.862 \times 10^{-6}$. Then $\mu_{3,1,\mathrm{pre}}^{\mathrm{Q10}} - q_{3,2}\mu_{2,1}^{\mathrm{Q10}}$ has total error $\le 2.09 \times 10^{-3}$, so `RDiv(..., 1024)` yields $|\mu_{3,1}^{\mathrm{post}}| \le 0.502587 < 0.503 = \eta_{3,1}$ and $|q_{3,1}| \le 21 < 64$ (strictly `int7`). Finally `((g30 - q32*g20) << 12) / r0 - q31*(mu10 >> 8)` uses exact $r_0$ and yields $|\mu_{3,0}^{\mathrm{post}}| \le 0.505514 < 0.506 = \eta_{3,0}$ and $|q_{3,0}| \le 30 < 64$ (strictly `int7`). **Every single envelope inequality closes strictly!**
6. **State 3.5 (Lovász-3 with $\delta_3 = 17/64 = 0.265625$):**
   Note that because $\mu_{3,0}' = \mathrm{trunc}((g_{3,0}' \ll 20) / r_0)$ truncates toward zero, Cauchy-Schwarz gives $0 \le (g_{3,0}' \mu_{3,0}') \gg 35 \le (g_{3,0}'^2 / r_0) \gg 15 \le n_3 \gg 15 = n_{3,\mathrm{hi15}}$, so $R_{3,\mathrm{proj1,hi15}} = n_{3,\mathrm{hi15}} - \mathrm{term}_{3,0,\mathrm{hi15}} \ge 0$ is strictly unsigned `uint22`. The total relative error of $R_{3,\mathrm{proj2,hi15}} \cdot 2^{15}$ divided by $r_2$ (with $r_1$ cancelled via $r_2 \ge c_2 r_1$) is at most $6.049 \times 10^{-4}$. Comparing $R_{3,\mathrm{proj2,hi15}} < (17 \cdot R_{2,\mathrm{hi21}}) \gg 6$ yields:
   - On `ST3_SWAP`: $R_{3,\mathrm{proj2}} / r_2 < \delta_3^{\mathrm{eff}} := \delta_3(1 + \rho_{R_2,\mathrm{lov}}) + 6.049 \times 10^{-4} \le 0.266305$.
   - On `ST3_RET` (if ever reached): $r_3 / r_2 \ge c_3 := \delta_3(1 - \rho_{R_2,\mathrm{lov}}) - \eta_{3,2}^2 - \frac{32{,}256}{r_{2,\min}} - 6.049 \times 10^{-4} \ge 0.006698 > 0$.

### 5.4 Complete Overflow and Bit-Width Proof

Every packed field and every 64-bit intermediate product has wide proven headroom:
- **Packed basis `w0..w4` (`int20`):** $|B[c][r]| \le B_3 = 348{,}473 < 524{,}288 = 2^{19}$ ($1.50\times$ headroom).
- **Norms & shifts:** $r_0, R_1, R_{1,\mathrm{est2}}, R_2^{\mathrm{hat}} \le 68{,}718{,}728{,}634 < 2^{36}$, so $R_{1,\mathrm{hi22}}$ (on both `ST1_DONE` and `ST3_SWAP`), $R_{2,\mathrm{hi22}} < 2^{22}$ and $R_{2,\mathrm{hi21}} < 2^{21}$; $n_3 \le B_3^2 \le 1.215 \times 10^{11} < 2^{37}$, so $n_{3,\mathrm{hi15}} \le 3{,}705{,}840 < 2^{22}$; $|\mu_{Q20}| \le 533{,}000 < 2^{20}$ and $|c_{0,Q20}| \le 786{,}491 < 2^{20}$ (all `int21`); $|\mathrm{term}_{0,\mathrm{hi17}}| \le 524{,}796 < 2^{20}$ (`int21`); $|q_{m21}| \le 27 \cdot 0.5001 \cdot 1024 \le 13{,}827 < 2^{14}$ (`int15`); $|S_{1,3}| \le B_3 \sqrt{R_{\max}} \le 9.135 \times 10^{10} < 2^{37}$ (`int38`); $\mathrm{mu10\_term\_hi10} \le 0.251 R_{\max} / 1024 \le 1.685 \times 10^7 < 2^{25}$ (`uint25`, bit 63 $= 0$); all quotients $|q_{2,1}| \le 7, |q_{2,0}| \le 10, |q_{3,2}| \le 27, |q_{3,1}| \le 21, |q_{3,0}| \le 30 < 64$ (all `int7`).
- **64-bit intermediate products:** $|g_{3,0} c_0| \le 7.19 \times 10^{16}$, $|g_{3,1} \mu_{2,1}| \le 5.36 \times 10^{16}$, $|g_{1,0} \ll 20| \le 3.61 \times 10^{16}$, $|(g_{3,0} - q_{3,2} g_{2,0}) \ll 12| \le 4.18 \times 10^{15}$ — all at least $128\times$ below $2^{63} = 9.223 \times 10^{18}$.

### 5.5 Unreachability of `ST3_RET`

Suppose for contradiction that `ST3_RET` were reached on an active-window input ($d \le 16{,}776{,}704$). Then $r_0 \ge r_{0,\min} = 2^{32} + 1$, $r_1 \ge \frac{3}{4} r_0$, $r_2 \ge c_2 r_1$, and $r_3 \ge c_3 r_2$, implying
$$d^2 = r_0 r_1 r_2 r_3 \ge \left(\frac{3}{4}\right)^3 c_2^2 c_3 \, r_{0,\min}^4 \ge 0.421875 \cdot (0.054580)^2 \cdot 0.006698 \cdot (4.294967 \times 10^9)^4 > 2.864 \times 10^{33},$$
contradicting $d^2 \le 16{,}776{,}704^2 = 2.815 \times 10^{14}$ by a factor of over $10^{19}$. Hence `ST3_RET` is mathematically unreachable; every active execution terminates via `ST1_EARLY`, `ST2_EARLY`, or `ST3_EARLY` with $\|v\|_2^2 \le \mathrm{TH} < 4096^2 \sqrt{d}$.

---

## 6. Worst-Case Work Bound ($W = 16{,}300$ Steps)

### 6.1 Exact Potential Bounds on Swaps ($s_{1,\mathrm{big}} \le 2$, $s_2 \le 5$, $s_3 \le 9$)

Consider the three partial lattice determinants $D_1 = r_0$, $D_2 = r_0 r_1$, $D_3 = r_0 r_1 r_2$. Initially $D_j^{(0)} \le R_{\max}^j$. None of `ST1_SWAP`, `ST2_SWAP`, or `ST3_SWAP` ever increases any $D_j$, and each swap strictly contracts its own potential:
1. **Big State-1 swaps ($n_1 \le r_0/3$):** Because `ST1_EARLY` checks $n_1 \le \mathrm{TH}$ **before** `ST1_SWAP`, every swap leaves $D_1^{\mathrm{new}} = n_1 \ge r_{0,\min}$ while dividing $D_1$ by $\ge 3$. Thus
   $$s_{1,\mathrm{big}} \le \left\lfloor \frac{\ln(R_{\max} / r_{0,\min})}{\ln 3} \right\rfloor = \lfloor 2.523705 \rfloor = 2.$$
2. **State-2 swaps (`ST2_SWAP`):** Immediately prior to the $m$-th `ST2_SWAP`, $D_2 \ge \frac{3}{4} r_{0,\min}^2$, and each `ST2_SWAP` multiplies $D_2$ by $< \delta_2^{\mathrm{eff}} \le 0.304696$. Hence $m - 1 \le \lfloor \ln(R_{\max}^2 / (\frac{3}{4} r_{0,\min}^2)) / \ln(1 / \delta_2^{\mathrm{eff}}) \rfloor = \lfloor 4.907968 \rfloor = 4$, giving **$s_2 \le 5$**.
3. **State-3 swaps (`ST3_SWAP`):** Immediately prior to the $m$-th `ST3_SWAP`, $D_3 = r_0 r_1 r_2 \ge (\frac{3}{4})^2 c_2 r_{0,\min}^3$, and each `ST3_SWAP` multiplies $D_3$ by $< \delta_3^{\mathrm{eff}} \le 0.266305$. Hence $m - 1 \le \lfloor \ln(R_{\max}^3 / ((\frac{3}{4})^2 c_2 r_{0,\min}^3)) / \ln(1 / \delta_3^{\mathrm{eff}}) \rfloor = \lfloor 8.919247 \rfloor = 8$, giving **$s_3 \le 9$**.
4. **Small State-1 swaps ($r_0/3 < n_1 < r_0$):** By exact 2D Gauss reduction ($|g_{1,0}| \le r_0/2$), if $r_0/3 < n_1 < r_0$, then after `Swap01_Word` the new pair $(B[0]^{\mathrm{new}}, B[1]^{\mathrm{new}})$ satisfies $r_0^{\mathrm{new}} = n_1$, $\|B[1]^{\mathrm{new}}\|_2^2 = r_0 < 3 r_0^{\mathrm{new}}$, and $|\langle B[1]^{\mathrm{new}}, B[0]^{\mathrm{new}} \rangle| = |g_{1,0}| \le r_0/2 < \frac{3}{2} r_0^{\mathrm{new}}$. Therefore $q^{\mathrm{next}} = \mathrm{RDiv}(g_{1,0}, r_0^{\mathrm{new}}) \in \{-1, 0, +1\}$. If $q^{\mathrm{next}} = 0$, the sheared norm is $r_0 > n_1 = r_0^{\mathrm{new}}$; if $|q^{\mathrm{next}}| = 1$, the sheared norm is $r_0 + n_1 - 2|g_{1,0}| \ge n_1 = r_0^{\mathrm{new}}$. In both cases $t_0 < w_5$ is **false**, so the very next State-1 iteration must exit via `ST1_EARLY` or `ST1_DONE` (never another swap). Thus every small State-1 swap is paired 1-to-1 with an immediately following `ST1_DONE` or `ST1_EARLY`, giving $x_{s1s} \le x_{d1} + x_{e1}$.

### 6.2 Exact Transition Costs and 3-Sink Kirchhoff Maximum

Every static worst-case transition cost sums the exact instruction counts annotated in Section 4 (taking the longest branch at every `if/else`, 6-step `RDiv`, and explicit `goto` jumps):

| Transition | Exact Static Worst-Case Steps | Derivation (from Section 4, incl. all `else`-bypass `jmp`s) |
|---|---:|---|
| `P0` (to `STATE_1`) | **281** | `6 + 121 + 4 + 5 + 4 + 5 + 96 + 18 + 2 + 18 + 2` |
| `ST1_EARLY` | **119** | `29 + 6 + 2 + 50 + 18 + 2 + 12` |
| `ST1_SWAP` | **127** | `29 + 6 + 2 + 50 + 18 + 2 + 1 + 2 + 1 + 15 + 1` |
| `ST1_DONE` | **167** | `29 + 6 + 2 + 50 + 18 + 2 + 1 + 2 + 29 + 7 + 18 + 3` |
| `ST2_EARLY` | **289** | `s2_1(76) + s2_2(181) + s2_3(20) + 12` |
| `ST2_PASS` | **358** | `s2_1(76) + s2_2(181) + s2_3(20) + s2_4(81)` |
| `ST2_SWAP` | **395** | `358 + 18 + 18 + 1` |
| `ST3_EARLY` | **689** | `s3_1(131) + s3_2(123) + s3_3a(188) + s3_3b(217) + s3_4(19) + 11` |
| `ST3_SWAP` | **856** | `s3_1(131) + s3_2(123) + s3_3a(188) + s3_3b(217) + s3_4(19) + s3_5(178)` |

Component sums (including `+1` unconditional `jmp` skipping each `else` block):
- State 2: $s_{2,1} = 29+2+3+30+1+1+6+4 = 76$; $s_{2,2} = 2+29+2+2+30+1+18+6+3+3+85 = 181$; $s_{2,3} = 18+2 = 20$; $s_{2,4} = 29+18+2+3+4+18+2+1+2+2 = 81$.
- State 3: $s_{3,1} = 29+2+3+30+1+2+3+3+18+1+2+2+1+18+3+4+2+1+3+3 = 131$; $s_{3,2} = 28+2+4+4+28+2+3+2+2+29+1+1+6+2+3+1+2+3 = 123$; $s_{3,3a} = 29+18+2+3+28+1+3+29+18+1+2+3+3+18+2+2+2+2+2+1+6+13 = 188$; $s_{3,3b} = 2+2+29+2+2+29+1+18+2+4+3+6+3+3+111 = 217$; $s_{3,4} = 17+2 = 19$; $s_{3,5} = 4+28+18+2+2+2+3+2+3+29+18+2+2+3+3+18+2+2+2+2+2+1+1+3+2+4+2+15+1 = 178$.

By Kirchhoff flow conservation on the 3-state FSM (`STATE_1`, `STATE_2`, `STATE_3`) with entry edge `P0 -> STATE_1` and the three reachable sinks (`ST1_EARLY`, `ST2_EARLY`, `ST3_EARLY`), let $x_{d1} = \mathrm{\#ST1\_DONE}$, $x_{s2} = \mathrm{\#ST2\_SWAP} \le 5$, $x_{p2} = \mathrm{\#ST2\_PASS}$, $x_{s3} = \mathrm{\#ST3\_SWAP} \le 9$, and $x_{s1} = x_{s1b} + x_{s1s}$ with $x_{s1b} \le 2$ and $x_{s1s} \le x_{d1} + x_{e1}$:

1. **Sink `ST3_EARLY` ($x_{e1}=0$):** $x_{d1} = 1 + x_{s2} \le 6$, $x_{p2} = 1 + x_{s3} \le 10$, $x_{s1s} \le x_{d1} \le 6 \implies x_{s1} \le 8$:
   $$W_{\mathrm{ST3\_EARLY}} \le 281 + 8(127) + 6(167) + 5(395) + 10(358) + 9(856) + 689 = 16{,}247 \le 16{,}300.$$
2. **Sink `ST2_EARLY` ($x_{e1}=0$):** $x_{d1} = 1 + x_{s2} \le 6$, $x_{p2} = x_{s3} \le 9$, $x_{s1s} \le 6 \implies x_{s1} \le 8$:
   $$W_{\mathrm{ST2\_EARLY}} \le 281 + 8(127) + 6(167) + 5(395) + 9(358) + 9(856) + 289 = 15{,}489 \le 16{,}300.$$
3. **Sink `ST1_EARLY` ($x_{e1}=1$):** $x_{d1} = x_{s2} \le 5$, $x_{p2} = x_{s3} \le 9$, $x_{s1s} \le x_{d1} + 1 \le 6 \implies x_{s1} \le 8$:
   $$W_{\mathrm{ST1\_EARLY}} \le 281 + 8(127) + 5(167) + 5(395) + 9(358) + 9(856) + 119 = 15{,}152 \le 16{,}300.$$

All non-active paths ($k \le 3$ and $k = 4$ Phase-0 exits) take $\le 293$ steps. Therefore, on every eligible basis through cutoff $n = 4$, `DetGatedL2_G4k_576` terminates deterministically within **$W = 16{,}300$ steps** and **$S = 576$ bits** of working space with $\|v\|_2 \le 4096 \cdot |\det(B_{\mathrm{in}})|^{1/k}$.
