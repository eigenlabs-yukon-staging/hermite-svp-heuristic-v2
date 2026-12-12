# `DetOrCol102_G11586`: Single-Load Straight-Line Exact Bit-18 Laplace Adjugate–First-Column Crossover

## 1. Certificate and Problem Statement

We certify the tuple
$$(n,\, W,\, S,\, \gamma) = (4,\; 102,\; 832,\; 11586/1)$$
under the exact machine-independent cost model of `rules.md`.

For every actual dimension $k$ and precision setting $p$ with $1 \le k \le p \le 4$, and every full-rank integer basis $B_{\mathrm{in}} \in \mathbb{Z}^{k \times k}$ with $\det(B_{\mathrm{in}}) \ne 0$ and $|B_{\mathrm{in}}[r, c]| < 2^{\lceil p/4 \rceil + 16} = 131{,}072$ (so $|B_{\mathrm{in}}[r, c]| \le M := 131{,}071$), the deterministic, loop-free, zero-heuristic algorithm `DetOrCol102_G11586` returns a nonzero lattice vector $v \in L = B_{\mathrm{in}}\mathbb{Z}^k$ satisfying
$$\|v\|_2 \le 11586 \cdot |\det(B_{\mathrm{in}})|^{1/k}$$
with probability $1$ ($\ge 99/100$), in at most $W = 102$ elementary word-sized integer steps (exact static worst case $102$ for $k = 4$, $38$ for $k = 3$, $21$ for $k = 2$, and $6$ for $k = 1$) and at most $S = 832$ bits of working space beyond the read-only input $B_{\mathrm{in}}$ ($16$ signed 32-bit registers `b00..b33` caching $B_{\mathrm{in}}$ once plus $5$ signed 64-bit registers `acc_hi, acc_lo, m, n, tmp`, including the returned output vector and zero hidden temporaries). Because the guarantee holds for all $1 \le k \le p \le 4$, it also covers cutoff $2$.

### Architectural Idea

Prior 5-register (`S = 320` bits) straight-line bit-18 Laplace evaluation (`DetOrCol320_G11586`, $W = 138$) reloads each of the $16$ input matrix entries three times across the $6$ complementary $2 \times 2$ Laplace pairs ($48$ input loads) and reloads the $4$ entries of column $0$ on the column-0 return path ($52$ total loads). Caching all $16$ entries of $B_{\mathrm{in}}$ once into $16$ signed 32-bit registers (`b00..b33`, $512$ bits) eliminates $32$ redundant loads during the Laplace expansion (plus all $4$ column-0 reloads on column-0 returns), while testing `if k != 4` first cuts dispatch on the $k = 4$ critical path by $4$ steps ($6 \to 2$). On the worst-case determinant-return path, these $32 + 4 = 36$ saved steps drop the exact worst-case work bound from $138$ down to **$102$ steps** ($-36$ steps, $1.35\times$ faster; column-0 returns save $40$ steps) with zero bit-packing, zero loops, zero divisions, and $> 170\times$ signed 64-bit overflow headroom everywhere.

---

## 2. Working-Space Layout ($S = 832$ Bits Exact)

All registers hold standard signed two's-complement integers; every `int32 x int32` multiplication producing a 64-bit register value is an explicit widening 64-bit integer multiply (`int64(x) * int64(y)`). No bit-packing, stack, heap, or hidden temporary is used.

| Register Group | Count & Width | Bits | Role (`k = 4`) | Role (`k <= 3`) | Role on Return |
|---|---|---:|---|---|---|
| `b00..b33` | $16 \times \mathrm{int32}$ | 512 | Read-once cache of $B_{\mathrm{in}}[r, c]$ ($|b_{rc}| \le 131{,}071 < 2^{17}$) | First $k^2 \le 9$ entries of $B_{\mathrm{in}}$ | `b00..b(k-1)0` hold output $v$ |
| `acc_hi, acc_lo` | $2 \times \mathrm{int64}$ | 128 | Bit-18 split 73-bit signed determinant limbs | `m0`, `d` | Unused |
| `m, n, tmp` | $3 \times \mathrm{int64}$ | 192 | Current $2 \times 2$ minor pair $(m_i, n_i)$ and product scratch | `m1`, `m2`, `tmp` | Unused |
| **Total** | **21 registers** | **832** | **$832$ bits exact** | **$\le 608$ bits** *(peak live $544$)* | **$\le 128 \le 832$ bits** |

Note that `(b00, ..., b(k-1)0)` serve directly as the return registers (so `return (b00, ..., b(k-1)0)` costs $1$ step with no extra memory stores). On return of $(d, 0, \dots, 0)$, the result $d \le 262{,}142 < 2^{18}$ fits comfortably inside signed `int32` register `b00`, and `b10..b(k-1)0` are zeroed in place, so the output vector reuses `b00..b(k-1)0` with zero additional working bits.

---

## 3. Complete Algorithm Specification (`DetOrCol102_G11586`)

Constant: `M18 = (1 << 18) - 1 = 262143`. Every elementary operation (load, widen-multiply, add, sub, bitwise `&`, arithmetic shift `>>`, negate, register write, `cmp`, conditional branch `br`, `return`) costs **1 step**; every `if` test costs **2 steps** (`cmp` + `br`).

```text
ALGORITHM DetOrCol102_G11586(k, B_in):
  if k != 4: goto K_SMALL                                   # 2 steps (cmp, br)

  # ==================== k = 4: SINGLE-LOAD BIT-18 LAPLACE ====================
  # Load all 16 entries of B_in once into signed int32 registers b00..b33 (16 steps):
  for r = 0..3, c = 0..3 (unrolled): b[r, c] = B_in[r, c]   # 16 steps

  # Pair 0: (c0,c1 | c2,c3) = (0,1 | 2,3), sign = +1 (10 steps):
  m   = int64(b00) * int64(b11)                             # 1
  tmp = int64(b01) * int64(b10)                             # 1
  m   = m - tmp                                             # 1  (m0)
  n   = int64(b22) * int64(b33)                             # 1
  tmp = int64(b23) * int64(b32)                             # 1
  n   = n - tmp                                             # 1  (n0)
  tmp = m & M18                                             # 1  (m0_lo in [0, 2^18-1])
  acc_lo = tmp * n                                          # 1
  m   = m >> 18                                             # 1  (m0_hi in [-131071, 131070])
  acc_hi = m * n                                            # 1

  # Pairs 1..5 (unrolled; 12 steps each -> 60 steps total):
  #   Pair 1: (0,2 | 1,3), sign = -1 (sub from acc_lo, acc_hi)
  #   Pair 2: (0,3 | 1,2), sign = +1 (add to   acc_lo, acc_hi)
  #   Pair 3: (1,2 | 0,3), sign = +1 (add to   acc_lo, acc_hi)
  #   Pair 4: (1,3 | 0,2), sign = -1 (sub from acc_lo, acc_hi)
  #   Pair 5: (2,3 | 0,1), sign = +1 (add to   acc_lo, acc_hi)
  # Each Pair i (12 steps):
  #   m   = int64(b[0,c0]) * int64(b[1,c1])                 # 1
  #   tmp = int64(b[0,c1]) * int64(b[1,c0])                 # 1
  #   m   = m - tmp                                         # 1
  #   n   = int64(b[2,c2]) * int64(b[3,c3])                 # 1
  #   tmp = int64(b[2,c3]) * int64(b[3,c2])                 # 1
  #   n   = n - tmp                                         # 1
  #   tmp = m & M18                                         # 1
  #   tmp = tmp * n                                         # 1
  #   acc_lo = acc_lo +/- tmp                               # 1  (sign_i)
  #   m   = m >> 18                                         # 1
  #   tmp = m * n                                           # 1
  #   acc_hi = acc_hi +/- tmp                               # 1  (sign_i)

  # Carry normalization: det(B_in) = acc_hi * 2^18 + acc_lo, acc_lo in [0, 2^18-1] (3 steps):
  tmp    = acc_lo >> 18                                     # 1  (arithmetic floor shift)
  acc_hi = acc_hi + tmp                                     # 1
  acc_lo = acc_lo & M18                                     # 1

  # Exact bit-18 threshold test for |det(B_in)| <= T_4 = 262142 = 2^18 - 2:
  if acc_hi == 0:                                           # 2 steps (cmp, br)
      if acc_lo <= 262142:                                  # 2 steps (cmp, br)
          b00 = acc_lo; b10 = 0; b20 = 0; b30 = 0           # 4 steps
          return (b00, b10, b20, b30)                       # 1 step  [total = 100]
      return (b00, b10, b20, b30)                           # 1 step  [total = 96]
  if acc_hi == -1:                                          # 2 steps (cmp, br)
      if acc_lo >= 2:                                       # 2 steps (cmp, br)
          b00 = 262144 - acc_lo; b10 = 0; b20 = 0; b30 = 0  # 4 steps (sub + 3 zero-writes)
          return (b00, b10, b20, b30)                       # 1 step  [total = 102, WORST CASE]
      return (b00, b10, b20, b30)                           # 1 step  [total = 98]
  return (b00, b10, b20, b30)                               # 1 step  [total = 96]

  # ==================== k in {1, 2, 3} FAST PATHS ====================
K_SMALL:
  if k == 1:                                                # 2 steps
      b00 = B_in[0, 0]                                      # 1 step
      return (b00)                                          # 1 step  [total = 6]
  if k == 2:                                                # 2 steps
      b00 = B_in[0,0]; b01 = B_in[0,1]                      # 2 steps
      b10 = B_in[1,0]; b11 = B_in[1,1]                      # 2 steps
      acc_lo = int64(b00)*int64(b11) - int64(b01)*int64(b10)# 3 steps (2 mul + 1 sub, via tmp)
      if acc_lo < 0: acc_lo = -acc_lo                       # 3 steps (in-place abs)
      if acc_lo <= 185362:                                  # 2 steps
          b00 = acc_lo; b10 = 0                             # 2 steps
          return (b00, b10)                                 # 1 step  [total = 21]
      return (b00, b10)                                     # 1 step  [total = 19]
  # k == 3 (unrolled 3x3 cofactor expansion along row 0):
  for r = 0..2, c = 0..2 (unrolled): b[r, c] = B_in[r, c]   # 9 steps
  m0 = int64(b11)*int64(b22) - int64(b12)*int64(b21)        # 3 steps (in acc_hi, via tmp)
  m1 = int64(b10)*int64(b22) - int64(b12)*int64(b20)        # 3 steps (in m, via tmp)
  m2 = int64(b10)*int64(b21) - int64(b11)*int64(b20)        # 3 steps (in n, via tmp)
  acc_lo = int64(b00)*m0 - int64(b01)*m1 + int64(b02)*m2    # 5 steps (3 mul, 1 sub, 1 add, via tmp; +3 if explicit int32->int64 sign-ext -> 41 << 102)
  if acc_lo < 0: acc_lo = -acc_lo                           # 3 steps (in-place abs)
  if acc_lo <= 227021:                                      # 2 steps
      b00 = acc_lo; b10 = 0; b20 = 0                        # 3 steps
      return (b00, b10, b20)                                # 1 step  [total = 38]
  return (b00, b10, b20)                                    # 1 step  [total = 35]
```

---

## 4. Exactness, Overflow-Freedom, and Length-Bound Proof

### 4.1 Nonzero Lattice Membership

Let $d := |\det(B_{\mathrm{in}})| \ge 1$ (since $B_{\mathrm{in}}$ is full-rank with $\det(B_{\mathrm{in}}) \ne 0$).
- Every column-0 return outputs $v_{\mathrm{col}} = B_{\mathrm{in}}[:, 0] = B_{\mathrm{in}} e_0 \in L \setminus \{0\}$ (nonzero because $B_{\mathrm{in}}$ is nonsingular).
- Every determinant return outputs $v_{\mathrm{det}} = (d, 0, \dots, 0)^{\mathsf{T}} = d \cdot e_0$. Because $B_{\mathrm{in}} \cdot \operatorname{adj}(B_{\mathrm{in}}) = \det(B_{\mathrm{in}}) I_k$ and the adjugate matrix $\operatorname{adj}(B_{\mathrm{in}})$ has strictly integer entries, $v_{\mathrm{det}} = B_{\mathrm{in}} (\operatorname{sgn}(\det(B_{\mathrm{in}})) \operatorname{adj}(B_{\mathrm{in}}) e_0) \in L \setminus \{0\}$ (nonzero since $d \ge 1$).

### 4.2 Zero-Overflow Signed 64-Bit Arithmetic & Exact Bit-18 Representation

- **$k = 2$:** $|b_{rc}| \le M = 131{,}071$, so $|b_{00} b_{11}| \le M^2 = 17{,}179{,}607{,}041 < 2^{34}$ and $|\det(B_{\mathrm{in}})| \le 2 M^2 = 34{,}359{,}214{,}082 < 2^{35} \ll 2^{63}$.
- **$k = 3$:** Each $2 \times 2$ minor satisfies $|m_i| \le 2 M^2 < 2^{35}$, each product $|b_{0i} m_i| \le 2 M^3 = 4{,}503{,}496{,}548{,}941{,}822 < 2^{52}$, and $|\det(B_{\mathrm{in}})| \le 6 M^3 = 13{,}510{,}489{,}646{,}825{,}466 < 2^{54} \ll 2^{63}$ ($682\times$ headroom).
- **$k = 4$:** By Laplace expansion along rows $\{0, 1\}$, $\det(B_{\mathrm{in}}) = \sum_{i=0}^{5} s_i m_i n_i$ with $(c_0, c_1 | c_2, c_3; s_i)$ matching the 6 complementary column pairs and exact permutation signs $(+1, -1, +1, +1, -1, +1)$.
  - Each minor satisfies $|m_i|, |n_i| \le 2 M^2 = 34{,}359{,}214{,}082$.
  - Splitting $m_i$ in two's complement via `m_lo = m_i & (2^18 - 1)` and `m_hi = m_i >> 18` (arithmetic floor right shift) gives the exact integer identity $m_i = 2^{18} m_{\mathrm{hi}} + m_{\mathrm{lo}}$ for all signed $m_i$, with $m_{\mathrm{lo}} \in [0, 262{,}143]$ and $m_{\mathrm{hi}} \in [-131{,}071, +131{,}070]$.
  - Each partial product satisfies $|m_{\mathrm{lo}} n_i| \le 262{,}143 \cdot 34{,}359{,}214{,}082 = 9{,}007{,}027{,}457{,}097{,}726 < 2^{53}$ and $|m_{\mathrm{hi}} n_i| \le 131{,}071 \cdot 34{,}359{,}214{,}082 = 4{,}503{,}496{,}548{,}941{,}822 < 2^{52}$.
  - Summing all 6 signed pairs satisfies $|\mathrm{acc\_lo}| \le 6 \cdot 9{,}007{,}027{,}457{,}097{,}726 = 54{,}042{,}164{,}742{,}586{,}356 < 2^{56}$ ($170.6\times$ below $2^{63}$) and $|\mathrm{acc\_hi}| \le 6 \cdot 4{,}503{,}496{,}548{,}941{,}822 = 27{,}020{,}979{,}293{,}650{,}932 < 2^{55}$ ($341.3\times$ below $2^{63}$).
  - After carry normalization (`tmp = acc_lo >> 18`, `acc_hi += tmp`, `acc_lo &= M18`), we have $|\mathrm{tmp}| \le 206{,}154{,}498{,}072 < 2^{38}$, so $|\mathrm{acc\_hi}| \le 27{,}021{,}185{,}448{,}149{,}004 < 2^{55} \ll 2^{63}$, with exact identity
    $$\det(B_{\mathrm{in}}) = 2^{18}\,\mathrm{acc\_hi} + \mathrm{acc\_lo}, \qquad \mathrm{acc\_lo} \in [0,\; 262{,}143].$$
  - **Exactness of the bit-18 threshold rule ($T_4 = 262{,}142 = 2^{18} - 2$):**
    - If $\mathrm{acc\_hi} \ge 1$: $\det(B_{\mathrm{in}}) \ge 2^{18} = 262{,}144 > 262{,}142$.
    - If $\mathrm{acc\_hi} \le -2$: $\det(B_{\mathrm{in}}) \le -2 \cdot 2^{18} + (2^{18} - 1) = -262{,}145$, so $d \ge 262{,}145 > 262{,}142$.
    - If $\mathrm{acc\_hi} = 0$: $\det(B_{\mathrm{in}}) = \mathrm{acc\_lo} \ge 1$ (since $\det \ne 0$), so $d \le 262{,}142 \iff \mathrm{acc\_lo} \le 262{,}142$, in which case $d = \mathrm{acc\_lo}$.
    - If $\mathrm{acc\_hi} = -1$: $\det(B_{\mathrm{in}}) = \mathrm{acc\_lo} - 262{,}144 \le -1$, so $d = 262{,}144 - \mathrm{acc\_lo}$; thus $d \le 262{,}142 \iff \mathrm{acc\_lo} \ge 2$.
    Hence the branch logic decides $d \le 262{,}142$ and computes exact $d$ with zero error on every full-rank input.

### 4.3 Universal Hermite Length Bound ($\gamma = 11586 / 1$)

Every eligible basis satisfies $\|B_{\mathrm{in}}[:, 0]\|_2 \le \sqrt{k}\, M$:
- **$k = 1$:** $\|v\|_2 = d = 1 \cdot d^1 \le 11586 \cdot d^1$.
- **$k = 2$ ($T_2 = 185{,}362$):** If $d \le 185{,}362$, $\|v\|_2 / d^{1/2} = d^{1/2} \le \sqrt{185{,}362} < 430.54 < 11586$. If $d \ge 185{,}363$, $\|v\|_2 / d^{1/2} \le \sqrt{2} M / \sqrt{185{,}363} < 430.54 < 11586$.
- **$k = 3$ ($T_3 = 227{,}021$):** If $d \le 227{,}021$, $\|v\|_2 / d^{1/3} = d^{2/3} \le 227{,}021^{2/3} < 3{,}721.45 < 11586$. If $d \ge 227{,}022$, $\|v\|_2 / d^{1/3} \le \sqrt{3} M / 227{,}022^{1/3} < 3{,}721.45 < 11586$.
- **$k = 4$ ($T_4 = 262{,}142$):**
  - If $d \le 262{,}142$: $d^3 \le 262{,}142^3 = 18{,}013{,}986{,}195{,}767{,}288 < 11586^4 = 18{,}019{,}141{,}539{,}276{,}816$, so $\|v\|_2 = d < 11586 \cdot d^{1/4}$ (ratio $\le 11{,}585.172 < 11{,}586$).
  - If $d \ge 262{,}143$: $\|v\|_2^4 \le (4 M^2)^2 = 4{,}722{,}222{,}369{,}330{,}828{,}410{,}896 < 11586^4 \cdot 262{,}143 = 4{,}723{,}591{,}820{,}530{,}642{,}376{,}688$, so $\|v\|_2 < 11586 \cdot d^{1/4}$ (ratio $\le 11{,}585.161 < 11{,}586$).

---

## 5. Exact Worst-Case Step Count ($W = 102$ Steps)

The algorithm is completely straight-line (zero loops, zero recursion). Summing the exact step annotations of Section 3 across every reachable control-flow path:

| Path | Exact Step Sum | Total Steps |
|---|---|---:|
| $k = 1$ | `2 (k!=4) + 2 (k==1) + 1 (load) + 1 (ret)` | **6** |
| $k = 2$, $d \le 185{,}362$ (worst: $\det < 0$) | `2 + 2 + 2 + 4 + 3 + 3 + 2 + 2 + 1` | **21** |
| $k = 2$, $d \ge 185{,}363$ (worst: $\det < 0$) | `2 + 2 + 2 + 4 + 3 + 3 + 2 + 1` | **19** |
| $k = 3$, $d \le 227{,}021$ (worst: $\det < 0$) | `2 + 2 + 2 + 9 + 14 + 3 + 2 + 3 + 1` | **38** |
| $k = 3$, $d \ge 227{,}022$ (worst: $\det < 0$) | `2 + 2 + 2 + 9 + 14 + 3 + 2 + 1` | **35** |
| $k = 4$, `acc_hi == 0, acc_lo <= 262142` | `2 + 16 + 10 + 60 + 3 + 2 + 2 + 4 + 1` | **100** |
| $k = 4$, `acc_hi == 0, acc_lo == 262143` | `2 + 16 + 10 + 60 + 3 + 2 + 2 + 1` | **96** |
| **$k = 4$, `acc_hi == -1, acc_lo >= 2` (global worst case)** | **`2 + 16 + 10 + 60 + 3 + 2 + 2 + 2 + 4 + 1`** | **102** |
| $k = 4$, `acc_hi == -1, acc_lo <= 1` | `2 + 16 + 10 + 60 + 3 + 2 + 2 + 2 + 1` | **98** |
| $k = 4$, `acc_hi not in {0, -1}` | `2 + 16 + 10 + 60 + 3 + 2 + 2 + 1` | **96** |

Therefore, on every eligible basis through cutoff $n = 4$, `DetOrCol102_G11586` returns deterministically within **$W = 102$ steps** and **$S = 832$ bits** of working space with $\|v\|_2 \le 11586 \cdot |\det(B_{\mathrm{in}})|^{1/k}$.
