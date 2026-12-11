# Descending-Dispatch 32-Bit First-Column Algorithm (`FirstColumnBalanced32`) — Certificate `(4, 12, 192, 262142/1)`

This submission certifies the tuple **`(n, W, S, γ) = (4, 12, 192, 262142/1)`** for the
deterministic, loop-free algorithm `FirstColumnBalanced32` described below. It covers
every eligible basis through cutoff `n = 4` (every `1 ≤ k ≤ p ≤ 4`) and therefore also
covers cutoff `n = 2`.

Compared to the cutoff-4 starter baseline `(4, 28, 3776, 262144/1)`, this algorithm
achieves strict simultaneous improvements on all three Pareto axes:
- **Work `W = 12` steps** (vs. `28` starter): descending dispatch (`k == 4`, then
  `k == 3`, then `k == 2`, else `k == 1`) exactly balances control-flow depth (`+2`
  steps per failed equality test) against copy volume (`-2` steps per smaller `k`),
  equalizing `k ∈ {4, 3, 2}` at exactly `12` elementary steps and `k = 1` at `10`.
- **Space `S = 192` bits** (vs. `3,776` starter): every eligible matrix coordinate
  satisfies `|B[i, j]| ≤ 131,071 < 2¹⁷`, fitting losslessly with `14` bits of signed
  headroom inside standard 32-bit signed machine words (`int32`, range
  `[-2³¹, 2³¹ - 1]`). Working memory comprises only `6` signed 32-bit words (`192`
  bits total), with peak simultaneous live state at most `160` bits (`5` words).
- **Length multiplier `γ = 262,142 / 1`** (vs. `262,144` starter): uses the strict
  inequality `|B[i, j]| < 2¹⁷ ⇔ |B[i, j]| ≤ 131,071`, giving
  `‖v‖₂ ≤ √4 · 131,071 = 262,142`.

## 1. The Algorithm

**Input (read-only):** Dimension `k ∈ {1, 2, 3, 4}` and full-rank integer basis
`B ∈ ℤ^{k×k}` with `|B[i, j]| ≤ 131,071`. Because the algorithm branches into four
dimension-specialized leaves (`k = 4, 3, 2, 1`), the offsets of the first-column
entries `B[0, 0], …, B[k-1, 0]` are compile-time constants in **either** standard
matrix layout — `(0, 1, 2, 3)` in column-major order or `(0, k, 2k, 3k)` in row-major
order — so no layout precondition or runtime index arithmetic is required.

**Working memory & calling convention (all signed 32-bit machine words, `int32`):**
The algorithm uses a fixed, statically sized `4`-word output buffer `v[0..3]` (`128`
bits; no dynamic heap allocation) together with two `int32` registers: `k_reg` (`32`
bits) and `tmp` (`32` bits). During dispatch comparisons, `tmp` is not yet live and
holds the comparison predicate/flag; once inside a copy leaf, `k_reg` is dead and
`tmp` serves as the single load/store transfer register. On `return v`, the algorithm
returns the `k`-coordinate output buffer `v[0..k-1]` (handle/register return, with
`k` already known to the caller) in `1` step.

**Output:** Integer vector `v ∈ ℤ^k` equal to the first basis column `B[:, 0]`.

```
Algorithm FirstColumnBalanced32(B, k):
    # Static working memory: int32 v[0..3] (128 bits), int32 k_reg (32 bits),
    # int32 tmp (32 bits, reused as comparison predicate during dispatch).
    # Total working space: 6 * 32 = 192 bits (peak simultaneous live: <= 160 bits).

    k_reg <- load(k)                      # 1 step

    tmp <- (k_reg == 4)                   # 1 compare step (predicate in tmp)
    if tmp:                               # 1 branch step
        tmp <- load(B[0, 0]); v[0] <- tmp # 1 load + 1 store = 2 steps
        tmp <- load(B[1, 0]); v[1] <- tmp # 1 load + 1 store = 2 steps
        tmp <- load(B[2, 0]); v[2] <- tmp # 1 load + 1 store = 2 steps
        tmp <- load(B[3, 0]); v[3] <- tmp # 1 load + 1 store = 2 steps
        return v                          # 1 step   (total for k=4: 12 steps)

    tmp <- (k_reg == 3)                   # 1 compare step (predicate in tmp)
    if tmp:                               # 1 branch step
        tmp <- load(B[0, 0]); v[0] <- tmp # 2 steps
        tmp <- load(B[1, 0]); v[1] <- tmp # 2 steps
        tmp <- load(B[2, 0]); v[2] <- tmp # 2 steps
        return v                          # 1 step   (total for k=3: 12 steps)

    tmp <- (k_reg == 2)                   # 1 compare step (predicate in tmp)
    if tmp:                               # 1 branch step
        tmp <- load(B[0, 0]); v[0] <- tmp # 2 steps
        tmp <- load(B[1, 0]); v[1] <- tmp # 2 steps
        return v                          # 1 step   (total for k=2: 12 steps)

    # Otherwise k_reg == 1 (only remaining eligible dimension in {1, 2, 3, 4})
    tmp <- load(B[0, 0]); v[0] <- tmp     # 2 steps
    return v                              # 1 step   (total for k=1: 10 steps)
```

The algorithm is completely deterministic (zero random draws, zero loops, zero retries),
so its success probability on every eligible basis is identically `1 ≥ 99/100`.

## 2. Rigorous Correctness on Every Eligible Basis Through Cutoff 4

Fix any eligible basis under `rules.md` §1 for cutoff `n = 4`: any actual dimension `k`
and precision setting `p` with `1 ≤ k ≤ p ≤ 4`, and any integer matrix `B ∈ ℤ^{k×k}`
with `det(B) ≠ 0` and `|B[i, j]| < 2^{b(p)}` for all `0 ≤ i, j < k`, where
`b(p) = ⌈p / 4⌉ + 16`.

1. **Exact coordinate bound and lossless 32-bit representation.**
   For every `p ∈ {1, 2, 3, 4}`, `⌈p / 4⌉ = 1`, so `b(p) = 17` and `2^{b(p)} = 131,072`.
   Because every entry `B[i, j]` is an integer satisfying `|B[i, j]| < 131,072`, we have
   `|B[i, j]| ≤ 131,071 = 2¹⁷ - 1`. Every copied coordinate lies in `[-131071, 131071]`,
   which is strictly inside the signed 32-bit word range `[-2³¹, 2³¹ - 1]` (with `14`
   bits of unused headroom), and `k ∈ {1, 2, 3, 4}` likewise fits in `int32`. Hence
   every load and store through `tmp` into `v[0..k-1]` is completely lossless with zero
   truncation or overflow.

2. **Lattice membership (`v ∈ L`).**
   For every `k ∈ {1, 2, 3, 4}`, the matching leaf copies `v[i] = B[i, 0]` for all
   `0 ≤ i < k`. Thus `v = B · e₁`, where `e₁ = (1, 0, …, 0)^T ∈ ℤ^k`, so
   `v ∈ L = B · ℤ^k`.

3. **Nonzeroness (`v ≠ 0`).**
   By eligibility, `det(B) ≠ 0`, so `B` has full rank `k` and its columns are linearly
   independent. In particular, its first column `B[:, 0]` cannot be the zero vector.
   Therefore `v = B[:, 0] ≠ 0`.

4. **Euclidean length bound (`‖v‖₂ ≤ γ · d^{1/k}` with `γ = 262,142`).**
   Each of the `k ≤ 4` coordinates of `v` satisfies `|v[i]| ≤ 131,071`, so
   ```
   ‖v‖₂ = sqrt( sum_{i=0}^{k-1} v[i]^2 )
        ≤ sqrt( k · 131,071^2 )
        = √k · 131,071
        ≤ √4 · 131,071
        = 2 · 131,071
        = 262,142.
   ```
   Because `B ∈ ℤ^{k×k}` has integer entries and `det(B) ≠ 0`, its covolume
   `d = |det(B)|` is a positive integer, so `d ≥ 1` and hence `d^{1/k} ≥ 1`. Therefore
   ```
   ‖v‖₂ ≤ 262,142 ≤ 262,142 · d^{1/k} = γ · d^{1/k},    γ = 262,142 / 1.
   ```
   (Moreover, `γ = 262,142` is tight for any first-column algorithm under the
   integer-rounded scoring axis: the eligible `4 × 4` matrix with columns
   `b₀ = (131071, 131071, 131071, 131070)^T`, `b₁ = (1, 1, 1, 1)^T`,
   `b₂ = (0, 1, 0, 0)^T`, `b₃ = (0, 0, 1, 0)^T` has `|det(B)| = 1` and
   `‖b₀‖₂ = sqrt(3 · 131071² + 131070²) = sqrt(68,718,166,023) = 262,141.50000143…`,
   whose ceiling is `262,142`.)

5. **Deterministic success and lower-cutoff coverage.**
   Because the bound holds for every eligible basis with `1 ≤ k ≤ p ≤ 4` and no random
   choices are made, `Pr[v ∈ L \ {0} ∧ ‖v‖₂ ≤ γ · d^{1/k}] = 1 ≥ 99/100`. Since
   `{(k, p) : 1 ≤ k ≤ p ≤ 2} ⊂ {(k, p) : 1 ≤ k ≤ p ≤ 4}`, cutoff `n = 2` is also
   covered automatically.

## 3. Worst-Case Work Bound: `W = 12` Steps

Under the machine-independent cost model of `rules.md` §2, each elementary operation on
word-sized (`int32`) integers — load, store, compare, conditional branch, or return —
counts as `1` step. All four indices `0, 1, 2, 3` are compile-time constant offsets into
the read-only input `B` (under either column-major or row-major layout) and the static
output buffer `v`, so no dynamic allocation, index arithmetic, or loop-counter updates
are executed.

Exact step ledger across all four eligible dimensions `k ∈ {1, 2, 3, 4}`:

| Dimension `k` | `load(k)` | Compares | Branches | Loads (`B[i,0]`) | Stores (`v[i]`) | `return` | **Total steps** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `k = 4` | `1` | `1` | `1` | `4` | `4` | `1` | **`12`** |
| `k = 3` | `1` | `2` | `2` | `3` | `3` | `1` | **`12`** |
| `k = 2` | `1` | `3` | `3` | `2` | `2` | `1` | **`12`** |
| `k = 1` | `1` | `3` | `3` | `1` | `1` | `1` | **`10`** |

**Why descending dispatch is optimal:** Moving from `k` to `k - 1` adds one
`(compare, branch)` pair (`+2` steps) while removing one `(load, store)` pair
(`-2` steps), leaving total path length invariant at `12` for `k = 4, 3, 2` and dropping
to `10` for `k = 1` (which needs no fourth test). By contrast, a symmetric binary-tree
dispatch (`k <= 2` then `k == 3`) charges `2` comparisons and `2` branches on the
heaviest leaf `k = 4`, reaching `1 + 4 + 8 + 1 = 14` steps.

There are no loops, no arithmetic operations, no retries, and no random draws. Thus
the exact worst-case step count over every eligible basis is `max(12, 12, 12, 10) = 12 ≤ W = 12`,
well inside `[1, 2⁴⁸]`.

## 4. Worst-Case Working-Space Bound: `S = 192` Bits

Beyond the read-only input `(B, k)`, the algorithm uses strictly standard signed 32-bit
machine words (`int32`, 32 bits per word):

| Variable | Type | Allocated words (worst case `k = 4`) | Bits | Live phase |
| :--- | :---: | :---: | :---: | :--- |
| Output buffer `v[0..3]` | `int32` | `4` words | `128` | Copy & return |
| Transfer / predicate `tmp` | `int32` | `1` word | `32` | Predicate in dispatch; transfer in copy |
| Local dimension `k_reg` | `int32` | `1` word | `32` | Dispatch only (dead during copy) |
| **Total allocated working space** | | **`6` words (`int32`)** | **`192`** | **Peak live `≤ 5` words (`160` bits)** |

Specifically:
- During dispatch (`k_reg == 4, 3, 2`), only `k_reg` (`32` bits) and the predicate in
  `tmp` (`32` bits) are live (`64` bits simultaneously live; `v` has not been written).
- During the copy leaf (`k = 4`), `k_reg` is dead and only `v[0..3]` (`128` bits) plus
  `tmp` (`32` bits) are live (`160` bits simultaneously live).
- Even charging the full union of all `6` allocated `int32` slots without liveness
  overlap gives `6 × 32 = 192` bits.

No dynamic allocation, call stack frames, auxiliary buffers, or 64-bit registers are
needed, because every stored integer lies in `[-131071, 131071] ⊂ [-2³¹, 2³¹ - 1]`.
Therefore peak working memory over every eligible basis through cutoff `4` is strictly
bounded by `S = 192` bits, well inside `[1, 2³²]`.

## 5. Certificate Summary

- **Cutoff:** `n = 4` (covers `1 ≤ k ≤ p ≤ 4`, including cutoff `2`)
- **Work:** `W = 12` elementary steps
- **Space:** `S = 192` bits (`6` signed 32-bit words; `≤ 160` bits simultaneously live)
- **Length multiplier:** `γ = 262142 / 1`
- **Success probability:** `1` (deterministic, `≥ 99/100`)
