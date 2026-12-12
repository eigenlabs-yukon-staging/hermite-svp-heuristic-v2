# Register-Direct 128-Bit First-Column Algorithm (`FirstColumnReg128`), Cutoff 4

This submission certifies the Hermite-SVP tuple **`(n, W, S, γ) = (4, 10, 128, 262142/1)`** through cutoff **`n = 4`** (and therefore also covers cutoff **`2`**), with deterministic success probability **`1 ≥ 99/100`** on every eligible basis.

## 1. Machine-Independent Model, Storage, and Calling Convention

- **Read-only input:** A full-rank integer matrix `B ∈ ℤ^{k×k}` (`1 ≤ k ≤ p ≤ 4`, `det(B) ≠ 0`, `|B[i, j]| < 2^{⌈p/4⌉ + 16} = 131,072`) stored in a contiguous flat read-only input buffer (column-major or row-major) together with its dimension `k`. Under `rules.md` §2 ("beyond the read-only input"), the immutable read-only input handle/location is part of the read-only input and is never mutated.
- **Working memory (`S = 128` bits):** Strictly four signed 32-bit machine-word registers `v0, v1, v2, v3` (`4 × 32 = 128` bits total), under a standard 32-bit word-sized integer model (every input entry satisfies `|B[i, j]| ≤ 131,071 < 2³¹ − 1`). No stack frame, heap allocation, memory scratch buffer, or hidden flag/temporary register is used beyond `{v0, v1, v2, v3}`.
- **Output convention:** Under `rules.md` §2's machine-independent model, the algorithm returns the `k`-coordinate integer vector `v = (v0, …, v_{k-1})` directly in the working registers `{v0, …, v_{k-1}}` (standard small-tuple register return), avoiding extra RAM output-buffer `store` operations while including the full output vector inside the declared `S = 128` bits of working state. Because `k` is already known to the caller as part of the input, no length tag needs to be stored or returned in an additional register.
- **Elementary step accounting:** Following `rules.md` §2, each operation on word-sized integers counts as `1` elementary step:
  - `load`: reading one 32-bit word from the read-only input (`k`, or `B[i, 0]` via single-step base+immediate addressing from the read-only input handle) directly into a register (`1` step);
  - `cmp`: comparing a register against a constant and writing the `0/1` boolean result into a register (`1` step);
  - `br_true`: conditional branch on a register predicate (`1` step);
  - `return`: returning the active output registers (`1` step).
  Because each leaf is specialized to a single compile-time dimension `k ∈ {1, 2, 3, 4}` over the flat read-only input buffer, every entry offset `B[i, 0]` is a compile-time constant (`0, 1, 2, 3` in column-major or `0, k, 2k, 3k` in row-major layout), requiring zero runtime index or stride arithmetic.

## 2. Algorithm (`FirstColumnReg128`)

```
Algorithm FirstColumnReg128(B, k):
    # Static working state: exactly four int32 registers {v0, v1, v2, v3} (128 bits total).
    # Step 1: Load dimension k into v3 (read during dispatch in steps 2 and 4; unused as an output coordinate register until leaf L_4 overwrites it after step 5).
    v3 <- load k                            # (1)  live: {v3} = 32 bits

    # Steps 2-3: Binary-tree dispatch separating k in {1, 2} from k in {3, 4}.
    v2 <- (v3 <= 2)                         # (2)  live: {v2, v3} = 64 bits
    br_true v2, L_12                        # (3)  live: {v3} = 32 bits (v2 dead)

    # --- Branch k in {3, 4} ---
    v2 <- (v3 == 4)                         # (4)  live: {v2, v3} = 64 bits
    br_true v2, L_4                         # (5)  live: {} = 0 bits (v2, v3 dead)

    # Leaf k = 3:
    v0 <- load B[0, 0]                      # (6)  live: {v0} = 32 bits
    v1 <- load B[1, 0]                      # (7)  live: {v0, v1} = 64 bits
    v2 <- load B[2, 0]                      # (8)  live: {v0, v1, v2} = 96 bits
    return (v0, v1, v2)                     # (9)  k = 3 total: 9 steps

L_4:
    # Leaf k = 4:
    v0 <- load B[0, 0]                      # (6)  live: {v0} = 32 bits
    v1 <- load B[1, 0]                      # (7)  live: {v0, v1} = 64 bits
    v2 <- load B[2, 0]                      # (8)  live: {v0, v1, v2} = 96 bits
    v3 <- load B[3, 0]                      # (9)  live: {v0, v1, v2, v3} = 128 bits
    return (v0, v1, v2, v3)                 # (10) k = 4 total: 10 steps

L_12:
    # --- Branch k in {1, 2} ---
    v2 <- (v3 == 2)                         # (4)  live: {v2, v3} = 64 bits
    br_true v2, L_2                         # (5)  live: {} = 0 bits (v2, v3 dead)

    # Leaf k = 1:
    v0 <- load B[0, 0]                      # (6)  live: {v0} = 32 bits
    return (v0)                             # (7)  k = 1 total: 7 steps

L_2:
    # Leaf k = 2:
    v0 <- load B[0, 0]                      # (6)  live: {v0} = 32 bits
    v1 <- load B[1, 0]                      # (7)  live: {v0, v1} = 64 bits
    return (v0, v1)                         # (8)  k = 2 total: 8 steps
```

The algorithm uses no random draws, no loops, no retries, and no arithmetic operations beyond integer comparisons.

## 3. Exact Correctness on Every Eligible Basis Through Cutoff 4

Fix any eligible input: actual dimension `k` and precision setting `p` with `1 ≤ k ≤ p ≤ 4`, and any full-rank integer matrix `B ∈ ℤ^{k×k}` satisfying `det(B) ≠ 0` and `|B[i, j]| < 2^{b(p)}` for all `0 ≤ i, j < k`, where `b(p) = ⌈p/4⌉ + 16`.

1. **Exact coordinate bound.** For every `p ∈ {1, 2, 3, 4}`, `⌈p/4⌉ = 1`, so `b(p) = 17`. Because every entry `B[i, j]` is an integer with `|B[i, j]| < 2¹⁷ = 131,072`, every entry satisfies
   ```
   |B[i, j]| ≤ 2¹⁷ − 1 = 131,071.
   ```
   In particular, every coordinate fits losslessly inside signed 32-bit registers (`[-2³¹, 2³¹ − 1]`), with `14` bits of signed headroom (`131,071 < 2³¹ − 1`). Every comparison operand (`k ∈ {1, 2, 3, 4}`) and boolean predicate (`0` or `1`) likewise fits in `int32`.

2. **Lattice membership (`v ∈ L`).** On every `k ∈ {1, 2, 3, 4}`, the binary-tree dispatch selects the unique leaf matching `k`:
   - `k = 1`: `v3 <= 2` is true, `v3 == 2` is false → executes leaf `k = 1` and returns `(B[0, 0]) = B · e₁`.
   - `k = 2`: `v3 <= 2` is true, `v3 == 2` is true → executes leaf `L_2` and returns `(B[0, 0], B[1, 0]) = B · e₁`.
   - `k = 3`: `v3 <= 2` is false, `v3 == 4` is false → executes leaf `k = 3` and returns `(B[0, 0], B[1, 0], B[2, 0]) = B · e₁`.
   - `k = 4`: `v3 <= 2` is false, `v3 == 4` is true → executes leaf `L_4` and returns `(B[0, 0], B[1, 0], B[2, 0], B[3, 0]) = B · e₁`.
   In every case, `v = B · e₁` is an integer linear combination of the columns of `B` with coefficient vector `e₁ = (1, 0, …, 0)^T ∈ ℤ^k`, so `v ∈ L = B · ℤ^k`.

3. **Nonzeroness (`v ≠ 0`).** Because `B` is full-rank (`det(B) ≠ 0`), its columns are linearly independent over `ℝ`, so its first column cannot be the zero vector: `v = B[:, 0] ≠ 0`.

4. **Euclidean length bound (`‖v‖₂ ≤ γ · d^{1/k}` with `γ = 262,142`).** Since `v` has `k ≤ 4` integer coordinates each of magnitude at most `131,071`,
   ```
   ‖v‖₂ = ( ∑_{i=0}^{k-1} B[i, 0]² )^{1/2} ≤ √k · 131,071 ≤ √4 · 131,071 = 2 · 131,071 = 262,142.
   ```
   Because `B ∈ ℤ^{k×k}` is an integer matrix with `det(B) ≠ 0`, its covolume `d = |det(B)|` is a positive integer, so `d ≥ 1` and `d^{1/k} ≥ 1`. Hence
   ```
   ‖v‖₂ ≤ 262,142 ≤ 262,142 · d^{1/k} = γ · d^{1/k}
   ```
   deterministically (`Pr_ω = 1 ≥ 99/100`) for every eligible basis through cutoff `n = 4` (and hence also through cutoff `2`).

5. **Tightness of `γ = 262,142` for first-column outputs.** For `k = p = 4`, the eligible basis with columns `(131071, 131071, 131071, 131070)^T`, `(1, 1, 1, 1)^T`, `(0, 1, 0, 0)^T`, `(0, 0, 1, 0)^T` satisfies `|B[i, j]| ≤ 131,071`, `|det(B)| = 1`, and `‖B[:, 0]‖₂ = √(3 · 131071² + 131070²) = √68,718,166,023 ≈ 262,141.50000143 > 262,141`, so `262,142` is the exact tight integer ceiling for returning `B[:, 0]`.

## 4. Exact Worst-Case Work Bound: `W = 10` Steps

Every execution path is straight-line and loop-free with zero retries and zero random draws. Summing every elementary instruction along all four possible paths:

| Path (`k`) | `load k` | `cmp` | `br_true` | `load B[i, 0]` | `return` | Total steps |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `k = 1` | `1` | `2` (`<= 2`, `== 2`) | `2` | `1` | `1` | **`7`** |
| `k = 2` | `1` | `2` (`<= 2`, `== 2`) | `2` | `2` | `1` | **`8`** |
| `k = 3` | `1` | `2` (`<= 2`, `== 4`) | `2` | `3` | `1` | **`9`** |
| `k = 4` | `1` | `2` (`<= 2`, `== 4`) | `2` | `4` | `1` | **`10`** |

The exact worst-case step count over all eligible bases through cutoff `4` is `max(7, 8, 9, 10) = 10 ≤ W = 10`, well within the `2⁴⁸` cap.

*(Optimality note under separate 2-step compare+branch: any binary decision tree over `k ∈ {1, 2, 3, 4}` with leaf depth `d_k`, 2 steps per `(cmp, br)` test, `k` direct loads, plus `load k` and `return` satisfies `max_k (2 + 2 d_k + k) ≥ 10`, because `2 d_k + k ≤ 7` would require integer depths `d_4 ≤ 1, d_3 ≤ 2, d_2 ≤ 2, d_1 ≤ 3`, giving `∑_{k=1}^{4} 2^{-d_k} ≥ 2⁻¹ + 2⁻² + 2⁻² + 2⁻³ = 9/8 > 1` and violating Kraft's inequality `∑_{k=1}^{4} 2^{-d_k} ≤ 1`.)*

## 5. Exact Worst-Case Working Space Bound: `S = 128` Bits

Beyond the read-only input `(B, k)`, the algorithm allocates strictly four signed 32-bit registers `{v0, v1, v2, v3}` (`4 × 32 = 128` bits total):

| Execution phase | Live registers | Live bits | Allocated bits |
| :--- | :--- | :---: | :---: |
| Step 1 (`v3 <- load k`) | `{v3}` | `32` | `128` |
| Step 2 (`v2 <- (v3 <= 2)`) | `{v2, v3}` | `64` | `128` |
| Step 3 (`br_true v2, L_12`) | `{v3}` (`v2` dead after branch) | `32` | `128` |
| Step 4 (`v2 <- (v3 == 4)` or `(v3 == 2)`) | `{v2, v3}` | `64` | `128` |
| Step 5 (`br_true v2, ...`) | `{}` (both `v2, v3` dead after branch) | `0` | `128` |
| Leaf `k = 1` return | `{v0}` | `32` | `128` |
| Leaf `k = 2` return | `{v0, v1}` | `64` | `128` |
| Leaf `k = 3` return | `{v0, v1, v2}` | `96` | `128` |
| Leaf `k = 4` return | `{v0, v1, v2, v3}` | `128` | `128` |

At every single step of execution, both the total allocated working memory and the peak simultaneous live state (including the returned output vector and the explicit comparison predicate register `v2`) are at most **`128` bits** (`≤ S = 128`, well within the `2³²` cap).
