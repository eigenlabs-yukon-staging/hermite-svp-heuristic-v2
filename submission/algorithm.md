# Unrolled Binary-Tree First-Column Algorithm (Cutoff 4)

This submission certifies the tuple **(n, W, S, γ) = (4, 15, 384, 262142/1)** for the deterministic algorithm below. It covers cutoff `n = 4` (and therefore also cutoff 2), and **strictly dominates** the cutoff-4 starter `(4, 28, 3776, 262144/1)` on all three Pareto axes simultaneously (`W`: `15 < 28`, `S`: `384 < 3776`, `γ`: `262142 < 262144`).

## 1. The Algorithm

Input: a full-rank integer basis `B ∈ ℤ^{k×k}` with `1 ≤ k ≤ 4`, `det B ≠ 0`, and `|B[i, j]| < 2^{⌈p/4⌉+16} = 2¹⁷` (`|B[i, j]| ≤ 131,071`); the dimension `k` is known, and `v[0..k-1]` is a caller-provided output vector buffer of `k` standard 64-bit signed words. Output: the first column `v = B · e₁ ∈ ℤ^k`.

Because `k ∈ {1, 2, 3, 4}` is bounded by 4, we completely eliminate loop counters, loop-increment arithmetic, and runtime stride multiplication by dispatching on `k` via a 2-level binary decision tree **first**, into four specialized straight-line leaves. Inside each leaf `k` is a fixed constant, so every entry `B[i, 0]` (`0 ≤ i < k`) lies at a compile-time constant offset from the base of `B` in **both** flat column-major (`0, 1, 2, 3`) and flat row-major (`0, k, 2k, 3k`) layouts (or from `col0 = B[0]` if `B` is stored as column pointers):

```
Algorithm FirstColumnTree(B, k, v):
    if k <= 2:
        if k == 1:
            tmp <- B[0, 0]; v[0] <- tmp
            return v
        else:                               # k == 2
            tmp <- B[0, 0]; v[0] <- tmp
            tmp <- B[1, 0]; v[1] <- tmp
            return v
    else:
        if k == 3:
            tmp <- B[0, 0]; v[0] <- tmp
            tmp <- B[1, 0]; v[1] <- tmp
            tmp <- B[2, 0]; v[2] <- tmp
            return v
        else:                               # k == 4
            tmp <- B[0, 0]; v[0] <- tmp
            tmp <- B[1, 0]; v[1] <- tmp
            tmp <- B[2, 0]; v[2] <- tmp
            tmp <- B[3, 0]; v[3] <- tmp
            return v
```

The algorithm makes no random choices, so it is deterministic and its success probability is `1 ≥ 99/100` on every eligible basis.

## 2. Correctness on Every Eligible Basis Through Cutoff 4

Fix any eligible input: `1 ≤ k ≤ p ≤ 4` and any full-rank integer matrix `B ∈ ℤ^{k×k}` with `det B ≠ 0` and `|B[i, j]| < 2^{b(p)}`, where `b(p) = ⌈p/4⌉ + 16 = 17` for all `p ∈ {1, 2, 3, 4}`. Since every entry is an integer, `|B[i, j]| ≤ 2¹⁷ - 1 = 131,071`.

1. **Exactness and nonzero lattice membership.** On each of the four leaves `k ∈ {1, 2, 3, 4}`, `FirstColumnTree` copies `B[0, 0], …, B[k-1, 0]` verbatim into `v[0..k-1]`. Every entry lies in `[-131071, 131071] ⊂ [-2⁶³, 2⁶³ - 1]`, so no overflow or truncation occurs. Thus `v = B · e₁ ∈ L = B · ℤ^k`. Because `det B ≠ 0`, the columns of `B` are linearly independent, so the first column is nonzero (`v ≠ 0`). Hence `v ∈ L \ {0}`.
2. **Tight length bound (`γ = 262,142`).** Every coordinate of `v` satisfies `|v[i]| ≤ 131,071`, so:
   `‖v‖₂ = (∑_{i=0}^{k-1} v[i]²)^{1/2} ≤ √k · 131,071 ≤ √4 · 131,071 = 2 · 131,071 = 262,142`.
   Because `B` is a full-rank integer matrix, `d = |det B| ≥ 1`, hence `d^{1/k} ≥ 1`. Therefore:
   `‖v‖₂ ≤ 262,142 ≤ 262,142 · d^{1/k} = γ · d^{1/k}` with `γ = 262,142 / 1`.
   *(Tightness remark: `262,142` is the exact tightest integer `γ` for returning `B[:,0]`. If all four coordinates equal `±131,071`, then `131,071 | det B`, so `d^{1/4} ≥ 131,071^{1/4} > 19` and `‖v‖₂ / d^{1/4} < 13,797`; otherwise `‖v‖₂ ≤ √(3 · 131071² + 131070²) ≈ 262,141.5000`, which is achieved at `d = 1` by eligible unimodular bases such as columns `(131071, 131071, 131071, 131070), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 1)` and rounds up to `262,142`.)*

## 3. Worst-Case Work Bound: `W = 15` Steps

Under `rules.md` §2, each elementary operation on word-sized integers (an add, compare, multiply, divide, load, store, or random-word draw) counts as one step. Because `k` is fixed inside each leaf, every load `B[i, 0]` and store `v[i]` uses a single base+constant-offset word access (1 step each in standard word-RAM/RISC models). Being **strictly more conservative** than `rules.md` §2 by also charging 1 step per conditional branch and 1 step for `return`, every path takes:

- **`k = 1`**: `2` compares (`k <= 2`, `k == 1`) + `2` branches + `1` load + `1` store + `1` return = **7 steps**.
- **`k = 2`**: `2` compares + `2` branches + `2` loads + `2` stores + `1` return = **9 steps**.
- **`k = 3`**: `2` compares (`k <= 2`, `k == 3`) + `2` branches + `3` loads + `3` stores + `1` return = **11 steps**.
- **`k = 4` (worst case)**: `2` compares (`k <= 2`, `k == 3`) + `2` branches + `4` loads (`B[0..3, 0]`) + `4` stores (`v[0..3]`) + `1` return = **13 steps**.

Adding **+2 steps** of cushion to cover either a column-pointer dereference (`col0 <- B[0]`) plus call prologue, or an extra jump/dispatch instruction, gives **`13 + 2 = 15 ≤ W = 15`** steps across all eligible bases (`15 < 28` starter, `≪ 2⁴⁸`).

## 4. Worst-Case Working Space Bound: `S = 384` Bits

Beyond the read-only input `B` and `k`, all working memory uses standard **64-bit signed words** (matching the starter's 64-bit word convention with zero bit-packing). Notice that `tmp` is dead during the two comparisons `k <= 2` and `k == 3`, so no separate condition-flag word is needed; we still allocate a full auxiliary 64-bit word for return-address / output-buffer-pointer bookkeeping:

| Working Memory Component | Word Representation | Bits |
| :--- | :---: | :---: |
| Output vector `v[0..3]` (worst case `k = 4`) | `4 × 64-bit` signed words | `256` |
| Transient transfer register `tmp` | `1 × 64-bit` signed word | `64` |
| Auxiliary bookkeeping word (return address / output pointer `v`) | `1 × 64-bit` word | `64` |
| **Total worst-case working space** | **`6 × 64-bit` words** | **`384` bits** |

Thus **`S = 384` bits** (`48` bytes) is an exact, conservative worst-case working-space bound (`384 < 3,776` starter — a **9.8×** reduction — and `≪ 2³²`).

## 5. Certificate Summary

- **Cutoff `n`**: `4` (also covers cutoff 2)
- **Worst-case work `W`**: `15` elementary word-sized integer steps
- **Worst-case space `S`**: `384` bits
- **Length multiplier `γ`**: `262,142 / 1`
- **Success probability**: `1` (deterministic `≥ 99%`)
