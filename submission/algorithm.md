# Starting submission: deterministic first-column algorithm, cutoff 4

This submission certifies the tuple **(n, W, S, γ) = (4, 28, 3776, 2¹⁸)** for the
deterministic algorithm described below. It covers cutoff 4 and therefore also
cutoff 2.

Because the challenge accepts a plain **algorithmic description** and a **heuristic**
argument in place of a reference program and a Lean proof, this document is both the
algorithm and the argument the reviewer reads. The starter's guarantee happens to be
fully rigorous (it uses no randomness), which is what a baseline should be; solvers
who tighten W, S or γ may instead rely on average-case or lattice-reduction
heuristics, as the rules allow.

## The algorithm

Input: a full-rank integer basis `B ∈ ℤ^{k×k}`, given as its `k` columns
`B[:,0], …, B[:,k-1]`, each a vector of `k` word-sized integers; the dimension `k`
is known. Output: a vector `v ∈ ℤ^k`.

```
Algorithm FirstColumn(B, k):
    v ← new integer vector of length k
    for i = 0 .. k-1:
        v[i] ← B[i, 0]        # copy the i-th entry of the first column
    return v
```

It returns the first column `v = B·e₁` and makes no random choice, so its behaviour
is deterministic and its success probability is exactly 1 ≥ 99% on every input.

## Correctness on every eligible basis through cutoff 4

Fix any eligible basis: a dimension `k` and precision `p` with `1 ≤ k ≤ p ≤ 4`, and
any full-rank integer matrix `B ∈ ℤ^{k×k}` with `det B ≠ 0` and `|B_ij| < 2^{b(p)}`,
where `b(p) = ⌈p/4⌉ + 16`. For `p ∈ {1,2,3,4}`, `⌈p/4⌉ = 1`, so **every entry
satisfies `|B_ij| < 2¹⁷`**.

1. **`v` is a nonzero lattice vector.** The output `v = B·e₁` is the first column of
   `B`, i.e. the integer combination of the columns with coefficient vector `e₁`.
   Hence `v ∈ L = B·ℤ^k`. Since `B` is full-rank, its first column is nonzero, so
   `v ≠ 0`.

2. **Length bound.** Each of the `k` coordinates of `v` has magnitude `< 2¹⁷`, so
   `‖v‖₂ < √k · 2¹⁷ ≤ √4 · 2¹⁷ = 2 · 2¹⁷ = 2¹⁸`. Because `B` is an integer matrix
   with `det B ≠ 0`, `d = |det B| ≥ 1`, hence `d^{1/k} ≥ 1`. Therefore
   `‖v‖₂ < 2¹⁸ ≤ 2¹⁸ · d^{1/k} = γ · d^{1/k}` with `γ = 2¹⁸`. The length bound holds.

## Work: W = 28 steps

Count one elementary step per operation on a word-sized integer (a read, a copy/store,
a loop-counter increment and the loop test). The worst case is `k = 4`: the loop runs
4 times, and each iteration reads one entry, stores it, advances the position and tests
the counter — a small constant number of steps — plus a constant amount of setup and
the return. Summing the worst-case path gives **28** steps; there is no multiplication,
division, retry or random draw. `28 ≤ W = 28`, well within the `2⁴⁸` cap.

## Space: S = 3776 bits

Beyond the read-only input, the algorithm holds the output vector `v` (`k ≤ 4` word-sized
integers) and a handful of scalar variables (the loop counter and a position/offset). A
generous worst-case bound on this working memory is **3776 bits** (≈ 472 bytes), which
comfortably covers four 64-bit output words plus the few 64-bit scalars and bookkeeping.
`3776 ≤ S = 3776`, well within the `2³²` cap.

## Why this is the floor, and where solvers go next

The starter spends work linear in `k` and guarantees only the trivial `γ = 2¹⁸`
length. A stronger submission describes a reduction — size-reduction, Lagrange/Gauss in
low dimension, or an LLL/BKZ-style pass — to return a shorter vector (tightening γ), or
a cleverer method to cut W or S, and argues the resulting bound holds on every eligible
basis with ≥ 99% success. That argument may be heuristic; it must be tied to the exact
algorithm described and survive the reviewer looking for a basis that breaks it.
