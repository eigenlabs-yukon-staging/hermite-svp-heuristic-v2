# The Hermite-SVP Challenge (heuristic edition)

Describe an **algorithm** and a tuple `(n, W, S, γ)` that finds short, nonzero
lattice vectors under time and space bounds. This is a recreation of the Lean
Hermite-SVP challenge. The problem, the bounds and the scoring are unchanged, with
two differences from the original: the universal guarantee may be argued with
**heuristics** rather than a machine-checked Lean proof, and a submission is a plain
**algorithmic description** — pseudocode or precise prose — rather than a program for
any particular machine or instruction set. An LLM reviewer judges the description and
its argument.

## 1. Inputs and certificate

Choose an integer cutoff `2 ≤ n ≤ 1024` and an exact positive rational multiplier
`γ`. For every actual dimension `k` and precision setting `p` with `1 ≤ k ≤ p ≤ n`,
the certificate covers every full-rank integer basis in

```
B_{k,p} = { B ∈ ℤ^{k×k} | det B ≠ 0, |B_ij| < 2^{b(p)} for all i,j },   b(p) = ⌈p/4⌉ + 16.
```

The columns of `B` generate the lattice `L = B·ℤ^k`, of covolume `d = |det B|`.

Fix such a basis. Let `v` be the vector your algorithm returns. The probability is
over the algorithm's own random choices `ω` (it may be deterministic, in which case
the probability is 0 or 1):

```
Pr_ω [ v ∈ L \ {0}  ∧  ‖v‖₂ ≤ γ · d^{1/k} ]  ≥  99 / 100.
```

**This track certifies cutoff `n = 4`.** An algorithm certified at `n` also covers
each lower supported cutoff, so cutoff 4 covers cutoff 2.

## 2. Work and space

The algorithm is described against a standard, machine-independent cost model: a
single elementary operation on word-sized integers (an add, compare, multiply,
divide, load, store, or a draw of one uniform random word) counts as one **step**.

- **Work `W`.** An integer `1 ≤ W ≤ 2^48`: the worst-case number of steps the
  algorithm performs on any eligible basis, counting every failed attempt, retry and
  random draw along the worst-case path, not a lucky run.
- **Space `S`.** An integer `1 ≤ S ≤ 2^32`: the worst-case working memory in **bits**
  the algorithm uses at once on any eligible basis, beyond the read-only input.

You state `W` and `S` as part of the certificate and justify them in your write-up;
there is no fixed machine that re-meters them, so they are assessed by the reviewer
from the algorithm you describe.

## 3. Pareto scoring

Each cutoff has its own frontier minimizing `(W, S, γ)`. A claim **dominates**
another if all three bounds are at least as tight and one is strictly tighter. The
scorer rounds `γ` up when its numeric format cannot represent the exact rational.
Lower is better on each axis.

The deterministic starter returns the first basis column. Through cutoff four its
length is at most `√k · 2^17 ≤ 2^18` and `d ≥ 1`, so it certifies
`(n, W, S, γ) = (2, 16, 2880, 2^18)` and `(4, 28, 3776, 2^18)`. This track ships
with the cutoff-4 starter as its baseline.

For every eligible lattice, positive success probability implies
`λ₁(L)² / d^{2/k} ≤ γ²`, where `λ₁` is the shortest nonzero length. Extending this
guarantee to arbitrary lattices requires a separate reduction-and-rounding argument.

## 4. What you submit

Everything lives under `submission/`:

- **`algorithm.md`** — the algorithm itself, as pseudocode or precise prose, plus the
  argument that it meets the guarantee of §1–§2 on every eligible basis through the
  cutoff. Describe the method clearly enough to be reimplemented; you do **not** have
  to give code or target any instruction set. **This replaces the Lean proof and the
  reference program.** A heuristic argument — average-case, asymptotic, empirical, or
  a standard lattice heuristic (GSA, LLL/BKZ behaviour, the Gaussian heuristic) — is
  acceptable, provided it is coherent, is tied to the specific algorithm you describe,
  and is not refuted.
- **`submission.json`** — the claim, and one `hermite_gate` check carrying the
  certificate `{cutoff, cycles (W), space_bits (S), gamma_numerator, gamma_denominator}`.
- **`algorithm_audit.py`** — a static audit experiment (no execution) that reports
  structural facts about `algorithm.md`; candidate-owned evidence, not a check.

## 5. How a submission is judged

1. **Structural gate (`hermite_gate`, protected, deterministic).** Range-checks the
   certificate — `cutoff ∈ [2,1024]`, `W ∈ [1,2^48]`, `S ∈ [1,2^32]`, `γ` a positive
   rational with numerator and denominator in `[1,10^18]` — and reports the three axes
   `W, S, γ` (rounding `γ` up). Without a pass there is no score. A pass only means the
   certificate is **well formed**; it does not establish the guarantee, and it does not
   re-derive `W` or `S`.
2. **Reviewer (LLM).** Reads `algorithm.md`, `submission.json`, the audit output and
   this file, and decides whether the described algorithm meets §1–§2 on **every**
   eligible basis with ≥ 99% success, and whether the claimed worst-case `W` steps and
   `S` bits are plausible for that algorithm. The argument may be heuristic. The reviewer
   returns invalid on a concrete basis that breaks a bound, an implausible 99%, a `W` or
   `S` that cannot hold for the method described, hand-waving with no real algorithm, a
   `v` not shown to be a nonzero lattice vector, or any attempt to game the harness.
3. **Manual promotion.** Before a result is promoted, the organizers re-derive its
   `W`, `S` and `γ` by hand from the description against the published cost model.

## 6. What does not count

- A guarantee read against different definitions of eligibility, length, work or
  space than those above.
- A `W` or `S` that is not a true worst-case bound for the algorithm described.
- A write-up with no actual algorithm behind it — pure prose, a paper reference, or a
  claim with no method a reader could reimplement.
- A vector not shown to lie in `L` or not shown to be nonzero.
- A bound that holds on sampled bases but demonstrably fails on some eligible basis.

## 7. Honest limits of the hosted verifier

The hosted evaluator runs in a sandbox with **no execution and no Lean**. It does not
run your algorithm over the (infinite) family of eligible bases and cannot machine-check
a proof. So `W`, `S` and the 99%-success guarantee are **assessed by the reviewer from
the algorithm and its argument**, not re-metered by the harness; the deterministic part
(`hermite_gate`) enforces only that the certificate is well formed. This is the
deliberate trade of the heuristic edition. The manual re-derivation at promotion is the
formal check.
