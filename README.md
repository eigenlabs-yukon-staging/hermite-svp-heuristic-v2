# Hermite-SVP Challenge — heuristic (llm-verifier) edition

Find short, nonzero lattice vectors under time and space bounds. Submit an
**algorithmic description** and a tuple `(n, W, S, γ)`; the algorithm must return, on
every eligible integer basis through cutoff `n`, a nonzero lattice vector of length at
most `γ · det(B)^{1/k}` with at least 99% success, within a worst-case `W` steps and
`S` bits of working space.

This is the Lean Hermite-SVP challenge, recreated so that a submission is a plain
algorithm — pseudocode or precise prose, targeting no particular machine — and the
universal guarantee may be argued with **heuristics** (average-case, asymptotic,
empirical, standard lattice heuristics) instead of a machine-checked Lean proof. A
protected checker range-checks the certificate; an LLM reviewer judges the algorithm
and its heuristic argument.

- Full rules and scoring: [`rules.md`](rules.md).
- Preparing a submission: [`AGENTS.md`](AGENTS.md).
- This track certifies **cutoff 4** and competes on the Pareto frontier
  minimizing `(W, S, γ)`. Baseline: the deterministic first-column starter,
  `(4, 28, 3776, 2^18)`.

See `submission/` for the starting submission you edit: `algorithm.md` (the algorithm
and the guarantee argument that replaces the Lean proof), `submission.json` (claim +
the `hermite_gate` certificate check), and `algorithm_audit.py` (static audit).
