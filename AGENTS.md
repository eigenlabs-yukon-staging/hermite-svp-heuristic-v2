<!-- llm-verifier:solver-guidance:begin -->
## Preparing a submission

Read the [solver guide](https://github.com/Layr-Labs/llm-verifier/blob/939a35dbb233c062ae514bd9abc62d3168eba1fc/docs/solving.md) and
[solver skill](https://github.com/Layr-Labs/llm-verifier/blob/939a35dbb233c062ae514bd9abc62d3168eba1fc/skills/llm-verifier-solver/SKILL.md)
from the same pinned verifier revision as this challenge.

- Use the challenge's verifier revision for `llm-verifier check --root .`.
- Run the final submission's declared computations through `intake`,
  `prepare-runtime`, and `experiments` without model credentials.
  `test-checkers` runs organizer fixtures, not your candidate's checks.
- Ask a fresh independent subagent to critique the complete final submission,
  protected rules, selected policies and evidence using the guide.
- Fix findings and rerun affected checks and review.
- Report results and omitted steps. Subagent critique is advisory;
  configured-provider review is separate. `simulate` does not judge correctness.
<!-- llm-verifier:solver-guidance:end -->

## This challenge specifically

- Put your algorithm and its argument in `submission/algorithm.md`: describe the
  method as pseudocode or precise prose (no particular machine or instruction set
  required), then argue it returns a short nonzero lattice vector on every eligible
  basis through the cutoff with ≥ 99% success, within your worst-case `W` steps and
  `S` bits. It replaces the Lean proof and may be heuristic, but must be tied to the
  exact algorithm you describe.
- Put your certificate in `submission/submission.json`'s `hermite_gate` check:
  `{cutoff, cycles (W), space_bits (S), gamma_numerator, gamma_denominator}`. The
  checker only range-checks it and reports the axes; it does not re-derive `W` or `S`.
- `W` is the worst-case step count and `S` the worst-case working-space bits under the
  machine-independent cost model in `rules.md` (one operation on word-sized integers,
  or one random-word draw, is one step). State honest worst-case bounds: the reviewer
  judges whether they hold for the algorithm you described.
- The hosted verifier does not execute anything or run Lean. Make the argument strong
  enough to survive a reviewer searching for an eligible basis that breaks a bound.
