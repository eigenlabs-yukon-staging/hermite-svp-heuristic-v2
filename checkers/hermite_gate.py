"""Organizer-owned structural gate for the Hermite-SVP (heuristic) challenge.

Reads one declared certificate (cutoff, worst-case step bound W, space bound S in
bits, and the length multiplier gamma as an exact rational) from stdin and checks
only what is decidable by arithmetic, with no execution and no machine model: that
the claimed quantities are present, well formed and in range. It then reports the
three Pareto axes W, S and gamma for scoring.

It deliberately does NOT re-derive W or S: the submission is an algorithmic
description, not a program for a fixed machine, so the worst-case step count W and
the working-space bound S are claims the REVIEWER assesses from the description and
its argument. A pass here only binds the score axes to a well-formed certificate; it
does not establish that the algorithm meets the guarantee within W, S and gamma.
"""
import json
import math
import sys

TWO_48 = 2 ** 48            # cap on the worst-case step bound W
TWO_32 = 2 ** 32            # cap on the space bound S (bits)
TEN_18 = 10 ** 18           # cap on gamma numerator / denominator


def fail(msg, cutoff=0):
    return {
        "passed": False, "cutoff": cutoff,
        "W": 1, "S": 1, "gamma": 1,
        "message": msg[:180],
    }


inputs = json.load(sys.stdin)
cutoff = inputs["cutoff"]
cycles = inputs["cycles"]
space_bits = inputs["space_bits"]
gnum = inputs["gamma_numerator"]
gden = inputs["gamma_denominator"]

# --- range checks: the only things arithmetic can decide ---------------------
if not (2 <= cutoff <= 1024):
    print(json.dumps(fail("cutoff n must be an integer in [2, 1024]", cutoff))); sys.exit(0)
if not (1 <= cycles <= TWO_48):
    print(json.dumps(fail("worst-case step bound W must be an integer in [1, 2^48]", cutoff))); sys.exit(0)
if not (1 <= space_bits <= TWO_32):
    print(json.dumps(fail("space bound S must be an integer in [1, 2^32] bits", cutoff))); sys.exit(0)
if not (1 <= gnum <= TEN_18 and 1 <= gden <= TEN_18):
    print(json.dumps(fail("gamma numerator and denominator must be integers in [1, 10^18]", cutoff))); sys.exit(0)

gamma_axis = math.ceil(gnum / gden)  # scorer rounds gamma up to an integer

print(json.dumps({
    "passed": True,
    "cutoff": cutoff,
    "W": cycles,
    "S": space_bits,
    "gamma": gamma_axis,
    "message": "certificate is well-formed: cutoff, W, S and gamma are in range; the reviewer assesses whether the algorithm meets them",
}, ensure_ascii=True))
