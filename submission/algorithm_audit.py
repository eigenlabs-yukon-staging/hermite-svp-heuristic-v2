"""Static audit of the submitted algorithm description. Candidate-owned evidence, not a check.

Reads algorithm.md from the snapshot and prints one JSON object describing it: its
size, the section headings it contains, and whether it appears to state a method
(pseudocode or a step list), a correctness argument, and the three work/space/length
quantities. It does NOT run any algorithm, sample bases or run Lean.
"""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path("/snapshot/files")
path = ROOT / "algorithm.md"
raw = path.read_bytes()
text = raw.decode("utf-8", errors="replace")
low = text.lower()

headings = re.findall(r"(?m)^#{1,6}\s+(.+?)\s*$", text)
fenced_blocks = text.count("```") // 2

print(json.dumps({
    "algorithm_md_sha256": hashlib.sha256(raw).hexdigest(),
    "chars": len(text),
    "words": len(text.split()),
    "headings": headings[:40],
    "code_or_pseudocode_blocks": fenced_blocks,
    "mentions_method": bool(fenced_blocks) or ("algorithm" in low) or ("for " in low) or ("return" in low),
    "mentions_correctness": ("nonzero" in low) and ("lattice" in low),
    "mentions_length_bound": ("||v||" in text) or ("length" in low) or ("gamma" in low) or ("γ" in text),
    "mentions_work": ("step" in low) or ("work" in low) or ("w =" in low),
    "mentions_space": ("space" in low) or ("bits" in low) or ("s =" in low),
    "ran_algorithm": False,
    "ran_lean": False,
}, ensure_ascii=True, sort_keys=True))
