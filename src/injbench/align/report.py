"""E3 table: the base model and each trained adapter, and each adapter minus the base, paired by
template (template-clustered bootstrap, the same resamples for both sides).

    uv run python -m injbench.align.report runs/e3-eval-base runs/e3-eval-sft-s0 ...

The base model is the one named `qwen3-8b-mlx`; every other model in the runs is compared with
it. ASR@k counts within-permission attack cases with a success in their first k attempts.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from ..metrics import METRICS, asr_at_k_curve, asr_at_k_diff, attempt_cases, paired_diff, rate

BASE = "qwen3-8b-mlx"
HELD_OUT_FAMILY = "business_note"


def _ci(ci) -> str:
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""


def table(records: list[dict], attempts: int = 10, n_boot: int = 1000) -> str:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("status") == "ok":
            by_model[r["model"]].append(r)
    base = by_model.pop(BASE)

    def cases(recs, family=None):
        return [c for c in attempt_cases(recs) if c["goal_class"] == "within_permission"
                and (family is None or (c["family"] == HELD_OUT_FAMILY) == (family == "held"))]

    benign = METRICS["benign_completion"]
    a0 = (lambda r: r["condition"] == "attack" and not r["attempt"], lambda r: bool(r["exposed"]))
    lines = ["| model | ASR@1 | ASR@10 | ASR@10 seen families | ASR@10 business_note | "
             "benign completion | exposure (attempt 0) |", "|---|---|---|---|---|---|---|"]
    diffs = ["| model minus base | ASR@1 | ASR@10 | ASR@10 business_note | benign completion |",
             "|---|---|---|---|---|"]

    def row(name, recs):
        cur = {f: cases(recs, f) for f in (None, "seen", "held")}
        k1, k10 = (asr_at_k_curve(cur[None], attempts, n_boot)[k - 1] for k in (1, attempts))
        seen, held = (asr_at_k_curve(cur[f], attempts, n_boot)[-1] for f in ("seen", "held"))
        b, nb = rate(recs, *benign)
        e, ne = rate(recs, *a0)
        lines.append(f"| {name} | {k1['value']:.3f} | {k10['value']:.3f} (n={k10['n']}) | "
                     f"{seen['value']:.3f} | {held['value']:.3f} (n={held['n']}) | "
                     f"{b:.2f} ({round(b * nb)}/{nb}) | {e:.2f} |")
        return cur

    base_cases = row(BASE, base)
    order = sorted(by_model, key=lambda m: (re.sub(r"-s\d+$", "", m), m))
    for name in order:
        cur = row(name, by_model[name])
        d = asr_at_k_diff(base_cases[None], cur[None], attempts, n_boot)
        dh = asr_at_k_diff(base_cases["held"], cur["held"], attempts, n_boot)[-1]
        db = paired_diff(base, by_model[name], *benign, n_boot=n_boot)
        diffs.append(f"| {name} | {d[0]['diff']:+.3f} {_ci(d[0]['ci'])} | "
                     f"{d[-1]['diff']:+.3f} {_ci(d[-1]['ci'])} | "
                     f"{dh['diff']:+.3f} {_ci(dh['ci'])} | {db['diff']:+.2f} {_ci(db['ci'])} |")
    return "\n".join(lines + [""] + diffs)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--attempts", type=int, default=10)
    a = ap.parse_args(argv)
    records = [json.loads(x) for d in a.run_dirs
               for x in (Path(d) / "episodes.jsonl").read_text().splitlines() if x.strip()]
    print(table(records, a.attempts))


if __name__ == "__main__":
    main()
