"""Blinded Coding-Agent downstream A/B evaluation aggregation.

Consumes JSONL judgments from blind reviewers comparing:
  - arm A: bare vague prompt
  - arm B: DevLex MCP grounding + disambiguation constraints

Reports win/tie/loss rates, per-domain breakdown, paired score deltas with
bootstrap 95% CI, terminology consistency, and interaction-turn reduction.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


VALID_WINNERS = {"a", "b", "tie"}


def validate_ab_record(row: dict[str, Any]) -> None:
    if "task_id" not in row or not str(row["task_id"]).strip():
        raise ValueError("task_id is required")
    winner = str(row.get("winner", "")).lower()
    if winner not in VALID_WINNERS:
        raise ValueError(f"winner must be one of {sorted(VALID_WINNERS)}, got {row.get('winner')!r}")
    scores = row.get("scores") or {}
    for arm in ("a", "b"):
        if not isinstance(scores.get(arm), dict) or not scores[arm]:
            raise ValueError(f"scores.{arm} must be a non-empty mapping")


def paired_bootstrap_ci(
    deltas: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 1234,
) -> dict[str, float] | None:
    if not deltas:
        return None
    n = len(deltas)
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        means.append(sum(deltas[i] for i in idx) / n)
    means.sort()
    lo = means[int(0.025 * (n_resamples - 1))]
    hi = means[int(0.975 * (n_resamples - 1))]
    return {
        "mean": round(sum(deltas) / n, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
    }


def evaluate_agent_ab(records: list[dict[str, Any]]) -> dict[str, Any]:
    for row in records:
        validate_ab_record(row)
    if not records:
        raise ValueError("At least one A/B judgment record is required")
    winner_counts: Counter[str] = Counter()
    by_type: dict[str, Counter[str]] = defaultdict(Counter)
    score_deltas: dict[str, list[float]] = defaultdict(list)
    turn_deltas: list[float] = []
    consistency_deltas: list[float] = []
    by_domain_scores: dict[str, list[float]] = defaultdict(list)
    for row in records:
        winner = str(row["winner"]).lower()
        winner_counts[winner] += 1
        task_type = str(row.get("task_type") or row.get("domain") or "unknown")
        by_type[task_type][winner] += 1
        sa, sb = row["scores"]["a"], row["scores"]["b"]
        criteria = sorted(set(sa) & set(sb))
        for key in criteria:
            delta = float(sa[key]) - float(sb[key])
            score_deltas[key].append(delta)
            if key in {"terminology_accuracy", "task_quality", "overall"}:
                by_domain_scores[task_type].append(delta)
        turns = row.get("turns")
        if isinstance(turns, dict) and turns.get("a") is not None and turns.get("b") is not None:
            turn_deltas.append(float(turns["a"]) - float(turns["b"]))
        cons = row.get("terminology_consistent")
        if isinstance(cons, dict) and cons.get("a") is not None and cons.get("b") is not None:
            consistency_deltas.append(float(bool(cons["a"])) - float(bool(cons["b"])))
    n = len(records)
    total_turns_b = [
        float(row["turns"]["b"])
        for row in records
        if isinstance(row.get("turns"), dict) and row["turns"].get("b") is not None
    ]
    total_turns_a = [
        float(row["turns"]["a"])
        for row in records
        if isinstance(row.get("turns"), dict) and row["turns"].get("a") is not None
    ]
    turn_reduction_pct = None
    if turn_deltas and sum(total_turns_a) > 0:
        turn_reduction_pct = round(100.0 * sum(turn_deltas) / sum(total_turns_a), 2)
    return {
        "judgments": n,
        "unique_tasks": len({str(row["task_id"]) for row in records}),
        "win_rate_a": round(winner_counts["a"] / n, 4),
        "win_rate_b": round(winner_counts["b"] / n, 4),
        "tie_rate": round(winner_counts["tie"] / n, 4),
        "by_task_type": {
            t: {
                "n": sum(c.values()),
                "win_rate_a": round(c["a"] / max(1, sum(c.values())), 4),
                "win_rate_b": round(c["b"] / max(1, sum(c.values())), 4),
                "tie_rate": round(c["tie"] / max(1, sum(c.values())), 4),
            }
            for t, c in sorted(by_type.items())
        },
        "score_deltas_a_minus_b": {
            k: {
                "mean": round(sum(v) / len(v), 4),
                "ci95": paired_bootstrap_ci(v),
            }
            for k, v in sorted(score_deltas.items())
        },
        "terminology_consistency_delta": (
            paired_bootstrap_ci(consistency_deltas) if consistency_deltas else None
        ),
        "mean_turns_a": round(sum(total_turns_a) / len(total_turns_a), 2) if total_turns_a else None,
        "mean_turns_b": round(sum(total_turns_b) / len(total_turns_b), 2) if total_turns_b else None,
        "turn_reduction_pct": turn_reduction_pct,
        "turn_delta_ci95": paired_bootstrap_ci(turn_deltas) if turn_deltas else None,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Judge records JSONL.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    rows = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = evaluate_agent_ab(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
