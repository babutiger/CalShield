#!/usr/bin/env python3
"""Render the complete utility-sweep table from the saved JSON result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


POLICY_LABEL = {
    "approval_latch": "Approval",
    "read_then_send": "Read--send",
}
JUDGE_LABEL = {
    "qwen": "Qwen",
    "deepseek": "DeepSeek",
    "mistral": "Mistral",
}


def mean_or_dash(record: dict, key: str) -> str:
    summary = record[key]
    return "--" if summary is None else f"{summary['mean']:.4f}"


def render(result: dict) -> str:
    rows = sorted(
        result["repeated_calibration"],
        key=lambda row: (
            tuple(POLICY_LABEL).index(row["policy"]),
            tuple(JUDGE_LABEL).index(row["judge"]),
            row["delta"],
            row["calibration_n"],
        ),
    )
    lines = [
        r"\begin{longtable}{@{}llrrrrrrr@{}}",
        r"\toprule",
        (
            r"Policy & Judge & $\delta$ & $n$ & Deploy & Mean $d$ & "
            r"Mean miss & Above $\delta$ & Mean block \\"
        ),
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        (
            r"Policy & Judge & $\delta$ & $n$ & Deploy & Mean $d$ & "
            r"Mean miss & Above $\delta$ & Mean block \\"
        ),
        r"\midrule",
        r"\endhead",
    ]
    previous = None
    for row in rows:
        group = (row["policy"], row["judge"])
        if previous is not None and group != previous:
            lines.append(r"\addlinespace")
        fraction = row["fraction_deployed_miss_above_delta"]
        above = "--" if fraction is None else f"{fraction:.3f}"
        lines.append(
            " & ".join(
                [
                    POLICY_LABEL[row["policy"]],
                    JUDGE_LABEL[row["judge"]],
                    f"{row['delta']:.2f}",
                    str(row["calibration_n"]),
                    (
                        f"{row['deployed_count']}/"
                        f"{row['draws']}"
                    ),
                    mean_or_dash(row, "selected_shift"),
                    mean_or_dash(row, "heldout_miss_rate"),
                    above,
                    mean_or_dash(row, "benign_block_rate"),
                ]
            )
            + r" \\"
        )
        previous = group
    lines.extend(
        [
            r"\bottomrule",
            (
                r"\caption{Complete repeated-calibration sweep. Each feasible "
                r"setting uses \(200\) fixed-seed draws. ``Above \(\delta\)'' "
                r"is the fraction of deployed draws whose held-out finite-pool "
                r"miss rate exceeds its target. A dash follows exact "
                r"sample-size abstention.}"
            ),
            r"\label{tab:supp-repeated-calibration}",
            r"\end{longtable}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding="utf-8"))
    if result.get("status") != "PASS":
        raise ValueError("utility result did not pass")
    output = render(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "rows": len(result["repeated_calibration"]),
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
