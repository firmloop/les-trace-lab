#!/usr/bin/env python3
"""Build the static ModelScope Studio page from checked-in JSON reports."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
STUDIO = ROOT / "studio"


def load(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def main() -> None:
    template = (STUDIO / "template.html").read_text(encoding="utf-8")
    replacements = {
        "__BUDGET__": load("reports/budget24_pareto.json"),
        "__CAL__": load("reports/runtime_calibration.json"),
        "__REAL__": load("reports/real_trace_results.json"),
        "__SPEED__": load("reports/end_to_end_speed.json"),
        "__MULTI__": load("reports/multi_budget_pareto.json"),
    }
    html = template
    for token, data in replacements.items():
        html = html.replace(token, json.dumps(data, ensure_ascii=False))
    out = STUDIO / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()