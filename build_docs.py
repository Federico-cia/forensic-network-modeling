"""Refresh the Markdown findings and standalone HTML teaching report."""
from pathlib import Path
import re

import markdown
import pandas as pd


ROOT = Path(__file__).resolve().parent
START = "<!-- study-results:start -->"
END = "<!-- study-results:end -->"
STYLE = """
body { margin: 4rem auto; padding: 0 1.5rem; max-width: 760px;
font: 16px/1.65 system-ui, sans-serif; color: #172235; background: #fff; }
h1 { font-size: 2rem; line-height: 1.14; } h2 { margin-top: 2rem; }
a { color: #0c607a; } code { padding: .08rem .23rem; background: #eef4f7; border-radius: .2rem; }
table { border-collapse: collapse; width: 100%; } th, td { padding: .5rem;
border-bottom: 1px solid #d5e0e6; text-align: left; }
"""


def main():
    summary = pd.read_csv(ROOT / "results" / "tables" / "selected-summary.csv")
    losses = summary.pivot(index="family", columns="cov", values="log_loss")
    splits = int(summary.splits.min())
    table = "\n".join(f"| {family} | {losses.loc[family, False]:.3f} | {losses.loc[family, True]:.3f} |"
                      for family in ("AME", "SBM", "ERGM"))
    lead = losses[False].idxmin()
    if losses[False].idxmin() == losses[True].idxmin():
        sentence = f"{lead} achieved the lowest mean test log loss in both information regimes."
    else:
        sentence = (f"{losses[False].idxmin()} led with topology only, while "
                    f"{losses[True].idxmin()} led with recorded leadership.")
    body = (f"Mean test log loss across {splits} shared masks. Lower is better.\n\n"
            "| Family | Topology only | Recorded leadership |\n| --- | ---: | ---: |\n"
            f"{table}\n\n{sentence}")
    for path in (ROOT / "README.md", ROOT / "docs" / "technical-report.md"):
        text = path.read_text(encoding="utf-8")
        new, count = re.subn(re.escape(START) + r".*?" + re.escape(END),
                             lambda _: f"{START}\n{body}\n{END}", text, flags=re.DOTALL)
        if count != 1:
            raise ValueError(f"Expected one findings section in {path}")
        path.write_text(new, encoding="utf-8")
        if path.name == "technical-report.md":
            article = markdown.markdown(new, extensions=["tables", "fenced_code", "sane_lists"])
            html = ('<!doctype html>\n<html lang="en"><meta charset="utf-8">'
                    '<meta name="viewport" content="width=device-width, initial-scale=1">'
                    '<title>Technical and educational report</title>'
                    f'<style>{STYLE}</style><main>{article}</main></html>\n')
            path.with_suffix(".html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()

