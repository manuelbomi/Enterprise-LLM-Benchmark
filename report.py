"""
report.py — Benchmark Results Visualiser

OVERVIEW
--------
Reads one or more summary.json files produced by `bench.py run` and generates
a 2×2 comparison chart saved to docs/images/results.png.

The four panels show the metrics that matter most for a production decision:

  Accuracy          — does the model get the label right?
  P95 latency       — will the slowest 5 % of requests breach the SLO?
  Goodput           — how many CORRECT responses fit within the SLO per second?
  Cost / accepted   — what does each accepted output actually cost?

DESIGN NOTE
-----------
Cost and goodput together answer the enterprise question:
  "What is the cheapest way to meet our quality AND latency requirements?"

A model with 95 % accuracy but high latency may have lower goodput than a
99 %-accurate model at lower concurrency.  Plotting all four panels side by
side makes the trade-offs immediately visible.

USAGE
-----
  # Single run (rules baseline only):
  python report.py runs/rules/summary.json

  # Multi-model comparison (adds bars for each run):
  python report.py runs/rules/summary.json runs/base/summary.json \
                   runs/tuned/summary.json runs/frontier/summary.json

REQUIREMENTS
------------
  pip install matplotlib

OUTPUT
------
  docs/images/results.png  (overwritten on each call)
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def load_summaries(paths: list[str]) -> list[dict]:
    """
    Load and validate summary.json files.

    Validation
    ~~~~~~~~~~
    All runs must reference the same dataset_sha256.  Comparing runs on
    different dataset versions would produce meaningless numbers — this
    guard catches that mistake early.
    """
    summaries = [json.loads(Path(p).read_text()) for p in paths]
    assert summaries, 'Provide at least one summary.json path as argument'

    dataset_hashes = {r['dataset_sha256'] for r in summaries}
    assert len(dataset_hashes) == 1, (
        'All compared runs must use the same dataset.\n'
        f'Found {len(dataset_hashes)} distinct dataset_sha256 values: '
        + ', '.join(dataset_hashes)
    )

    return summaries


def plot_comparisons(summaries: list[dict]) -> None:
    """
    Draw a 2×2 panel chart and save it to docs/images/results.png.

    Panel behaviour when data is unavailable
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Some metrics (cost_per_accepted) may be None if cost parameters were not
    provided to bench.py.  Those runs are simply omitted from the relevant
    panel rather than plotting as zero — zero would imply free, which is wrong.
    A "Not measured" label is shown if no run has data for a panel.
    """
    # Metric definitions: (summary_key, human-readable title)
    panels = [
        ('accuracy',          'Exact label accuracy'),
        ('p95_seconds',       'P95 end-to-end latency (s)'),
        ('goodput',           'Accepted outputs / second'),
        ('cost_per_accepted', 'Estimated USD / accepted output'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')

    for ax, (key, title) in zip(axes.flat, panels):
        # Only include runs that actually measured this metric.
        measured = [r for r in summaries if r[key] is not None]

        if measured:
            names  = [r['name'] for r in measured]
            values = [r[key]    for r in measured]
            ax.bar(names, values)
            ax.tick_params(axis='x', rotation=15)
            ax.grid(axis='y', alpha=0.2)
        else:
            # Visually indicate missing data rather than showing an empty chart.
            ax.text(0.5, 0.5, 'Not measured',
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=12, color='grey')

        ax.set_title(title)

    fig.suptitle(
        'Recorded synthetic benchmark — not customer production traffic',
        fontsize=11,
        color='dimgrey',
    )

    out_path = Path('docs/images/results.png')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f'Chart saved → {out_path}')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    summaries = load_summaries(sys.argv[1:])
    plot_comparisons(summaries)
