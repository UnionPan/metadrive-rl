"""Summarise closed-loop evaluations from AlpaSim's aggregated results.

AlpaSim clips its scored interval at the first incident or reference-corridor
departure. An at-fault collision or offroad in that interval fails the rollout,
otherwise the score is clipped relative progress. The optional full-horizon
table checks the raw post-handover metrics for incidents after the cutoff.
This reports per-run means with 95% confidence intervals from a cluster
bootstrap over scenes: rollouts of one scene are not independent, so scenes
are resampled and each contributes the mean of its rollouts. Rollouts aborted
by the simulator (e.g. CATK RPC failures) carry no metrics; they are excluded
and counted.

Usage:
    python -m metadrive_ais.evaluation.summarize <run-dir>[=label] ... \\
        [--common-scenes] [--paired LABEL_A LABEL_B] [--full-horizon-safety] [--out table.md]
"""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np

METRICS = (
    ("score", "score"),
    ("passed", "pass rate"),
    ("collision_at_fault", "at-fault collision"),
    ("offroad", "offroad"),
    ("progress", "progress"),
    ("dist_traveled_m", "distance (m)"),
)


def simulator_error(rollout: dict) -> bool:
    """Whether a results-summary rollout was aborted by the simulator."""
    return "error" in rollout["metrics"]


def raw_safety_events(folder: Path) -> dict[str, float | None]:
    """First off-road and front/lateral collision flags over all learned driving."""
    import polars as pl

    from metadrive_ais.data.asl import iter_entries

    with closing(iter_entries(folder / "rollout.asl")) as entries:
        meta = next(e.rollout_metadata for e in entries if e.HasField("rollout_metadata"))
    handover = meta.session_metadata.render_start_timestamp_us + meta.force_gt_duration
    data = pl.read_parquet(folder / "metrics.parquet").filter(
        pl.col("valid"), pl.col("timestamps_us") > handover
    )
    events = {
        "first_offroad_s": ("offroad",),
        "first_at_fault_collision_s": ("collision_front", "collision_lateral"),
    }
    expected = {name for names in events.values() for name in names}
    missing = expected.difference(data["name"].unique())
    if missing:
        raise ValueError(f"Missing post-handover metrics {sorted(missing)} in {folder}")
    positive = data.filter(pl.col("values") > 0)
    result = {}
    for name, metrics in events.items():
        stamp = positive.filter(pl.col("name").is_in(metrics))["timestamps_us"].min()
        result[name] = (stamp - handover) / 1e6 if stamp is not None else None
    return result


def full_horizon_safety(run_dir: Path, scenes: set[str] | None = None) -> dict[str, int]:
    counts = dict(scored=0, clean=0, offroad=0, collision=0, passes_with_incident=0)
    for f in sorted(run_dir.glob("**/aggregate/results-summary.json")):
        for row in json.loads(f.read_text())["rollouts"]:
            if simulator_error(row) or (scenes is not None and row["clipgt_id"] not in scenes):
                continue
            folder = f.parents[1] / "rollouts" / row["clipgt_id"] / row["rollout_id"]
            events = raw_safety_events(folder)
            offroad = events["first_offroad_s"] is not None
            collision = events["first_at_fault_collision_s"] is not None
            counts["scored"] += 1
            counts["clean"] += not (offroad or collision)
            counts["offroad"] += offroad
            counts["collision"] += collision
            counts["passes_with_incident"] += row["passed"] and (offroad or collision)
    return counts


def rollouts(run_dir: Path) -> tuple[list[dict], int]:
    """Scored rollouts of a run, and the number aborted by the simulator."""
    files = sorted(run_dir.glob("**/aggregate/results-summary.json"))
    if not files:
        raise FileNotFoundError(f"no results-summary.json under {run_dir}")
    out, aborted = [], 0
    for f in files:
        for r in json.loads(f.read_text())["rollouts"]:
            if simulator_error(r):
                aborted += 1
                continue
            out.append(
                {
                    "scene": r["clipgt_id"],
                    "score": r["score"],
                    "passed": float(r["passed"]),
                    **{k: r["metrics"][k] for k, _ in METRICS[2:]},
                }
            )
    return out, aborted


def bootstrap_ci(scene_values: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean over scenes, resampling scenes with replacement."""
    if len(scene_values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(scene_values, size=(n, len(scene_values)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def scene_means(rows: list[dict], key: str, scenes: list[str]) -> np.ndarray:
    return np.array([np.mean([r[key] for r in rows if r["scene"] == s]) for s in scenes])


def table(runs: dict[str, list[dict]], aborted: dict[str, int]) -> str:
    header = (
        "| run | scenes | rollouts | aborted | " + " | ".join(name for _, name in METRICS) + " |"
    )
    lines = [header, "|" + "---|" * (header.count("|") - 1)]
    for label, rows in runs.items():
        scenes = sorted({r["scene"] for r in rows})
        cells = []
        for key, _ in METRICS:
            values = scene_means(rows, key, scenes)
            lo, hi = bootstrap_ci(values)
            mean = values.mean()
            cells.append(f"{mean:.3g} [{lo:.3g}, {hi:.3g}]" if np.isfinite(lo) else f"{mean:.3g}")
        lines.append(
            f"| {label} | {len(scenes)} | {len(rows)} | {aborted[label]} | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines)


def paired(a: list[dict], b: list[dict], label: str) -> str:
    """Per-scene paired difference a - b on the scenes both completed."""
    scenes = sorted({r["scene"] for r in a} & {r["scene"] for r in b})
    lines = [f"Paired {label} over {len(scenes)} matched scenes:"]
    for key, name in METRICS:
        diff = scene_means(a, key, scenes) - scene_means(b, key, scenes)
        lo, hi = bootstrap_ci(diff)
        changed = int((np.abs(diff) > 1e-9).sum())
        lines.append(
            f"- {name}: {diff.mean():+.3g} [{lo:+.3g}, {hi:+.3g}] ({changed} scenes differ)"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", help="run directory, optionally run_dir=label")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--common-scenes",
        action="store_true",
        help="restrict every run to scenes that completed in all runs (matched comparison)",
    )
    parser.add_argument("--paired", nargs=2, metavar=("A", "B"), help="report A - B per scene")
    parser.add_argument(
        "--full-horizon-safety",
        action="store_true",
        help="also count incidents in the untruncated post-handover logs",
    )
    args = parser.parse_args()
    runs, aborted, directories = {}, {}, {}
    for spec in args.runs:
        path, _, label = spec.partition("=")
        label = label or Path(path).name
        runs[label], aborted[label] = rollouts(Path(path))
        directories[label] = Path(path)
    common = None
    if args.common_scenes:
        common = set.intersection(*({r["scene"] for r in rows} for rows in runs.values()))
        runs = {k: [r for r in rows if r["scene"] in common] for k, rows in runs.items()}
    text = table(runs, aborted)
    if args.paired:
        a, b = args.paired
        text += "\n\n" + paired(runs[a], runs[b], f"{a} − {b}")
    if args.full_horizon_safety:
        lines = [
            "Full post-handover logs for the included rollouts",
            "",
            "| run | rollouts | incident-free | off-road | at-fault collision | "
            "scored passes with later incidents |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for label, directory in directories.items():
            c = full_horizon_safety(directory, common)
            lines.append(
                f"| {label} | {c['scored']} | {c['clean']} | {c['offroad']} | {c['collision']} | "
                f"{c['passes_with_incident']} |"
            )
        text += "\n\n" + "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
