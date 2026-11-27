#!/usr/bin/env python3
"""
Sobol' indices of the patient sensitivity analysis side by side across
patients.

Reads the finished sweep directories of
scripts/patient_sensitivity_analysis.py (one per patient, each with
spec.json and sobol.csv) and collects, for the run-level QoIs (--qois,
default DEFAULT_QOIS: the fit's objective profiled over the thresholds,
objective_star; the objective at the row thresholds, objective; the mean
post-op core Dice, dice_mean_core), the first-order and total-order
indices of every factor per patient. Per-session QoIs are not compared by
default because the patients' sessions differ; any QoI column of
sobol.csv can be named.

The sweeps must share their factors (same search space and threshold
mode); a sweep with other factors is refused. A QoI a sweep does not hold
is reported and skipped for that patient.

Output (--output-dir):
  sobol_across_patients.csv   one line per QoI, factor and patient: S1,
                              S1_conf, ST, ST_conf, n_blocks_used
  sobol_across_patients_summary.csv
                              one line per QoI and factor: the mean, the
                              standard deviation, the minimum and the
                              maximum of ST and of S1 over the patients
                              and the factor's rank by mean ST
  ST_<qoi>.pdf / .png         heat map of the total-order index, factors
                              (sorted by their mean over the patients) by
                              patients, the values written in the cells
  S1_<qoi>.pdf / .png         the same for the first-order index

Usage:
    python scripts/patient_sensitivity_analysis_across_patients.py \\
        /mnt/Drive4/lucas/stupp_sensitivity_analysis_patient/sa_sub-*_2026-11-20 \\
        --output-dir /mnt/Drive4/lucas/stupp_sensitivity_analysis_patient/across_patients_2026-11-20
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_QOIS: tuple[str, ...] = ("objective_star", "objective", "dice_mean_core")
INDEX_COLUMNS: tuple[str, ...] = ("S1", "S1_conf", "ST", "ST_conf")
LONG_COLUMNS: tuple[str, ...] = ("qoi", "factor", "patient", *INDEX_COLUMNS, "n_blocks_used")
SUMMARY_COLUMNS: tuple[str, ...] = (
    "qoi",
    "factor",
    "rank_by_mean_ST",
    "n_patients",
    "ST_mean",
    "ST_std",
    "ST_min",
    "ST_max",
    "S1_mean",
    "S1_std",
    "S1_min",
    "S1_max",
)


def read_sweep(sweep_dir: Path) -> dict[str, Any]:
    """
    A sweep's patient id, factor names and Sobol' table.

    Returns:
        {"patient", "factors", "rows"}: rows maps (qoi, factor) to the
        sobol.csv line.

    Raises:
        FileNotFoundError: spec.json or sobol.csv is missing (the sweep
            is not analysed yet).
    """
    spec_path, sobol_path = sweep_dir / "spec.json", sweep_dir / "sobol.csv"
    missing = [str(path) for path in (spec_path, sobol_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("not a finished sweep, missing:\n  " + "\n  ".join(missing))
    spec = json.loads(spec_path.read_text())
    with sobol_path.open(newline="") as handle:
        rows = {(row["qoi"], row["factor"]): row for row in csv.DictReader(handle)}
    return {
        "patient": str(spec["patient"]["patient"]),
        "factors": [str(name) for name in spec["factor_names"]],
        "rows": rows,
    }


def collect(sweeps: Sequence[dict[str, Any]], qois: Sequence[str]) -> list[dict[str, Any]]:
    """The long table: one record per QoI, factor and patient that holds
    the QoI (a missing QoI is reported on stderr)."""
    records: list[dict[str, Any]] = []
    for qoi in qois:
        for sweep in sweeps:
            if not any(key[0] == qoi for key in sweep["rows"]):
                print(f"{sweep['patient']}: sobol.csv has no QoI {qoi!r}, skipped", file=sys.stderr)
                continue
            for factor in sweep["factors"]:
                row = sweep["rows"][(qoi, factor)]
                records.append(
                    {
                        "qoi": qoi,
                        "factor": factor,
                        "patient": sweep["patient"],
                        **{column: float(row[column]) for column in INDEX_COLUMNS},
                        "n_blocks_used": int(float(row["n_blocks_used"])),
                    }
                )
    return records


def index_matrix(
    records: Sequence[dict[str, Any]], qoi: str, factors: Sequence[str], patients: Sequence[str], column: str
) -> np.ndarray:
    """The index ``column`` of a QoI as a factors-by-patients array (NaN
    where a patient does not hold the QoI)."""
    matrix = np.full((len(factors), len(patients)), np.nan)
    for record in records:
        if record["qoi"] == qoi and record["patient"] in patients:
            matrix[factors.index(record["factor"]), patients.index(record["patient"])] = record[column]
    return matrix


def summarise(
    records: Sequence[dict[str, Any]], qois: Sequence[str], factors: Sequence[str], patients: Sequence[str]
) -> list[dict[str, Any]]:
    """Per QoI and factor the statistics of ST and S1 over the patients
    (NaN indices ignored) and the rank by mean ST (1 = largest)."""
    summary: list[dict[str, Any]] = []
    for qoi in qois:
        total = index_matrix(records, qoi, factors, patients, "ST")
        first = index_matrix(records, qoi, factors, patients, "S1")
        if not np.isfinite(total).any():
            continue
        with np.errstate(all="ignore"):
            mean_total = np.nanmean(total, axis=1)
        order = np.argsort(-np.nan_to_num(mean_total, nan=-np.inf), kind="stable")
        ranks = {int(index): rank for rank, index in enumerate(order, start=1)}
        for index, factor in enumerate(factors):
            entry: dict[str, Any] = {
                "qoi": qoi,
                "factor": factor,
                "rank_by_mean_ST": ranks[index],
                "n_patients": int(np.isfinite(total[index]).sum()),
            }
            for name, matrix in (("ST", total), ("S1", first)):
                values = matrix[index][np.isfinite(matrix[index])]
                for statistic, function in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
                    entry[f"{name}_{statistic}"] = float(function(values)) if values.size else float("nan")
            summary.append(entry)
    return summary


def plot_heatmap(matrix: np.ndarray, factors: Sequence[str], patients: Sequence[str], title: str, path: Path) -> None:
    """A factors-by-patients heat map of an index with a last column for
    the mean over the patients; the factors sorted by that mean, the
    values written in the cells. Saved as pdf and png."""
    with np.errstate(all="ignore"):
        mean = np.nanmean(matrix, axis=1)
    order = np.argsort(-np.nan_to_num(mean, nan=-np.inf), kind="stable")
    shown = np.column_stack([matrix, mean])[order]
    labels = [*patients, "mean"]
    figure, axis = plt.subplots(figsize=(1.6 + 0.95 * len(labels), 1.2 + 0.36 * len(factors)))
    image = axis.imshow(shown, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(factors)), [factors[i] for i in order])
    axis.axvline(len(patients) - 0.5, color="white", linewidth=2)
    for (row, column), value in np.ndenumerate(shown):
        if np.isfinite(value):
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7, color="white" if value < 0.6 else "black")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    for suffix in (".pdf", ".png"):
        figure.savefig(path.with_suffix(suffix), dpi=200)
    plt.close(figure)


def write_csv(path: Path, columns: Sequence[str], records: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(records)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweep_dirs", nargs="+", help="finished sweep directories, one per patient")
    parser.add_argument("--output-dir", required=True, help="directory of the tables and figures (created)")
    parser.add_argument("--qois", nargs="+", default=list(DEFAULT_QOIS), help=f"QoI columns of sobol.csv (default {' '.join(DEFAULT_QOIS)})")
    args = parser.parse_args(argv)

    sweeps = [read_sweep(Path(directory).resolve()) for directory in args.sweep_dirs]
    patients = [sweep["patient"] for sweep in sweeps]
    if len(set(patients)) != len(patients):
        raise ValueError(f"a patient appears in more than one sweep directory: {patients}.")
    factors = sweeps[0]["factors"]
    for sweep in sweeps[1:]:
        if sweep["factors"] != factors:
            raise ValueError(
                f"{sweep['patient']}: factors {sweep['factors']} differ from {patients[0]}'s {factors}; the sweeps "
                "must share their search space and threshold mode."
            )
    records = collect(sweeps, args.qois)
    summary = summarise(records, args.qois, factors, patients)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "sobol_across_patients.csv", LONG_COLUMNS, records)
    write_csv(output_dir / "sobol_across_patients_summary.csv", SUMMARY_COLUMNS, summary)
    for qoi in args.qois:
        for column, name in (("ST", "total-order"), ("S1", "first-order")):
            matrix = index_matrix(records, qoi, factors, patients, column)
            if np.isfinite(matrix).any():
                plot_heatmap(matrix, factors, patients, f"{name} Sobol' index of {qoi}", output_dir / f"{column}_{qoi}")
    for qoi in args.qois:
        ranked = sorted((entry for entry in summary if entry["qoi"] == qoi), key=lambda entry: entry["rank_by_mean_ST"])
        if not ranked:
            continue
        print(f"{qoi}: total-order index, mean over {len(patients)} patients (min .. max)")
        for entry in ranked:
            print(f"  {entry['rank_by_mean_ST']:>2}  {entry['factor']:<28}{entry['ST_mean']:6.3f}  ({entry['ST_min']:.3f} .. {entry['ST_max']:.3f})")
    print(f"written to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
