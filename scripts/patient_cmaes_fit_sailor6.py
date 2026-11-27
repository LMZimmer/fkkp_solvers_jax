"""
patient_cmaes_fit.py for the six quality-controlled SAILOR patients (sub-08,
sub-09, sub-15, sub-21, sub-22, sub-23) on the inputs their sensitivity
analysis used, plus a queue that runs the fits on a few GPUs.

Without a subcommand the script runs the queue, one fit per patient:

  python scripts/patient_cmaes_fit_sailor6.py --gpus 0,5,6 --list
  python scripts/patient_cmaes_fit_sailor6.py --gpus 0,5,6 --dry-run
  python scripts/patient_cmaes_fit_sailor6.py --gpus 0,5,6
  python scripts/patient_cmaes_fit_sailor6.py --gpus 0,5,6 --patients sub-08,sub-22 --n-seeds 1,2 --top 1

With a subcommand of patient_cmaes_fit.py it runs that command for one
patient:

  python scripts/patient_cmaes_fit_sailor6.py starts --patient sub-08
  python scripts/patient_cmaes_fit_sailor6.py fit --patient sub-08 --name sub-08_1seed --gpus 0
  python scripts/patient_cmaes_fit_sailor6.py resolve --fit-dir /mnt/Drive4/lucas/stupp_patient_fit_sailor6/sub-08_1seed --gpu 0

The fit itself is patient_cmaes_fit.py: this script injects the patient
defaults into the command line and hands over to patient_cmaes_fit.main.
Every option of patient_cmaes_fit.py works unchanged and given options
override the injected defaults (argparse keeps the last occurrence).

Inputs
------
A patient's inputs are those of its sensitivity-analysis sweep
SWEEP_ROOT/sa_<patient>_<SWEEP_TAG> (scripts/patient_sensitivity_analysis.py,
launched by scripts/patient_sensitivity_analysis_sailor_qc.sh) and are read
from the sweep's spec.json, not repeated here:

  processed data root   the standard layout, /mnt/Drive4/lucas/SAILOR/processed
  session labels        /mnt/Drive4/lucas/SAILOR/session_labels.tsv
  sessions              the pre-op session and the sweep's later sessions (those
                        within about one year of the pre-op scan: sub-08 01-09,
                        sub-09 01-10, sub-15 01-11, sub-21 01-10, sub-22 01-05
                        with 07 and 08, sub-23 01-10); all of them are the
                        objective's sessions, as in the sweep's objective QoIs
  dose map              the layout's file, except where the sweep clipped it:
                        the dose maps of sub-21 and sub-23 hold negative values,
                        which the fit script and the solver refuse; their sweeps
                        ran on a copy with the negative values set to 0
                        (<sweep>/rt_dose_clipped.nii.gz) and so do the fits

``patient_files_of`` replaces the fit script's ``patient_files`` so that the
layout's dose map is exchanged for the sweep's copy exactly when it is the
file the copy was made from; the fit's spec.json and best/config.json then
name the copy. The replacement is made for starts, fit (also with --resume)
and resolve, so resume or resolve a fit of sub-21 or sub-23 through this
script: patient_cmaes_fit.py itself would read the layout's map and refuse it.

Before the fit script runs, ``verify_inputs`` loads the files again and
compares them with the sweep's records: the patient record (file paths,
session labels and dates, cavity and dose sessions) and the data checks
(grid, affine, label counts per session before and after the cavity
correction, tissue ranges, dose range and nonzero count) must equal the
sweep's spec.json. A file changed since the sweep therefore stops the fit,
naming what differs; nothing is fitted on inputs the sweep did not see.

Defaults of a fit
-----------------
Injected: the inputs above; --init-from-sweep the patient's own sweep, so
the starts are the fit script's default, the sweep's --top (5) best distinct
runs, one restart each; --output-dir OUTPUT_DIR; --popsize POPSIZE (the fit
script's "auto" would give 4 members on one worker). Everything else is the
fit script's default: FKPPSolver, its search space, --objective full,
--loss core, one seed, and its stop rule: a restart ends when the best loss
so far has stalled and the search has contracted, at the latest after
--generations (200). The fit directory
receives DESIGN_FILE with the sweep and the inputs taken from it.

Queue
-----
One fit per patient and seed count (--n-seeds, default 1), named
<patient>_<n>seed[_<suffix>], one worker each, on the devices of --gpus: a device id
given twice takes two jobs at a time. Jobs run one seed count after the
other and within one the shortest horizon first. Options the queue does not
know are passed to every fit (--top 1, --no-sweep-init, --generations 50,
--objective preop, --search-space ...); they are checked against the fit
script's command line before anything starts. A round with other options
gets its own names with --suffix (<patient>_<n>seed_<suffix>, e.g. --suffix
ratio with the search space that fits the diffusivity ratio) or its own
--output-dir; without either the names do not tell rounds apart. Every
patient's inputs are verified before the first job starts, so a data problem
stops the queue before any solve.

The queue itself is patient_cmaes_fit_respond.run_queue. A job's log is
<output-dir>/<name>.log and ends with EXIT_CODE=; its environment drops
LD_LIBRARY_PATH (a JAX CPU fallback otherwise) and sets
NUMPY_MADVISE_HUGEPAGE=0. Started again with the same options, the queue
skips finished fits (summary.json and best/ exist) and continues interrupted
ones with --resume. A fit directory without spec.json stops the queue before
any job starts and is not touched. A failed job does not stop the others, is
never retried within a run, and makes the queue exit with 1. --dry-run
evaluates each start once under <name>_dryrun; those names are not skipped or
resumed, so an existing one stops the queue in the same way: remove it before
repeating the dry run. --list prints the jobs with their command lines and
starts nothing.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shlex
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import patient_cmaes_fit  # noqa: E402
from patient_cmaes_fit_respond import FIT_COMMANDS, fit_dir_of, run_queue  # noqa: E402
from patient_sensitivity_analysis import (  # noqa: E402
    DEFAULT_OUTPUT_DIR as SWEEP_ROOT,
    PatientData,
    Session,
    check_patient_data,
    patient_files,
    read_session_labels,
    select_sessions,
)
from sensitivity_analysis import read_json  # noqa: E402

PATIENTS: tuple[str, ...] = ("sub-08", "sub-09", "sub-15", "sub-21", "sub-22", "sub-23")  # the queue's default
SWEEP_TAG = "2026-11-20"  # the sweeps the inputs are read from: SWEEP_ROOT/sa_<patient>_<SWEEP_TAG>
OUTPUT_DIR = Path("/mnt/Drive4/lucas/stupp_patient_fit_sailor6")
DESIGN_FILE = "sailor6_design.json"
POPSIZE = 12  # the value of the RESPOND fits

ABSENT = "<absent>"  # a record entry only one side has (``record_differences``)
QUEUE_SETS: tuple[str, ...] = ("--patient", "--name", "--resume", "--fit-dir", "--gpu")  # not to be passed through the queue


# --- the inputs of a sweep ---


@dataclass(frozen=True)
class SweepInputs:
    """
    What a patient's sweep recorded about its inputs (its spec.json).

    Attributes:
        patient: The subject id, "sub-08".
        sweep_dir: The sweep directory.
        created: The sweep's creation time.
        session_labels: The session-labels tsv.
        horizon_days: The last session's day after the pre-op scan.
        record: The sweep's patient record (``PatientData.record``).
        dose_clipping: The sweep's record of its clipped dose copy, None when the layout's map was used.
        data_checks: The sweep's data checks (``check_patient_data``).
    """

    patient: str
    sweep_dir: Path
    created: str
    session_labels: Path
    horizon_days: int
    record: dict[str, Any]
    dose_clipping: dict[str, Any] | None
    data_checks: dict[str, Any]

    @property
    def root(self) -> Path:
        return Path(self.record["root"])

    @property
    def sessions(self) -> tuple[str, ...]:
        """The session ids, the pre-op one first."""
        return tuple(s["id"] for s in self.record["sessions"])

    @property
    def dose(self) -> Path:
        """The dose map the sweep's runs read."""
        return Path(self.record["dose"])


def load_sweep_inputs(patient: str) -> SweepInputs:
    """
    The inputs of the patient's sweep.

    Raises:
        FileNotFoundError: No sweep of the patient, or its dose map is gone.
        ValueError: The sweep is of another patient.
    """
    sweep_dir = SWEEP_ROOT / f"sa_{patient}_{SWEEP_TAG}"
    path = sweep_dir / "spec.json"
    if not path.is_file():
        raise FileNotFoundError(f"no sensitivity-analysis sweep of {patient}: {path} not found (a fit's inputs are read from it).")
    spec = read_json(path)
    if spec["patient"]["patient"] != patient:
        raise ValueError(f"{path} is the sweep of {spec['patient']['patient']!r}, not of {patient!r}.")
    inputs = SweepInputs(
        patient=patient,
        sweep_dir=sweep_dir,
        created=str(spec["created"]),
        session_labels=Path(spec["session_labels"]),
        horizon_days=int(spec["timeline"]["horizon"]["offset_days"]),
        record=spec["patient"],
        dose_clipping=spec.get("dose_clipping"),
        data_checks=spec["data_checks"],
    )
    if not inputs.dose.is_file():
        raise FileNotFoundError(f"the dose map of the sweep {sweep_dir} not found: {inputs.dose}")
    return inputs


def patient_files_of(inputs: SweepInputs) -> Callable[[str | Path, str, Sequence[Session]], PatientData]:
    """
    patient_sensitivity_analysis.patient_files with the sweep's dose map:
    where the sweep ran on a clipped copy, the layout's map is exchanged for
    that copy exactly when it is the file the copy was made from (other
    files, e.g. of another --patient-root, are left to the fit script's own
    checks).
    """
    source = None if inputs.dose_clipping is None else Path(inputs.dose_clipping["source"])

    def patient_files_sailor6(root: str | Path, patient: str, sessions: Sequence[Session]) -> PatientData:
        data = patient_files(root, patient, sessions)
        if source is not None and data.dose == source:
            return replace(data, dose=inputs.dose)
        return data

    return patient_files_sailor6


def record_differences(now: Any, recorded: Any, where: str = "") -> list[str]:
    """The entries in which two JSON records differ, as '<path>: now ..., in the sweep ...'."""
    if isinstance(now, dict) and isinstance(recorded, dict):
        return [
            difference
            for key in sorted(now.keys() | recorded.keys())
            for difference in record_differences(now.get(key, ABSENT), recorded.get(key, ABSENT), f"{where}/{key}")
        ]
    return [] if now == recorded else [f"{where}: now {now!r}, in the sweep {recorded!r}"]


def verify_inputs(inputs: SweepInputs) -> None:
    """
    Load the sweep's input files and compare them with the sweep's records
    (module docstring, Inputs).

    Raises:
        RuntimeError: The files no longer give the sweep's patient record
            or data checks, naming the entries that differ.
    """
    sessions = select_sessions(read_session_labels(inputs.session_labels, inputs.patient), inputs.sessions[1:])
    data = patient_files_of(inputs)(inputs.root, inputs.patient, sessions)
    with contextlib.redirect_stdout(io.StringIO()):  # the fit script prints the same table when it sets the fit up
        checks = check_patient_data(data)
    now = json.loads(json.dumps({"patient": data.record(), "data_checks": checks}))
    differences = record_differences(now, {"patient": inputs.record, "data_checks": inputs.data_checks})
    if differences:
        raise RuntimeError(
            f"the inputs of {inputs.patient} are no longer those of its sweep {inputs.sweep_dir} (created {inputs.created}); "
            f"{len(differences)} entr{'y differs' if len(differences) == 1 else 'ies differ'}:\n  " + "\n  ".join(differences)
        )
    clipped = "" if inputs.dose_clipping is None else " (the sweep's clipped copy)"
    print(
        f"inputs of {inputs.patient}: {len(inputs.sessions)} sessions {inputs.sessions[0]}..{inputs.sessions[-1]} under {inputs.root}, "
        f"dose map {inputs.dose}{clipped}; the files give the records of the sweep {inputs.sweep_dir}",
        flush=True,
    )


# --- the record and the command line of one fit ---


def design_record(inputs: SweepInputs) -> dict[str, Any]:
    return {
        "script": Path(__file__).name,
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "patient": inputs.patient,
        "inputs": "those of the patient's sensitivity-analysis sweep, read from its spec.json",
        "sweep_dir": str(inputs.sweep_dir),
        "sweep_created": inputs.created,
        "patient_root": str(inputs.root),
        "session_labels": str(inputs.session_labels),
        "sessions": list(inputs.sessions),
        "dose": str(inputs.dose),
        "dose_clipping": inputs.dose_clipping,
        "inputs_check": (
            "when the fit was set up, the files gave the sweep's patient record and data checks (file paths, session labels and "
            "dates, grid, affine, label counts, tissue ranges, dose range)"
        ),
        "starts": f"--init-from-sweep {inputs.sweep_dir} unless given otherwise (starts.json)",
        "notes": "see the module docstring of the script",
    }


def patient_of(argv: Sequence[str]) -> str:
    """The patient of a starts, fit or resolve command line (resolve: the fit directory's)."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--patient", default=None)
    parser.add_argument("--fit-dir", default=None)
    args, _rest = parser.parse_known_args(list(argv[1:]))
    if argv[0] == "resolve":
        if args.fit_dir is None:
            raise SystemExit("resolve needs --fit-dir.")
        return read_json(Path(args.fit_dir) / "spec.json")["patient"]["patient"]
    if args.patient is None:
        raise SystemExit(f"{argv[0]} needs --patient; the queue's patients are {list(PATIENTS)}.")
    return args.patient


def inject_defaults(argv: Sequence[str], inputs: SweepInputs) -> list[str]:
    """The argv with the patient defaults inserted after the subcommand (given options come later and win)."""
    command = argv[0]
    defaults: list[str] = []
    if command in ("starts", "fit"):
        defaults += [
            "--patient-root", str(inputs.root),
            "--session-labels", str(inputs.session_labels),
            "--sessions", ",".join(inputs.sessions),
            "--init-from-sweep", str(inputs.sweep_dir),
        ]
    if command == "fit":
        defaults += ["--output-dir", str(OUTPUT_DIR), "--popsize", str(POPSIZE)]
    return [command, *defaults, *argv[1:]]


def run_one_fit(argv: Sequence[str]) -> int:
    """A starts, fit or resolve command of one patient."""
    argv = list(argv)
    if "-h" in argv or "--help" in argv:
        return patient_cmaes_fit.main(argv)
    inputs = load_sweep_inputs(patient_of(argv))
    verify_inputs(inputs)
    patient_cmaes_fit.patient_files = patient_files_of(inputs)  # looked up in the fit script's namespace (build_problem)
    argv = inject_defaults(argv, inputs)
    fit_dir = fit_dir_of(argv)
    try:
        return patient_cmaes_fit.main(argv)
    finally:
        # The record of a fit set up here; an existing one is kept.
        if fit_dir is not None and (fit_dir / "spec.json").is_file() and not (fit_dir / DESIGN_FILE).exists():
            (fit_dir / DESIGN_FILE).write_text(json.dumps(design_record(inputs), indent=2) + "\n", encoding="utf-8")
            print(f"design record: {fit_dir / DESIGN_FILE}")


# --- the queue ---


@dataclass(frozen=True)
class Job:
    """One fit of the queue (the attributes patient_cmaes_fit_respond.run_queue reads: name, log, output_dir, command)."""

    inputs: SweepInputs
    n_seeds: int
    output_dir: Path
    dry_run: bool
    extra: tuple[str, ...]
    suffix: str = ""

    @property
    def name(self) -> str:
        suffix = f"_{self.suffix}" if self.suffix else ""
        return f"{self.inputs.patient}_{self.n_seeds}seed{suffix}" + ("_dryrun" if self.dry_run else "")

    @property
    def fit_dir(self) -> Path:
        return self.output_dir / self.name

    @property
    def log(self) -> Path:
        return self.output_dir / f"{self.name}.log"

    def state(self) -> str:
        """new, finished, interrupted or broken (module docstring, Queue)."""
        if not self.fit_dir.exists():
            return "new"
        if self.dry_run:
            return "broken"
        if (self.fit_dir / "summary.json").is_file() and (self.fit_dir / "best").is_dir():
            return "finished"
        return "interrupted" if (self.fit_dir / "spec.json").is_file() else "broken"

    def command(self, gpu: str) -> list[str]:
        command = [
            sys.executable, str(Path(__file__).resolve()), "fit",
            "--patient", self.inputs.patient,
            "--name", self.name,
            "--n-seeds", str(self.n_seeds),
            "--output-dir", str(self.output_dir),
            "--gpus", gpu,
            *self.extra,
        ]
        if self.dry_run:
            command.append("--dry-run")
        elif self.state() == "interrupted":
            command.append("--resume")
        return command


def queue_main(argv: Sequence[str]) -> int:
    """The queue (module docstring, Queue)."""
    parser = argparse.ArgumentParser(
        prog=Path(__file__).name,
        description=(
            "Run the CMA-ES fits of the six quality-controlled SAILOR patients on a few GPUs. Options not listed here are "
            "passed to every fit (patient_cmaes_fit.py fit). With a first argument starts, fit or resolve the script runs "
            "that command of patient_cmaes_fit.py for one --patient instead."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--gpus", required=True, help="comma-separated device ids, one job at a time per entry (an id given twice takes two jobs)")
    parser.add_argument("--patients", default=",".join(PATIENTS), help=f"comma-separated patients (default {','.join(PATIENTS)})")
    parser.add_argument("--n-seeds", default="1", help="comma-separated seed counts, run in this order (default 1)")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help=f"the fit directories and logs (default {OUTPUT_DIR})")
    parser.add_argument("--suffix", default="", help="appended to the names, <patient>_<n>seed_<suffix>, to tell a round with other options apart")
    parser.add_argument("--dry-run", action="store_true", help="evaluate each start once under <name>_dryrun")
    parser.add_argument("--list", action="store_true", help="print the jobs and their command lines; start nothing")
    args, extra = parser.parse_known_args(list(argv))

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        parser.error("--gpus names no device.")
    reserved = [option for option in extra if option.split("=")[0] in QUEUE_SETS]
    if reserved:
        parser.error(f"{reserved} cannot be passed through the queue, which sets them per job (patients: --patients).")
    patients = [p.strip() for p in args.patients.split(",") if p.strip()]
    seed_counts = [int(n) for n in args.n_seeds.split(",")]
    inputs = sorted((load_sweep_inputs(patient) for patient in dict.fromkeys(patients)), key=lambda i: (i.horizon_days, i.patient))
    output_dir = Path(args.output_dir).resolve()
    jobs = [
        Job(patient_inputs, n, output_dir, bool(args.dry_run), tuple(extra), args.suffix.strip("_"))
        for n in seed_counts
        for patient_inputs in inputs
    ]
    for job in jobs:  # the fit script's parser refuses an option it does not know, before anything starts
        patient_cmaes_fit.build_parser().parse_args(inject_defaults(job.command(gpus[0])[2:], job.inputs))

    states = {job.name: job.state() for job in jobs}
    print(f"{len(jobs)} job(s) on {gpus}, inputs of the sweeps sa_<patient>_{SWEEP_TAG} under {SWEEP_ROOT}")
    for job in jobs:
        print(f"  {job.name:<20} horizon {job.inputs.horizon_days:>4} d  sessions {len(job.inputs.sessions):>3}  {states[job.name]}")
    remaining = [job for job in jobs if states[job.name] != "finished"]
    if args.list:
        for job in remaining:
            print(f"$ {shlex.join(job.command('<gpu>'))}")
        return 0

    broken = [job.name for job in remaining if states[job.name] == "broken"]
    if broken:
        print(f"these fit directories exist but cannot be continued; nothing was started, and they were not touched: {broken}")
        return 1
    for patient_inputs in inputs:
        verify_inputs(patient_inputs)
    return run_queue(remaining, gpus)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in FIT_COMMANDS:
        return run_one_fit(argv)
    return queue_main(argv)


if __name__ == "__main__":
    sys.exit(main())
