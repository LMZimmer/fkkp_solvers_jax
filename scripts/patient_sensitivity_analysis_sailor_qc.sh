#!/usr/bin/env bash
# Patient sensitivity analysis (scripts/patient_sensitivity_analysis.py) of the
# six quality-controlled SAILOR patients: one sweep directory per patient,
# sa_<patient>_<TAG>, all with the script's default search space, design seed
# and threshold mode and the same N, so the indices are comparable.
#
# Two passes over the patients, so that every patient has results early:
#   pass 1  per patient: design (CPU), run of the first FIRST_BLOCKS Saltelli
#           blocks (all GPUs of GPUS), then qoi + analyze of those blocks in
#           the background on the CPU while the next patient's runs use the
#           GPUs (the complete blocks are a Saltelli design of their own);
#   pass 2  per patient: run of the remaining blocks, then qoi + analyze of
#           the whole design, which replaces the pass-1 results (sobol.csv
#           keeps the indices of the first half of the blocks as S1_half and
#           ST_half).
# A design that exists is kept, the run stage resumes by itself and
# qoi + analyze are skipped when sobol_summary.json is newer than
# run_status.csv (no run finished since), so the script can be started again
# after an interruption, also with other GPUS.
#
# Sessions: the later sessions within about one year of the pre-op scan
# (the treatment modelled ends with adjuvant cycle 6; sub-22 has no ses-06).
#
# Usage (inside tmux, from anywhere):
#   TAG=2026-11-20 scripts/patient_sensitivity_analysis_sailor_qc.sh
# Environment:
#   TAG           required; names the sweep directories
#   LOG2_N        N = 2 ** LOG2_N base points (default 10; 1 for a smoke sweep)
#   FIRST_BLOCKS  blocks of pass 1 (default N / 2 for LOG2_N >= 6, else 0;
#                 0: one pass over the whole design)
#   GPUS          comma-separated CUDA device ids (default 0,1,5,6)
#   JOBS_PER_GPU  slots per GPU (default 3)
#   QOI_WORKERS   processes of the qoi stage (default 32)
#   OUTPUT_DIR    parent of the sweep directories
#                 (default /mnt/Drive4/lucas/stupp_sensitivity_analysis_patient)
#   PATIENTS      space-separated subset of the six (default: all)
#   DESIGN_ONLY   1: write the designs and stop (no solve)
# Logs, next to the sweep directories, each ending with EXIT_CODE=<code>:
#   sa_<patient>_<TAG>.log                   design + run (both passes appended)
#   sa_<patient>_<TAG>.blocks<N>.qoi.log     qoi + analyze of pass 1
#   sa_<patient>_<TAG>.qoi.log               qoi + analyze of the whole design
set -u

: "${TAG:?set TAG, e.g. TAG=2026-11-20}"
LOG2_N="${LOG2_N:-10}"
if [ "$LOG2_N" -ge 6 ]; then DEFAULT_FIRST_BLOCKS=$((2 ** (LOG2_N - 1))); else DEFAULT_FIRST_BLOCKS=0; fi
FIRST_BLOCKS="${FIRST_BLOCKS:-$DEFAULT_FIRST_BLOCKS}"
GPUS="${GPUS:-0,1,5,6}"
JOBS_PER_GPU="${JOBS_PER_GPU:-3}"
QOI_WORKERS="${QOI_WORKERS:-32}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/Drive4/lucas/stupp_sensitivity_analysis_patient}"
PATIENTS="${PATIENTS:-sub-08 sub-09 sub-15 sub-21 sub-22 sub-23}"
DESIGN_ONLY="${DESIGN_ONLY:-0}"

declare -A SESSIONS=(
    [sub-08]="02-09"
    [sub-09]="02-10"
    [sub-15]="02-11"
    [sub-21]="02-10"
    [sub-22]="ses-02,ses-03,ses-04,ses-05,ses-07,ses-08"
    [sub-23]="02-10"
)

PYTHON=/home/home/lucas/bin/miniconda3/envs/fkkp_solver/bin/python
SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patient_sensitivity_analysis.py"

# This machine's shell LD_LIBRARY_PATH makes JAX fall back to the CPU without
# a word; numpy's hugepage advice stalls on fragmented host memory.
unset LD_LIBRARY_PATH
export NUMPY_MADVISE_HUGEPAGE=0

mkdir -p "$OUTPUT_DIR"

# qoi + analyze of one sweep, on the CPU; the log ends with EXIT_CODE=.
score() {
    local sweep="$1" log="$2" code
    {
        JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= "$PYTHON" "$SCRIPT" qoi --sweep-dir "$sweep" --workers "$QOI_WORKERS" \
            && JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= "$PYTHON" "$SCRIPT" analyze --sweep-dir "$sweep"
        code=$?
        echo "EXIT_CODE=$code"
    } > "$log" 2>&1
}

# Design (when missing), run (the first $1 blocks, or everything for an empty
# $1) and background qoi + analyze of every patient.
pass_over_patients() {
    local blocks="$1" patient sessions name sweep log code suffix
    local -a limit=()
    suffix=".qoi.log"
    if [ -n "$blocks" ]; then
        limit=(--blocks "$blocks")
        suffix=".blocks${blocks}.qoi.log"
    fi
    for patient in $PATIENTS; do
        sessions="${SESSIONS[$patient]:?no sessions for $patient}"
        name="sa_${patient}_${TAG}"
        sweep="$OUTPUT_DIR/$name"
        log="$OUTPUT_DIR/$name.log"
        echo "$(date '+%F %T') $patient: sessions $sessions, ${blocks:-all} blocks -> $sweep"
        {
            code=0
            if [ -f "$sweep/spec.json" ]; then
                echo "design: $sweep/spec.json exists, kept"
            else
                "$PYTHON" "$SCRIPT" design --patient "$patient" --sessions "$sessions" --log2-n "$LOG2_N" \
                    --output-dir "$OUTPUT_DIR" --name "$name"
                code=$?
            fi
            if [ "$code" -eq 0 ] && [ "$DESIGN_ONLY" != 1 ]; then
                "$PYTHON" "$SCRIPT" run --sweep-dir "$sweep" --gpus "$GPUS" --jobs-per-gpu "$JOBS_PER_GPU" "${limit[@]}"
                code=$?
            fi
            echo "EXIT_CODE=$code"
        } >> "$log" 2>&1
        echo "$(date '+%F %T') $patient: design + run finished, $(tail -n 1 "$log")"
        if [ "$DESIGN_ONLY" = 1 ] || [ ! -f "$sweep/run_status.csv" ]; then
            continue
        fi
        if [ "$sweep/sobol_summary.json" -nt "$sweep/run_status.csv" ]; then
            echo "$(date '+%F %T') $patient: no run finished since the last analysis, qoi + analyze skipped"
        else
            score "$sweep" "$OUTPUT_DIR/$name$suffix" &
        fi
    done
}

if [ "$FIRST_BLOCKS" -gt 0 ] && [ "$DESIGN_ONLY" != 1 ]; then
    echo "$(date '+%F %T') pass 1: the first $FIRST_BLOCKS blocks of every patient"
    pass_over_patients "$FIRST_BLOCKS"
    echo "$(date '+%F %T') pass 2: the remaining blocks of every patient"
fi
pass_over_patients ""

wait
echo "$(date '+%F %T') all stages finished:"
for patient in $PATIENTS; do
    name="sa_${patient}_${TAG}"
    for log in "$OUTPUT_DIR/$name.log" "$OUTPUT_DIR/$name.blocks${FIRST_BLOCKS}.qoi.log" "$OUTPUT_DIR/$name.qoi.log"; do
        [ -f "$log" ] && echo "  $log: $(tail -n 1 "$log")"
    done
done
