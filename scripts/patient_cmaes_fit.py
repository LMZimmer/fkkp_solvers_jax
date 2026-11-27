#!/usr/bin/env python
"""CMA-ES fit of a Stupp-protocol forward model of fisher_kpp_jax (--solver:
standard = FKPPSolver, the isotropic model; twospecies =
TwoCompartmentWithNutrientFKPPSolver, the proliferative / necrotic /
nutrient model; see Solver below)
to ONE real patient of the SAILOR cohort: the factors of a search-space file
(ten with the 2026-09-27 isotropic file, fourteen with the two-species
file) are adjusted so that the forward run agrees with the patient's longitudinal tumour segmentations,
with the covariance matrix adaptation evolution strategy (CMA-ES) of the
glioma inverse fitting tool (GIFT,
https://github.com/jonasw247/glioma-inverse-fitting-tool, branch dtiStuff,
file cmaes.py, "derived from implementation by Sergey Litvinov"), ported
into this script (``CMAES``) with one deliberate change, the bound handling
(below).

The patient data, the sessions, the clinical timeline, the reference masks,
the snapshot moments, the seedable voxels and the Dice machinery are those
of scripts/patient_sensitivity_analysis.py (the sensitivity analysis, SA)
and are imported from it, together with the atlas script's derivations
(scripts/sensitivity_analysis.py); nothing of the two is copied. What the
fit adds is below.

Solver (--solver, SOLVER_MODES, default standard). standard runs
FKPPSolver and scores its cell density u_s; twospecies runs
TwoCompartmentWithNutrientFKPPSolver and scores, per session, the
densities of ``region_densities``, which depend on the loss: with
--loss core+necrotic (the two-species default since 2026-10-02) P
(proliferative) is the core density, N (necrotic) the necrotic density
and P + N the whole-tumour density, and the pre-op core is scored as the
union of the thresholded P and the thresholded N (the Objective below);
with --loss core (the rule until 2026-10-02) P + N is the core density
of the pre-op session and the whole-tumour density of every session and
P alone the core density of every later session (the cells
killed by chemotherapy and radiotherapy become necrotic in that model, so
after the surgery only the viable cells are comparable with the
enhancing tumour). The nutrient is not scored. With twospecies the
default base config is fisher_kpp_jax/configs/TwoCompartmentWithNutrientFKPPSolver_stupp.json,
the default search space
fisher_kpp_jax/search_spaces/patient_fit_search_space_twospecies.json
(the isotropic factors plus necrosis_rate, nutrient_threshold,
nutrient_diffusivity and nutrient_consumption_rate as direct factors),
--loss core+whole is refused (the whole-tumour Dice is recorded, not
optimised), and the sweep starts fill the four factors the isotropic
sweep lacks with SWEEP_FILL_VALUES, a well-fed tumour (necrosis rate
0.02, threshold 0.15, nutrient diffusivity 0.5, consumption 0.02; recorded
as filled in starts.json; the midpoint of the ranges is a starved tumour
whose post-op core is empty, see SWEEP_FILL_VALUES). The
recorded frames are P and N per session (MODEL_FIELDS); the resolve
writes <ses>_proliferative, <ses>_necrotic and <ses>_nutrient.nii.gz.
spec.json records the solver; a fit directory is resumed and resolved
with its own solver.

Objective scope (--objective, OBJECTIVE_SCOPES, default full). full fits
the whole exam series: the pre-op session and the later sessions of
--sessions are simulated by the treated forward run (resection,
radiotherapy, chemotherapy at the patient's timeline) and scored. preop
fits the pre-op exam alone: the forward run is the UNTREATED growth from
the seed to the pre-op scan (stopping_time = preop_time, resection_time
inf, no resection cavity, no dose map, no fractions, no chemotherapy
sessions; the horizon offset is 0, so n_steps = ceil(steps_per_day
preop_time_max) = 2400 at the defaults), the pre-op session is the only
one simulated, recorded and scored (the objective's sessions are
(ses-01,); --session-weights may name it alone), and the treatment
factors TREATMENT_FACTORS (rt_alpha, chemo_kill_rate) are NOT fitted (no
event fires before the scan, so they have no effect; they are removed
from the search space, ``FitSpace.dropped``, recorded in spec.json, and
the base config's values stand in the run config). --sessions still
names the later sessions the patient data is assembled from (the post-op
session is the cavity's source, the CRT start session the dose map's;
the timeline is recorded in spec.json for reference), but none of them
is simulated. spec.json objective.scope records the scope; a fit
directory is resumed and resolved with its own scope (old specs are
full). visualize_patient_best_run.py and
visualize_patient_best_run_twospecies.py render a preop fit as the pre-op
panel alone, the run ending at the scan.

Objective. loss = 1 - J on the unit cube [0, 1]^n, n the number of factors.
One evaluation is one
solver run recording one field u_s per session s (the pre-op
session and the later sessions of the design, ``select_sessions``; the
pre-op session alone with --objective preop; with
--solver twospecies u_s stands for the region's density of
``region_densities``), and J
is the agreement of the fields with the sessions' references
(``fit_session_references``: the SA's cavity-corrected masks, the
session's own cavity voxels excluded from the model and the reference,
and in every later session the post-op cavity, i.e. the solver's
resection cavity, excluded as well; FIT_LABEL_CONVENTIONS, since
2026-09-28: fit directories set up before are refused). The reference
core core_s is the SA's: the necrotic and the enhancing tumour (labels 1
and 3; a pre-op segmentation with label 4 is refused, since 2026-10-02)
in the pre-op session and the enhancing tumour alone
(label 3) in every later session (since 2026-10-01, with the
two-compartment solver's killed cells turning necrotic; fit directories
set up before are refused as well). Per
session and core threshold tau_c of THRESHOLD_GRID_CORE (0.50..0.85: the
SA's grid 0.30..0.85 without the values below CORE_THRESHOLD_FLOOR = 0.5,
since 2026-09-27; the 2026-09-25 fit profiled the core threshold to the
old floor 0.3, which is not a defensible enhancing-tumour threshold, and
gained only 0.02 mean Dice over the fixed pair by it):
dice_core_s(tau_c) = dice((u_s >= tau_c) & valid_s, core_s); per edema
threshold tau_e of THRESHOLD_GRID_EDEMA (0.10..0.60, the SA's): dice_whole_s(tau_e)
against the whole-tumour reference; both on the session's ``crop_box``
(exact). dice is the SOFT Dice (since 2026-11-20; ``dice_pair``,
``Objective.dice``):
  dice(model, reference) = (2 overlap + epsilon) / (model + reference + epsilon)
with the volumes of the thresholded model mask, of the reference mask and
of their overlap, and epsilon = SOFT_DICE_EPSILON_ML = 0.5 mL (500 voxels
at 1 mm). It is 1 when both masks are empty and epsilon / (model + epsilon)
for a model volume against an empty reference, so every session has a
value and is counted, and model tumour in a session without a reference
costs. The fits set up before scored the PLAIN Dice (the SA's ``dice``:
2 overlap / (model + reference), 0 when one mask is empty, NaN when both
are, the session then dropped from the mean); their fit directories (a
spec.json without the objective's "dice" entry) keep it on --resume and
resolve, and their losses are not comparable with the soft ones. The
thresholds are PROFILED, one pair for all sessions:
  --loss core (default)  J = max over tau_c of the weighted mean over the
                         objective's sessions of dice_core_s(tau_c). The
                         edema threshold is profiled separately for
                         reporting only, over the grid values below the
                         profiled core threshold (the pairs rule of the
                         SA); it does not enter the loss.
  --loss core+whole      J = max over the pairs (tau_c, tau_e) of
                         ``fit_threshold_pairs`` (tau_e < tau_c) of the mean of
                         the two regions' weighted means, dice_core at
                         tau_c and dice_whole at tau_e (the SA's
                         ``profiled_qois`` rule with weights).
  --loss core+necrotic   (--solver twospecies only, its default; 2026-10-02)
                         a third region, the NECROTIC tumour: per session
                         the reference necrotic_s is label 1 after the
                         cavity correction, the excluded cavity removed
                         (``fit_session_references``);
                         per necrotic threshold tau_n of
                         THRESHOLD_GRID_NECROTIC (0.10..0.85, the edema
                         and the SA's core grids joined, lower than the
                         core grid because N stays below the core
                         densities): dice_necrotic_s(tau_n) =
                         dice((N_s >= tau_n) & valid_s, necrotic_s), NaN
                         (the session DROPPED from the necrotic mean with
                         its weight) when necrotic_s is empty, i.e. the
                         session has no necrotic label. The core region
                         scores P: dice_core_s(tau_c, tau_n) =
                         dice(((P_s >= tau_c) | (N_s >= tau_n)) & valid_s,
                         core_s) in the pre-op session (the thresholded P
                         or the thresholded N against labels 1 and 3) and
                         dice((P_s >= tau_c) & valid_s, core_s) in every
                         later session (P against the enhancing tumour).
                         J = max over the pairs (tau_c, tau_n) of the
                         EQUAL-WEIGHT mean of the two regions' weighted
                         session means, mean_core(tau_c, tau_n) and
                         mean_necrotic(tau_n); a region whose mean is NaN
                         at a pair (no session with a finite Dice) is left
                         out of that pair's mean, so with no necrotic
                         label in any session the loss is the core term
                         alone. The edema threshold is profiled for
                         reporting as in --loss core. The fixed-pair
                         columns use FIXED_NECROTIC_THRESHOLD (0.3) for
                         tau_n.
The objective's sessions are --sessions (default 01-08: the pre-op session
ses-01 and the later sessions; the pre-op session and every requested
later session are simulated and recorded, and only the requested ones
enter the sums; with --objective preop the pre-op session alone), weighted
by --session-weights (ses-01=1,ses-02=1,...; default 1 per later session
and PREOP_SESSION_WEIGHT (2) for the pre-op session, so by default the
pre-op scan counts twice as much as one later scan; 1 for the pre-op
session alone; until 2026-11-20 the default pre-op weight was 0.5 times
the later sessions' summed weight). A session whose Dice is NaN at a threshold (with the plain
Dice of the earlier fits: the model and the reference both empty; with
the soft Dice only a session without a necrotic label, in the necrotic
mean) is dropped from
that threshold's mean with its weight (the mean is renormalised over the
sessions with a finite Dice); a region whose mean is NaN at every
threshold is left out of the core+whole objective; the number of
objective sessions with a NaN Dice at the profiled pair is recorded
(n_nan_sessions; a session dropped from the necrotic mean is not
counted). Ties in the argmax go to the first grid value (grid
order: core ascending, then edema or necrotic ascending). A failed solve
(Result.success False, an exception, a non-finite field, a missing
snapshot) gets loss = 1 and its error string, GIFT's convention; an
objective that is NaN (every session's Dice NaN everywhere) gets loss = 1
as well and an error string. Per evaluation the record holds the profiled
thresholds (core_threshold_star, edema_threshold_star,
necrotic_threshold_star; NaN where the region is not scored), J, loss,
per session the PLAIN Dice of the regions at them (<ses>_dice_core_star,
<ses>_dice_whole_star, <ses>_dice_necrotic_star; NaN where not scored or
dropped, or both masks empty; the reported metric whatever Dice the
objective scores, the one the visualisers recompute and the earlier fits
logged), with the soft Dice also the soft Dice at them, the terms of J
(<ses>_soft_dice_core_star, <ses>_soft_dice_whole_star,
<ses>_soft_dice_necrotic_star), log_vol_ratio_core at them (the SA's ``threshold_qois``
without distances; with core+necrotic the pre-op model core is the
union above) and the plain Dice at the SA's fixed pair 0.6 / 0.3 and the fixed
necrotic threshold 0.3 (<ses>_dice_core_fixed, <ses>_dice_whole_fixed,
<ses>_dice_necrotic_fixed) for comparability with the sweeps. --loss
defaults per solver (DEFAULT_LOSSES: standard core, twospecies
core+necrotic); core+necrotic is refused for the standard solver (no
necrotic compartment) and core+whole for the two-species one.

Parametrisation (--search-space, default
fisher_kpp_jax/search_spaces/patient_fit_search_space.json, read by
this script's own ``read_fit_search_space``: keys starting with '_' are
comments, an entry {"min", "max", "scale"} ("log" or "linear", mapped with
the atlas's ``transform_factor``) is a fitted factor, any other entry is a
fixed value: a solver parameter is written into every run config,
seed_peak_density is consumed by the seed derivation (it may be a range,
fitted, or a fixed number, as in the 2026-09-25 file; ``FitSpace.seed_peak``);
"solver" must name the class of --solver (FKPPSolver, or StuppFKPPSolver,
its former name, for standard; TwoCompartmentWithNutrientFKPPSolver for
twospecies); the factor order in the file is the coordinate order of the
unit cube). The factors and the derivations, per
evaluation (``FitProblem.derive``):
  growth        white_matter_diffusivity = v lambda / 2 and rho = v / (2 lambda)
                from v = front_speed_mm_per_day and lambda = front_width_mm
                (``growth_parameters``).
  seed shape    gaussian_seed_diffusion_time = sigma^2 / 2 and
                gaussian_seed_mass = c_peak (4 pi tau)^(3/2) from
                sigma = seed_sigma_mm and c_peak = seed_peak_density (fitted
                since 2026-09-27, 0.5-1.0; a fixed number in older files)
                (``seed_parameters``); the peak's range (or value) is checked
                against the base config's gaussian_seed_floor and the clip at
                1 at start-up, and gaussian_seed_scale must be 1.
  clock         preop_time = growth_length_mm / front_speed_mm_per_day
                (days), clamped to [preop_time_min, preop_time_max] of
                --preop-time-range (default 7,200); preop_time_clamped
                records whether the clamp was active. The timeline is the
                SA's at that preop_time (``Timeline.model_days``:
                resection_time, time_after_resection, rt_times,
                chemo_times, chemo_doses and the session moments
                t_pre + offset_s).
  seed position seed_bbox_x/y/z in [0, 1] map onto the seedable voxels of
                ``patient_seed_geometry`` (pre-op core, labels 1 and 3,
                with wm + gm >= min_tissue_fraction): with lo, hi
                the inclusive index bounds of the seedable voxels per axis,
                the point p = lo + u (hi - lo) is rounded to the nearest
                voxel (numpy rounding, half to even); a voxel that is not
                seedable is replaced by the nearest seedable voxel in
                Euclidean voxel distance (scipy's cKDTree over the seedable
                indices, built once); seed_voxel_i/j/k and seed_snapped are
                recorded. The config receives
                gaussian_seed_positions = [[(v + 0.5) / n per axis]] as
                ``project_seeds`` writes them (int(fraction n) recovers v;
                checked for every seedable voxel at start-up).
                With --n-seeds n > 1 (default 1; any n >= 1) the file's
                three box factors stand for ONE seed and are expanded, at
                their place in the factor order, into one block per seed,
                seed_bbox_x_1, seed_bbox_y_1, seed_bbox_z_1, seed_bbox_x_2,
                ... (``seed_bbox_names``; with n = 1 the names stay
                seed_bbox_x/y/z, so a one-seed fit is the fit of before);
                every block is mapped as above, the config receives one
                row of gaussian_seed_positions per seed and the solver
                sums the kernels (floored, clipped at 1, cut to the
                tissue). The seed SHAPE is shared: one seed_sigma_mm and
                one seed_peak_density for every seed, written as the
                scalars gaussian_seed_diffusion_time and
                gaussian_seed_mass, which the solver broadcasts to every
                row; the total initial mass grows with n and overlapping
                seeds saturate at 1. The seeds are ORDERED along the box's
                x axis: the loss is invariant under a permutation of the
                seed blocks (the kernels are summed), so the optimizer
                only proposes points whose blocks ascend in seed_bbox_x
                (``FitSpace.order_seeds``, applied to every member after
                the bound clip, the CMA-ES repair below; a stable sort of
                the blocks by x; a manual start is ordered as well): the
                search runs in one fundamental domain instead of n!
                mirror copies, and seed k of a record is the k-th seed
                along x. The columns seed_voxel_i/j/k_<k> and
                seed_snapped_<k> record each seed (``seed_columns``; the
                bare names with n = 1).
  direct        rt_alpha and chemo_kill_rate are written as they are.
Fixed values (the search-space file's, overriding the base config's):
rt_alpha_beta_ratio 8 Gy and diffusivity_ratio 10, which the SA found
inert on the agreement QoIs; chemo_decay_rate 9.24
(confounded with chemo_kill_rate); gaussian_seed_scale 1. Everything else
comes from the base config (--config, default per --solver:
fisher_kpp_jax/configs/FKPPSolver_stupp.json or
TwoCompartmentWithNutrientFKPPSolver_stupp.json) with the patient's tissue
maps, resection_cavity (the post-op session's label 4) and rt_dose set as
the SA's ``run_config`` sets them (its signature takes a SearchSpace, so
the assembly is repeated here with the same keys, ``FitProblem.config_of``).
The unit-cube <-> physical mapping is ``FitSpace.to_physical`` /
``FitSpace.to_unit`` (pure; to_unit is the inverse of transform_factor) and
the config assembly ``FitProblem.evaluation_config(u, resolution_factor)``,
so that starts are taken from sweep rows and the best configuration is
rebuilt from its logged unit vector.

Forward evaluation (in a worker, ``evaluate_point``). One solve per
evaluation, no growth stage: the cavity and the dose map are the
patient's. The time step: n_steps is FIXED per resolution factor,
n_steps = ceil(steps_per_day (preop_time_max + last session offset)) with
--steps-per-day (default 12, the base config's value), and dt and
steps_per_day are None in the config, so the solver uses
dt = stopping_time / n_steps <= 1/12 day (the horizon is
preop_time + last session offset). n_steps and the number of snapshot
slots are jit-static arguments of the solver's time scan
(fisher_kpp_jax.operators._run_time_scan), so a fixed n_steps means one
compilation per worker and resolution factor instead of one per distinct
horizon; the price is that dt differs slightly between evaluations and
from the sweeps' 1/12 day. The design-time check builds a solver
at the stiffest corner (largest diffusivity, longest horizon) per factor
and confirms with ``resolve_time_stepping`` that the solver keeps n_steps
(it raises the count only where its stability estimate is stricter); if
it raises it, the raised count is used and logged (spec.json
time_stepping). An evaluation whose solve reports another n_steps is
recorded as such (its snapshots then miss their days and the evaluation
fails). Snapshots: the session moments t_pre + offset_s mapped with
``session_snapshot_days`` to the last step end at least half a step before
the moment (the SA's run-one rule), written into the config as
snapshot_times so that the config alone reproduces the frames; the
sessions' days are distinct (checked), so the slot count equals the
number of sessions. Resolution: resolution_factor from the schedule
(below), 1.0 by default; the recorded frames come back on the
full-resolution grid (``_assemble_result`` upsamples them with
``_upsample_to``), so the Dice is always on the 1 mm segmentation grid.
Fields: every session frame is rounded for storage (``round_field``)
before the masks are taken, as the SA rounds its fields, the metrics are
computed, and the fields are discarded. NOTHING is written per
evaluation; the main process appends one row to evaluations.csv per
result.

Execution (``WorkerPool``): multiprocessing "spawn", one persistent worker
process per entry of --gpus (comma-separated CUDA device ids, default
0,1,2,3; --jobs-per-gpu, default 1, starts several per device; '' starts CPU
workers, for plumbing checks only). A worker's environment is set before
it starts (it inherits it, so the variables are in place before jax is
imported, which jax 0.11 needs: JAX_PLATFORMS and JAX_COMPILATION_CACHE_DIR
are read at import): CUDA_VISIBLE_DEVICES=<id>,
XLA_PYTHON_CLIENT_PREALLOCATE=false and the compilation cache
<output-dir>/<name>/jax_cache (JAX_COMPILATION_CACHE_DIR and
FISHER_KPP_JAX_CACHE: fisher_kpp_jax configures the cache itself at import
and its variable wins). kill -USR1 <pid> makes a worker (or the main
process) print its Python stack into the log. Each worker loads
the references and reports its JAX backend and device; a worker given a
GPU that reports another backend than "gpu" aborts the run (a shell
whose LD_LIBRARY_PATH breaks the CUDA plugin makes jax fall back to the
CPU silently, and a fit on the CPU would take days) unless
--allow-cpu-fallback turns that into a warning; then it loops on the job
queue: (eval_id, u, resolution_factor, save_dir) -> a flat result
record on the result queue. An exception in an evaluation becomes a
failed record (loss 1, the error string), never a hang; a worker process
that dies is detected by the main loop (it polls is_alive while waiting
with a timeout) and aborts the run with a message naming the worker; None
on the job queue stops a worker. The main process runs no JAX operation
and never initialises a JAX backend (it imports jax through
fisher_kpp_jax, as the SA scripts do; the design-time checks run in a
separate CPU-only subprocess, and the final re-solve runs in a worker on
--gpu), so it never takes GPU memory. Population size: --popsize, default
4 x the number of workers (16 on 4 GPUs) so that every generation fills
the workers; "gift" gives GIFT's default 4 + floor(3 ln N) = 10; an
integer sets it. The wall time of the first evaluation of every worker
(it includes the compilation) is reported separately (first_on_worker in
evaluations.csv, workers in summary.json). --dry-run evaluates the starts
once (one generation of K points, rows in dry_run/evaluations.csv, tag
dry_run), prints the per-evaluation wall times and exits: the plumbing
and timing check to run before a fit (it creates the directory; the fit
is then started with --resume, which finds no restart and begins at
restart 0).

CMA-ES (``CMAES``, ask/tell): GIFT's update equations and constants.
lambda = popsize, mu = lambda // 2, weights log((lambda + 1) / 2) - log(i + 1)
normalised, mueff = 1 / sum w^2, cc = (4 + mueff / N) / (N + 4 + 2 mueff / N),
cs = (mueff + 2) / (N + mueff + 5), c1 = 2 / ((N + 1.3)^2 + mueff),
cmu = min(1 - c1, 2 (mueff - 2 + 1 / mueff) / ((N + 2)^2 + mueff)),
damps = 1 + 2 max(0, sqrt((mueff - 1) / (N + 1)) - 1) + cs,
chiN = sqrt(2) Gamma((N + 1) / 2) / Gamma(N / 2). Sampling
x = m + sigma sqrtC z, z ~ N(0, I); the members sorted by loss;
m = sum w_i x_i over the mu best; ps = (1 - cs) ps + sqrt(cs (2 - cs) mueff) sum w_i z_i;
sigma *= exp(cs / damps (|ps| / chiN - 1)); Cmu = sum w_i y_i y_i^T with
y = sqrtC z; the stall test (N + 1) |ps|^2 < 2 N (N + 3) (1 - (1 - cs)^(2 gen))
(gen the 1-based generation number) with the two branches as written in
GIFT: pc = (1 - cc) pc + sqrt(cc (2 - cc) mueff) sum w_i y_i and
C = (1 - c1 - cmu) C + c1 pc pc^T + cmu Cmu when it holds, else
pc = (1 - cc) pc and C = (1 - c1 - cmu) C + c1 (pc pc^T + cc (2 - cc) C) + cmu Cmu
(sigma is updated before C, as in GIFT). Differences to GIFT's cmaes.py:
(1) bound handling, the ONE deliberate deviation: after sampling, x is
clipped to [0, 1] (and, with --n-seeds n > 1, its seed blocks are then
ordered along x, ``FitSpace.order_seeds``, the same way), the clipped
point is evaluated, and the step is
REPAIRED so that every update sees the same point, y = (x_clip - m) / sigma
and z = invsqrtC y, used in the mean, path and covariance updates (GIFT
evaluates the clipped point but updates the paths and the covariance with
the unclipped z and y, which degenerates the distribution on a boundary
optimum); (2) numpy.random.Generator (seeded, --seed, one stream per
restart) instead of random.gauss; (3) the symmetric eigendecomposition
C = B diag(d^2) B^T (numpy.linalg.eigh of the symmetrised C) gives
sqrtC = B diag(d) B^T and invsqrtC = B diag(1 / d) B^T instead of
scipy.linalg.sqrtm, eigenvalues below EIGENVALUE_FLOOR floored so that
invsqrtC exists; (4) float64 numpy sums instead of math.fsum; (5) ties in
the loss are broken by member order (a stable sort) rather than by GIFT's
tuple comparison; (6) the start x0 itself is evaluated first (generation
0, tag start) so that the incumbent exists from the first generation on
and a restart is never worse than its start. Restarts run sequentially,
each a fresh CMAES from its own start with --sigma0 (default 0.1; a
comma-separated list gives one value per start).

Stop of a restart (``StopRule``), tested after every generation: the
restart ends when BOTH hold (termination converged),
  no progress   the best loss so far (the incumbent's, the start
                evaluation included) fell by less than
                --stop-loss-improvement (default 0.001) over the last
                --stop-window generations (default 20): the value after
                generation g - 20 minus the value after generation g, so
                no restart ends before generation 20;
  contracted    the largest per-factor standard deviation of the sampling
                distribution, max_i sigma sqrt(C_ii) (``CMAES.spread``,
                after the generation's update), is below --stop-spread
                (default 0.01) in unit-cube coordinates: every factor is
                pinned to within 1 % of its range.
Neither test alone ends a restart: a stalled loss under a wide
distribution is still searching, and a narrow distribution whose loss
still falls is still descending. --generations (default 200; a
comma-separated list gives one value per start) is the maximum: a restart
that does not meet the rule, e.g. one whose step size never contracts,
ends there (termination generations). --stop-window 0 switches the rule
off, so that every restart runs its --generations. The termination and
the last max_i sigma sqrt(C_ii) (final_max_spread) of every restart are in
summary.json; the generation lines of the log print the spread as "max
spread".

The optimizer state (m, sigma,
C, ps, pc, gen, the rng state, the incumbent and its loss, the best loss
so far per generation for the no-progress test) is
checkpointed to restart_<k>/state.npz after every generation; --resume
continues an interrupted run from the last complete generation of the
last incomplete restart (the evaluations.csv rows of the incomplete
generation are discarded and redone; completed restarts are kept), with
the starts of starts.json and the settings checked against spec.json
(--generations and the three stop options included; a fit directory whose
spec.json has no stop record ran without the rule and is resumed with
--stop-window 0 and its own --generations).
Resolution schedule (--resolution-schedule, default 0:1.0 = full
resolution throughout): GIFT's format by generation fraction, e.g.
0:0.5,0.8:1.0 = factor 0.5 from the start and 1.0 from 80 % of the
restart's generations on (generation g runs at the factor of the last
entry whose fraction is at most (g - 1) / generations, generations being
the maximum --generations whether or not the stop rule ends the restart
earlier). At every switch
sigma is reset to the restart's sigma0, the incumbent is re-evaluated at
the new factor (one extra evaluation, tag incumbent_reeval) and the
incumbent is reset to it, so bests are never compared across factors;
every row carries its factor, and a restart's best is the incumbent of
its final factor. The stop rule is tested in the schedule's last stage
only, so that a restart always ends at its final factor, and its
no-progress window counts from that stage's switch (the re-evaluated
incumbent is its first value): with 0:0.5,0.8:1.0 and 200 generations the
last stage begins at generation 161 and the rule can end the restart from
generation 180 on.

Starts. --init-from-sweep <sweep-dir> (default DEFAULT_SWEEP_DIR, a
patient_sensitivity_analysis.py sweep of sub-01) with --top K (default 5):
the sweep's design.csv, qoi.csv and spec.json are read, its patient must
be --patient and the objective's sessions must be among its sessions.
Runs are ranked by a PROXY of the objective: the qoi rows are grouped by
run_name, per run the maximum over its rows of the weighted mean (the
fit's weights, NaN dropped) over the objective's sessions of
<ses>_dice_core is taken, the runs are sorted descending and the top K
runs with DISTINCT starts are kept: a run whose converted unit-cube
point lies within --min-start-distance (Euclidean distance in [0, 1]^n,
default 0.25) of a start already taken is skipped and recorded (the runs
of one Saltelli block differ in one factor or only in parameters the fit
fixes, so without the distance the top K would all come from the best
block). The proxy is the closest quantity qoi.csv offers:
in a sampled-mode sweep every row of a run carries its own sampled core
threshold, so the maximum over the rows profiles the threshold over the
sampled values (not the fit's grid), and the Dice are the sweep's (14-day
adjuvant cycles before 2026-09-17, and the necrotic and the enhancing
tumour as the post-op core before 2026-10-01, both recorded in the sweep's
spec.json; the fit's timeline and masks use the SA's current constants),
so the proxy is not the fit's objective at that point; the start is evaluated with the objective
at generation 0. Each run's design row is converted: v, lambda, sigma
from the row, growth_length_mm = v preop_time, the seed voxel
seed_voxel_i/j/k mapped back into box coordinates ((v - lo) / (hi - lo);
with --n-seeds n > 1 every seed block takes the row's one voxel, so the
seeds start together and the optimizer separates them),
rt_alpha and chemo_kill_rate; the values are clipped into the fit's
ranges (recorded) and mapped with to_unit. The row's seed_peak_density is
carried when the fit fits it (2026-09-27 file) and not carried when the
file fixes it; the row's diffusivity_ratio and rt_alpha_beta_ratio are not
carried (fixed in the fit), nor rt_alpha and chemo_kill_rate with
--objective preop (dropped; the not-carried values are recorded). If the sweep directory does not exist and no
--init-values is given the script exits with an error; with
--init-values it warns and uses the manual start. --no-sweep-init
disables the sweep starts. --init-values name=value,... (physical units,
every fitted factor named, the per-seed box factors included; its seed
blocks are ordered along x, recorded when that changed them) adds one
manual start after the sweep starts.
--no-sweep-init without --init-values gives one start at the unit-cube
centre (every seed at the box centre). starts.json records every start
(source, physical and unit values, proxy). The subcommand starts prints
the resolved starts and exits (no GPU).

Output layout (--output-dir, default DEFAULT_OUTPUT_DIR; --name required;
nothing is written outside <output-dir>/<name>/):
  spec.json            patient, sessions (requested and simulated), solver,
                       timeline (the SA's record), label
                       conventions, data_checks, protocol, the search space
                       (source, factors, fixed values, dropped factors), the
                       objective settings (mode, scope, sessions, weights,
                       grids), the parametrisation (clamp range, seed box,
                       formulas, objective_scope), the CMA-ES settings (the
                       maximum generations and the stop rule among them), time_stepping
                       (n_steps, dt range and the design-time check per
                       resolution factor), workers, argv, created
  search_space.json    copy of the file used
  base_config.json     the config of the unit-cube centre with the
                       patient's volumes and its timeline (the design-time
                       checks ran on its corner variants; no solve)
  starts.json          the resolved starts
  restart_<k>/
    evaluations.csv    one row per evaluation, appended as results arrive
                       (``evaluation_columns``: eval_id, restart,
                       generation, member, worker, resolution_factor,
                       u_<factor> and <factor> per factor,
                       white_matter_diffusivity, rho, gaussian_seed_mass,
                       gaussian_seed_diffusion_time, preop_time,
                       preop_time_clamped, seed_voxel_i/j/k and
                       seed_snapped (suffixed _<k> per seed with
                       --n-seeds n > 1), success, error, loss, J,
                       core_threshold_star,
                       edema_threshold_star, necrotic_threshold_star,
                       n_nan_sessions, per session
                       <ses>_dice_core_star, <ses>_dice_whole_star,
                       <ses>_dice_necrotic_star, <ses>_log_vol_ratio_core,
                       <ses>_dice_core_fixed, <ses>_dice_whole_fixed,
                       <ses>_dice_necrotic_fixed, with the soft Dice
                       <ses>_soft_dice_core_star,
                       <ses>_soft_dice_whole_star and
                       <ses>_soft_dice_necrotic_star, n_steps, dt,
                       solve_wall_time_s, wall_time_s, first_on_worker,
                       tag; tag is empty, start, incumbent_reeval or
                       dry_run; member is -1 for the start and the
                       re-evaluations)
    trace.npz          per generation: gen, xmean, sigma, C, ps, pc,
                       best_loss, mean_loss, n_failed, resolution_factor
                       (GIFT's trace without wandb)
    state.npz          the resume checkpoint (with complete and the
                       termination: converged, generations or interrupted)
  dry_run/evaluations.csv   the --dry-run rows
  summary.json         restarts ranked by best loss (best unit and physical
                       values, derived values, thresholds, per-session
                       Dice, n_evaluations, wall time, generations_max and
                       generations_done, the termination, final_sigma and
                       final_max_spread), the overall best
                       (restart, eval_id), the workers, the resolve record
  best/                written by resolve only: config.json (with the
                       evaluation's _fit record), result.json,
                       <ses>_<field>.nii.gz and final_<field>.nii.gz per
                       recorded field (cell_density; or proliferative,
                       necrotic and nutrient with --solver twospecies)
                       as the SA's run-one writes them (``Result.save`` and
                       ``_save_session_snapshots``), timeline.json, and
                       objective.json with the objective recomputed at full
                       resolution next to the logged values
  jax_cache/           the workers' persistent compilation cache

Subcommands: starts (the resolved starts, no GPU); fit (everything:
design-time checks -> starts -> restarts -> summary -> resolve, unless
--no-resolve); resolve --fit-dir <dir> [--restart k] --gpu <id> (rebuild
the config of the overall best, or of restart k's best, from its logged
unit vector with evaluation_config(u, 1.0), re-solve it once at
resolution_factor 1.0 in one worker on --gpu, snapshot the sessions and
write best/; the resolve is recorded in summary.json). Run from the
project root, e.g.:
  python scripts/patient_cmaes_fit.py starts --top 5
  python scripts/patient_cmaes_fit.py fit --name fit_sub01 --gpus 0,1,2,3 --top 5 --dry-run
  python scripts/patient_cmaes_fit.py fit --name fit_sub01 --gpus 0,1,2,3 --top 5 --resume
  python scripts/patient_cmaes_fit.py fit --name fit_sub01 --gpus 0,1,2,3 --top 5
  python scripts/patient_cmaes_fit.py fit --objective preop --name fit_sub01_preop --gpus 0 --top 5
  python scripts/patient_cmaes_fit.py fit --n-seeds 3 --name fit_sub01_3seeds --gpus 0,1,2,3 --top 5
  python scripts/patient_cmaes_fit.py resolve --fit-dir /mnt/Drive4/lucas/stupp_patient_fit/fit_sub01 --gpu 0

Adaptations of the imported code, without changing it: ``parse_sessions``
does not know the pre-op session, so the pre-op id is removed from the
requested ids before ``select_sessions`` (which puts it first) and kept
for the objective; ``run_config`` takes a SearchSpace, so the config is
assembled here with the same keys; the frames of ``Result.time_series``
are matched to the sessions by their recorded day (nearest within half a
step); the final re-solve runs in a worker process rather than in the
main process, so that the main process never initialises JAX; the
protocol doses of a fit directory are taken from its spec.json (the
copied base_config.json holds the patient's shifted schedule, which
``protocol_from_config`` is not meant to parse).
"""

from __future__ import annotations

import argparse
import csv
import faulthandler
import json
import math
import os
import shutil
import signal
import sys
import time
import traceback
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from multiprocessing import get_context
from multiprocessing.context import BaseContext
from multiprocessing.process import BaseProcess
from pathlib import Path
from queue import Empty
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "32")

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import jax  # noqa: E402  (the workers report their backend; the main process runs no JAX operation)
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from fisher_kpp_jax import FKPPSolver, TwoCompartmentWithNutrientFKPPSolver, read_config, write_config  # noqa: E402
from patient_sensitivity_analysis import (  # noqa: E402
    ADJUVANT_CYCLE_DAYS,
    CORE_LABELS,
    DEFAULT_PATIENT,
    DEFAULT_PATIENT_ROOT,
    DEFAULT_SESSION_LABELS,
    FIXED_THRESHOLDS,
    LABEL_CAVITY,
    LABEL_CONVENTIONS,
    LABEL_NECROTIC,
    LABEL_PREOP,
    OBJECTIVE_CORE_THRESHOLD_FLOOR,
    OBJECTIVE_GRID_CORE,
    OBJECTIVE_LOSSES,
    PATIENT_VOLUME_KEYS,
    PREOP_SESSION_WEIGHT,
    SOFT_DICE_EPSILON_ML,
    THRESHOLD_GRID_CORE as SA_THRESHOLD_GRID_CORE,
    THRESHOLD_GRID_EDEMA,
    TIMELINE_FILE,
    TIMELINE_KEYS,
    PatientData,
    Protocol,
    Reference,
    Session,
    Timeline,
    _save_session_snapshots,
    build_timeline,
    check_patient_data,
    check_preop_labels,
    comparable_label_conventions,
    crop_box,
    dice_pair,
    distinct_runs,
    format_timeline,
    load_segmentation,
    model_core_mask,
    objective_session_references,
    parse_sessions,
    patient_files,
    patient_seed_geometry,
    protocol_from_config,
    read_config_from_mapping,
    read_session_labels,
    region_mean,
    select_sessions,
    session_snapshot_days,
    snapshot_file,
    soft_dice_epsilon_voxels,
    weighted_session_mean,
)
from sensitivity_analysis import (  # noqa: E402
    DEFAULT_CONFIG,
    GROWTH_SPEED_FACTOR,
    GROWTH_WIDTH_FACTOR,
    SEED_PEAK_FACTOR,
    SEED_SIGMA_FACTOR,
    SOLVER_KEY,
    TIME_STEP_KEYS,
    SearchSpaceParameter,
    SeedGeometry,
    _csv_cell,
    _is_success,
    _parse_parameter,
    as_float,
    growth_parameters,
    names_solver,
    read_csv,
    read_json,
    round_field,
    seed_parameters,
    transform_factor,
    write_csv,
    write_json,
)

# The solver (--solver): the class, its treated base config and its search
# space, and the state fields the objective reads (``region_densities``).
SOLVER_MODES: dict[str, type[FKPPSolver] | type[TwoCompartmentWithNutrientFKPPSolver]] = {
    "standard": FKPPSolver,
    "twospecies": TwoCompartmentWithNutrientFKPPSolver,
}
DEFAULT_SOLVER_MODE = "standard"
DEFAULT_CONFIGS: dict[str, Path] = {
    "standard": Path(DEFAULT_CONFIG),
    "twospecies": _ROOT / "fisher_kpp_jax" / "configs" / "TwoCompartmentWithNutrientFKPPSolver_stupp.json",
}
DEFAULT_SEARCH_SPACES: dict[str, Path] = {
    "standard": _ROOT / "fisher_kpp_jax" / "search_spaces" / "patient_fit_search_space.json",
    "twospecies": _ROOT / "fisher_kpp_jax" / "search_spaces" / "patient_fit_search_space_twospecies.json",
}
MODEL_FIELDS: dict[str, tuple[str, ...]] = {
    "standard": ("cell_density",),
    "twospecies": ("proliferative", "necrotic"),
}
DEFAULT_SEARCH_SPACE = DEFAULT_SEARCH_SPACES[DEFAULT_SOLVER_MODE]
DEFAULT_OUTPUT_DIR = Path("/mnt/Drive4/lucas/stupp_patient_fit")
DEFAULT_SWEEP_DIR = Path("/mnt/Drive4/lucas/stupp_sensitivity_analysis_patient/sa_sub01_2026-09-16")
DEFAULT_SESSIONS = "01-08"  # the objective's sessions, the pre-op one included (``split_sessions``)
# The definitions of the objective that the patient sensitivity analysis
# scores as well are imported from scripts/patient_sensitivity_analysis.py
# (its objective QoIs): PREOP_SESSION_WEIGHT, SOFT_DICE_EPSILON_ML,
# OBJECTIVE_GRID_CORE with its floor, OBJECTIVE_LOSSES, ``dice_pair``,
# ``model_core_mask``, ``objective_session_references``,
# ``weighted_session_mean`` and ``region_mean``.
# The pre-op session's weight (``parse_session_weights``): unless
# --session-weights names it, the pre-op weight is PREOP_SESSION_WEIGHT (2,
# against 1 per later session). An objective of the pre-op session alone
# weighs it 1.
# The fit's masks (``fit_session_references``, since 2026-09-28): the SA's,
# with every later session's cavity also covering the post-op cavity (the
# solver's resection cavity), so the region the model keeps empty is never
# scored.
FIT_LABEL_CONVENTIONS: dict[str, Any] = {
    **LABEL_CONVENTIONS,
    "postop_exclusion": (
        f"in every later session, the post-op session's label {LABEL_CAVITY} voxels (the solver's resection cavity) "
        f"and the session's own label {LABEL_CAVITY} voxels after the cavity correction are removed from the model "
        "and the reference masks"
    ),
}


def same_label_conventions(recorded: Mapping[str, Any] | None) -> bool:
    """Whether a fit's recorded label_conventions are the script's
    FIT_LABEL_CONVENTIONS (``comparable_label_conventions`` of both, so
    the legacy pre-op relabel key does not count)."""
    return json.dumps(comparable_label_conventions(recorded), sort_keys=True) == json.dumps(
        comparable_label_conventions(FIT_LABEL_CONVENTIONS), sort_keys=True
    )


DEFAULT_FIT_GPUS = "0,1,2,3"
DEFAULT_JOBS_PER_GPU = 1
DEFAULT_TOP = 5
DEFAULT_MIN_START_DISTANCE = 0.25  # Euclidean distance in the unit cube between sweep starts
DEFAULT_PREOP_TIME_RANGE = "7,200"  # days
DEFAULT_STEPS_PER_DAY = 12.0
DEFAULT_SIGMA0 = "0.1"
DEFAULT_GENERATIONS = "200"  # the maximum per restart; the stop rule below usually ends a restart earlier
# The automatic stop of a restart (``StopRule``, the module docstring's
# CMA-ES section): both tests must hold after a generation.
DEFAULT_STOP_WINDOW = 20  # generations of the no-progress test; 0 = no automatic stop
DEFAULT_STOP_LOSS_IMPROVEMENT = 1e-3  # no progress: the best loss so far fell by less than this over the window
DEFAULT_STOP_SPREAD = 1e-2  # contracted: max_i sigma sqrt(C_ii) below this (unit cube, 1 % of a factor's range)
TERMINATION_INTERRUPTED = "interrupted"
TERMINATION_CONVERGED = "converged"  # the stop rule held
TERMINATION_GENERATIONS = "generations"  # the maximum was reached
DEFAULT_SEED = 0
DEFAULT_RESOLUTION_SCHEDULE = "0:1.0"
DEFAULT_POPSIZE = "auto"
POPSIZE_PER_WORKER = 4  # "auto": this many members per worker
LOSS_MODES: tuple[str, ...] = ("core", "core+whole", "core+necrotic")
DEFAULT_LOSS = "core"
# --loss unset: the loss per solver. The two-species solver fits its
# necrotic compartment to the necrotic label (core+necrotic, 2026-10-02):
# under --loss core the fit switched necrosis off (fit_sub01_twospecies_2026-10-01:
# the necrosis factors on their floors, N below 0.6 everywhere), because
# that loss cannot reward necrotic cells. OBJECTIVE_LOSSES is also the loss
# the patient sensitivity analysis scores per solver.
DEFAULT_LOSSES: dict[str, str] = dict(OBJECTIVE_LOSSES)  # standard: core; twospecies: core+necrotic
# The Dice the objective scores (``Objective.dice``, ``dice_pair``; the
# module docstring's Objective). soft (every fit set up since 2026-11-20):
# (2 overlap + epsilon) / (model + reference + epsilon) on the volumes of
# the thresholded masks, epsilon = SOFT_DICE_EPSILON_ML (0.5 mL, 500 voxels
# at 1 mm). plain: the SA's
# ``dice``, kept for the fit directories set up before (a spec.json without
# the objective's "dice" entry), which resume and resolve with it.
DICE_MODES: tuple[str, ...] = ("soft", "plain")
DEFAULT_DICE = "soft"
# The objective's scope (--objective, the module docstring's Objective
# scope): full = the pre-op session and the later sessions of --sessions
# under the treated forward run; preop = the pre-op session alone under
# the untreated growth to the pre-op scan, TREATMENT_FACTORS not fitted.
OBJECTIVE_SCOPES: tuple[str, ...] = ("full", "preop")
DEFAULT_OBJECTIVE_SCOPE = "full"
FULL_RESOLUTION = 1.0

# The script factors (not solver parameters): the required ones are ranges;
# the optional one (seed_peak_density) is a range (fitted) or a fixed number
# (a script constant, the 2026-09-25 file).
GROWTH_LENGTH_FACTOR = "growth_length_mm"
SEED_BBOX_FACTORS: tuple[str, ...] = ("seed_bbox_x", "seed_bbox_y", "seed_bbox_z")
# --n-seeds: the number of seeds (any n >= 1). The search-space file's
# three box factors stand for one seed; with n > 1 they are expanded into
# one block per seed (``seed_bbox_names``), the width and the peak stay
# shared. The seeds are ordered along x (``FitSpace.order_seeds``).
DEFAULT_N_SEEDS = 1
SEED_VOXEL_COLUMNS: tuple[str, ...] = ("seed_voxel_i", "seed_voxel_j", "seed_voxel_k")
SEED_SNAPPED_COLUMN = "seed_snapped"


def seed_suffix(k: int, n_seeds: int) -> str:
    """The per-seed suffix of a factor or column name: '' with one seed,
    '_<k>' (k 1-based) with several."""
    if not 1 <= int(k) <= int(n_seeds):
        raise ValueError(f"seed {k} is not one of {n_seeds} seed(s).")
    return "" if int(n_seeds) == 1 else f"_{int(k)}"


def seed_bbox_names(k: int, n_seeds: int) -> tuple[str, str, str]:
    """The three box factors of seed k (1-based) of n: seed_bbox_x/y/z with
    one seed, seed_bbox_x_<k>/y_<k>/z_<k> with several."""
    suffix = seed_suffix(k, n_seeds)
    names = tuple(f"{name}{suffix}" for name in SEED_BBOX_FACTORS)
    return names[0], names[1], names[2]


def is_seed_bbox_factor(name: str) -> bool:
    """Whether a factor name is a seed box factor, bare or per seed."""
    for base in SEED_BBOX_FACTORS:
        if name == base:
            return True
        if name.startswith(base + "_") and name[len(base) + 1 :].isdigit():
            return True
    return False


def seed_columns(n_seeds: int) -> list[str]:
    """The per-seed evaluations.csv columns, seed_voxel_i/j/k and
    seed_snapped per seed, suffixed as the factors (``seed_suffix``)."""
    return [
        f"{column}{seed_suffix(k, n_seeds)}"
        for k in range(1, int(n_seeds) + 1)
        for column in (*SEED_VOXEL_COLUMNS, SEED_SNAPPED_COLUMN)
    ]
REQUIRED_SCRIPT_FACTORS: tuple[str, ...] = (
    GROWTH_SPEED_FACTOR,
    GROWTH_WIDTH_FACTOR,
    SEED_SIGMA_FACTOR,
    GROWTH_LENGTH_FACTOR,
    *SEED_BBOX_FACTORS,
)
SCRIPT_CONSTANTS: tuple[str, ...] = (SEED_PEAK_FACTOR,)  # allowed as fixed numbers
SCRIPT_FACTORS: tuple[str, ...] = (*REQUIRED_SCRIPT_FACTORS, *SCRIPT_CONSTANTS)
# The treatment factors: no effect before the pre-op scan, so --objective
# preop removes them from the search space (``read_fit_search_space``).
TREATMENT_FACTORS: tuple[str, ...] = ("rt_alpha", "chemo_kill_rate")
# The solver factors every sweep varies; a sweep start must carry them
# (when the fit fits them).
STANDARD_SOLVER_FACTORS: tuple[str, ...] = TREATMENT_FACTORS
# A solver factor the sweep has no column for starts here (clipped into
# the fit's range; a factor not listed starts at the unit-cube centre).
# The two-species values are a WELL-FED tumour (2026-10-01): at the
# midpoint of the ranges (necrosis 0.1 /day, threshold 0.5, nutrient
# diffusivity 0.1 mm^2/day, consumption 0.1 /day, a depletion length of
# 1 mm) the nutrient is gone everywhere but a thin rim, the viable cells
# turn necrotic throughout, and P reaches the core threshold nowhere after
# the surgery: every post-op core Dice of the first generation of
# fit_sub01_twospecies_2026-10-01_starved_start was 0, a flat start the
# optimizer had to walk out of. Here the depletion length is 5 mm and the
# necrosis time scale 50 days, a little inside the range ends (unit-cube
# coordinates 0.06 to 0.85) so that the first proposals are not clipped.
SWEEP_FILL_VALUES: dict[str, float] = {
    "necrosis_rate": 0.02,
    "nutrient_threshold": 0.15,
    "nutrient_diffusivity": 0.5,
    "nutrient_consumption_rate": 0.02,
}
DERIVED_SOLVER_KEYS: tuple[str, ...] = (
    "white_matter_diffusivity",
    "rho",
    "gaussian_seed_mass",
    "gaussian_seed_diffusion_time",
)
SEED_POSITIONS_KEY = "gaussian_seed_positions"  # the solver's seed entry, [[x, y, z]] fractions
# Config entries the script sets per evaluation; a search space may not hold them.
FORBIDDEN_KEYS: tuple[str, ...] = (
    *TIMELINE_KEYS,
    "stopping_time",
    *PATIENT_VOLUME_KEYS,
    *TIME_STEP_KEYS,
    "resolution_factor",
    *DERIVED_SOLVER_KEYS,
    SEED_POSITIONS_KEY,
)
# The resolved base-config values the parametrisation depends on.
CONSTANT_KEYS: tuple[str, ...] = ("min_tissue_fraction", "gaussian_seed_floor", "gaussian_seed_scale")

# The fit's core threshold grid: the SA's without the values below the floor
# (2026-09-27, see the module docstring's Objective); the edema grid is the SA's.
CORE_THRESHOLD_FLOOR = OBJECTIVE_CORE_THRESHOLD_FLOOR  # 0.5
THRESHOLD_GRID_CORE: tuple[float, ...] = OBJECTIVE_GRID_CORE  # 0.50..0.85


# The necrotic threshold grid (--loss core+necrotic): the edema and the SA's
# core grids joined, 0.10..0.85 (2026-10-02; the necrotic density stays
# below the core densities, so its grid starts lower than the core grid).
THRESHOLD_GRID_NECROTIC: tuple[float, ...] = tuple(sorted(set(THRESHOLD_GRID_EDEMA) | set(SA_THRESHOLD_GRID_CORE)))
FIXED_NECROTIC_THRESHOLD = FIXED_THRESHOLDS[1]  # 0.3: the fixed-pair column of the necrotic region


def fit_threshold_pairs() -> list[tuple[float, float]]:
    """The SA's ``threshold_pairs`` on the fit's grids: every (core, edema)
    pair of THRESHOLD_GRID_CORE x THRESHOLD_GRID_EDEMA with edema < core,
    in grid order."""
    return [(core, edema) for core in THRESHOLD_GRID_CORE for edema in THRESHOLD_GRID_EDEMA if edema < core]


# The smallest threshold any metric applies (the crop box's threshold).
MIN_THRESHOLD = float(min(*THRESHOLD_GRID_CORE, *THRESHOLD_GRID_EDEMA, *THRESHOLD_GRID_NECROTIC, *FIXED_THRESHOLDS))

# evaluations.csv columns besides the factor and session columns.
BOOKKEEPING_COLUMNS: list[str] = ["eval_id", "restart", "generation", "member", "worker", "resolution_factor"]


def derived_columns(n_seeds: int) -> list[str]:
    """The derived columns of evaluations.csv: the derived solver keys,
    preop_time and its clamp flag, then the per-seed columns
    (``seed_columns``)."""
    return [*DERIVED_SOLVER_KEYS, "preop_time", "preop_time_clamped", *seed_columns(n_seeds)]


OUTCOME_COLUMNS: list[str] = [
    "success",
    "error",
    "loss",
    "J",
    "core_threshold_star",
    "edema_threshold_star",
    "necrotic_threshold_star",
    "n_nan_sessions",
]
SESSION_COLUMNS: list[str] = [
    "dice_core_star",
    "dice_whole_star",
    "dice_necrotic_star",
    "log_vol_ratio_core",
    "dice_core_fixed",
    "dice_whole_fixed",
    "dice_necrotic_fixed",
]
# With the soft Dice (``Objective.session_columns``): the terms of J, after
# the plain-Dice columns above.
SOFT_SESSION_COLUMNS: list[str] = ["soft_dice_core_star", "soft_dice_whole_star", "soft_dice_necrotic_star"]
TAIL_COLUMNS: list[str] = ["n_steps", "dt", "solve_wall_time_s", "wall_time_s", "first_on_worker", "tag"]
INT_COLUMNS: frozenset[str] = frozenset({"eval_id", "restart", "generation", "member", "worker", "n_nan_sessions", "n_steps"})
BOOL_COLUMNS: frozenset[str] = frozenset({"preop_time_clamped", "success", "first_on_worker"})
STR_COLUMNS: frozenset[str] = frozenset({"error", "tag"})


def is_int_column(key: str) -> bool:
    """An integer column: INT_COLUMNS and the seed voxel columns of every seed."""
    return key in INT_COLUMNS or any(key == column or key.startswith(column + "_") for column in SEED_VOXEL_COLUMNS)


def is_bool_column(key: str) -> bool:
    """A boolean column: BOOL_COLUMNS and the seed_snapped column of every seed."""
    return key in BOOL_COLUMNS or key == SEED_SNAPPED_COLUMN or key.startswith(SEED_SNAPPED_COLUMN + "_")
TAG_START = "start"
TAG_REEVAL = "incumbent_reeval"
TAG_DRY_RUN = "dry_run"
MEMBER_NONE = -1  # the member column of the start and the re-evaluations

# Files of a restart directory and of the fit directory.
EVALUATIONS_FILE = "evaluations.csv"
TRACE_FILE = "trace.npz"
STATE_FILE = "state.npz"
SPEC_FILE = "spec.json"
STARTS_FILE = "starts.json"
SUMMARY_FILE = "summary.json"
BEST_DIR = "best"
DRY_RUN_DIR = "dry_run"
CACHE_DIR = "jax_cache"
OBJECTIVE_FILE = "objective.json"

# Worker pool.
POLL_SECONDS = 5.0
WORKER_STOP_TIMEOUT_S = 60.0
READY_NOTE_SECONDS = 60.0
# The CPU-only environment of the design-time check subprocess.
DESIGN_CHECK_ENV: dict[str, str | None] = {"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""}

# CMA-ES numerics.
EIGENVALUE_FLOOR = 1e-20


# --- command-line value parsing ---


def parse_preop_time_range(text: str) -> tuple[float, float]:
    """The clamp range of preop_time from "lo,hi" (days): 0 < lo < hi."""
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    if len(parts) != 2:
        raise ValueError(f"--preop-time-range must be 'lo,hi' in days, got {text!r}.")
    lo, hi = float(parts[0]), float(parts[1])
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi):
        raise ValueError(f"--preop-time-range needs 0 < lo < hi, got {lo!r}, {hi!r}.")
    return lo, hi


def parse_session_weights(
    text: str | Mapping[str, Any], session_ids: Sequence[str], preop_id: str | None = None
) -> dict[str, float]:
    """
    The objective's session weights from "ses-01=1,ses-02=1,..." (or a
    mapping): every named session must be one of the objective's sessions,
    an unnamed later one weighs 1, an unnamed pre-op session (preop_id)
    weighs PREOP_SESSION_WEIGHT (1 when it is the only session), no
    weight is negative and at least
    one is positive. A spec's recorded weights name every session, so a
    resumed fit keeps its own.
    """
    given: dict[str, float] = {}
    if isinstance(text, Mapping):
        given = {str(key): float(value) for key, value in text.items()}
    else:
        for item in (part.strip() for part in str(text).split(",") if part.strip()):
            name, sep, value = item.partition("=")
            if not sep:
                raise ValueError(f"--session-weights: expected name=value, got {item!r}.")
            given[name.strip()] = float(value)
    unknown = sorted(set(given) - set(session_ids))
    if unknown:
        raise ValueError(f"--session-weights: session(s) {unknown} are not among the objective's {list(session_ids)}.")
    weights = {sid: float(given.get(sid, 1.0)) for sid in session_ids}
    if preop_id in weights and preop_id not in given:
        weights[preop_id] = PREOP_SESSION_WEIGHT if len(weights) > 1 else 1.0
    if any(not np.isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError(f"--session-weights must be finite and nonnegative, got {weights}.")
    if not any(w > 0 for w in weights.values()):
        raise ValueError("--session-weights: at least one weight must be positive.")
    return weights


def parse_float_list(text: str, name: str, n: int) -> list[float]:
    """A comma-separated list of positive floats broadcast to n values
    (one value applies to every start; else one per start)."""
    values = [float(part) for part in str(text).split(",") if part.strip()]
    if not values or any(not np.isfinite(v) or v <= 0 for v in values):
        raise ValueError(f"{name} must be positive number(s), got {text!r}.")
    if len(values) == 1:
        return values * n
    if len(values) != n:
        raise ValueError(f"{name}: {len(values)} values for {n} start(s); give one or one per start.")
    return values


def parse_int_list(text: str, name: str, n: int) -> list[int]:
    """As ``parse_float_list`` for positive integers."""
    values = [int(part) for part in str(text).split(",") if part.strip()]
    if not values or any(v < 1 for v in values):
        raise ValueError(f"{name} must be positive integer(s), got {text!r}.")
    if len(values) == 1:
        return values * n
    if len(values) != n:
        raise ValueError(f"{name}: {len(values)} values for {n} start(s); give one or one per start.")
    return values


def parse_gpus(text: str) -> list[str | None]:
    """The GPU ids of --gpus; '' gives one CPU slot (None)."""
    gpus: list[str | None] = [g.strip() for g in str(text).split(",") if g.strip()]
    return gpus or [None]


@dataclass(frozen=True)
class ResolutionSchedule:
    """
    GIFT's resolution schedule by generation fraction: entries
    (fraction, factor), the first at fraction 0; generation g (1-based) of
    a restart with G generations runs at the factor of the last entry
    whose fraction is at most (g - 1) / G.
    """

    entries: tuple[tuple[float, float], ...]

    @classmethod
    def parse(cls, text: str) -> ResolutionSchedule:
        entries: list[tuple[float, float]] = []
        for item in (part.strip() for part in str(text).split(",") if part.strip()):
            fraction, sep, factor = item.partition(":")
            if not sep:
                raise ValueError(f"--resolution-schedule: expected fraction:factor, got {item!r}.")
            entries.append((float(fraction), float(factor)))
        if not entries:
            raise ValueError("--resolution-schedule must name at least one entry.")
        entries.sort()
        fractions = [f for f, _ in entries]
        if fractions[0] != 0.0 or any(not 0 <= f < 1 for f in fractions) or len(set(fractions)) != len(fractions):
            raise ValueError(f"--resolution-schedule: the fractions must start at 0, lie in [0, 1) and be distinct, got {fractions}.")
        if any(not (np.isfinite(r) and 0 < r <= 1) for _, r in entries):
            raise ValueError(f"--resolution-schedule: the factors must lie in (0, 1], got {[r for _, r in entries]}.")
        return cls(tuple(entries))

    @property
    def factors(self) -> list[float]:
        """The distinct factors, ascending."""
        return sorted({factor for _, factor in self.entries})

    def factor_at(self, generation: int, n_generations: int) -> float:
        fraction = (int(generation) - 1) / float(n_generations)
        factor = self.entries[0][1]
        for start, value in self.entries:
            if start <= fraction:
                factor = value
        return factor

    def in_last_stage(self, generation: int, n_generations: int) -> bool:
        """Whether the generation runs under the schedule's last entry."""
        return self.entries[-1][0] <= (int(generation) - 1) / float(n_generations)

    def record(self) -> dict[str, Any]:
        return {
            "entries": [{"fraction": f, "factor": r} for f, r in self.entries],
            "rule": "generation g (1-based) runs at the factor of the last entry whose fraction is at most (g - 1) / generations",
        }


# --- search space and parametrisation ---


@dataclass(frozen=True)
class FitSpace:
    """
    The fit's search-space file (``read_fit_search_space``).

    Attributes:
        factors: The fitted factors by name, in file order (the coordinate
            order of the unit cube).
        overrides: Fixed solver parameters written into every run config.
        constants: Fixed script constants (seed_peak_density when the file
            fixes it; empty when it is fitted).
        source: The file's entries as read, comments included.
        path: The file.
        dropped: The file's factors the objective scope removed from the
            fit (TREATMENT_FACTORS with --objective preop), by name;
            neither fitted nor written (the base config's values stand).
        n_seeds: The number of seeds (--n-seeds): the file's three box
            factors expanded into one block per seed (``seed_bbox_names``).
    """

    factors: dict[str, SearchSpaceParameter]
    overrides: dict[str, Any]
    constants: dict[str, float]
    source: dict[str, Any]
    path: Path
    dropped: dict[str, SearchSpaceParameter] = field(default_factory=dict)
    n_seeds: int = DEFAULT_N_SEEDS

    @property
    def names(self) -> list[str]:
        return list(self.factors)

    @property
    def dimension(self) -> int:
        return len(self.factors)

    @property
    def solver_factor_names(self) -> list[str]:
        """The factors that are solver parameters, written directly."""
        return [name for name in self.factors if name not in SCRIPT_FACTORS and not is_seed_bbox_factor(name)]

    @property
    def seed_blocks(self) -> list[tuple[str, str, str]]:
        """The box factors of every seed, seed 1 first (``seed_bbox_names``)."""
        return [seed_bbox_names(k, self.n_seeds) for k in range(1, self.n_seeds + 1)]

    @property
    def seed_bbox_names(self) -> list[str]:
        """Every seed's box factors, in seed order."""
        return [name for block in self.seed_blocks for name in block]

    def seed_order(self, values: Mapping[str, float]) -> list[int]:
        """The seed indices (0-based) sorted by the seeds' x box coordinate
        (a stable sort: equal x keeps the given order)."""
        xs = [float(values[block[0]]) for block in self.seed_blocks]
        return sorted(range(self.n_seeds), key=lambda i: xs[i])

    def order_seed_values(self, values: Mapping[str, float]) -> dict[str, float]:
        """The factor values with the seed blocks permuted so that their x
        box coordinates ascend (seed 1 the left-most); every other value
        as given."""
        out = dict(values)
        blocks = self.seed_blocks
        for target, source in enumerate(self.seed_order(values)):
            for name_target, name_source in zip(blocks[target], blocks[source], strict=True):
                out[name_target] = values[name_source]
        return out

    def order_seeds(self, u: NDArray | Sequence[float]) -> NDArray:
        """
        ``order_seed_values`` on a unit vector (the box factors are linear
        on [0, 1], so the unit coordinate is the box coordinate): the
        CMA-ES repair of the seed order. A copy; the identity with one
        seed.
        """
        vector = np.array(u, dtype=np.float64).ravel()
        if self.n_seeds == 1:
            return vector
        index = {name: i for i, name in enumerate(self.factors)}
        blocks = [[index[name] for name in block] for block in self.seed_blocks]
        xs = [float(vector[block[0]]) for block in blocks]
        order = sorted(range(self.n_seeds), key=lambda i: xs[i])
        out = vector.copy()
        for target, source in enumerate(order):
            out[blocks[target]] = vector[blocks[source]]
        return out

    @property
    def seed_peak_fitted(self) -> bool:
        """Whether seed_peak_density is a factor (else a constant)."""
        return SEED_PEAK_FACTOR in self.factors

    def seed_peak(self, physical: Mapping[str, float]) -> float:
        """The seed peak density of a point: its factor value or the constant."""
        if self.seed_peak_fitted:
            return float(physical[SEED_PEAK_FACTOR])
        return float(self.constants[SEED_PEAK_FACTOR])

    def seed_peak_bounds(self) -> tuple[float, float]:
        """The (min, max) the seed peak density can take."""
        if self.seed_peak_fitted:
            factor = self.factors[SEED_PEAK_FACTOR]
            return float(factor.low), float(factor.high)
        value = float(self.constants[SEED_PEAK_FACTOR])
        return value, value

    def seed_peak_record(self) -> dict[str, Any]:
        low, high = self.seed_peak_bounds()
        return {"fitted": self.seed_peak_fitted, "min": low, "max": high}

    def check_unit(self, u: NDArray | Sequence[float]) -> NDArray:
        """u as a float64 vector of the space's dimension within [0, 1]."""
        vector = np.asarray(u, dtype=np.float64).ravel()
        if vector.shape != (self.dimension,):
            raise ValueError(f"a unit vector must have {self.dimension} coordinates, got shape {vector.shape}.")
        if not np.all(np.isfinite(vector)) or np.any(vector < 0) or np.any(vector > 1):
            raise ValueError(f"a unit vector must lie in [0, 1]^{self.dimension}, got {vector.tolist()}.")
        return vector

    def to_physical(self, u: NDArray | Sequence[float]) -> dict[str, float]:
        """The physical factor values of a unit-cube point (``transform_factor``)."""
        vector = self.check_unit(u)
        return {
            name: float(transform_factor(vector[i], factor.low, factor.high, factor.scale))
            for i, (name, factor) in enumerate(self.factors.items())
        }

    def to_unit(self, values: Mapping[str, float]) -> NDArray:
        """
        The unit-cube point of physical factor values, the inverse of
        ``transform_factor`` per factor: (x - min) / (max - min) for a
        linear factor, (log10 x - log10 min) / (log10 max - log10 min) for
        a log one. Values outside a range give coordinates outside [0, 1]
        (``clip`` first).
        """
        u = np.empty(self.dimension, dtype=np.float64)
        for i, (name, factor) in enumerate(self.factors.items()):
            if name not in values:
                raise KeyError(f"no value for the factor {name!r}.")
            x = float(values[name])
            if factor.scale == "log":
                if x <= 0:
                    raise ValueError(f"{name}: a log-scaled factor needs a positive value, got {x!r}.")
                u[i] = (np.log10(x) - np.log10(factor.low)) / (np.log10(factor.high) - np.log10(factor.low))
            else:
                u[i] = (x - factor.low) / (factor.high - factor.low)
        return u

    def clip(self, values: Mapping[str, float]) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        """The values clipped into the ranges and, by factor, the ones that
        were ({"given", "clipped"})."""
        clipped: dict[str, float] = {}
        changed: dict[str, dict[str, float]] = {}
        for name, factor in self.factors.items():
            x = float(values[name])
            y = float(min(max(x, factor.low), factor.high))
            clipped[name] = y
            if y != x:
                changed[name] = {"given": x, "clipped": y}
        return clipped, changed

    def record(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "factor_names": self.names,
            "factors": {name: {"min": f.low, "max": f.high, "scale": f.scale} for name, f in self.factors.items()},
            "overrides": dict(self.overrides),
            "constants": dict(self.constants),
            "dropped_factors": {name: {"min": f.low, "max": f.high, "scale": f.scale} for name, f in self.dropped.items()},
            "n_seeds": self.n_seeds,
            "seed_bbox_factors": self.seed_bbox_names,
            "source": dict(self.source),
        }


def read_fit_search_space(
    path: str | Path,
    solver_mode: str = DEFAULT_SOLVER_MODE,
    objective_scope: str = DEFAULT_OBJECTIVE_SCOPE,
    n_seeds: int = DEFAULT_N_SEEDS,
) -> FitSpace:
    """
    Read the fit's search-space file (the module docstring's format) for
    the solver of ``solver_mode`` (SOLVER_MODES): the file must name that
    class, and a factor or fixed value that is not a script factor must be
    one of its parameters. With the objective scope "preop" the file's
    TREATMENT_FACTORS are removed from the fitted factors (``dropped``).
    With n_seeds > 1 the file's seed_bbox_x/y/z are replaced, at their
    place in the factor order, by one block per seed (``seed_bbox_names``)
    with the file's range.

    Raises:
        ValueError: The file is not a JSON object or names another solver;
            an entry is set per evaluation (FORBIDDEN_KEYS); a required
            script factor is not a range or seed_peak_density neither a
            range nor a number; an unknown key; a missing script factor; a
            seed box factor not linear on [0, 1]; n_seeds below 1.
    """
    n_seeds = int(n_seeds)
    if n_seeds < 1:
        raise ValueError(f"--n-seeds must be at least 1, got {n_seeds}.")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"search space not found: {path}")
    entries = json.loads(path.read_text(encoding="utf-8"))
    where = f"search space {path}"
    if not isinstance(entries, Mapping):
        raise ValueError(f"{where}: must be a JSON object.")
    cls = SOLVER_MODES[solver_mode]
    if not names_solver(entries.get(SOLVER_KEY), cls.__name__):
        raise ValueError(f"{where}: {SOLVER_KEY!r} must be {cls.__name__!r} (--solver {solver_mode}), got {entries.get(SOLVER_KEY)!r}.")
    solver_keys = cls.config_keys()
    factors: dict[str, SearchSpaceParameter] = {}
    overrides: dict[str, Any] = {}
    constants: dict[str, float] = {}
    for key, value in entries.items():
        if key.startswith("_") or key == SOLVER_KEY:
            continue
        if key in FORBIDDEN_KEYS:
            raise ValueError(f"{where}: {key} is set per evaluation by the script and may not appear.")
        if isinstance(value, Mapping):
            if key not in SCRIPT_FACTORS and key not in solver_keys:
                raise ValueError(f"{where}: unknown factor {key!r}; a factor is a script factor {list(SCRIPT_FACTORS)} or a {cls.__name__} parameter.")
            factors[key] = _parse_parameter(key, value, where)
        elif key in SCRIPT_CONSTANTS:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
                raise ValueError(f"{where}: {key} must be a finite number, got {value!r}.")
            constants[key] = float(value)
        elif key in SCRIPT_FACTORS:
            raise ValueError(f"{where}: the script factor {key} must be a range {{\"min\", \"max\", \"scale\"}}, got {value!r}.")
        elif key in solver_keys:
            overrides[key] = value
        else:
            raise ValueError(f"{where}: unknown key {key!r}.")
    missing = [name for name in REQUIRED_SCRIPT_FACTORS if name not in factors]
    if missing:
        raise ValueError(f"{where}: the script factor(s) {missing} must be ranges.")
    missing_constants = [name for name in SCRIPT_CONSTANTS if name not in constants and name not in factors]
    if missing_constants:
        raise ValueError(f"{where}: {missing_constants} must be given, as a range (fitted) or a fixed number.")
    for name in SEED_BBOX_FACTORS:
        factor = factors[name]
        if factor.scale != "linear" or factor.low != 0.0 or factor.high != 1.0:
            raise ValueError(f"{where}: {name} must be linear on [0, 1], got {factor}.")
    if n_seeds > 1:
        # One block of box factors per seed, in the place of the file's
        # three (the file's seed_bbox_y/z entries are dropped from wherever
        # they stand; the blocks are consecutive).
        expanded: dict[str, SearchSpaceParameter] = {}
        for name, factor in factors.items():
            if name == SEED_BBOX_FACTORS[0]:
                for k in range(1, n_seeds + 1):
                    for base, per_seed in zip(SEED_BBOX_FACTORS, seed_bbox_names(k, n_seeds), strict=True):
                        expanded[per_seed] = replace(factors[base], name=per_seed)
            elif name in SEED_BBOX_FACTORS:
                continue
            else:
                expanded[name] = factor
        factors = expanded
    if objective_scope not in OBJECTIVE_SCOPES:
        raise ValueError(f"the objective scope must be one of {OBJECTIVE_SCOPES}, got {objective_scope!r}.")
    dropped: dict[str, SearchSpaceParameter] = {}
    if objective_scope == "preop":
        # No event fires before the pre-op scan: the treatment factors
        # have no effect on the objective and are not fitted.
        dropped = {name: factors.pop(name) for name in TREATMENT_FACTORS if name in factors}
    return FitSpace(
        factors=factors, overrides=overrides, constants=constants, source=dict(entries), path=path, dropped=dropped, n_seeds=n_seeds
    )


@dataclass(frozen=True)
class SeedMap:
    """
    The seed position map of the module docstring: box coordinates in
    [0, 1]^3 -> a seedable voxel.

    Attributes:
        geometry: The seedable voxels (``patient_seed_geometry``).
        lo: The inclusive lower index bound of the seedable voxels per
            axis, int64 (3,).
        hi: The inclusive upper bound.
        tree: A cKDTree over the seedable voxel indices.
    """

    geometry: SeedGeometry
    lo: NDArray
    hi: NDArray
    tree: cKDTree

    @classmethod
    def build(cls, geometry: SeedGeometry) -> SeedMap:
        voxels = np.asarray(geometry.voxels, dtype=np.int64)
        return cls(
            geometry=geometry,
            lo=voxels.min(axis=0),
            hi=voxels.max(axis=0),
            tree=cKDTree(voxels.astype(np.float64)),
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.geometry.shape

    def voxel(self, u_xyz: Sequence[float]) -> tuple[tuple[int, int, int], bool]:
        """
        The seed voxel of box coordinates: p = lo + u (hi - lo) rounded to
        the nearest voxel (half to even), replaced by the nearest seedable
        voxel in Euclidean voxel distance when it is not seedable.

        Returns:
            (voxel, snapped).
        """
        u = np.asarray(u_xyz, dtype=np.float64).ravel()
        if u.shape != (3,) or not np.all(np.isfinite(u)) or np.any(u < 0) or np.any(u > 1):
            raise ValueError(f"box coordinates must be three values in [0, 1], got {u.tolist()}.")
        point = self.lo + u * (self.hi - self.lo)
        rounded = np.rint(point).astype(np.int64)
        if self.geometry.mask[tuple(rounded)]:
            return (int(rounded[0]), int(rounded[1]), int(rounded[2])), False
        _, index = self.tree.query(rounded.astype(np.float64))
        nearest = self.geometry.voxels[int(index)]
        return (int(nearest[0]), int(nearest[1]), int(nearest[2])), True

    def fractions(self, voxel: Sequence[int]) -> tuple[float, float, float]:
        """The config fractions (v + 0.5) / n of a voxel, checked to map
        back onto it through the solver's int(fraction n)."""
        out = []
        for v, n in zip(voxel, self.shape, strict=True):
            fraction = (int(v) + 0.5) / n
            if int(fraction * n) != int(v):
                raise RuntimeError(f"the seed fraction {fraction!r} of voxel index {v} on {n} voxels does not map back onto it.")
            out.append(float(fraction))
        return out[0], out[1], out[2]

    def to_bbox(self, voxel: Sequence[int]) -> tuple[float, float, float]:
        """The box coordinates of a voxel, (v - lo) / (hi - lo) per axis
        (0.5 on an axis of one slab), clipped into [0, 1]."""
        out = []
        for v, lo, hi in zip(voxel, self.lo, self.hi, strict=True):
            out.append(float(np.clip((int(v) - lo) / (hi - lo), 0.0, 1.0)) if hi > lo else 0.5)
        return out[0], out[1], out[2]

    def check_fractions(self) -> None:
        """Every seedable voxel's fractions map back onto it."""
        voxels = np.asarray(self.geometry.voxels, dtype=np.int64)
        n = np.asarray(self.shape, dtype=np.float64)
        back = ((voxels + 0.5) / n * n).astype(np.int64)
        if not np.array_equal(back, voxels):
            raise RuntimeError("the (v + 0.5) / n seed fractions do not map back onto every seedable voxel.")

    def record(self) -> dict[str, Any]:
        return {
            "grid_shape": list(self.shape),
            "n_seedable_voxels": self.geometry.n_voxels,
            "bbox_lo_voxel": self.lo.tolist(),
            "bbox_hi_voxel": self.hi.tolist(),
            "bbox_lo_fraction": np.asarray(self.geometry.bbox_lo).tolist(),
            "bbox_hi_fraction": np.asarray(self.geometry.bbox_hi).tolist(),
            "rule": (
                "p = lo + u (hi - lo) in voxel coordinates rounded to the nearest voxel (half to even); a voxel that is "
                "not seedable is replaced by the nearest seedable voxel in Euclidean voxel distance (cKDTree); the "
                "config fractions are (v + 0.5) / n"
            ),
        }


@dataclass(frozen=True)
class Point:
    """
    One evaluated parameter point: the unit vector, the physical factor
    values and everything derived from them (``FitProblem.derive``).
    """

    unit: NDArray
    physical: dict[str, float]
    white_matter_diffusivity: float
    rho: float
    gaussian_seed_mass: float
    gaussian_seed_diffusion_time: float
    preop_time_raw: float
    preop_time: float
    preop_time_clamped: bool
    seed_voxels: tuple[tuple[int, int, int], ...]
    seed_snapped: tuple[bool, ...]
    seed_fractions: tuple[tuple[float, float, float], ...]

    @property
    def n_seeds(self) -> int:
        return len(self.seed_voxels)

    def record(self, names: Sequence[str]) -> dict[str, Any]:
        """The evaluations.csv fields of the point (u_<factor>, <factor>,
        ``derived_columns``)."""
        out: dict[str, Any] = {f"u_{name}": float(self.unit[i]) for i, name in enumerate(names)}
        out.update({name: float(self.physical[name]) for name in names})
        out.update(
            white_matter_diffusivity=self.white_matter_diffusivity,
            rho=self.rho,
            gaussian_seed_mass=self.gaussian_seed_mass,
            gaussian_seed_diffusion_time=self.gaussian_seed_diffusion_time,
            preop_time=self.preop_time,
            preop_time_clamped=self.preop_time_clamped,
        )
        for k, (voxel, snapped) in enumerate(zip(self.seed_voxels, self.seed_snapped, strict=True), start=1):
            suffix = seed_suffix(k, self.n_seeds)
            out.update({f"{column}{suffix}": int(v) for column, v in zip(SEED_VOXEL_COLUMNS, voxel, strict=True)})
            out[f"{SEED_SNAPPED_COLUMN}{suffix}"] = bool(snapped)
        return out


def format_seed_voxels(point: Point) -> str:
    """'seed voxel [i, j, k]' (' (snapped)') with one seed; 'seed voxels
    [[i, j, k], ...]' with the snapped seeds' numbers with several."""
    if point.n_seeds == 1:
        return f"seed voxel {list(point.seed_voxels[0])}" + (" (snapped)" if point.seed_snapped[0] else "")
    snapped = [k for k, flag in enumerate(point.seed_snapped, start=1) if flag]
    return f"seed voxels {[list(v) for v in point.seed_voxels]}" + (f" (snapped: {snapped})" if snapped else "")


# --- objective ---


def _grid_index(grid: Sequence[float], value: float) -> int:
    """The index of a threshold in a grid (exact up to rounding)."""
    matches = [i for i, t in enumerate(grid) if abs(float(t) - float(value)) < 1e-9]
    if not matches:
        raise ValueError(f"the threshold {value} is not on the grid {list(grid)}.")
    return matches[0]


FIXED_CORE_INDEX = _grid_index(THRESHOLD_GRID_CORE, FIXED_THRESHOLDS[0])
FIXED_EDEMA_INDEX = _grid_index(THRESHOLD_GRID_EDEMA, FIXED_THRESHOLDS[1])
FIXED_NECROTIC_INDEX = _grid_index(THRESHOLD_GRID_NECROTIC, FIXED_NECROTIC_THRESHOLD)


def _first_nanargmax(values: NDArray) -> int | None:
    """The first index of the largest finite value, None without one."""
    finite = np.isfinite(values)
    if not finite.any():
        return None
    best = np.nanmax(values)
    return int(np.flatnonzero(finite & (values >= best))[0])


@dataclass(frozen=True)
class ProfiledObjective:
    """
    The profiled objective of one evaluation.

    Attributes:
        J: The objective (NaN when undefined).
        loss: 1 - J, 1 when J is NaN.
        core_index, edema_index: The grid indices of the profiled pair,
            None where undefined.
        n_nan_sessions: The objective sessions with a NaN Dice at the pair
            (a session dropped from the necrotic mean is not counted).
        error: Why the objective is undefined, else "".
        necrotic_index: The grid index of the profiled necrotic threshold
            (core+necrotic), None otherwise.
    """

    J: float
    loss: float
    core_index: int | None
    edema_index: int | None
    n_nan_sessions: int
    error: str = ""
    necrotic_index: int | None = None

    @property
    def core_threshold(self) -> float:
        return float("nan") if self.core_index is None else float(THRESHOLD_GRID_CORE[self.core_index])

    @property
    def edema_threshold(self) -> float:
        return float("nan") if self.edema_index is None else float(THRESHOLD_GRID_EDEMA[self.edema_index])

    @property
    def necrotic_threshold(self) -> float:
        return float("nan") if self.necrotic_index is None else float(THRESHOLD_GRID_NECROTIC[self.necrotic_index])


@dataclass(frozen=True)
class Objective:
    """
    The loss of the module docstring.

    Attributes:
        mode: "core", "core+whole" or "core+necrotic" (LOSS_MODES).
        session_ids: The sessions of the sums, in simulation order.
        weights: Their weights.
        scope: "full" or "preop" (OBJECTIVE_SCOPES, --objective).
        dice: The Dice J averages, "soft" or "plain" (DICE_MODES).
        epsilon_ml: The soft Dice's epsilon in mL.
    """

    mode: str
    session_ids: tuple[str, ...]
    weights: dict[str, float]
    scope: str = DEFAULT_OBJECTIVE_SCOPE
    dice: str = DEFAULT_DICE
    epsilon_ml: float = SOFT_DICE_EPSILON_ML

    def __post_init__(self) -> None:
        if self.mode not in LOSS_MODES:
            raise ValueError(f"the loss must be one of {LOSS_MODES}, got {self.mode!r}.")
        if self.scope not in OBJECTIVE_SCOPES:
            raise ValueError(f"the objective scope must be one of {OBJECTIVE_SCOPES}, got {self.scope!r}.")
        if self.dice not in DICE_MODES:
            raise ValueError(f"the objective's Dice must be one of {DICE_MODES}, got {self.dice!r}.")
        if not np.isfinite(self.epsilon_ml) or self.epsilon_ml <= 0:
            raise ValueError(f"the soft Dice's epsilon must be positive, got {self.epsilon_ml!r} mL.")
        if not self.session_ids:
            raise ValueError("the objective needs at least one session.")

    @property
    def session_columns(self) -> list[str]:
        """The per-session columns of an evaluation record: SESSION_COLUMNS,
        with the soft Dice followed by SOFT_SESSION_COLUMNS."""
        return [*SESSION_COLUMNS, *SOFT_SESSION_COLUMNS] if self.dice == "soft" else list(SESSION_COLUMNS)

    def epsilon_voxels(self, zooms: Sequence[float]) -> float:
        """The soft Dice's epsilon in voxels of the given size in mm (0.5 mL
        is 500 voxels at 1 mm)."""
        return soft_dice_epsilon_voxels(zooms, self.epsilon_ml)

    def describe_dice(self, zooms: Sequence[float]) -> str:
        """The objective's Dice in a few words, for the log."""
        if self.dice == "soft":
            return f"soft Dice, epsilon {self.epsilon_ml:g} mL = {self.epsilon_voxels(zooms):g} voxels"
        return "plain Dice"

    def weighted_means(self, dice_by_session: Mapping[str, NDArray]) -> NDArray:
        """
        The weighted mean over the objective's sessions per grid value (a
        1-D grid, or the 2-D core x necrotic grid of core+necrotic), a
        session with a NaN Dice dropped from that value's mean with its
        weight; NaN where no session has a finite Dice.
        """
        return weighted_session_mean(
            [dice_by_session[sid] for sid in self.session_ids], [self.weights[sid] for sid in self.session_ids]
        )

    def profile(
        self,
        dice_core: Mapping[str, NDArray],
        dice_whole: Mapping[str, NDArray],
        dice_necrotic: Mapping[str, NDArray] | None = None,
    ) -> ProfiledObjective:
        """
        The profiled thresholds and J of one evaluation, from the Dice
        the objective scores (``dice``: the soft or the plain one).

        Args:
            dice_core: Per session (at least the objective's) the Dice of
                the core over THRESHOLD_GRID_CORE; with core+necrotic over
                THRESHOLD_GRID_CORE x THRESHOLD_GRID_NECROTIC (2-D).
            dice_whole: Likewise over THRESHOLD_GRID_EDEMA.
            dice_necrotic: core+necrotic only: per session the Dice of the
                necrotic region over THRESHOLD_GRID_NECROTIC (all NaN for
                a session without a necrotic reference).
        """
        mean_core = self.weighted_means(dice_core)
        mean_whole = self.weighted_means(dice_whole)
        core_index: int | None = None
        edema_index: int | None = None
        necrotic_index: int | None = None
        J = float("nan")

        def edema_below(tau_c: float) -> int | None:
            below = np.array([np.isfinite(m) and t < tau_c for t, m in zip(THRESHOLD_GRID_EDEMA, mean_whole)])
            return _first_nanargmax(np.where(below, mean_whole, np.nan))

        if self.mode == "core":
            core_index = _first_nanargmax(mean_core)
            if core_index is not None:
                J = float(mean_core[core_index])
                edema_index = edema_below(THRESHOLD_GRID_CORE[core_index])
        elif self.mode == "core+necrotic":
            if dice_necrotic is None or mean_core.ndim != 2:
                raise ValueError("core+necrotic needs the necrotic Dice and a 2-D core Dice (core x necrotic grid).")
            mean_necrotic = self.weighted_means(dice_necrotic)
            if mean_core.shape != (len(THRESHOLD_GRID_CORE), len(THRESHOLD_GRID_NECROTIC)) or mean_necrotic.shape != (len(THRESHOLD_GRID_NECROTIC),):
                raise ValueError(f"unexpected Dice grid shapes {mean_core.shape} / {mean_necrotic.shape}.")
            # The equal-weight mean of the two regions' means per pair, a
            # region with a NaN mean left out of that pair.
            value = region_mean(mean_core, mean_necrotic)
            flat = _first_nanargmax(value.ravel())
            if flat is not None:
                core_index, necrotic_index = divmod(flat, value.shape[1])
                J = float(value[core_index, necrotic_index])
                edema_index = edema_below(THRESHOLD_GRID_CORE[core_index])
        else:
            best = -np.inf
            for tau_c, tau_e in fit_threshold_pairs():
                i = _grid_index(THRESHOLD_GRID_CORE, tau_c)
                j = _grid_index(THRESHOLD_GRID_EDEMA, tau_e)
                finite = [m for m in (mean_core[i], mean_whole[j]) if np.isfinite(m)]
                if not finite:
                    continue
                value = float(sum(finite) / len(finite))
                if value > best:
                    best, core_index, edema_index = value, i, j
            if core_index is not None:
                J = best
        n_nan = 0
        for sid in self.session_ids:
            if core_index is None:
                nan_core = False
            elif self.mode == "core+necrotic":
                nan_core = not np.isfinite(dice_core[sid][core_index, necrotic_index])
            else:
                nan_core = not np.isfinite(dice_core[sid][core_index])
            nan_whole = self.mode == "core+whole" and edema_index is not None and not np.isfinite(dice_whole[sid][edema_index])
            n_nan += int(nan_core or nan_whole)
        if not np.isfinite(J):
            return ProfiledObjective(
                float("nan"), 1.0, None, None, len(self.session_ids),
                "objective undefined: the Dice of every objective session is NaN at every threshold (model and reference empty)",
            )
        return ProfiledObjective(J, 1.0 - J, core_index, edema_index, n_nan, necrotic_index=necrotic_index)

    def record(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "scope": self.scope,
            "loss": "1 - J",
            "dice": (
                {
                    "mode": "soft",
                    "formula": (
                        "(2 overlap + epsilon) / (model + reference + epsilon): the volumes of the thresholded model "
                        "mask, of the reference mask and of their overlap; 1 when both masks are empty"
                    ),
                    "epsilon_ml": float(self.epsilon_ml),
                }
                if self.dice == "soft"
                else {
                    "mode": "plain",
                    "formula": "2 overlap / (model + reference): 0 when one mask is empty, NaN when both are",
                }
            ),
            "sessions": list(self.session_ids),
            "weights": dict(self.weights),
            "grid_core": list(THRESHOLD_GRID_CORE),
            "grid_edema": list(THRESHOLD_GRID_EDEMA),
            "grid_necrotic": list(THRESHOLD_GRID_NECROTIC),
            "fixed_pair": {"core": FIXED_THRESHOLDS[0], "edema": FIXED_THRESHOLDS[1]},
            "fixed_necrotic": FIXED_NECROTIC_THRESHOLD,
            "min_threshold": MIN_THRESHOLD,
            "necrotic_reference": (
                f"label {LABEL_NECROTIC} after the cavity correction, the session's excluded cavity removed; scored by "
                "core+necrotic only; a session with an empty necrotic reference is dropped from the necrotic mean"
            ),
            "rule": (
                "dice_core, dice_whole and dice_necrotic below are the Dice of the entry \"dice\". "
                "core: J = max over the core grid of the weighted mean over the objective sessions of dice_core; the edema "
                "threshold is profiled for reporting over the grid values below the profiled core threshold. core+whole: "
                "J = max over the pairs (edema < core) of the mean of the two regions' weighted means. core+necrotic: "
                "J = max over the pairs (core, necrotic) of the equal-weight mean of the core mean (pre-op: thresholded P "
                "or thresholded N against labels 1 + 3; later: thresholded P against label 3) and the necrotic mean "
                "(thresholded N against label 1), the edema threshold profiled for reporting as in core. A session whose "
                "Dice is NaN at a threshold (plain Dice: model and reference both empty; either Dice: no necrotic "
                "reference) is dropped from that "
                "threshold's mean with its weight; a region with a NaN mean at every threshold is left out of core+whole "
                "and core+necrotic; ties go to the first grid value; a failed solve or an undefined objective gets loss 1"
            ),
        }


# --- the fit problem: patient, timeline, parametrisation, configs ---


def region_densities(
    fields: Mapping[str, NDArray], preop: bool, solver_mode: str, loss: str = DEFAULT_LOSS
) -> dict[str, NDArray | None]:
    """
    The model densities the regions are thresholded on (the module
    docstring's Objective and Solver), by region "core", "whole" and
    "necrotic" (None unless the loss scores it): the standard solver's
    cell density for core and whole; for the two-species solver under
    core+necrotic P for the core, N for the necrotic region and P + N for
    the whole tumour (the pre-op core mask is the union of the thresholded
    P and N, ``objective_metrics``), under the other losses P + N for the
    pre-op core and the whole tumour and P alone for the core of every
    later session. The whole density is pointwise at least every other
    density, so a crop box of the whole density holds every mask.
    """
    if solver_mode == "standard":
        density = np.asarray(fields["cell_density"])
        return {"core": density, "whole": density, "necrotic": None}
    if solver_mode == "twospecies":
        proliferative = np.asarray(fields["proliferative"])
        necrotic = np.asarray(fields["necrotic"])
        total = proliferative + necrotic
        if loss == "core+necrotic":
            return {"core": proliferative, "whole": total, "necrotic": necrotic}
        return {"core": total if preop else proliferative, "whole": total, "necrotic": None}
    raise ValueError(f"unknown solver mode {solver_mode!r}; known: {list(SOLVER_MODES)}.")


def split_sessions(sessions: Sequence[Session], requested_ids: Sequence[str]) -> tuple[str, list[str]]:
    """
    The pre-op session id (the one row labelled preop) and the requested
    ids without it, the later sessions ``select_sessions`` takes (the SA's
    ``parse_sessions`` does not know the pre-op session).
    """
    preops = [s for s in sessions if s.label == LABEL_PREOP]
    if len(preops) != 1:
        raise ValueError(f"expected one session labelled {LABEL_PREOP}, got {[s.id for s in preops]}.")
    later = [sid for sid in requested_ids if sid != preops[0].id]
    if not later:
        raise ValueError("--sessions must name at least one later session (the post-op one among them).")
    return preops[0].id, later


def n_steps_count(steps_per_day: float, preop_time_max: float, horizon_offset: float) -> int:
    """The fixed step count: ceil(steps_per_day (preop_time_max + horizon_offset))."""
    if not (np.isfinite(steps_per_day) and steps_per_day > 0):
        raise ValueError(f"--steps-per-day must be positive, got {steps_per_day!r}.")
    return int(math.ceil(float(steps_per_day) * (float(preop_time_max) + float(horizon_offset)) - 1e-9))


def resolved_constants(base: Mapping[str, Any], space: FitSpace, cls: type = FKPPSolver) -> dict[str, float]:
    """The CONSTANT_KEYS as the solver resolves them: the class's default
    config, the base config, the search space's overrides (no solver is
    built; the design-time check confirms the values)."""
    merged = {**cls.get_default_config(), **base, **space.overrides}
    missing = [key for key in CONSTANT_KEYS if merged.get(key) is None]
    if missing:
        raise ValueError(f"the base config resolves no value for {missing}.")
    return {key: float(merged[key]) for key in CONSTANT_KEYS}


def build_seed_map(data: PatientData, min_tissue_fraction: float) -> tuple[SeedMap, tuple[float, float, float], NDArray]:
    """
    The seed map of the patient (``patient_seed_geometry`` of the pre-op
    core and the tissue maps), the voxel size of the white-matter map and
    its affine.
    """
    wm_image = nib.load(str(data.tissue["white_matter_pbmap"]))
    wm = np.asarray(wm_image.get_fdata(), dtype=np.float64)
    gm = np.asarray(nib.load(str(data.tissue["gray_matter_pbmap"])).get_fdata(), dtype=np.float64)
    segmentation, _ = load_segmentation(data.preop_segmentation)
    core = np.isin(check_preop_labels(segmentation, str(data.preop_segmentation)), CORE_LABELS)
    geometry = patient_seed_geometry(wm, gm, core, min_tissue_fraction)
    seed_map = SeedMap.build(geometry)
    seed_map.check_fractions()
    zooms = tuple(float(z) for z in wm_image.header.get_zooms()[:3])
    return seed_map, (zooms[0], zooms[1], zooms[2]), np.asarray(wm_image.affine, dtype=np.float64)


@dataclass(frozen=True)
class FitProblem:
    """
    Everything one evaluation needs besides the point: the base config,
    the search space, the patient, the timeline, the seed map, the
    objective and the time-stepping rule. Picklable (it is sent to the
    workers once).

    Attributes:
        base: The base config (``read_config``).
        space: The search space.
        data: The patient's files and sessions (the pre-op one first).
        timeline: The clinical timeline (``build_timeline``).
        seed_map: The seed position map.
        objective: The loss.
        preop_time_range: The clamp range of preop_time (days).
        steps_per_day: The steps per day the fixed n_steps is built from.
        n_steps: The fixed step count per resolution factor.
        constants: The resolved CONSTANT_KEYS.
        voxel_size_mm: The segmentation grid's voxel size.
        protocol: The protocol doses the timeline was built with.
        solver_mode: The solver, a key of SOLVER_MODES (--solver).
        objective_scope: The objective's scope, one of OBJECTIVE_SCOPES
            (--objective): "preop" simulates the pre-op session alone by
            the untreated growth to the pre-op scan.
    """

    base: dict[str, Any]
    space: FitSpace
    data: PatientData
    timeline: Timeline
    seed_map: SeedMap
    objective: Objective
    preop_time_range: tuple[float, float]
    steps_per_day: float
    n_steps: dict[float, int]
    constants: dict[str, float]
    voxel_size_mm: tuple[float, float, float]
    protocol: Protocol
    solver_mode: str = DEFAULT_SOLVER_MODE
    objective_scope: str = DEFAULT_OBJECTIVE_SCOPE

    @property
    def preop_only(self) -> bool:
        """Whether the objective scope is "preop"."""
        return self.objective_scope == "preop"

    @property
    def solver_class(self) -> type:
        """The solver class of ``solver_mode``."""
        return SOLVER_MODES[self.solver_mode]

    @property
    def model_fields(self) -> tuple[str, ...]:
        """The state fields the objective reads (MODEL_FIELDS)."""
        return MODEL_FIELDS[self.solver_mode]

    @property
    def sessions(self) -> tuple[Session, ...]:
        """The simulated sessions, the pre-op one first (the pre-op one
        alone with the objective scope "preop")."""
        return self.data.sessions[:1] if self.preop_only else self.data.sessions

    @property
    def prefixes(self) -> list[str]:
        return [s.prefix for s in self.sessions]

    def resection_cavity(self) -> NDArray:
        """The solver's resection cavity: the cavity session's label-LABEL_CAVITY voxels."""
        segmentation, _ = load_segmentation(self.data.segmentations[self.data.cavity_session])
        return segmentation == LABEL_CAVITY

    def session_records(self) -> list[dict[str, Any]]:
        """The session records ``fit_session_references`` takes, with the prefixes."""
        return [
            {**s.record(), "segmentation": str(self.data.segmentation(s)), "prefix": s.prefix}
            for s in self.sessions
        ]

    @property
    def horizon_offset(self) -> int:
        """The days simulated after the pre-op scan: the timeline's horizon,
        0 with the objective scope "preop" (the run ends at the scan)."""
        return 0 if self.preop_only else int(self.timeline.horizon_offset)

    def to_physical(self, u: NDArray | Sequence[float]) -> dict[str, float]:
        return self.space.to_physical(u)

    def to_unit(self, values: Mapping[str, float]) -> NDArray:
        return self.space.to_unit(values)

    def derive(self, values: Mapping[str, float], unit: NDArray | None = None) -> Point:
        """The derived quantities of physical factor values (the module
        docstring's derivations)."""
        physical = {name: float(values[name]) for name in self.space.names}
        growth = growth_parameters(physical[GROWTH_SPEED_FACTOR], physical[GROWTH_WIDTH_FACTOR])
        seed = seed_parameters(self.space.seed_peak(physical), physical[SEED_SIGMA_FACTOR])
        preop_raw = physical[GROWTH_LENGTH_FACTOR] / physical[GROWTH_SPEED_FACTOR]
        lo, hi = self.preop_time_range
        preop = float(min(max(preop_raw, lo), hi))
        voxels: list[tuple[int, int, int]] = []
        snapped: list[bool] = []
        for block in self.space.seed_blocks:
            voxel, snap = self.seed_map.voxel([physical[name] for name in block])
            voxels.append(voxel)
            snapped.append(snap)
        return Point(
            unit=np.asarray(self.space.to_unit(physical) if unit is None else unit, dtype=np.float64),
            physical=physical,
            white_matter_diffusivity=float(growth["white_matter_diffusivity"]),
            rho=float(growth["rho"]),
            gaussian_seed_mass=float(seed["gaussian_seed_mass"]),
            gaussian_seed_diffusion_time=float(seed["gaussian_seed_diffusion_time"]),
            preop_time_raw=float(preop_raw),
            preop_time=preop,
            preop_time_clamped=preop != preop_raw,
            seed_voxels=tuple(voxels),
            seed_snapped=tuple(snapped),
            seed_fractions=tuple(self.seed_map.fractions(voxel) for voxel in voxels),
        )

    def stopping_time(self, preop_time: float) -> float:
        return float(preop_time) + float(self.horizon_offset)

    def dt_range(self, resolution_factor: float) -> tuple[float, float]:
        """The range of dt = stopping_time / n_steps over the clamp range."""
        n = self.n_steps[float(resolution_factor)]
        return self.stopping_time(self.preop_time_range[0]) / n, self.stopping_time(self.preop_time_range[1]) / n

    def config_of(self, point: Point, resolution_factor: float) -> dict[str, Any]:
        """
        The run config of a point: the base config with the search
        space's fixed values, the derived and direct factor values, the
        seed fractions (one row of gaussian_seed_positions per seed; the
        shared width and mass as scalars, broadcast by the solver), the
        patient's tissue maps, cavity and dose map, the
        timeline at the point's preop_time, the fixed n_steps of the
        resolution factor and the session snapshot days; the "_fit" entry
        records the point (stripped before the solver sees the config,
        ``read_config_from_mapping``). With the objective scope "preop"
        the run is the untreated growth to the pre-op scan: stopping_time
        = preop_time, resection_time inf, no cavity, no dose map, no
        fractions, no chemotherapy sessions, the pre-op snapshot alone.
        """
        factor = float(resolution_factor)
        if factor not in self.n_steps:
            raise ValueError(f"no fixed n_steps for the resolution factor {factor!r}; known: {sorted(self.n_steps)}.")
        n_steps = int(self.n_steps[factor])
        if self.preop_only:
            stopping_time = float(point.preop_time)
            days: dict[str, Any] = {"snapshots": {self.data.preop.id: stopping_time}, "stopping_time": stopping_time}
            schedule: dict[str, Any] = {
                "resection_time": float("inf"),
                "time_after_resection": None,
                "stopping_time": stopping_time,
                "rt_times": [],
                "chemo_times": [],
                "chemo_doses": [],
            }
            volumes: dict[str, Any] = {"resection_cavity": None, "rt_dose": None}
        else:
            days = self.timeline.model_days(point.preop_time)
            stopping_time = float(days["stopping_time"])
            schedule = {key: days[key] for key in ("resection_time", "time_after_resection", "rt_times", "chemo_times", "chemo_doses")}
            volumes = {
                "resection_cavity": {
                    "segmentation": str(self.data.segmentations[self.data.cavity_session]),
                    "label": LABEL_CAVITY,
                },
                "rt_dose": str(self.data.dose),
            }
        dt = stopping_time / n_steps
        snapshot_days = session_snapshot_days(days["snapshots"], dt)
        if len(set(snapshot_days.values())) != len(snapshot_days):
            raise RuntimeError(f"two sessions share a snapshot step at dt={dt:g}: {snapshot_days}.")
        config: dict[str, Any] = {
            SOLVER_KEY: self.solver_class.__name__,
            "_fit": {
                "script": "scripts/patient_cmaes_fit.py",
                "unit": {name: float(point.unit[i]) for i, name in enumerate(self.space.names)},
                "physical": dict(point.physical),
                "constants": dict(self.space.constants),
                "preop_time_raw": point.preop_time_raw,
                "preop_time": point.preop_time,
                "preop_time_clamped": point.preop_time_clamped,
                "preop_time_range": list(self.preop_time_range),
                "n_seeds": point.n_seeds,
                "seed_voxels": [list(voxel) for voxel in point.seed_voxels],
                "seed_snapped": list(point.seed_snapped),
                "objective_scope": self.objective_scope,
                "resolution_factor": factor,
                "n_steps": n_steps,
                "dt": dt,
                "stopping_time": stopping_time,
                "snapshot_moments": dict(days["snapshots"]),
                "snapshot_days": dict(snapshot_days),
            },
        }
        config.update({key: value for key, value in self.base.items() if key != SOLVER_KEY})
        config.update(self.space.overrides)
        config.update(
            white_matter_diffusivity=point.white_matter_diffusivity,
            rho=point.rho,
            gaussian_seed_mass=point.gaussian_seed_mass,
            gaussian_seed_diffusion_time=point.gaussian_seed_diffusion_time,
        )
        config.update({name: point.physical[name] for name in self.space.solver_factor_names})
        config[SEED_POSITIONS_KEY] = [list(fractions) for fractions in point.seed_fractions]
        config.update({key: str(path) for key, path in self.data.tissue.items()})
        config.update(volumes)
        config.update(schedule)
        config["resolution_factor"] = factor
        config["n_steps"] = n_steps
        config["dt"] = None
        config["steps_per_day"] = None
        config["snapshot_times"] = sorted(set(snapshot_days.values()))
        return config

    def solver_record(self) -> dict[str, Any]:
        """The spec.json solver record: the mode, the class, the fields
        read and the densities the regions are thresholded on."""
        densities = {
            "standard": "core and whole: cell_density",
            "twospecies": (
                "core: proliferative (pre-op: thresholded proliferative or thresholded necrotic); necrotic: necrotic; "
                "whole: proliferative + necrotic"
                if self.objective.mode == "core+necrotic"
                else "pre-op core and whole (every session): proliferative + necrotic; core of every later session: proliferative"
            ),
        }[self.solver_mode]
        return {"mode": self.solver_mode, "class": self.solver_class.__name__, "fields": list(self.model_fields), "densities": densities}

    def evaluation_config(self, u: NDArray | Sequence[float], resolution_factor: float) -> dict[str, Any]:
        """The run config of a unit-cube point (``derive`` and ``config_of``)."""
        vector = self.space.check_unit(u)
        return self.config_of(self.derive(self.space.to_physical(vector), vector), resolution_factor)

    def record(self) -> dict[str, Any]:
        """The spec.json parametrisation record."""
        return {
            "solver": self.solver_record(),
            "objective_scope": self.objective_scope,
            "treatment_factors_dropped": list(self.space.dropped),
            "factor_names": self.space.names,
            "preop_time_range": list(self.preop_time_range),
            "preop_time": f"{GROWTH_LENGTH_FACTOR} / {GROWTH_SPEED_FACTOR}, clamped to preop_time_range (preop_time_clamped records the clamp)",
            "growth": (
                f"white_matter_diffusivity = {GROWTH_SPEED_FACTOR} * {GROWTH_WIDTH_FACTOR} / 2, "
                f"rho = {GROWTH_SPEED_FACTOR} / (2 {GROWTH_WIDTH_FACTOR})"
            ),
            "seed_shape": (
                f"gaussian_seed_diffusion_time = {SEED_SIGMA_FACTOR}^2 / 2, gaussian_seed_mass = {SEED_PEAK_FACTOR} "
                "(4 pi gaussian_seed_diffusion_time)^(3/2); one width and one peak shared by every seed (the solver "
                "broadcasts the scalars to every seed)"
            ),
            "n_seeds": self.space.n_seeds,
            "seed_bbox_factors": self.space.seed_bbox_names,
            "seed_ordering": (
                "the seed blocks of every evaluated point ascend in their x box coordinate (seed 1 the left-most): the "
                "optimizer's members are permuted into that order after the bound clip and a manual start is ordered the "
                "same way, so one of the n! equivalent seed labellings is searched; a no-op with one seed"
            ),
            "seed_position": self.seed_map.record(),
            "direct": self.space.solver_factor_names,
            "constants": dict(self.constants),
            "seed_peak_density": self.space.seed_peak_record(),
            "steps_per_day": self.steps_per_day,
            "horizon_offset_days": self.horizon_offset,
            "n_steps": {str(factor): n for factor, n in sorted(self.n_steps.items())},
            "n_steps_rule": (
                "ceil(steps_per_day (preop_time_max + horizon_offset)), fixed per resolution factor; dt = stopping_time / n_steps; "
                "horizon_offset is 0 with objective_scope preop (the run ends at the pre-op scan)"
            ),
            "dt_range": {str(factor): list(self.dt_range(factor)) for factor in sorted(self.n_steps)},
            "voxel_size_mm": list(self.voxel_size_mm),
        }


def build_problem(
    config_path: str | Path,
    search_space_path: str | Path,
    patient: str,
    patient_root: str | Path,
    session_labels: str | Path,
    sessions: str,
    session_weights: str | Mapping[str, Any],
    loss: str,
    preop_time_range: tuple[float, float],
    steps_per_day: float,
    resolution_factors: Sequence[float],
    n_steps: Mapping[float, int] | None = None,
    protocol: Protocol | None = None,
    solver_mode: str = DEFAULT_SOLVER_MODE,
    objective_scope: str = DEFAULT_OBJECTIVE_SCOPE,
    n_seeds: int = DEFAULT_N_SEEDS,
    dice: str = DEFAULT_DICE,
    soft_dice_epsilon_ml: float = SOFT_DICE_EPSILON_ML,
) -> FitProblem:
    """
    Assemble the fit problem: the solver (SOLVER_MODES), the base config,
    the search space (its treatment factors dropped with the objective
    scope "preop"; its seed box factors expanded to n_seeds seeds), the
    patient's sessions and files
    (``read_session_labels``, ``split_sessions``, ``select_sessions``,
    ``patient_files``), the objective (the pre-op session alone with the
    scope "preop"; the soft Dice unless a fit directory's plain one is
    given, DICE_MODES), the timeline (the base config's
    protocol doses unless a Protocol is given), the seed map and the fixed
    step counts (the formula unless given). No solve, no JAX operation.
    """
    if solver_mode not in SOLVER_MODES:
        raise ValueError(f"unknown solver mode {solver_mode!r}; known: {list(SOLVER_MODES)}.")
    if objective_scope not in OBJECTIVE_SCOPES:
        raise ValueError(f"unknown objective scope {objective_scope!r}; known: {list(OBJECTIVE_SCOPES)}.")
    if solver_mode == "twospecies" and loss == "core+whole":
        raise ValueError(
            f"--loss {loss} is not available with --solver twospecies: the whole-tumour Dice (P + N against labels 1, 2, 3) "
            "is recorded but not part of the objective; use --loss core+necrotic or core."
        )
    if solver_mode == "standard" and loss == "core+necrotic":
        raise ValueError(f"--loss {loss} needs --solver twospecies: {FKPPSolver.__name__} has no necrotic compartment.")
    cls = SOLVER_MODES[solver_mode]
    base = read_config(config_path, solver=cls)
    space = read_fit_search_space(search_space_path, solver_mode, objective_scope, n_seeds)
    all_sessions = read_session_labels(session_labels, patient)
    requested = parse_sessions(sessions)
    preop_id, later_ids = split_sessions(all_sessions, requested)
    selected = select_sessions(all_sessions, later_ids)
    data = patient_files(patient_root, patient, selected)
    if objective_scope == "preop":
        objective_ids: tuple[str, ...] = (preop_id,)
    else:
        objective_ids = tuple(s.id for s in selected if s.id in set(requested))
    weights = parse_session_weights(session_weights, objective_ids, preop_id)
    objective = Objective(loss, objective_ids, weights, objective_scope, dice, float(soft_dice_epsilon_ml))
    doses = protocol if protocol is not None else protocol_from_config(base)
    timeline = build_timeline(data.sessions, doses)
    horizon_offset = 0 if objective_scope == "preop" else timeline.horizon_offset
    constants = resolved_constants(base, space, cls)
    seed_map, zooms, _ = build_seed_map(data, constants["min_tissue_fraction"])
    factors = sorted({float(f) for f in resolution_factors} | {FULL_RESOLUTION})
    if n_steps is None:
        counts = {factor: n_steps_count(steps_per_day, preop_time_range[1], horizon_offset) for factor in factors}
    else:
        counts = {float(k): int(v) for k, v in n_steps.items()}
        missing = [factor for factor in factors if factor not in counts]
        if missing:
            raise ValueError(f"no n_steps for the resolution factor(s) {missing}.")
    return FitProblem(
        base=base,
        space=space,
        data=data,
        timeline=timeline,
        seed_map=seed_map,
        objective=objective,
        preop_time_range=(float(preop_time_range[0]), float(preop_time_range[1])),
        steps_per_day=float(steps_per_day),
        n_steps=counts,
        constants=constants,
        voxel_size_mm=zooms,
        protocol=doses,
        solver_mode=solver_mode,
        objective_scope=objective_scope,
    )


def protocol_from_spec(spec: Mapping[str, Any]) -> Protocol:
    """
    The protocol doses of a fit's spec.json (``Protocol.record``) and its
    adjuvant cycle cap: a spec written before 2026-10-28 has no
    adjuvant_cycles entry and scheduled every cycle up to the horizon,
    which None reproduces (``build_timeline``).
    """
    record = spec["protocol"]
    cycles = record.get("adjuvant_cycles")
    return Protocol(
        concomitant_dose=float(record["concomitant_dose_mg_m2"]),
        adjuvant_first_dose=float(record["adjuvant_first_cycle_dose_mg_m2"]),
        adjuvant_later_dose=float(record["adjuvant_later_cycles_dose_mg_m2"]),
        base_cycle_days=record.get("base_config_cycle_days"),
        adjuvant_cycles=None if cycles is None else int(cycles),
    )


def problem_from_fit_dir(fit_dir: Path, spec: Mapping[str, Any]) -> FitProblem:
    """
    Rebuild the problem of a fit directory from its spec.json and its
    copies (search_space.json; base_config.json as the base config: the
    evaluation overwrites every entry it sets), the protocol doses from
    the spec, the step counts from the spec, the objective's Dice from the
    spec (a spec written before 2026-11-20 has no "dice" entry and scored
    the plain Dice); the rebuilt timeline must equal the spec's.
    """
    parametrisation = spec["parametrisation"]
    dice_record = spec["objective"].get("dice") or {"mode": "plain"}
    problem = build_problem(
        fit_dir / "base_config.json",
        fit_dir / "search_space.json",
        spec["patient"]["patient"],
        spec["patient"]["root"],
        spec["session_labels"],
        spec["sessions_requested"],
        spec["objective"]["weights"],
        spec["objective"]["mode"],
        tuple(parametrisation["preop_time_range"]),
        float(parametrisation["steps_per_day"]),
        [float(f) for f in parametrisation["n_steps"]],
        {float(f): int(n) for f, n in parametrisation["n_steps"].items()},
        protocol_from_spec(spec),
        spec.get("solver", {}).get("mode", DEFAULT_SOLVER_MODE),
        spec["objective"].get("scope", DEFAULT_OBJECTIVE_SCOPE),
        int(parametrisation.get("n_seeds", DEFAULT_N_SEEDS)),  # specs before 2026-11-04 have one seed
        str(dice_record["mode"]),
        float(dice_record.get("epsilon_ml", SOFT_DICE_EPSILON_ML)),
    )
    rebuilt = problem.timeline.record()
    for key in ("snapshot_offsets", "chemo_offsets", "chemo_doses", "resection", "rt_fractions"):
        if json.dumps(rebuilt[key], sort_keys=True) != json.dumps(spec["timeline"][key], sort_keys=True):
            raise RuntimeError(f"the rebuilt timeline differs from {fit_dir / SPEC_FILE} in {key}; the schedule constants changed?")
    if problem.space.names != list(spec["parametrisation"]["factor_names"]):
        raise RuntimeError(f"the factor order of {fit_dir / 'search_space.json'} differs from the spec's.")
    grids = [("grid_core", THRESHOLD_GRID_CORE), ("grid_edema", THRESHOLD_GRID_EDEMA)]
    if "grid_necrotic" in spec["objective"]:  # specs before 2026-10-02 have no necrotic grid (their loss never used one)
        grids.append(("grid_necrotic", THRESHOLD_GRID_NECROTIC))
    for key, grid in grids:
        if [float(t) for t in spec["objective"][key]] != [float(t) for t in grid]:
            raise RuntimeError(
                f"the fit's {key} {list(grid)} differs from {fit_dir / SPEC_FILE}'s {spec['objective'][key]}; "
                "the script's threshold grid changed since the fit was set up (CORE_THRESHOLD_FLOOR)."
            )
    if not same_label_conventions(spec.get("label_conventions")):
        raise RuntimeError(
            f"the label conventions of {fit_dir / SPEC_FILE} differ from the script's FIT_LABEL_CONVENTIONS; the fit was "
            "set up with other reference masks (before 2026-09-28 the post-op cavity was not excluded from every later "
            "session; before 2026-10-01 the post-op reference core was the necrotic and the enhancing tumour, not the "
            "enhancing tumour alone)."
        )
    return problem


# --- evaluation records ---


def evaluation_columns(
    names: Sequence[str],
    prefixes: Sequence[str],
    n_seeds: int = DEFAULT_N_SEEDS,
    session_columns: Sequence[str] = SESSION_COLUMNS,
) -> list[str]:
    """The evaluations.csv columns (the module docstring); session_columns
    are the objective's (``Objective.session_columns``)."""
    return [
        *BOOKKEEPING_COLUMNS,
        *(f"u_{name}" for name in names),
        *names,
        *derived_columns(n_seeds),
        *OUTCOME_COLUMNS,
        *(f"{prefix}{name}" for prefix in prefixes for name in session_columns),
        *TAIL_COLUMNS,
    ]


def typed_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """An evaluation record with typed values (a CSV row's strings turned
    into int / bool / float, None for an empty field; a typed record is
    returned as it is)."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, str):
            if key in STR_COLUMNS:
                out[key] = value
            elif value == "":
                out[key] = None if is_int_column(key) or is_bool_column(key) else float("nan")
            elif is_int_column(key):
                out[key] = int(float(value))
            elif is_bool_column(key):
                out[key] = value == "True"
            else:
                out[key] = float(value)
        else:
            out[key] = value
    return out


def read_evaluations(path: Path) -> list[dict[str, Any]]:
    """The typed rows of an evaluations.csv (empty without the file)."""
    if not path.is_file():
        return []
    return [typed_row(row) for row in read_csv(path)]


def empty_record(problem: FitProblem, u: NDArray | Sequence[float]) -> dict[str, Any]:
    """A failed evaluation's record before anything is known: the unit
    vector, loss 1, everything else empty."""
    vector = np.asarray(u, dtype=np.float64).ravel()
    record: dict[str, Any] = {f"u_{name}": float(vector[i]) for i, name in enumerate(problem.space.names)}
    record.update(success=False, error="", loss=1.0, J=float("nan"))
    record.update(
        core_threshold_star=float("nan"), edema_threshold_star=float("nan"), necrotic_threshold_star=float("nan"),
        n_nan_sessions=None,
    )
    for prefix in problem.prefixes:
        record.update({f"{prefix}{name}": float("nan") for name in problem.objective.session_columns})
    record.update(n_steps=None, dt=None, solve_wall_time_s=None)
    return record


def fit_session_references(
    segmentations: Sequence[NDArray], sessions: Sequence[Mapping[str, Any]], resection_cavity: NDArray
) -> list[Reference]:
    """
    The fit's reference masks (FIT_LABEL_CONVENTIONS), the SA's
    ``objective_session_references``: ``session_references`` of the
    sessions' raw label volumes with every later session's cavity
    expanded by the resection cavity (the post-op session's label-4
    voxels), i.e. valid = the SA's valid without the resection cavity, and
    the core, the whole and the necrotic reference (label LABEL_NECROTIC
    after the cavity correction; scored by --loss core+necrotic only)
    restricted to it. The necrotic correction is the SA's: the union of
    earlier cavities it uses holds the post-op cavity already.
    """
    return objective_session_references(segmentations, sessions, resection_cavity)


def session_frames(
    result: Any, snapshot_days: Mapping[str, float], dt: float, fields: Sequence[str] = MODEL_FIELDS[DEFAULT_SOLVER_MODE]
) -> dict[str, dict[str, NDArray]]:
    """
    The recorded frames of every session, per field in ``fields``
    (``Result.time_series`` matched to the session's requested day, the
    nearest recorded day within half a step), rounded for storage
    (``round_field``).

    Raises:
        RuntimeError: No frames, a session without a frame, a non-finite
            frame.
    """
    if result.time_series is None or result.snapshot_times is None:
        raise RuntimeError("the solve recorded no snapshots.")
    recorded = np.asarray(result.snapshot_times, dtype=np.float64)
    out: dict[str, dict[str, NDArray]] = {}
    for session_id, day in snapshot_days.items():
        if recorded.size == 0:
            raise RuntimeError(f"no frame recorded for {session_id} (day {day:g}).")
        index = int(np.argmin(np.abs(recorded - float(day))))
        if abs(float(recorded[index]) - float(day)) > 0.5 * float(dt) + 1e-9:
            raise RuntimeError(
                f"no frame recorded for {session_id} at day {day:g} (nearest recorded day {recorded[index]:g}, dt {dt:g})."
            )
        out[session_id] = {}
        for field in fields:
            frame = np.asarray(result.time_series[field][index])
            if not np.all(np.isfinite(frame)):
                raise RuntimeError(f"the {field} frame of {session_id} is not finite.")
            out[session_id][field] = round_field(frame)
    return out


def log_vol_ratio(n_model: int, n_reference: int, zooms: Sequence[float]) -> float:
    """The SA's log_vol_ratio (``threshold_qois``): log10 of the model
    volume over the reference volume, each plus one voxel; NaN for an
    empty reference."""
    voxel_volume = float(np.prod(np.asarray(zooms, dtype=np.float64)))
    if not n_reference:
        return float("nan")
    return float(np.log10(voxel_volume * (n_model + 1)) - np.log10(voxel_volume * (n_reference + 1)))


def objective_metrics(
    problem: FitProblem,
    references: Mapping[str, Reference],
    zooms: Sequence[float],
    frames: Mapping[str, Mapping[str, NDArray]],
) -> dict[str, Any]:
    """
    The objective and the per-session metrics of the session fields (the
    module docstring's Objective): per session the densities of the
    regions (``region_densities``), the plain and the soft Dice of the
    regions (``dice_pair``) over the
    grids on the crop box of the whole density (with core+necrotic the
    core Dice over the core x necrotic grid, ``model_core_mask``, and the
    necrotic Dice over the necrotic grid, all NaN for a session without a
    necrotic reference), the thresholds, J and loss profiled on the Dice
    the objective scores (``Objective.dice``), and per session the plain
    Dice at them, with the soft Dice the soft Dice at them as well,
    log_vol_ratio_core at them and the plain Dice at the fixed thresholds.
    """
    necrotic_scored = problem.objective.mode == "core+necrotic"
    soft_scored = problem.objective.dice == "soft"
    epsilon = problem.objective.epsilon_voxels(zooms)
    dice_core: dict[str, NDArray] = {}
    dice_whole: dict[str, NDArray] = {}
    dice_necrotic: dict[str, NDArray] = {}
    soft_core: dict[str, NDArray] = {}
    soft_whole: dict[str, NDArray] = {}
    soft_necrotic: dict[str, NDArray] = {}
    cropped: dict[str, tuple[NDArray, NDArray | None, Reference]] = {}
    for session in problem.sessions:
        reference = references[session.id]
        preop = session.label == LABEL_PREOP
        densities = region_densities(frames[session.id], preop, problem.solver_mode, problem.objective.mode)
        box = crop_box(densities["whole"], reference, MIN_THRESHOLD)
        field = densities["core"][box]
        whole_field = densities["whole"][box]
        valid = reference.valid[box]
        local = Reference(reference.session, reference.core[box], reference.whole[box], valid, reference.n_cavity, reference.n_relabelled)
        # Every score array ends with the axis (plain, soft) of ``dice_pair``.
        scores = np.array([dice_pair((whole_field >= t) & valid, local.whole, epsilon) for t in THRESHOLD_GRID_EDEMA])
        dice_whole[session.id], soft_whole[session.id] = scores[..., 0], scores[..., 1]
        necrotic_field: NDArray | None = None
        if necrotic_scored:
            necrotic_field = densities["necrotic"][box]
            necrotic_reference = getattr(reference, "necrotic", None)
            if necrotic_reference is None:
                raise ValueError(f"{session.id}: core+necrotic needs the necrotic reference (``fit_session_references``).")
            necrotic_reference = necrotic_reference[box]
            scores = np.array(
                [
                    [
                        dice_pair(model_core_mask(field, necrotic_field, preop, tc, tn) & valid, local.core, epsilon)
                        for tn in THRESHOLD_GRID_NECROTIC
                    ]
                    for tc in THRESHOLD_GRID_CORE
                ]
            )
            if necrotic_reference.any():
                necrotic_scores = np.array(
                    [dice_pair((necrotic_field >= t) & valid, necrotic_reference, epsilon) for t in THRESHOLD_GRID_NECROTIC]
                )
            else:
                # No necrotic label in the session: dropped from the necrotic mean, with either Dice.
                necrotic_scores = np.full((len(THRESHOLD_GRID_NECROTIC), 2), np.nan)
            dice_necrotic[session.id], soft_necrotic[session.id] = necrotic_scores[..., 0], necrotic_scores[..., 1]
        else:
            scores = np.array([dice_pair((field >= t) & valid, local.core, epsilon) for t in THRESHOLD_GRID_CORE])
        dice_core[session.id], soft_core[session.id] = scores[..., 0], scores[..., 1]
        cropped[session.id] = (field, necrotic_field, local)
    if soft_scored:
        profiled = problem.objective.profile(soft_core, soft_whole, soft_necrotic if necrotic_scored else None)
    else:
        profiled = problem.objective.profile(dice_core, dice_whole, dice_necrotic if necrotic_scored else None)
    record: dict[str, Any] = {
        "success": True,
        "error": profiled.error,
        "loss": profiled.loss,
        "J": profiled.J,
        "core_threshold_star": profiled.core_threshold,
        "edema_threshold_star": profiled.edema_threshold,
        "necrotic_threshold_star": profiled.necrotic_threshold,
        "n_nan_sessions": profiled.n_nan_sessions,
    }
    nan = float("nan")
    for session in problem.sessions:
        prefix = session.prefix
        core, whole = dice_core[session.id], dice_whole[session.id]
        field, necrotic_field, local = cropped[session.id]
        if necrotic_scored:
            star = (profiled.core_index, profiled.necrotic_index)
            record[f"{prefix}dice_core_star"] = float(core[star]) if profiled.core_index is not None else nan
            record[f"{prefix}dice_core_fixed"] = float(core[FIXED_CORE_INDEX, FIXED_NECROTIC_INDEX])
            necrotic = dice_necrotic[session.id]
            record[f"{prefix}dice_necrotic_star"] = float(necrotic[profiled.necrotic_index]) if profiled.necrotic_index is not None else nan
            record[f"{prefix}dice_necrotic_fixed"] = float(necrotic[FIXED_NECROTIC_INDEX])
        else:
            record[f"{prefix}dice_core_star"] = float(core[profiled.core_index]) if profiled.core_index is not None else nan
            record[f"{prefix}dice_core_fixed"] = float(core[FIXED_CORE_INDEX])
            record[f"{prefix}dice_necrotic_star"] = nan
            record[f"{prefix}dice_necrotic_fixed"] = nan
        record[f"{prefix}dice_whole_star"] = float(whole[profiled.edema_index]) if profiled.edema_index is not None else nan
        record[f"{prefix}dice_whole_fixed"] = float(whole[FIXED_EDEMA_INDEX])
        if soft_scored:
            star_core = (profiled.core_index, profiled.necrotic_index) if necrotic_scored else profiled.core_index
            record[f"{prefix}soft_dice_core_star"] = float(soft_core[session.id][star_core]) if profiled.core_index is not None else nan
            record[f"{prefix}soft_dice_whole_star"] = (
                float(soft_whole[session.id][profiled.edema_index]) if profiled.edema_index is not None else nan
            )
            record[f"{prefix}soft_dice_necrotic_star"] = (
                float(soft_necrotic[session.id][profiled.necrotic_index])
                if necrotic_scored and profiled.necrotic_index is not None
                else nan
            )
        if profiled.core_index is not None:
            preop = session.label == LABEL_PREOP
            model = model_core_mask(field, necrotic_field, preop, profiled.core_threshold, profiled.necrotic_threshold) & local.valid
            record[f"{prefix}log_vol_ratio_core"] = log_vol_ratio(int(model.sum()), int(local.core.sum()), zooms)
        else:
            record[f"{prefix}log_vol_ratio_core"] = nan
    return record


def save_resolve(run_dir: Path, result: Any, config: Mapping[str, Any], fit: Mapping[str, Any]) -> dict[str, float]:
    """
    Write the re-solved best run as the SA's run-one does: the session
    frames of every recorded field (``_save_session_snapshots``;
    <ses>_cell_density.nii.gz for the standard solver, <ses>_proliferative,
    <ses>_necrotic and <ses>_nutrient.nii.gz for the two-species one),
    ``Result.save`` without the initial state and with the final fields
    rounded (config.json, result.json, final_<field>.nii.gz), the config
    with its "_fit" record over Result.save's config.json, and
    timeline.json (per session the first field's file under "file", every
    field's under "files").

    Returns:
        The recorded day by session id.
    """
    run_dir.mkdir(parents=True, exist_ok=False)
    days = {sid: float(day) for sid, day in fit["snapshot_days"].items()}
    result.initial_state = {}
    result.final_state = {key: round_field(value) for key, value in result.final_state.items()}
    affine = np.eye(4) if result.affine is None else np.asarray(result.affine, dtype=np.float64)
    fields = [] if result.time_series is None else list(result.time_series)
    recorded: dict[str, float] = {}
    if result.snapshot_times is not None:
        for field in fields:
            recorded = _save_session_snapshots(run_dir, result, days, affine, field)
    result.time_series = None
    result.save(run_dir)
    write_config(config, run_dir / "config.json")
    write_json(
        run_dir / TIMELINE_FILE,
        {
            "dt": result.dt,
            "n_steps": result.n_steps,
            "dt_planned": fit["dt"],
            "resection_time": float(config["resection_time"]),  # inf (no resection, objective scope preop) is written as null
            "stopping_time": float(fit["stopping_time"]),
            "snapshots": {
                sid: {
                    "moment": float(fit["snapshot_moments"][sid]),
                    "requested_day": days[sid],
                    "recorded_day": recorded.get(sid),
                    "file": snapshot_file(sid, fields[0]) if sid in recorded and fields else None,
                    "files": {field: snapshot_file(sid, field) for field in fields} if sid in recorded else {},
                }
                for sid in days
            },
        },
    )
    return recorded


def evaluate_point(
    problem: FitProblem,
    references: Mapping[str, Reference],
    zooms: Sequence[float],
    u: NDArray,
    resolution_factor: float,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """
    One forward evaluation (the module docstring's Forward evaluation):
    the config of the point, one solve of the problem's solver, the session
    frames, the metrics; with save_dir the run is written there as well
    (the resolve). Every failure is a record with success False, loss 1
    and the error string.
    """
    record = empty_record(problem, u)
    try:
        vector = problem.space.check_unit(u)
        point = problem.derive(problem.to_physical(vector), vector)
        record.update(point.record(problem.space.names))
        config = problem.config_of(point, resolution_factor)
        fit = config["_fit"]
        solver = problem.solver_class(read_config_from_mapping(config))
        result = solver.solve()
        record.update(n_steps=result.n_steps, dt=result.dt, solve_wall_time_s=result.wall_time_s)
        if not result.success:
            record["error"] = result.error or "solver failure"
            return record
        if result.n_steps != fit["n_steps"]:
            record["error"] = f"the solver used n_steps={result.n_steps}, not the fixed {fit['n_steps']}"
            return record
        frames = session_frames(result, fit["snapshot_days"], float(result.dt), problem.model_fields)
        record.update(objective_metrics(problem, references, zooms, frames))
        if save_dir is not None:
            recorded = save_resolve(save_dir, result, config, fit)
            if len(recorded) != len(frames):
                record["error"] = f"{len(recorded)} of {len(frames)} session frames saved"
    except Exception as exc:  # noqa: BLE001 - every failure is a failed evaluation, never a dead worker
        record["success"] = False
        record["loss"] = 1.0
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


# --- persistent workers ---


def start_process(ctx: BaseContext, target: Any, args: tuple[Any, ...], env: Mapping[str, str | None]) -> BaseProcess:
    """
    Start a spawned process with the given environment entries set (None
    removes one) in the parent's environment while it starts, so that the
    child inherits them before it imports anything; the parent's
    environment is restored afterwards.
    """
    saved = {key: os.environ.get(key) for key in env}
    for key, value in env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    try:
        process = ctx.Process(target=target, args=args, daemon=True)
        process.start()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return process


def worker_environment(gpu: str | None, cache_dir: Path) -> dict[str, str | None]:
    """The environment of a worker: its CUDA device (CPU workers hide the
    devices and force the CPU backend), no preallocation, the
    compilation cache directory."""
    return {
        "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu),
        "JAX_PLATFORMS": "cpu" if gpu is None else None,
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "JAX_COMPILATION_CACHE_DIR": str(cache_dir),
        # fisher_kpp_jax sets jax_compilation_cache_dir itself at import
        # (FISHER_KPP_JAX_CACHE, default ~/.cache/fisher_kpp_jax), which
        # overrides the JAX variable; both point at the fit's cache.
        "FISHER_KPP_JAX_CACHE": str(cache_dir),
    }


def worker_main(worker_id: int, gpu: str | None, problem: FitProblem, jobs: Any, results: Any) -> None:
    """
    The worker loop: load the references once, report readiness (the
    JAX backend and device), then evaluate jobs (eval_id, u,
    resolution_factor, save_dir) until None arrives. Every message on the
    result queue is (kind, worker_id, payload) with kind "ready", "result"
    or "error" (a failure of the setup; the process then exits).
    """
    label = f"[worker {worker_id}]"
    start = time.perf_counter()
    # kill -USR1 <worker pid> prints the worker's Python stack (the main
    # thread) to its stderr, i.e. the run's log: where a slow evaluation is.
    faulthandler.register(signal.SIGUSR1, all_threads=False)
    try:
        records = problem.session_records()
        segmentations = [load_segmentation(record["segmentation"])[0] for record in records]
        references = {
            r.session: r for r in fit_session_references(segmentations, records, problem.resection_cavity())
        }
        zooms = problem.voxel_size_mm
        backend = jax.default_backend()
        device_kind = jax.devices()[0].device_kind
        info = {
            "worker": worker_id,
            "gpu": gpu,
            "backend": backend,
            "device_kind": device_kind,
            "setup_wall_time_s": round(time.perf_counter() - start, 3),
            "pid": os.getpid(),
        }
        results.put(("ready", worker_id, info))
    except Exception:  # noqa: BLE001 - reported to the main process, which aborts
        results.put(("error", worker_id, traceback.format_exc()))
        return
    n_done = 0
    while True:
        job = jobs.get()
        if job is None:
            return
        eval_id, u, factor, save_dir = job
        started = time.perf_counter()
        try:
            record = evaluate_point(
                problem, references, zooms, np.asarray(u, dtype=np.float64), float(factor),
                None if save_dir is None else Path(save_dir),
            )
        except Exception as exc:  # noqa: BLE001 - never a dead worker
            record = empty_record(problem, u)
            record["error"] = f"{type(exc).__name__}: {exc}"
        record.update(
            eval_id=int(eval_id),
            worker=worker_id,
            resolution_factor=float(factor),
            wall_time_s=round(time.perf_counter() - started, 3),
            first_on_worker=n_done == 0,
        )
        n_done += 1
        print(
            f"{label} eval {eval_id}: {'ok' if record['success'] else 'FAILED'} loss={record['loss']:.4f} "
            f"in {record['wall_time_s']:.1f} s" + (f" ({record['error']})" if record["error"] else ""),
            flush=True,
        )
        results.put(("result", worker_id, record))


class WorkerPool:
    """
    The persistent workers of a fit (the module docstring's Execution):
    one spawned process per slot, a job queue and a result queue.

    Args:
        problem: The fit problem, sent to every worker once.
        gpus: One entry per GPU (None for a CPU slot).
        jobs_per_gpu: Slots per entry.
        cache_dir: The workers' JAX compilation cache directory.
        allow_cpu_fallback: Whether a GPU worker on another backend is a
            warning instead of an error (``_note_ready``).
    """

    def __init__(
        self,
        problem: FitProblem,
        gpus: Sequence[str | None],
        jobs_per_gpu: int,
        cache_dir: Path,
        allow_cpu_fallback: bool = False,
    ) -> None:
        if jobs_per_gpu < 1:
            raise ValueError(f"--jobs-per-gpu must be at least 1, got {jobs_per_gpu}.")
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self.ctx = get_context("spawn")
        self.jobs = self.ctx.Queue()
        self.results = self.ctx.Queue()
        self.slots: list[str | None] = [gpu for gpu in gpus for _ in range(jobs_per_gpu)]
        self.info: dict[int, dict[str, Any]] = {}
        self.first_evaluation: dict[int, dict[str, Any]] = {}
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.processes: list[BaseProcess] = [
            start_process(self.ctx, worker_main, (wid, gpu, problem, self.jobs, self.results), worker_environment(gpu, cache_dir))
            for wid, gpu in enumerate(self.slots)
        ]

    @property
    def n_workers(self) -> int:
        return len(self.slots)

    def _check_alive(self, pending: int) -> None:
        for wid, process in enumerate(self.processes):
            if not process.is_alive():
                raise RuntimeError(
                    f"worker {wid} ({'CPU' if self.slots[wid] is None else 'GPU ' + str(self.slots[wid])}) died with exit "
                    f"code {process.exitcode} while {pending} evaluation(s) were pending; the run is aborted (its "
                    "checkpoints allow --resume)."
                )

    def _next_message(self, pending: int, waiting_for: str) -> tuple[str, int, Any]:
        """The next result-queue message, polling the workers' liveness."""
        last_note = time.perf_counter()
        while True:
            try:
                kind, wid, payload = self.results.get(timeout=POLL_SECONDS)
            except Empty:
                self._check_alive(pending)
                if time.perf_counter() - last_note >= READY_NOTE_SECONDS:
                    print(f"  waiting for {waiting_for} ({pending} pending)", flush=True)
                    last_note = time.perf_counter()
                continue
            if kind == "error":
                raise RuntimeError(f"worker {wid} failed during its setup:\n{payload}")
            return kind, wid, payload

    def _note_ready(self, wid: int, info: Mapping[str, Any]) -> None:
        self.info[wid] = dict(info)
        where = "CPU" if info["gpu"] is None else f"GPU {info['gpu']}"
        print(
            f"worker {wid}: {where}, JAX backend {info['backend']} ({info['device_kind']}), setup {info['setup_wall_time_s']:.1f} s",
            flush=True,
        )
        if info["gpu"] is not None and info["backend"] != "gpu":
            message = (
                f"worker {wid} was given GPU {info['gpu']} but runs on the {info['backend']} backend "
                "(a broken CUDA plugin, e.g. through LD_LIBRARY_PATH, makes JAX fall back to the CPU silently)"
            )
            if not self.allow_cpu_fallback:
                raise RuntimeError(f"{message}; the run is aborted (--allow-cpu-fallback turns this into a warning).")
            print(f"WARNING: {message}.", flush=True)

    def wait_ready(self) -> None:
        """Block until every worker reported readiness."""
        pending = {wid for wid in range(self.n_workers) if wid not in self.info}
        while pending:
            kind, wid, payload = self._next_message(len(pending), "the workers' setup")
            if kind == "ready":
                self._note_ready(wid, payload)
                pending.discard(wid)
            else:
                raise RuntimeError(f"unexpected {kind!r} message from worker {wid} before it was ready.")

    def evaluate(self, jobs: Sequence[tuple[int, NDArray, float, str | None]]) -> Iterator[dict[str, Any]]:
        """
        Dispatch jobs (eval_id, u, resolution_factor, save_dir) and yield
        the result records as they arrive (any order). A worker's first
        record is kept in ``first_evaluation`` (its wall time includes the
        compilation).
        """
        for job in jobs:
            eval_id, u, factor, save_dir = job
            self.jobs.put((int(eval_id), np.asarray(u, dtype=np.float64).tolist(), float(factor), save_dir))
        pending = {int(job[0]) for job in jobs}
        while pending:
            kind, wid, payload = self._next_message(len(pending), "evaluations")
            if kind == "ready":
                self._note_ready(wid, payload)
                continue
            record = dict(payload)
            if record.get("first_on_worker") and wid not in self.first_evaluation:
                self.first_evaluation[wid] = {
                    "eval_id": record["eval_id"],
                    "wall_time_s": record["wall_time_s"],
                    "solve_wall_time_s": record["solve_wall_time_s"],
                    "resolution_factor": record["resolution_factor"],
                }
                print(
                    f"worker {wid}: first evaluation {record['wall_time_s']:.1f} s wall "
                    f"(solve {record['solve_wall_time_s'] if record['solve_wall_time_s'] is not None else float('nan'):.1f} s, "
                    "includes the compilation)",
                    flush=True,
                )
            pending.discard(int(record["eval_id"]))
            yield record

    def record(self) -> list[dict[str, Any]]:
        """The workers' records for summary.json."""
        return [
            {**self.info.get(wid, {"worker": wid, "gpu": gpu}), "first_evaluation": self.first_evaluation.get(wid)}
            for wid, gpu in enumerate(self.slots)
        ]

    def close(self) -> None:
        """Stop the workers (None per worker), terminate the ones that do
        not stop in time."""
        for process in self.processes:
            if process.is_alive():
                try:
                    self.jobs.put(None)
                except (ValueError, OSError):
                    pass
        deadline = time.perf_counter() + WORKER_STOP_TIMEOUT_S
        for process in self.processes:
            process.join(timeout=max(0.0, deadline - time.perf_counter()))
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
        for queue in (self.jobs, self.results):
            try:
                queue.close()
            except (ValueError, OSError):
                pass


# --- design-time checks (a CPU-only subprocess) ---


def design_checks(problem: FitProblem, resolution_factors: Sequence[float]) -> dict[str, Any]:
    """
    The design-time checks (no solve): a solver of the unit-cube
    centre config confirms the resolved constants (CONSTANT_KEYS) and the
    voxel size; the fixed seed peak is checked against gaussian_seed_floor
    and the clip at 1 and gaussian_seed_scale must be 1; per resolution
    factor a solver at the stiffest corner (the largest diffusivity of
    the space, the longest horizon of the clamp range) resolves its time
    stepping (``resolve_time_stepping``) so that the fixed n_steps is
    confirmed or the raised count reported.

    Returns:
        The spec.json record: centre, seed_peak, time_stepping per factor
        (n_steps_requested, n_steps_resolved, dt_resolved, raised, the
        corner's D, rho and stopping time, the low-resolution grid).
    """
    space = problem.space
    centre_config = problem.evaluation_config(np.full(space.dimension, 0.5), FULL_RESOLUTION)
    solver = problem.solver_class(read_config_from_mapping(centre_config))
    params = solver.params
    for key in CONSTANT_KEYS:
        if float(params[key]) != problem.constants[key]:
            raise RuntimeError(f"the solver resolves {key} = {params[key]!r}, the script assumed {problem.constants[key]!r}.")
    voxel_size = tuple(float(v) for v in params["voxel_size_mm"])
    if not np.allclose(voxel_size, problem.voxel_size_mm, rtol=1e-6, atol=0):
        raise RuntimeError(f"the solver's voxel size {voxel_size} differs from the white-matter map's {problem.voxel_size_mm}.")
    peak_low, peak_high = space.seed_peak_bounds()
    floor = float(params["gaussian_seed_floor"])
    if not peak_low > floor:
        raise ValueError(f"{SEED_PEAK_FACTOR} min {peak_low!r} must exceed the base config's gaussian_seed_floor {floor:g}.")
    if peak_high > 1:
        raise ValueError(f"{SEED_PEAK_FACTOR} max {peak_high!r} must be at most 1 (the solver clips above 1).")
    if float(params["gaussian_seed_scale"]) != 1.0:
        raise ValueError(f"{SEED_SIGMA_FACTOR} is in mm, which needs gaussian_seed_scale = 1, got {params['gaussian_seed_scale']!r}.")
    record: dict[str, Any] = {
        "centre": {
            **{key: float(params[key]) for key in CONSTANT_KEYS},
            "voxel_size_mm": list(voxel_size),
            "grid_shape": list(params["white_matter_pbmap"].shape),
            "stopping_time": float(params["stopping_time"]),
            "preop_time": centre_config["_fit"]["preop_time"],
        },
        "seed_peak": {**space.seed_peak_record(), "gaussian_seed_floor": floor, "clip": 1.0},
        "time_stepping": {},
    }
    corner_values = {name: factor.high for name, factor in space.factors.items()}
    corner_values.update({name: 0.5 for name in space.seed_bbox_names})
    corner = replace(problem.derive(corner_values), preop_time=problem.preop_time_range[1], preop_time_clamped=True)
    for factor in sorted({float(f) for f in resolution_factors} | {FULL_RESOLUTION}):
        config = problem.config_of(corner, factor)
        probe = problem.solver_class(read_config_from_mapping(config))
        n_resolved, dt_resolved = probe.resolve_time_stepping()
        requested = int(config["n_steps"])
        record["time_stepping"][str(factor)] = {
            "n_steps_requested": requested,
            "n_steps_resolved": int(n_resolved),
            "dt_resolved": float(dt_resolved),
            "raised": int(n_resolved) > requested,
            "corner": {
                "white_matter_diffusivity": corner.white_matter_diffusivity,
                "rho": corner.rho,
                "stopping_time": config["_fit"]["stopping_time"],
            },
            "lowres_grid_shape": list(probe.grid_shape),
            "grid_spacing_mm": list(probe.grid_spacing),
        }
    return record


def _design_check_process(problem: FitProblem, resolution_factors: Sequence[float], queue: Any) -> None:
    """The subprocess side of ``run_design_checks``."""
    try:
        queue.put(("ok", design_checks(problem, resolution_factors)))
    except Exception:  # noqa: BLE001 - reported to the main process
        queue.put(("error", traceback.format_exc()))


def run_design_checks(problem: FitProblem, resolution_factors: Sequence[float]) -> dict[str, Any]:
    """``design_checks`` in a spawned CPU-only subprocess (JAX_PLATFORMS=cpu,
    no visible CUDA device), so that the main process never initialises a
    JAX backend."""
    ctx = get_context("spawn")
    queue = ctx.Queue()
    process = start_process(ctx, _design_check_process, (problem, list(resolution_factors), queue), DESIGN_CHECK_ENV)
    try:
        while True:
            try:
                kind, payload = queue.get(timeout=POLL_SECONDS)
                break
            except Empty:
                if not process.is_alive():
                    raise RuntimeError(f"the design-check subprocess died with exit code {process.exitcode}.") from None
    finally:
        process.join(timeout=WORKER_STOP_TIMEOUT_S)
        if process.is_alive():
            process.terminate()
    if kind != "ok":
        raise RuntimeError(f"the design-time checks failed:\n{payload}")
    return payload


# --- CMA-ES (a port of GIFT's cmaes.py) ---


class CMAES:
    """
    The CMA-ES of GIFT's cmaes.py (the module docstring's CMA-ES
    section) as an ask/tell optimizer on [0, 1]^N with repaired bounds.

    Args:
        x0: The start, in [0, 1]^N.
        sigma0: The initial step size.
        popsize: lambda, the number of members per generation (at least 2).
        rng: The random generator of the sampling.
        repair: A map of a clipped member onto an equivalent point (the
            seed order, ``FitSpace.order_seeds``), applied in ``ask`` after
            the clip; the repaired member is evaluated and used in every
            update as the clipped one is. None: the clip alone.

    Attributes:
        mean: m, the distribution mean.
        sigma: The step size.
        C: The covariance matrix.
        ps, pc: The evolution paths.
        generation: The number of completed generations (GIFT's gen after
            the update).
    """

    def __init__(
        self,
        x0: NDArray | Sequence[float],
        sigma0: float,
        popsize: int,
        rng: np.random.Generator,
        repair: Callable[[NDArray], NDArray] | None = None,
    ) -> None:
        mean = np.array(x0, dtype=np.float64).ravel()
        n = int(mean.size)
        if n < 1:
            raise ValueError("CMA-ES needs at least one coordinate.")
        if int(popsize) < 2:
            raise ValueError(f"the population size must be at least 2, got {popsize}.")
        if not (np.isfinite(sigma0) and sigma0 > 0):
            raise ValueError(f"sigma0 must be positive, got {sigma0!r}.")
        self.n = n
        self.popsize = int(popsize)
        self.mu = self.popsize // 2
        raw = np.array([math.log((self.popsize + 1) / 2) - math.log(i + 1) for i in range(self.mu)], dtype=np.float64)
        self.weights = raw / raw.sum()
        self.mueff = 1.0 / float(np.sum(self.weights**2))
        mueff = self.mueff
        self.cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        self.cs = (mueff + 2) / (n + mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + mueff)
        self.cmu = min(1 - self.c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
        self.damps = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + self.cs
        self.chiN = math.sqrt(2) * math.gamma((n + 1) / 2) / math.gamma(n / 2)
        self.mean = mean
        self.sigma = float(sigma0)
        self.C = np.identity(n)
        self.ps = np.zeros(n)
        self.pc = np.zeros(n)
        self.generation = 0
        self.rng = rng
        self.repair = repair
        self._sqrt_c: NDArray | None = None
        self._inv_sqrt_c: NDArray | None = None

    def _decompose(self) -> None:
        """C = B diag(d^2) B^T of the symmetrised C (eigenvalues floored
        at EIGENVALUE_FLOOR): sqrtC = B diag(d) B^T, invsqrtC = B diag(1/d) B^T."""
        self.C = 0.5 * (self.C + self.C.T)
        eigenvalues, basis = np.linalg.eigh(self.C)
        d = np.sqrt(np.maximum(eigenvalues, EIGENVALUE_FLOOR))
        self._sqrt_c = (basis * d) @ basis.T
        self._inv_sqrt_c = (basis / d) @ basis.T

    @property
    def spread(self) -> NDArray:
        """sigma sqrt(C_ii) per coordinate: the standard deviation of the
        distribution along every factor, in unit-cube coordinates."""
        return self.sigma * np.sqrt(np.clip(np.diag(self.C), 0.0, None))

    def ask(self) -> NDArray:
        """The members of the next generation, (popsize, N), each
        x = m + sigma sqrtC z clipped into [0, 1] and repaired (``repair``)."""
        self._decompose()
        assert self._sqrt_c is not None
        z = self.rng.standard_normal((self.popsize, self.n))
        y = z @ self._sqrt_c  # sqrtC is symmetric: row i is sqrtC z_i
        members = np.clip(self.mean + self.sigma * y, 0.0, 1.0)
        if self.repair is not None:
            members = np.stack([np.asarray(self.repair(member), dtype=np.float64) for member in members])
        return members

    def tell(self, xs: NDArray, losses: Sequence[float]) -> None:
        """
        GIFT's update with the evaluated (clipped) members: the steps are
        repaired, y = (x - m) / sigma and z = invsqrtC y, the members
        sorted by loss (stable), then the mean, the paths, sigma and C.
        """
        if self._inv_sqrt_c is None:
            raise RuntimeError("tell() needs the decomposition of ask().")
        xs = np.asarray(xs, dtype=np.float64)
        losses = np.asarray(losses, dtype=np.float64)
        if xs.shape != (self.popsize, self.n) or losses.shape != (self.popsize,):
            raise ValueError(f"tell() expects {self.popsize} members of {self.n} coordinates and one loss each.")
        if not np.all(np.isfinite(losses)):
            raise ValueError("every loss must be finite (a failed evaluation is loss 1).")
        y_all = (xs - self.mean) / self.sigma
        z_all = y_all @ self._inv_sqrt_c
        order = np.argsort(losses, kind="stable")[: self.mu]
        x_sel, y_sel, z_sel = xs[order], y_all[order], z_all[order]
        w = self.weights
        n, cs, cc, c1, cmu = self.n, self.cs, self.cc, self.c1, self.cmu
        self.mean = w @ x_sel
        self.ps = (1 - cs) * self.ps + math.sqrt(cs * (2 - cs) * self.mueff) * (w @ z_sel)
        pssq = float(self.ps @ self.ps)
        self.sigma *= math.exp(cs / self.damps * (math.sqrt(pssq) / self.chiN - 1))
        c_mu = (y_sel.T * w) @ y_sel
        self.generation += 1
        if (n + 1) * pssq < 2 * n * (n + 3) * (1 - (1 - cs) ** (2 * self.generation)):
            self.pc = (1 - cc) * self.pc + math.sqrt(cc * (2 - cc) * self.mueff) * (w @ y_sel)
            self.C = (1 - c1 - cmu) * self.C + c1 * np.outer(self.pc, self.pc) + cmu * c_mu
        else:
            self.pc = (1 - cc) * self.pc
            self.C = (1 - c1 - cmu) * self.C + c1 * (np.outer(self.pc, self.pc) + cc * (2 - cc) * self.C) + cmu * c_mu

    def state(self) -> dict[str, Any]:
        """The checkpoint of the optimizer (``from_state``)."""
        return {
            "mean": self.mean.copy(),
            "sigma": self.sigma,
            "C": self.C.copy(),
            "ps": self.ps.copy(),
            "pc": self.pc.copy(),
            "generation": self.generation,
            "rng_state": json.dumps(self.rng.bit_generator.state),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any], popsize: int, repair: Callable[[NDArray], NDArray] | None = None) -> CMAES:
        rng = np.random.default_rng(0)
        rng.bit_generator.state = json.loads(str(state["rng_state"]))
        optimizer = cls(np.asarray(state["mean"]), float(state["sigma"]), popsize, rng, repair)
        optimizer.C = np.array(state["C"], dtype=np.float64)
        optimizer.ps = np.array(state["ps"], dtype=np.float64)
        optimizer.pc = np.array(state["pc"], dtype=np.float64)
        optimizer.generation = int(state["generation"])
        return optimizer

    def constants(self) -> dict[str, float]:
        return {
            "N": self.n,
            "popsize": self.popsize,
            "mu": self.mu,
            "weights": self.weights.tolist(),
            "mueff": self.mueff,
            "cc": self.cc,
            "cs": self.cs,
            "c1": self.c1,
            "cmu": self.cmu,
            "damps": self.damps,
            "chiN": self.chiN,
        }


def gift_popsize(n: int) -> int:
    """GIFT's default population size 4 + floor(3 ln N)."""
    return 4 + int(3 * math.log(n))


def resolve_popsize(text: str, n_workers: int, dimension: int) -> int:
    """--popsize: "auto" = POPSIZE_PER_WORKER x workers, "gift" = GIFT's
    default, or an integer of at least 2."""
    text = str(text).strip().lower()
    if text == "auto":
        return POPSIZE_PER_WORKER * max(1, int(n_workers))
    if text == "gift":
        return gift_popsize(dimension)
    popsize = int(text)
    if popsize < 2:
        raise ValueError(f"--popsize must be at least 2, got {popsize}.")
    return popsize


# --- starts ---


@dataclass(frozen=True)
class Start:
    """
    One restart's start.

    Attributes:
        index: The restart index.
        label: "sweep:<run>", "manual" or "centre".
        unit: The unit-cube point.
        physical: The physical factor values.
        source: Where it came from (the sweep run, the proxy, clipping).
    """

    index: int
    label: str
    unit: NDArray
    physical: dict[str, float]
    source: dict[str, Any]

    def record(self, names: Sequence[str]) -> dict[str, Any]:
        return {
            "index": self.index,
            "label": self.label,
            "unit": {name: float(self.unit[i]) for i, name in enumerate(names)},
            "physical": dict(self.physical),
            "source": dict(self.source),
        }


def sweep_proxy(row: Mapping[str, str], objective: Objective) -> float:
    """The weighted mean over the objective's sessions of a qoi row's
    <ses>_dice_core, NaN entries dropped with their weight (NaN when none
    is finite)."""
    numerator = denominator = 0.0
    for sid in objective.session_ids:
        value = as_float(row.get(sid.replace("-", "") + "_dice_core"))
        if np.isfinite(value):
            numerator += objective.weights[sid] * value
            denominator += objective.weights[sid]
    return numerator / denominator if denominator > 0 else float("nan")


def convert_sweep_row(record: Mapping[str, str], problem: FitProblem) -> tuple[dict[str, float], dict[str, Any]]:
    """
    The fit's physical factor values of a sweep design row (the module
    docstring's Starts) and a record of the conversion: the row's
    preop_time and seed voxel, the not-carried parameters and the
    clipping.

    Returns:
        (values clipped into the fit's ranges, conversion record).
    """
    space = problem.space
    speed = as_float(record[GROWTH_SPEED_FACTOR])
    preop_time = as_float(record["preop_time"])
    voxel = tuple(int(float(record[f"seed_voxel_{axis}"])) for axis in "ijk")
    values: dict[str, float] = {
        GROWTH_SPEED_FACTOR: speed,
        GROWTH_WIDTH_FACTOR: as_float(record[GROWTH_WIDTH_FACTOR]),
        SEED_SIGMA_FACTOR: as_float(record[SEED_SIGMA_FACTOR]),
        GROWTH_LENGTH_FACTOR: speed * preop_time,
    }
    bbox = problem.seed_map.to_bbox(voxel)
    for block in space.seed_blocks:  # every seed at the row's one voxel
        values.update(dict(zip(block, bbox, strict=True)))
    centre = space.to_physical(np.full(space.dimension, 0.5))
    filled = {
        name: float(SWEEP_FILL_VALUES.get(name, centre[name]))
        for name in space.solver_factor_names if name not in record
    }
    for name in space.solver_factor_names:
        # A solver factor the sweep did not vary (the two-species
        # parameters in an isotropic sweep) starts at its SWEEP_FILL_VALUES
        # entry, or at the unit-cube centre without one.
        values[name] = filled[name] if name in filled else as_float(record[name])
    if space.seed_peak_fitted:
        values[SEED_PEAK_FACTOR] = as_float(record[SEED_PEAK_FACTOR])
    if any(not np.isfinite(v) for v in values.values()):
        raise ValueError(f"the sweep row {record.get('row_name')!r} lacks a value the fit needs: {values}.")
    clipped, changed = space.clip(values)
    not_carried = {
        key: as_float(record[key])
        for key in (SEED_PEAK_FACTOR, "diffusivity_ratio", "rt_alpha_beta_ratio", "core_threshold", "edema_threshold", *space.dropped)
        if key not in space.factors and key in record and record[key] != ""
    }
    conversion = {
        "sweep_preop_time": preop_time,
        "fit_preop_time": clipped[GROWTH_LENGTH_FACTOR] / clipped[GROWTH_SPEED_FACTOR],
        "sweep_seed_voxel": list(voxel),
        "seed_voxel_seedable_in_fit": bool(problem.seed_map.geometry.mask[voxel]),
        "fit_seed_voxel": list(problem.seed_map.voxel([clipped[name] for name in space.seed_blocks[0]])[0]),
        "not_carried": not_carried,
        "filled": filled,
        "clipped": changed,
    }
    return clipped, conversion


def sweep_starts(sweep_dir: Path, problem: FitProblem, top: int, min_distance: float) -> tuple[list[Start], dict[str, Any]]:
    """
    The top-K starts of a patient_sensitivity_analysis.py sweep (the
    module docstring's Starts): the runs ranked by ``sweep_proxy`` (the
    maximum over the rows sharing the run), converted with
    ``convert_sweep_row``; a run whose unit-cube point lies within
    min_distance (Euclidean) of a start already taken is skipped.

    Returns:
        (starts, record of the ranking for starts.json).

    Raises:
        FileNotFoundError: The sweep lacks design.csv, qoi.csv or spec.json.
        ValueError: Another patient; an objective session the sweep does
            not have; no successful run.
    """
    for name in ("design.csv", "qoi.csv", "spec.json"):
        if not (sweep_dir / name).is_file():
            raise FileNotFoundError(f"sweep file not found: {sweep_dir / name}")
    spec = read_json(sweep_dir / "spec.json")
    if spec["patient"]["patient"] != problem.data.patient:
        raise ValueError(f"the sweep {sweep_dir} is of {spec['patient']['patient']!r}, the fit of {problem.data.patient!r}.")
    sweep_ids = [s["id"] for s in spec["patient"]["sessions"]]
    missing = [sid for sid in problem.objective.session_ids if sid not in sweep_ids]
    if missing:
        raise ValueError(f"the objective's session(s) {missing} are not among the sweep's {sweep_ids}.")
    design = read_csv(sweep_dir / "design.csv")
    runs = distinct_runs(design)
    needed = [GROWTH_SPEED_FACTOR, GROWTH_WIDTH_FACTOR, SEED_SIGMA_FACTOR, "preop_time", "seed_voxel_i", "seed_voxel_j", "seed_voxel_k"]
    columns = set(design[0]) if design else set()
    # A solver factor the sweep has no column for is centre-filled
    # (``convert_sweep_row``), the others must be there.
    needed += [name for name in problem.space.solver_factor_names if name in columns or name in STANDARD_SOLVER_FACTORS]
    if problem.space.seed_peak_fitted:
        needed.append(SEED_PEAK_FACTOR)
    lacking = [column for column in needed if column not in columns]
    if lacking:
        raise ValueError(f"{sweep_dir / 'design.csv'} lacks the column(s) {lacking} the fit's parametrisation needs.")
    best: dict[str, float] = {}
    n_rows = n_success = 0
    for row in read_csv(sweep_dir / "qoi.csv"):
        n_rows += 1
        if not _is_success(row):
            continue
        n_success += 1
        proxy = sweep_proxy(row, problem.objective)
        if np.isfinite(proxy) and (row["run_name"] not in best or proxy > best[row["run_name"]]):
            best[row["run_name"]] = proxy
    if not best:
        raise ValueError(f"no successful run with a finite proxy in {sweep_dir / 'qoi.csv'}.")
    ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))
    starts: list[Start] = []
    duplicates: list[dict[str, Any]] = []
    taken: list[NDArray] = []
    for rank, (run, proxy) in enumerate(ranked):
        if len(starts) >= int(top):
            break
        record = runs[run]
        values, conversion = convert_sweep_row(record, problem)
        unit = problem.to_unit(values)
        distances = [float(np.linalg.norm(unit - other)) for other in taken]
        if distances and min(distances) < min_distance:
            # The runs of one Saltelli block differ in one factor (or in
            # none the fit sees): too close to be distinct starts.
            nearest = int(np.argmin(distances))
            duplicates.append({"run_name": run, "rank": rank, "proxy": proxy, "near": starts[nearest].label, "distance": distances[nearest]})
            continue
        taken.append(unit)
        starts.append(
            Start(
                index=len(starts),
                label=f"sweep:{run}",
                unit=unit,
                physical=values,
                source={"sweep_dir": str(sweep_dir), "run_name": run, "row_name": record["row_name"], "rank": rank, "proxy": proxy, **conversion},
            )
        )
    if len(starts) < top:
        warnings.warn(f"the sweep offers {len(starts)} distinct starts, fewer than --top {top}.", stacklevel=2)
    ranking = {
        "sweep_dir": str(sweep_dir),
        "sweep_name": spec.get("name"),
        "sweep_threshold_mode": spec.get("threshold_mode"),
        "sweep_adjuvant_cycle_days": spec.get("protocol", {}).get("adjuvant_cycle_days"),
        "fit_adjuvant_cycle_days": ADJUVANT_CYCLE_DAYS,
        "filled_factors": {name: value for s in starts for name, value in s.source.get("filled", {}).items()},
        "fill_rule": "a solver factor the sweep has no column for starts at SWEEP_FILL_VALUES (clipped into the range) or, unlisted, at the unit-cube centre",
        "sweep_label_conventions": spec.get("label_conventions"),
        "fit_label_conventions": FIT_LABEL_CONVENTIONS,
        "proxy": (
            "per run the maximum over its qoi rows of the weighted mean over the objective's sessions of <ses>_dice_core "
            "(NaN dropped with its weight); in a sampled-mode sweep the rows of a run differ in their sampled thresholds; "
            "the sweep's dice_core follows the sweep's label conventions (in sweeps before 2026-10-01 the post-op core "
            "was the necrotic and the enhancing tumour, the fit's is the enhancing tumour alone)"
        ),
        "n_qoi_rows": n_rows,
        "n_successful_rows": n_success,
        "n_ranked_runs": len(best),
        "top": int(top),
        "min_start_distance": float(min_distance),
        "distinct": "a run whose converted unit-cube point lies within min_start_distance (Euclidean) of a start already taken is skipped",
        "taken": [{"run_name": s.source["run_name"], "rank": s.source["rank"], "proxy": s.source["proxy"]} for s in starts],
        "skipped_duplicates": duplicates,
    }
    return starts, ranking


def manual_start(text: str, problem: FitProblem, index: int) -> Start:
    """The start of --init-values name=value,... (physical units; every
    fitted factor named; clipped into the ranges, recorded; with several
    seeds the blocks ordered along x, recorded when that changed them)."""
    given: dict[str, float] = {}
    for item in (part.strip() for part in str(text).split(",") if part.strip()):
        name, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--init-values: expected name=value, got {item!r}.")
        given[name.strip()] = float(value)
    names = problem.space.names
    unknown = sorted(set(given) - set(names))
    missing = [name for name in names if name not in given]
    if unknown or missing:
        raise ValueError(f"--init-values: unknown factor(s) {unknown}, missing {missing}; the factors are {names}.")
    values, changed = problem.space.clip(given)
    source: dict[str, Any] = {"given": given, "clipped": changed}
    if problem.space.n_seeds > 1:
        ordered = problem.space.order_seed_values(values)
        source["seeds_reordered"] = ordered != values
        values = ordered
    return Start(index, "manual", problem.to_unit(values), values, source)


def centre_start(problem: FitProblem, index: int) -> Start:
    """The start at the unit-cube centre."""
    unit = np.full(problem.space.dimension, 0.5)
    return Start(index, "centre", unit, problem.to_physical(unit), {"rule": "the unit-cube centre"})


def resolve_starts(
    problem: FitProblem, sweep_dir: Path | None, top: int, init_values: str | None, min_distance: float
) -> tuple[list[Start], dict[str, Any]]:
    """
    The starts of a fit (the module docstring's Starts): the sweep's
    top-K at least min_distance apart (sweep_dir None = --no-sweep-init),
    then the manual start, else the centre.

    Raises:
        FileNotFoundError: The sweep directory does not exist and no
            manual start is given.
    """
    starts: list[Start] = []
    record: dict[str, Any] = {"sweep": None, "manual": init_values, "centre": False}
    if sweep_dir is not None:
        if not sweep_dir.is_dir():
            if not init_values:
                raise FileNotFoundError(
                    f"sweep directory not found: {sweep_dir} (give --init-from-sweep, --init-values or --no-sweep-init)."
                )
            print(f"WARNING: sweep directory not found: {sweep_dir}; only the manual start is used.", flush=True)
            record["sweep"] = {"sweep_dir": str(sweep_dir), "missing": True}
        else:
            starts, ranking = sweep_starts(sweep_dir, problem, top, min_distance)
            record["sweep"] = ranking
    if init_values:
        starts.append(manual_start(init_values, problem, len(starts)))
    if not starts:
        starts.append(centre_start(problem, 0))
        record["centre"] = True
    if problem.space.n_seeds > 1:
        record["n_seeds"] = problem.space.n_seeds
        record["seed_rule"] = (
            "every seed of a sweep start takes the row's one seed voxel and every seed of the centre start the box centre "
            "(the seeds start together; the optimizer separates them); a manual start names every seed's box factors and "
            "its blocks are ordered along x"
        )
    return starts, record


def load_starts(path: Path, problem: FitProblem) -> list[Start]:
    """The starts of a starts.json."""
    entries = read_json(path)
    names = problem.space.names
    starts = []
    for entry in entries["starts"]:
        unit = np.array([float(entry["unit"][name]) for name in names])
        starts.append(Start(int(entry["index"]), entry["label"], unit, {n: float(entry["physical"][n]) for n in names}, dict(entry["source"])))
    return starts


def format_starts(starts: Sequence[Start], problem: FitProblem) -> str:
    """The printed table of the starts."""
    names = problem.space.names
    lines = [f"{len(starts)} start(s):"]
    for start in starts:
        point = problem.derive(start.physical, start.unit)
        proxy = start.source.get("proxy")
        lines.append(
            f"  start {start.index} ({start.label}"
            + (f", proxy {proxy:.4f}" if isinstance(proxy, float) else "")
            + f"): preop_time {point.preop_time:.1f} d"
            + (" (clamped)" if point.preop_time_clamped else "")
            + f", {format_seed_voxels(point)}"
            + (f", clipped {sorted(start.source['clipped'])}" if start.source.get("clipped") else "")
            + (" (seeds reordered along x)" if start.source.get("seeds_reordered") else "")
        )
        for name in names:
            lines.append(f"    {name:<24} u = {start.unit[names.index(name)]:.4f}   {start.physical[name]:.6g}")
        lines.append(
            f"    {'derived':<24} D = {point.white_matter_diffusivity:.4g} mm^2/day, rho = {point.rho:.4g} /day, "
            f"mass = {point.gaussian_seed_mass:.4g}, tau = {point.gaussian_seed_diffusion_time:.4g} mm^2"
        )
    return "\n".join(lines)


# --- the fit: settings, checkpoints, restarts, summary ---


@dataclass(frozen=True)
class StopRule:
    """
    The automatic stop of a restart (the module docstring's CMA-ES
    section). After a generation the restart ends when BOTH hold:
      no progress   the best loss so far fell by less than
                    ``loss_improvement`` over the last ``window``
                    generations;
      contracted    max_i sigma sqrt(C_ii) < ``spread``: every factor is
                    pinned to within that fraction of its range (unit-cube
                    coordinates).

    Attributes:
        window: The generations of the no-progress test (0 = no automatic
            stop).
        loss_improvement: The fall of the best loss over the window below
            which there is no progress.
        spread: The threshold on the largest per-coordinate standard
            deviation.
    """

    window: int
    loss_improvement: float
    spread: float

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> StopRule:
        rule = cls(int(args.stop_window), float(args.stop_loss_improvement), float(args.stop_spread))
        if rule.window < 0:
            raise ValueError(f"--stop-window must be at least 0, got {rule.window}.")
        if rule.enabled and not (rule.loss_improvement > 0 and rule.spread > 0):
            raise ValueError(
                f"--stop-loss-improvement and --stop-spread must be positive (at 0 the rule never holds), "
                f"got {rule.loss_improvement!r} and {rule.spread!r}; --stop-window 0 switches the rule off."
            )
        return rule

    @property
    def enabled(self) -> bool:
        return self.window > 0

    def no_progress(self, history: Sequence[float]) -> bool:
        """
        Args:
            history: The best loss so far after every generation of the
                current resolution stage, preceded by the stage's first
                evaluation (the start, or the re-evaluated incumbent). It
                never rises, so the fall over the window is its first
                minus its last value there.
        """
        return len(history) > self.window and history[-1 - self.window] - history[-1] < self.loss_improvement

    def contracted(self, spread: NDArray) -> bool:
        """spread: ``CMAES.spread``, sigma sqrt(C_ii) per coordinate."""
        return float(np.max(spread)) < self.spread

    def record(self) -> dict[str, Any] | None:
        """The spec.json record; None when the rule is off."""
        if not self.enabled:
            return None
        return {"window": self.window, "loss_improvement": self.loss_improvement, "spread": self.spread}

    def describe(self) -> str:
        if not self.enabled:
            return "no automatic stop"
        return (
            f"stop when the best loss so far fell by less than {self.loss_improvement:g} over {self.window} generations "
            f"and max sigma sqrt(C_ii) < {self.spread:g}"
        )


@dataclass(frozen=True)
class FitSettings:
    """
    The CMA-ES settings of a fit.

    Attributes:
        popsize: lambda.
        sigma0s: The initial step size per start.
        generations: The maximum number of generations per start.
        stop: The automatic stop of a restart.
        seed: The base seed (restart k draws from default_rng([seed, k])).
        schedule: The resolution schedule.
    """

    popsize: int
    sigma0s: tuple[float, ...]
    generations: tuple[int, ...]
    stop: StopRule
    seed: int
    schedule: ResolutionSchedule

    @classmethod
    def from_args(cls, args: argparse.Namespace, n_workers: int, n_starts: int, dimension: int) -> FitSettings:
        return cls(
            popsize=resolve_popsize(args.popsize, n_workers, dimension),
            sigma0s=tuple(parse_float_list(args.sigma0, "--sigma0", n_starts)),
            generations=tuple(parse_int_list(args.generations, "--generations", n_starts)),
            stop=StopRule.from_args(args),
            seed=int(args.seed),
            schedule=ResolutionSchedule.parse(args.resolution_schedule),
        )

    def record(self) -> dict[str, Any]:
        return {
            "popsize": self.popsize,
            "mu": self.popsize // 2,
            "sigma0": list(self.sigma0s),
            "generations": list(self.generations),
            "stop": self.stop.record(),
            "stop_rule": (
                "generations is the maximum per restart. After every generation of the resolution schedule's last stage a "
                "restart ends (termination converged) when both hold: the best loss so far of that stage (the start "
                "evaluation, or the incumbent re-evaluated at the stage's switch, included) fell by less than "
                "stop.loss_improvement over the last stop.window generations, and max_i sigma sqrt(C_ii) < stop.spread in "
                "unit-cube coordinates. stop null: no automatic stop, every restart runs its generations."
            ),
            "seed": self.seed,
            "rng": "numpy default_rng([seed, restart]) (PCG64)",
            "resolution_schedule": self.schedule.record(),
            "bound_handling": (
                "members are clipped into [0, 1] and the step repaired: y = (x_clip - m) / sigma, z = invsqrtC y in "
                "every update (GIFT updates with the unclipped z, y)"
            ),
            "source": "GIFT cmaes.py (github.com/jonasw247/glioma-inverse-fitting-tool, branch dtiStuff), ported; see the module docstring",
        }

    def check_against(self, record: Mapping[str, Any]) -> None:
        """Refuse a resume whose settings differ from the fit's spec.json."""
        mine = self.record()
        differences = [
            key for key in ("popsize", "sigma0", "generations", "stop", "seed", "resolution_schedule")
            if json.dumps(mine[key], sort_keys=True) != json.dumps(record.get(key), sort_keys=True)
        ]
        if differences:
            raise ValueError(
                f"--resume: the setting(s) {differences} differ from the fit's spec.json; give the fit's values "
                "(a spec.json without a stop record is a fit without the automatic stop: --stop-window 0)."
            )


@dataclass(frozen=True)
class Incumbent:
    """The best evaluated point of a restart at its current resolution
    factor: its unit vector, loss, eval_id, generation and record."""

    unit: NDArray
    loss: float
    eval_id: int
    generation: int
    record: dict[str, Any]


def _savez_atomic(path: Path, **arrays: Any) -> None:
    """np.savez into path through a temporary file (a crash mid-write
    leaves the previous file)."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)


def save_state(
    path: Path,
    optimizer: CMAES,
    incumbent: Incumbent | None,
    history: Sequence[float],
    next_eval_id: int,
    resolution_factor: float,
    complete: bool,
    wall_time_s: float,
    termination: str,
) -> None:
    """The resume checkpoint of a restart (state.npz); history is the
    input of ``StopRule.no_progress``."""
    state = optimizer.state()
    _savez_atomic(
        path,
        mean=state["mean"],
        sigma=np.float64(state["sigma"]),
        C=state["C"],
        ps=state["ps"],
        pc=state["pc"],
        generation=np.int64(state["generation"]),
        rng_state=np.array(state["rng_state"]),
        incumbent_unit=np.zeros(0) if incumbent is None else np.asarray(incumbent.unit, dtype=np.float64),
        incumbent_loss=np.float64(np.nan if incumbent is None else incumbent.loss),
        incumbent_eval_id=np.int64(-1 if incumbent is None else incumbent.eval_id),
        incumbent_generation=np.int64(-1 if incumbent is None else incumbent.generation),
        incumbent_history=np.asarray(history, dtype=np.float64),
        next_eval_id=np.int64(next_eval_id),
        resolution_factor=np.float64(resolution_factor),
        complete=np.bool_(complete),
        wall_time_s=np.float64(wall_time_s),
        termination=np.array(termination),
    )


def load_state(path: Path) -> dict[str, Any]:
    """The checkpoint of ``save_state`` as plain values. A checkpoint
    without incumbent_history (written before the stop rule) gets the
    incumbent's loss alone: the no-progress window then begins at the
    resumed generation."""
    with np.load(path) as archive:
        state = {key: archive[key] for key in archive.files}
    history = state["incumbent_history"] if "incumbent_history" in state else [state["incumbent_loss"]]
    out: dict[str, Any] = {
        "mean": np.asarray(state["mean"], dtype=np.float64),
        "sigma": float(state["sigma"]),
        "C": np.asarray(state["C"], dtype=np.float64),
        "ps": np.asarray(state["ps"], dtype=np.float64),
        "pc": np.asarray(state["pc"], dtype=np.float64),
        "generation": int(state["generation"]),
        "rng_state": str(state["rng_state"]),
        "incumbent_unit": np.asarray(state["incumbent_unit"], dtype=np.float64),
        "incumbent_loss": float(state["incumbent_loss"]),
        "incumbent_eval_id": int(state["incumbent_eval_id"]),
        "incumbent_generation": int(state["incumbent_generation"]),
        "incumbent_history": [float(value) for value in history],
        "next_eval_id": int(state["next_eval_id"]),
        "resolution_factor": float(state["resolution_factor"]),
        "complete": bool(state["complete"]),
        "wall_time_s": float(state["wall_time_s"]),
        "termination": str(state["termination"]),
    }
    return out


TRACE_KEYS: tuple[str, ...] = ("gen", "xmean", "sigma", "C", "ps", "pc", "best_loss", "mean_loss", "n_failed", "resolution_factor")


def save_trace(path: Path, trace: Sequence[Mapping[str, Any]]) -> None:
    """trace.npz: one array per TRACE_KEYS with the generations along the
    first axis."""
    if not trace:
        return
    _savez_atomic(path, **{key: np.asarray([entry[key] for entry in trace]) for key in TRACE_KEYS})


def load_trace(path: Path, up_to_generation: int) -> list[dict[str, Any]]:
    """The trace entries of the generations up to and including the given one."""
    if not path.is_file():
        return []
    with np.load(path) as archive:
        arrays = {key: archive[key] for key in TRACE_KEYS if key in archive.files}
    entries = []
    for i in range(len(arrays["gen"])):
        if int(arrays["gen"][i]) <= up_to_generation:
            entries.append({key: arrays[key][i] for key in arrays})
    return entries


def best_summary(record: Mapping[str, Any], problem: FitProblem) -> dict[str, Any]:
    """The summary.json entry of one evaluation record (a live record or
    a typed CSV row)."""
    row = typed_row(record)
    names = problem.space.names
    return {
        "eval_id": row["eval_id"],
        "generation": row.get("generation"),
        "member": row.get("member"),
        "resolution_factor": row["resolution_factor"],
        "tag": row.get("tag", ""),
        "success": row["success"],
        "error": row.get("error", ""),
        "loss": row["loss"],
        "J": row["J"],
        "core_threshold_star": row["core_threshold_star"],
        "edema_threshold_star": row["edema_threshold_star"],
        "necrotic_threshold_star": row.get("necrotic_threshold_star"),
        "n_nan_sessions": row["n_nan_sessions"],
        "unit": {name: row[f"u_{name}"] for name in names},
        "physical": {name: row.get(name) for name in names},
        "derived": {column: row.get(column) for column in derived_columns(problem.space.n_seeds)},
        "per_session": {
            session.id: {name: row.get(f"{session.prefix}{name}") for name in problem.objective.session_columns}
            for session in problem.sessions
        },
        "n_steps": row.get("n_steps"),
        "dt": row.get("dt"),
        "solve_wall_time_s": row.get("solve_wall_time_s"),
    }


def write_summary(
    fit_dir: Path,
    problem: FitProblem,
    settings: FitSettings,
    restarts: Sequence[Mapping[str, Any]],
    workers: Sequence[Mapping[str, Any]],
    wall_time_s: float,
    complete: bool,
) -> dict[str, Any]:
    """summary.json: the restarts ranked by best loss, the overall best,
    the workers; an existing resolve record is kept."""
    path = fit_dir / SUMMARY_FILE
    previous = read_json(path) if path.is_file() else {}
    ranked = sorted(restarts, key=lambda r: (r["best"]["loss"] if r.get("best") else np.inf, r["restart"]))
    best = next((r for r in ranked if r.get("best")), None)
    summary: dict[str, Any] = {
        "name": fit_dir.name,
        "fit_dir": str(fit_dir),
        "complete": complete,
        "n_restarts_done": len(restarts),
        "n_restarts": len(settings.sigma0s),
        "n_evaluations": int(sum(r["n_evaluations"] for r in restarts)),
        "wall_time_s": round(float(wall_time_s), 3),
        "objective": problem.objective.record(),
        "restarts": list(ranked),
        "best": None if best is None else {"restart": best["restart"], "eval_id": best["best"]["eval_id"], "loss": best["best"]["loss"]},
        "workers": list(workers),
        "resolve": previous.get("resolve"),
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(path, summary)
    return summary


class EvaluationLog:
    """An evaluations.csv opened for appending: one row per record as it
    arrives, flushed at once."""

    def __init__(self, path: Path, columns: Sequence[str]) -> None:
        self.path = path
        self.columns = list(columns)
        self.handle = open(path, "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.columns, extrasaction="ignore")
        if self.handle.tell() == 0:
            self.writer.writeheader()
            self.handle.flush()

    def write(self, record: Mapping[str, Any]) -> None:
        self.writer.writerow({key: _csv_cell(record.get(key)) for key in self.columns})
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def truncate_evaluations(path: Path, columns: Sequence[str], up_to_generation: int) -> tuple[list[dict[str, Any]], int]:
    """Keep the rows of the generations up to the given one (the rows of
    an interrupted generation are dropped and the file rewritten)."""
    rows = read_evaluations(path)
    kept = [row for row in rows if row["generation"] is not None and row["generation"] <= up_to_generation]
    if len(kept) != len(rows):
        write_csv(path, kept, columns)
    return kept, len(rows) - len(kept)


def submit(
    pool: WorkerPool,
    log: EvaluationLog,
    restart: int,
    generation: int,
    jobs: Sequence[tuple[int, NDArray, float, str | None]],
    members: Mapping[int, int],
    tag: str,
) -> list[dict[str, Any]]:
    """Evaluate jobs on the pool, log every record as it arrives with its
    bookkeeping, and return the records in eval_id order."""
    records: dict[int, dict[str, Any]] = {}
    for record in pool.evaluate(jobs):
        eval_id = int(record["eval_id"])
        record.update(restart=restart, generation=generation, member=members[eval_id], tag=tag)
        log.write(record)
        records[eval_id] = record
    return [records[int(job[0])] for job in jobs]


def run_restart(
    k: int,
    start: Start,
    problem: FitProblem,
    settings: FitSettings,
    pool: WorkerPool,
    fit_dir: Path,
    resume: bool,
) -> dict[str, Any]:
    """
    One restart (the module docstring's CMA-ES section): the start
    evaluated as generation 0, then the generations with the resolution
    schedule, the incumbent, the trace and the checkpoint after every
    generation, until the stop rule holds or the maximum number of
    generations is reached; resumed from state.npz when it exists.

    Returns:
        The restart's summary.json entry.
    """
    restart_dir = fit_dir / f"restart_{k}"
    state_path = restart_dir / STATE_FILE
    csv_path = restart_dir / EVALUATIONS_FILE
    trace_path = restart_dir / TRACE_FILE
    columns = evaluation_columns(problem.space.names, problem.prefixes, problem.space.n_seeds, problem.objective.session_columns)
    sigma0 = settings.sigma0s[k]
    n_generations = settings.generations[k]
    schedule = settings.schedule
    stop = settings.stop
    repair = problem.space.order_seeds if problem.space.n_seeds > 1 else None  # the seed order (the module docstring)
    incumbent: Incumbent | None = None
    history: list[float] = []  # the incumbent's loss per generation of the current resolution stage (``StopRule.no_progress``)
    trace: list[dict[str, Any]] = []
    elapsed_before = 0.0
    if state_path.is_file():
        if not resume:
            raise FileExistsError(f"{state_path} exists; a restart is never overwritten (use --resume).")
        state = load_state(state_path)
        rows, dropped = truncate_evaluations(csv_path, columns, state["generation"])
        optimizer = CMAES.from_state(state, settings.popsize, repair)
        if state["incumbent_eval_id"] >= 0:
            row = next(r for r in rows if r["eval_id"] == state["incumbent_eval_id"])
            incumbent = Incumbent(state["incumbent_unit"], state["incumbent_loss"], state["incumbent_eval_id"], state["incumbent_generation"], row)
            history = state["incumbent_history"]
        next_eval_id = max((r["eval_id"] for r in rows), default=-1) + 1
        current_factor: float | None = state["resolution_factor"]
        trace = load_trace(trace_path, state["generation"])
        elapsed_before = state["wall_time_s"]
        if state["complete"]:
            print(f"restart {k}: complete ({state['termination']}), {len(rows)} evaluations; skipped", flush=True)
            return restart_summary(k, start, problem, settings, optimizer, incumbent, rows, state["wall_time_s"], state["termination"], current_factor)
        print(
            f"restart {k}: resuming after generation {state['generation']} of at most {n_generations} "
            f"({len(rows)} evaluations kept, {dropped} of the interrupted generation dropped)",
            flush=True,
        )
    else:
        if restart_dir.exists() and not resume:
            raise FileExistsError(f"{restart_dir} exists; a restart is never overwritten (use --resume).")
        restart_dir.mkdir(parents=True, exist_ok=True)
        if csv_path.is_file():  # an interrupted generation 0 (no checkpoint yet): redone
            print(f"restart {k}: {csv_path} has rows but no checkpoint; they are discarded", flush=True)
            csv_path.unlink()
        optimizer = CMAES(start.unit, sigma0, settings.popsize, np.random.default_rng([settings.seed, k]), repair)
        next_eval_id = 0
        current_factor = None
        print(
            f"restart {k}: start {start.label}, sigma0 {sigma0:g}, at most {n_generations} generations ({stop.describe()}), "
            f"popsize {settings.popsize}",
            flush=True,
        )
    started = time.perf_counter()
    termination = TERMINATION_INTERRUPTED
    log = EvaluationLog(csv_path, columns)
    try:
        if incumbent is None:
            factor = schedule.factor_at(1, n_generations)
            current_factor = factor
            eval_id = next_eval_id
            next_eval_id += 1
            record = submit(pool, log, k, 0, [(eval_id, start.unit, factor, None)], {eval_id: MEMBER_NONE}, TAG_START)[0]
            incumbent = Incumbent(np.asarray(start.unit, dtype=np.float64), float(record["loss"]), eval_id, 0, record)
            history = [incumbent.loss]
            print(f"restart {k} generation 0: start loss {incumbent.loss:.4f} at factor {factor:g}", flush=True)
            save_state(state_path, optimizer, incumbent, history, next_eval_id, factor, False, elapsed_before + time.perf_counter() - started, termination)
        assert current_factor is not None
        for generation in range(optimizer.generation + 1, n_generations + 1):
            factor = schedule.factor_at(generation, n_generations)
            if factor != current_factor:
                optimizer.sigma = sigma0
                eval_id = next_eval_id
                next_eval_id += 1
                record = submit(pool, log, k, generation, [(eval_id, incumbent.unit, factor, None)], {eval_id: MEMBER_NONE}, TAG_REEVAL)[0]
                previous_loss = incumbent.loss
                incumbent = Incumbent(incumbent.unit, float(record["loss"]), eval_id, generation, record)
                history = [incumbent.loss]  # bests are not compared across factors: the no-progress window begins again
                current_factor = factor
                print(
                    f"restart {k} generation {generation}: resolution factor {factor:g}, sigma reset to {sigma0:g}, "
                    f"incumbent re-evaluated: loss {previous_loss:.4f} -> {incumbent.loss:.4f}",
                    flush=True,
                )
            members = optimizer.ask()
            jobs = [(next_eval_id + i, members[i], factor, None) for i in range(settings.popsize)]
            member_of = {next_eval_id + i: i for i in range(settings.popsize)}
            next_eval_id += settings.popsize
            gen_started = time.perf_counter()
            records = submit(pool, log, k, generation, jobs, member_of, "")
            losses = np.array([float(r["loss"]) for r in records])
            optimizer.tell(members, losses)
            best_member = int(np.argmin(losses))
            if losses[best_member] < incumbent.loss:
                incumbent = Incumbent(members[best_member].copy(), float(losses[best_member]), int(records[best_member]["eval_id"]), generation, records[best_member])
            history.append(incumbent.loss)
            spread = optimizer.spread
            n_failed = int(sum(1 for r in records if not r["success"]))
            trace.append(
                {
                    "gen": generation,
                    "xmean": optimizer.mean.copy(),
                    "sigma": optimizer.sigma,
                    "C": optimizer.C.copy(),
                    "ps": optimizer.ps.copy(),
                    "pc": optimizer.pc.copy(),
                    "best_loss": float(losses[best_member]),
                    "mean_loss": float(losses.mean()),
                    "n_failed": n_failed,
                    "resolution_factor": factor,
                }
            )
            save_trace(trace_path, trace)
            wall = elapsed_before + time.perf_counter() - started
            save_state(state_path, optimizer, incumbent, history, next_eval_id, factor, False, wall, termination)
            print(
                f"restart {k} generation {generation}/{n_generations}: best {losses[best_member]:.4f}, mean {losses.mean():.4f}, "
                f"incumbent {incumbent.loss:.4f} (eval {incumbent.eval_id}), sigma {optimizer.sigma:.4g}, "
                f"max spread {spread.max():.4g}, factor {factor:g}, {n_failed} failed, "
                f"{time.perf_counter() - gen_started:.0f} s",
                flush=True,
            )
            if stop.enabled and schedule.in_last_stage(generation, n_generations) and stop.no_progress(history) and stop.contracted(spread):
                termination = TERMINATION_CONVERGED
                print(
                    f"restart {k}: stopped after generation {generation}: the best loss so far fell by "
                    f"{history[-1 - stop.window] - history[-1]:.2g} (< {stop.loss_improvement:g}) over the last {stop.window} "
                    f"generations and max spread {spread.max():.4g} < {stop.spread:g}",
                    flush=True,
                )
                break
        else:
            termination = TERMINATION_GENERATIONS
    finally:
        log.close()
    wall = elapsed_before + time.perf_counter() - started
    save_state(state_path, optimizer, incumbent, history, next_eval_id, current_factor, True, wall, termination)
    rows = read_evaluations(csv_path)
    print(f"restart {k}: done ({termination}), best loss {incumbent.loss:.4f} (eval {incumbent.eval_id}), {len(rows)} evaluations, {wall / 60:.1f} min", flush=True)
    return restart_summary(k, start, problem, settings, optimizer, incumbent, rows, wall, termination, current_factor)


def restart_summary(
    k: int,
    start: Start,
    problem: FitProblem,
    settings: FitSettings,
    optimizer: CMAES,
    incumbent: Incumbent | None,
    rows: Sequence[Mapping[str, Any]],
    wall_time_s: float,
    termination: str,
    resolution_factor: float | None,
) -> dict[str, Any]:
    """The summary.json entry of a restart."""
    return {
        "restart": k,
        "start": start.record(problem.space.names),
        "sigma0": settings.sigma0s[k],
        "generations_max": settings.generations[k],
        "generations_done": optimizer.generation,
        "popsize": settings.popsize,
        "n_evaluations": len(rows),
        "n_failed": int(sum(1 for r in rows if not r["success"])),
        "wall_time_s": round(float(wall_time_s), 3),
        "termination": termination,
        "final_sigma": optimizer.sigma,
        "final_max_spread": float(optimizer.spread.max()),
        "final_resolution_factor": resolution_factor,
        "best": None if incumbent is None else best_summary(incumbent.record, problem),
    }


def dry_run(pool: WorkerPool, problem: FitProblem, starts: Sequence[Start], fit_dir: Path) -> None:
    """Evaluate every start once at full resolution (dry_run/evaluations.csv)
    and print the wall times."""
    directory = fit_dir / DRY_RUN_DIR
    directory.mkdir(parents=True, exist_ok=True)
    log = EvaluationLog(
        directory / EVALUATIONS_FILE,
        evaluation_columns(problem.space.names, problem.prefixes, problem.space.n_seeds, problem.objective.session_columns),
    )
    try:
        jobs = [(start.index, start.unit, FULL_RESOLUTION, None) for start in starts]
        started = time.perf_counter()
        records = []
        for record in pool.evaluate(jobs):
            record.update(restart=record["eval_id"], generation=0, member=MEMBER_NONE, tag=TAG_DRY_RUN)
            log.write(record)
            records.append(record)
    finally:
        log.close()
    total = time.perf_counter() - started
    print(f"dry run: {len(records)} evaluations in {total:.1f} s on {pool.n_workers} worker(s)", flush=True)
    for record in sorted(records, key=lambda r: r["eval_id"]):
        status = "ok" if record["success"] else f"FAILED ({record['error']})"
        solve = record["solve_wall_time_s"]
        print(
            f"  start {record['eval_id']} on worker {record['worker']}: {status}, loss {record['loss']:.4f}, J {record['J']:.4f}, "
            f"thresholds {record['core_threshold_star']:.2f}/{record['edema_threshold_star']:.2f}, "
            f"wall {record['wall_time_s']:.1f} s, solve {solve if solve is None else round(solve, 1)} s"
            + (" (first on its worker: includes the compilation)" if record["first_on_worker"] else ""),
            flush=True,
        )
    later = [r["wall_time_s"] for r in records if not r["first_on_worker"]]
    if later:
        print(f"  wall time per evaluation after the compilation: mean {np.mean(later):.1f} s (n = {len(later)})", flush=True)


def resolve_best(pool: WorkerPool, problem: FitProblem, fit_dir: Path, restart: int | None) -> dict[str, Any]:
    """
    Re-solve the overall best evaluation (or restart k's best) at full
    resolution in one worker, writing best/ (``save_resolve``) and
    best/objective.json (the objective recomputed next to the logged
    values); the record goes into summary.json.
    """
    summary_path = fit_dir / SUMMARY_FILE
    summary = read_json(summary_path)
    if restart is None:
        if not summary.get("best"):
            raise ValueError(f"{summary_path} has no best evaluation to resolve.")
        restart = int(summary["best"]["restart"])
    entry = next((r for r in summary["restarts"] if int(r["restart"]) == restart), None)
    if entry is None or not entry.get("best"):
        raise ValueError(f"restart {restart} has no best evaluation in {summary_path}.")
    eval_id = int(entry["best"]["eval_id"])
    rows = read_evaluations(fit_dir / f"restart_{restart}" / EVALUATIONS_FILE)
    row = next((r for r in rows if r["eval_id"] == eval_id), None)
    if row is None:
        raise ValueError(f"evaluation {eval_id} is not in restart_{restart}/{EVALUATIONS_FILE}.")
    unit = np.array([float(row[f"u_{name}"]) for name in problem.space.names])
    best_dir = fit_dir / BEST_DIR
    if best_dir.exists():
        raise FileExistsError(f"{best_dir} exists; move it away before resolving again.")
    print(f"resolve: restart {restart}, evaluation {eval_id} (logged loss {row['loss']:.4f} at factor {row['resolution_factor']:g}) at factor 1.0", flush=True)
    started = time.perf_counter()
    record = next(iter(pool.evaluate([(eval_id, unit, FULL_RESOLUTION, str(best_dir))])))
    record.update(restart=restart, generation=row.get("generation"), member=row.get("member"), tag="resolve")
    logged = best_summary(row, problem)
    resolved = best_summary(record, problem)
    objective = {
        "restart": restart,
        "eval_id": eval_id,
        "logged": logged,
        "resolved": resolved,
        "loss_difference": None if not record["success"] else float(record["loss"]) - float(row["loss"]),
        "note": (
            "resolved: the objective of the re-solve at resolution_factor 1.0 in best/; logged: the evaluation's row "
            "(at its own resolution factor); the two agree up to floating-point differences when the factor was 1.0"
        ),
        "wall_time_s": round(time.perf_counter() - started, 3),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(best_dir / OBJECTIVE_FILE, objective)
    summary["resolve"] = {
        "restart": restart,
        "eval_id": eval_id,
        "directory": str(best_dir),
        "success": record["success"],
        "error": record["error"],
        "logged_loss": row["loss"],
        "resolved_loss": record["loss"],
        "created": objective["created"],
    }
    write_json(summary_path, summary)
    status = "ok" if record["success"] else f"FAILED ({record['error']})"
    print(f"resolve: {status}, loss {record['loss']:.4f} (logged {row['loss']:.4f}), written to {best_dir}", flush=True)
    return objective


# --- the fit directory ---


def write_fit_directory(
    fit_dir: Path,
    problem: FitProblem,
    settings: FitSettings,
    starts: Sequence[Start],
    starts_record: Mapping[str, Any],
    checks: Mapping[str, Any],
    design: Mapping[str, Any],
    session_labels: Path,
    sessions: str,
    gpus: Sequence[str | None],
    jobs_per_gpu: int,
    min_start_distance: float,
) -> None:
    """spec.json, search_space.json, base_config.json and starts.json of a
    new fit directory (created here, never overwritten)."""
    fit_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(problem.space.path, fit_dir / "search_space.json")
    centre = problem.evaluation_config(np.full(problem.space.dimension, 0.5), FULL_RESOLUTION)
    centre["_design"] = (
        "the config of the unit-cube centre with the patient's volumes and its timeline: the design-time checks ran "
        "on its corner variants (no solve); see spec.json"
    )
    write_config(centre, fit_dir / "base_config.json")
    write_json(fit_dir / STARTS_FILE, {"starts": [s.record(problem.space.names) for s in starts], **starts_record})
    spec = {
        "name": fit_dir.name,
        "patient": problem.data.record(),
        "session_labels": str(session_labels),
        "sessions_requested": sessions,
        "sessions_simulated": [s.id for s in problem.sessions],
        "solver": problem.solver_record(),
        "label_conventions": FIT_LABEL_CONVENTIONS,
        "data_checks": checks,
        "protocol": problem.protocol.record(),
        "timeline": problem.timeline.record(),
        "search_space": problem.space.record(),
        "objective": problem.objective.record(),
        "parametrisation": problem.record(),
        "cmaes": settings.record(),
        "time_stepping": design["time_stepping"],
        "design_checks": {key: value for key, value in design.items() if key != "time_stepping"},
        "n_starts": len(starts),
        "min_start_distance": float(min_start_distance),
        "gpus": ["cpu" if gpu is None else gpu for gpu in gpus],
        "jobs_per_gpu": jobs_per_gpu,
        "n_workers": len(gpus) * jobs_per_gpu,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": list(sys.argv),
    }
    write_json(fit_dir / SPEC_FILE, spec)


def prepare_fit(args: argparse.Namespace, fit_dir: Path, gpus: Sequence[str | None]) -> tuple[FitProblem, FitSettings, list[Start]]:
    """
    A new fit directory (or the reloaded one on --resume): the problem,
    the settings and the starts.
    """
    n_workers = len(gpus) * int(args.jobs_per_gpu)
    schedule = ResolutionSchedule.parse(args.resolution_schedule)
    if args.resume:
        spec_path = fit_dir / SPEC_FILE
        if not spec_path.is_file():
            raise FileNotFoundError(f"--resume: {spec_path} not found.")
        spec = read_json(spec_path)
        problem = problem_from_fit_dir(fit_dir, spec)
        starts = load_starts(fit_dir / STARTS_FILE, problem)
        settings = FitSettings.from_args(args, n_workers, len(starts), problem.space.dimension)
        settings.check_against(spec["cmaes"])
        print(
            f"resuming {fit_dir}: {len(starts)} start(s), popsize {settings.popsize}, {problem.space.n_seeds} seed(s), "
            f"{problem.objective.describe_dice(problem.voxel_size_mm)}",
            flush=True,
        )
        return problem, settings, starts
    if fit_dir.exists():
        raise FileExistsError(f"{fit_dir} exists; a fit directory is never overwritten (continue it with --resume).")
    problem = build_problem(
        resolve_default(args.config, DEFAULT_CONFIGS, args.solver),
        resolve_default(args.search_space, DEFAULT_SEARCH_SPACES, args.solver),
        args.patient,
        args.patient_root,
        args.session_labels,
        args.sessions,
        args.session_weights,
        resolve_loss(args.loss, args.solver),
        parse_preop_time_range(args.preop_time_range),
        float(args.steps_per_day),
        schedule.factors,
        solver_mode=args.solver,
        objective_scope=args.objective,
        n_seeds=int(args.n_seeds),
    )
    print(f"solver: {problem.solver_class.__name__} (--solver {args.solver}); base config {problem.base.get(SOLVER_KEY)!s}", flush=True)
    checks = check_patient_data(problem.data)
    if problem.preop_only:
        print(
            f"objective scope preop: the untreated growth to the pre-op scan {problem.data.preop.id} is simulated; "
            f"the treatment factors {list(problem.space.dropped)} are not fitted",
            flush=True,
        )
    else:
        print(format_timeline(problem.timeline), flush=True)
    print(
        f"objective: loss {problem.objective.mode} (scope {problem.objective.scope}, "
        f"{problem.objective.describe_dice(problem.voxel_size_mm)}) over {list(problem.objective.session_ids)} "
        f"with weights {problem.objective.weights}; simulated sessions {[s.id for s in problem.sessions]}",
        flush=True,
    )
    print(
        f"seedable voxels: {problem.seed_map.geometry.n_voxels}, box {problem.seed_map.lo.tolist()} .. {problem.seed_map.hi.tolist()}; "
        f"{problem.space.n_seeds} seed(s), box factors {problem.space.seed_bbox_names}; "
        f"preop_time clamp {list(problem.preop_time_range)} days; horizon offset {problem.horizon_offset} days",
        flush=True,
    )
    design = run_design_checks(problem, schedule.factors)
    raised = {float(f): entry["n_steps_resolved"] for f, entry in design["time_stepping"].items() if entry["raised"]}
    if raised:
        print(f"WARNING: the solver's stability estimate raises n_steps at the corner: {raised}; using the raised counts.", flush=True)
        problem = replace(problem, n_steps={**problem.n_steps, **raised})
    for factor_text, entry in design["time_stepping"].items():
        lo, hi = problem.dt_range(float(factor_text))
        print(
            f"resolution factor {factor_text}: n_steps {problem.n_steps[float(factor_text)]} (solver resolves "
            f"{entry['n_steps_resolved']} at the corner D {entry['corner']['white_matter_diffusivity']:.3g}, "
            f"T {entry['corner']['stopping_time']:.0f}), dt in [{lo:.4g}, {hi:.4g}] day, low-resolution grid {entry['lowres_grid_shape']}",
            flush=True,
        )
    sweep_dir = None if args.no_sweep_init else Path(args.init_from_sweep)
    starts, starts_record = resolve_starts(problem, sweep_dir, int(args.top), args.init_values, float(args.min_start_distance))
    print(format_starts(starts, problem), flush=True)
    settings = FitSettings.from_args(args, n_workers, len(starts), problem.space.dimension)
    write_fit_directory(
        fit_dir, problem, settings, starts, starts_record, checks, design, Path(args.session_labels).resolve(),
        args.sessions, gpus, int(args.jobs_per_gpu), float(args.min_start_distance),
    )
    print(f"fit directory: {fit_dir}; popsize {settings.popsize} on {n_workers} worker(s)", flush=True)
    return problem, settings, starts


def run_fit(args: argparse.Namespace) -> int:
    """The fit subcommand (the module docstring)."""
    fit_dir = Path(args.output_dir).resolve() / args.name
    gpus = parse_gpus(args.gpus)
    problem, settings, starts = prepare_fit(args, fit_dir, gpus)
    started = time.perf_counter()
    pool = WorkerPool(problem, gpus, int(args.jobs_per_gpu), fit_dir / CACHE_DIR, bool(args.allow_cpu_fallback))
    try:
        pool.wait_ready()
        if args.dry_run:
            dry_run(pool, problem, starts, fit_dir)
            return 0
        restarts: list[dict[str, Any]] = []
        for k, start in enumerate(starts):
            restarts.append(run_restart(k, start, problem, settings, pool, fit_dir, bool(args.resume)))
            write_summary(fit_dir, problem, settings, restarts, pool.record(), time.perf_counter() - started, False)
        summary = write_summary(fit_dir, problem, settings, restarts, pool.record(), time.perf_counter() - started, True)
        best = summary["best"]
        print(
            f"fit done: {summary['n_evaluations']} evaluations in {summary['wall_time_s'] / 60:.1f} min; best restart "
            f"{best['restart']}, evaluation {best['eval_id']}, loss {best['loss']:.4f}" if best else "fit done: no successful evaluation",
            flush=True,
        )
        if not args.no_resolve and best:
            resolve_best(pool, problem, fit_dir, None)
    finally:
        pool.close()
    return 0


def run_resolve(args: argparse.Namespace) -> int:
    """The resolve subcommand: one worker on --gpu re-solves the best."""
    fit_dir = Path(args.fit_dir).resolve()
    spec = read_json(fit_dir / SPEC_FILE)
    problem = problem_from_fit_dir(fit_dir, spec)
    pool = WorkerPool(problem, [args.gpu], 1, fit_dir / CACHE_DIR, bool(args.allow_cpu_fallback))
    try:
        pool.wait_ready()
        resolve_best(pool, problem, fit_dir, None if args.restart is None else int(args.restart))
    finally:
        pool.close()
    return 0


def run_starts(args: argparse.Namespace) -> int:
    """The starts subcommand: the resolved starts, printed (no GPU)."""
    problem = build_problem(
        resolve_default(args.config, DEFAULT_CONFIGS, args.solver),
        resolve_default(args.search_space, DEFAULT_SEARCH_SPACES, args.solver),
        args.patient,
        args.patient_root,
        args.session_labels,
        args.sessions,
        args.session_weights,
        resolve_loss(args.loss, args.solver),
        parse_preop_time_range(args.preop_time_range),
        float(args.steps_per_day),
        [FULL_RESOLUTION],
        solver_mode=args.solver,
        objective_scope=args.objective,
        n_seeds=int(args.n_seeds),
    )
    sweep_dir = None if args.no_sweep_init else Path(args.init_from_sweep)
    starts, record = resolve_starts(problem, sweep_dir, int(args.top), args.init_values, float(args.min_start_distance))
    if record.get("sweep") and not record["sweep"].get("missing"):
        ranking = record["sweep"]
        print(
            f"sweep {ranking['sweep_dir']}: {ranking['n_successful_rows']}/{ranking['n_qoi_rows']} successful rows, "
            f"{ranking['n_ranked_runs']} ranked runs (adjuvant cycle {ranking['sweep_adjuvant_cycle_days']} days in the sweep, "
            f"{ranking['fit_adjuvant_cycle_days']} in the fit)",
            flush=True,
        )
    print(format_starts(starts, problem), flush=True)
    return 0


# --- command line ---


def resolve_default(given: str | None, defaults: Mapping[str, Path], solver_mode: str) -> Path:
    """A path argument: the given one, or the solver mode's default."""
    return Path(given) if given else defaults[solver_mode]


def resolve_loss(given: str | None, solver_mode: str) -> str:
    """--loss: the given one, or the solver mode's default (DEFAULT_LOSSES)."""
    return given if given else DEFAULT_LOSSES[solver_mode]


def _add_problem_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--solver", choices=list(SOLVER_MODES), default=DEFAULT_SOLVER_MODE,
        help=f"the forward model: standard = {SOLVER_MODES['standard'].__name__}, twospecies = {SOLVER_MODES['twospecies'].__name__} (default {DEFAULT_SOLVER_MODE})",
    )
    parser.add_argument(
        "--search-space", default=None,
        help="search-space JSON (default per --solver: " + ", ".join(f"{m} {p.name}" for m, p in DEFAULT_SEARCH_SPACES.items()) + ")",
    )
    parser.add_argument(
        "--config", default=None,
        help="base config JSON (default per --solver: " + ", ".join(f"{m} {p.name}" for m, p in DEFAULT_CONFIGS.items()) + ")",
    )
    parser.add_argument("--patient", default=DEFAULT_PATIENT, help="subject id")
    parser.add_argument("--patient-root", default=str(DEFAULT_PATIENT_ROOT), help="processed data root")
    parser.add_argument("--session-labels", default=str(DEFAULT_SESSION_LABELS), help="session labels tsv")
    parser.add_argument(
        "--sessions", default=DEFAULT_SESSIONS,
        help=(
            f"the objective's sessions: a range '01-08' or a list 'ses-01,ses-03'; the later ones must hold the post-op session "
            f"(default {DEFAULT_SESSIONS}); with --objective preop they only assemble the patient data, the pre-op session alone is scored"
        ),
    )
    parser.add_argument("--session-weights", default="", help="weights 'ses-01=1,ses-02=1,...' (default 1 per later session, PREOP_SESSION_WEIGHT = 2 for the pre-op one)")
    parser.add_argument(
        "--loss", choices=LOSS_MODES, default=None,
        help="the profiled objective (default per --solver: " + ", ".join(f"{m} {l}" for m, l in DEFAULT_LOSSES.items()) + ")",
    )
    parser.add_argument(
        "--objective", choices=list(OBJECTIVE_SCOPES), default=DEFAULT_OBJECTIVE_SCOPE,
        help=(
            "the objective's scope: full = the pre-op and the later sessions under the treated forward run, preop = the pre-op "
            f"session alone under the untreated growth to the pre-op scan, rt_alpha and chemo_kill_rate not fitted (default {DEFAULT_OBJECTIVE_SCOPE})"
        ),
    )
    parser.add_argument(
        "--n-seeds", type=int, default=DEFAULT_N_SEEDS,
        help=(
            "the number of seeds, any n >= 1: the search space's seed_bbox_x/y/z are expanded into one block per seed "
            "(seed_bbox_x_<k>, ...), the width and the peak are shared, the seeds are ordered along x; 1 is the single-seed "
            f"fit (default {DEFAULT_N_SEEDS})"
        ),
    )
    parser.add_argument("--preop-time-range", default=DEFAULT_PREOP_TIME_RANGE, help=f"clamp of preop_time in days 'lo,hi' (default {DEFAULT_PREOP_TIME_RANGE})")
    parser.add_argument("--steps-per-day", type=float, default=DEFAULT_STEPS_PER_DAY, help=f"the fixed n_steps is ceil(steps_per_day (preop_time_max + horizon)) (default {DEFAULT_STEPS_PER_DAY:g})")


def _add_start_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--init-from-sweep", default=str(DEFAULT_SWEEP_DIR), help="a patient_sensitivity_analysis.py sweep directory")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP, help=f"starts taken from the sweep (default {DEFAULT_TOP})")
    parser.add_argument(
        "--min-start-distance", type=float, default=DEFAULT_MIN_START_DISTANCE,
        help=f"a sweep run closer than this (Euclidean, unit cube) to a start already taken is skipped (default {DEFAULT_MIN_START_DISTANCE})",
    )
    parser.add_argument("--no-sweep-init", action="store_true", help="no sweep starts")
    parser.add_argument("--init-values", default="", help="one manual start 'name=value,...' in physical units, every factor named")


def _add_fit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="parent of the fit directory")
    parser.add_argument("--name", required=True, help="fit directory name")
    parser.add_argument("--gpus", default=DEFAULT_FIT_GPUS, help=f"comma-separated CUDA device ids, one worker each; '' = one CPU worker (default {DEFAULT_FIT_GPUS})")
    parser.add_argument("--allow-cpu-fallback", action="store_true", help="a GPU worker on another backend is a warning, not an error")
    parser.add_argument("--jobs-per-gpu", type=int, default=DEFAULT_JOBS_PER_GPU, help=f"workers per device (default {DEFAULT_JOBS_PER_GPU})")
    parser.add_argument("--popsize", default=DEFAULT_POPSIZE, help=f"'auto' = {POPSIZE_PER_WORKER} x workers, 'gift' = 4 + floor(3 ln N), or an integer (default {DEFAULT_POPSIZE})")
    parser.add_argument("--sigma0", default=DEFAULT_SIGMA0, help=f"initial step size, one value or one per start (default {DEFAULT_SIGMA0})")
    parser.add_argument(
        "--generations", default=DEFAULT_GENERATIONS,
        help=f"the maximum generations per restart, one value or one per start; the stop rule usually ends a restart earlier (default {DEFAULT_GENERATIONS})",
    )
    parser.add_argument(
        "--stop-window", type=int, default=DEFAULT_STOP_WINDOW,
        help=(
            "stop rule: a restart ends when the best loss so far fell by less than --stop-loss-improvement over this many "
            f"generations AND the search has contracted (--stop-spread); 0 = no automatic stop, every restart runs --generations (default {DEFAULT_STOP_WINDOW})"
        ),
    )
    parser.add_argument(
        "--stop-loss-improvement", type=float, default=DEFAULT_STOP_LOSS_IMPROVEMENT,
        help=f"stop rule, no progress: the fall of the best loss so far over the window below which the loss counts as stalled (default {DEFAULT_STOP_LOSS_IMPROVEMENT:g})",
    )
    parser.add_argument(
        "--stop-spread", type=float, default=DEFAULT_STOP_SPREAD,
        help=f"stop rule, contracted: the largest per-factor standard deviation sigma sqrt(C_ii) is below this, in unit-cube coordinates (default {DEFAULT_STOP_SPREAD:g})",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"random seed (default {DEFAULT_SEED})")
    parser.add_argument("--resolution-schedule", default=DEFAULT_RESOLUTION_SCHEDULE, help=f"'fraction:factor,...' by generation fraction (default {DEFAULT_RESOLUTION_SCHEDULE})")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted fit from its checkpoints")
    parser.add_argument("--dry-run", action="store_true", help="evaluate the starts once and exit")
    parser.add_argument("--no-resolve", action="store_true", help="do not re-solve the best at the end")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    starts = commands.add_parser("starts", help="print the resolved starts (no GPU)")
    _add_problem_args(starts)
    _add_start_args(starts)
    fit = commands.add_parser("fit", help="design-time checks, starts, restarts, summary, resolve")
    _add_problem_args(fit)
    _add_start_args(fit)
    _add_fit_args(fit)
    resolve = commands.add_parser("resolve", help="re-solve the best evaluation of a fit directory into best/")
    resolve.add_argument("--fit-dir", required=True, help="the fit directory")
    resolve.add_argument("--restart", type=int, default=None, help="resolve this restart's best instead of the overall best")
    resolve.add_argument("--gpu", required=True, help="the CUDA device id of the worker")
    resolve.add_argument("--allow-cpu-fallback", action="store_true", help="a GPU worker on another backend is a warning, not an error")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    faulthandler.register(signal.SIGUSR1, all_threads=False)
    args = build_parser().parse_args(argv)
    if args.command == "starts":
        return run_starts(args)
    if args.command == "fit":
        return run_fit(args)
    return run_resolve(args)


if __name__ == "__main__":
    sys.exit(main())
