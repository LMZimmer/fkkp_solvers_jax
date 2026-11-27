#!/usr/bin/env python
"""Variance-based (Sobol') sensitivity analysis of the Stupp-protocol forward
model, fisher_kpp_jax.StuppFKPPSolver, on atlas tissue maps.

A Saltelli design over the factors of a search-space file is run through
the solver (one process per run, one run directory each), quantities of
interest (QoIs) are read off the saved cell densities afterwards (the
final field and three snapshots: at resection and at two points of the
concomitant chemoradiotherapy), and SALib's Sobol' estimators give the
first-order (S1) and total-order (ST) indices of every QoI with
bootstrap confidence intervals.

Every run is two solves. The resection cavity and the radiotherapy dose
map are not inputs but follow from the tumor the run has grown by the
time of surgery. A growth stage (fisher_kpp_jax.FKPPSolver with the same
dynamics, seed, grid and time step, stopping_time = resection_time) gives
the cell density at resection_time; the cavity is the region where that
density is at or above --cavity-threshold (0.6) and the dose map is the
cavity grown by --rt-margin-mm (15 mm, Euclidean distance between voxel
centres in mm) carrying --rt-dose-per-fraction (2 Gy) times the number
of rt_times, 60 Gy for the 30 fractions of the base schedule, as the
solver's TOTAL dose. The treated stage (StuppFKPPSolver) then runs the
whole horizon from the same seed with those two maps. No treatment fires
before resection (chemo_times and rt_times are shifted with
resection_time, see below), and the treated stage is stepped on the
growth stage's grid of times: the growth stage resolves its step dt
(the base config's steps_per_day / dt, or the solver's stability
estimate, whose fixed 100-step term makes the estimate depend on the
horizon) and n_growth steps; the treated stage then gets n_steps =
n_growth + ceil(time_after_resection / dt) with the horizon rounded up
to a multiple of dt (time_after_resection grows by less than one step),
so its dt equals the growth stage's to floating-point precision and its
step n_growth ends exactly where the growth stage ended. Its config
states resection_time as the midpoint of that step, (n_growth - 1/2) dt,
so that the solver's t1 >= resection_time test fires at step n_growth
whatever the rounding of the state dtype; the sampled resection_time
(the one the schedule was shifted with) is kept in treatment.json. The
two step functions differ only by the treatment terms, so the treated
stage passes through the growth stage's final state up to floating-point
rounding before it resects it. Both maps are written into the run
directory as NIfTIs and the treated stage's config.json references them,
so StuppFKPPSolver(read_config(...)) reproduces the run. A run whose
density has not reached the threshold by resection_time gets an all-False
cavity and a zero dose map (nothing visible to resect or irradiate; the
run continues with chemotherapy only) and is counted in qoi_summary.json
as n_runs_empty_cavity. The growth stage's final density, the field the
cavity is thresholded from, is kept as pre_resection_cell_density.nii.gz
(--keep-pre-resection-field, default on) and gets its own QoIs.

Snapshots during treatment. The treated stage records its state on the
Sunday closing the third and the sixth week of the concomitant
chemoradiotherapy, the days with a TMZ dose but no fraction: with the
first fraction on a Monday rt_start, the Sundays rt_start + 20
(mid_crt) and rt_start + 41 (end_crt, the last concomitant dose), i.e.
resection_time + 34 and + 55 days for the base schedule's fractions 14
days after surgery. The design step derives rt_start as the first
rt_time of the base schedule, checks that the fractions are exactly the
30 of a five-on / two-off weekly pattern from that day (CRT_WEEKS,
FRACTIONS_PER_WEEK) and that each Sunday has a chemotherapy session and
no fraction (crt_snapshot_offsets; it refuses the design otherwise),
and records the two offsets after resection_time in spec.json
(snapshots); every run shifts them with its sampled resection_time as it
shifts the schedule. The snapshot is the state at the end of that day,
after its dose and before Monday's fraction: run_one requests, for the
moment t_end = resection_time + offset + 1 at which the next day (and
its fraction, which the solver fires in the step (t0, t1] containing
it) begins, the last step end at least half a step before it,
m dt = floor(t_end / dt - 1/2) dt (snapshot_days; 1-3 h before midnight
at 12 steps/day, needing dt <= 1/2 day), which the solver's
snapshot_times mechanism records exactly; both bounds are half a step
away from any step end, so the state dtype's rounding of the step ends
cannot move the fraction before the snapshot nor the session after it.
The frames are saved as mid_crt_cell_density.nii.gz and
end_crt_cell_density.nii.gz next to the pre-resection field (float32,
the final field's affine, rounded for storage), the requested and the
recorded days go into treatment.json and the treated stage's config.json
holds the requested days as snapshot_times, so a re-solve of the saved
config reproduces the frames. Each snapshot gets the full QoI set under
its prefix (mid_crt_, end_crt_), analysed alongside the pre_ and the
final QoIs. Growth-only runs have no treated stage and no snapshots.

Growth-only mode (--growth-only on design, run and all; recorded in
spec.json as growth_only, which a run pass follows): the growth stage is
the run. run_one saves it into the run directory itself (config.json is
the FKPPSolver config, final_cell_density.nii.gz the density at
resection_time, pre_resection_cell_density.nii.gz a symlink to it, no
maps, no growth/, no treatment.json, no mid_crt / end_crt snapshots),
so the final and the pre_ QoIs coincide and the mid_crt_ / end_crt_
QoIs are absent. The horizon is resection_time (a factor or a fixed
value). No treatment parameter other than resection_time may be a factor
or a derived parameter of such a design, since none reaches the
response; the treatment settings and the chemotherapy budget are still
recorded. It is meant for a cheaper identifiability sweep over the
growth factors (with --second-order).

Search-space file (JSON, --search-space; default
fisher_kpp_jax/search_spaces/atlas_SA_v2_search_space.json). It reads like
a config: "solver" names FKPPSolver (resolved through the solver registry
and checked against the class the script uses, so a file that names it
StuppFKPPSolver, the class's former name, still loads), keys starting
with '_' are comments and are dropped, every other key is either
  - a StuppFKPPSolver parameter other than the derived resection_cavity
    and rt_dose, given as
      - a plain JSON value: a fixed override written into every run config, or
      - {"min": a, "max": b, "scale": "linear" | "log"}: a factor, sampled on
        the unit cube (u in [0, 1)) and transformed to a + u (b - a) for
        "linear" or 10 ** (log10 a + u (log10 b - log10 a)) for "log"; or
  - a derived factor group: a key that is not a parameter (e.g. "growth",
    "seed") whose value has "derives": [<solver parameters>] and one
    {"min", "max", "scale"} sub-entry per sampled factor of the
    derivation registered for those parameters (DERIVATIONS, keyed by
    the "derives" tuple; where several factor sets are registered for
    the same parameters, the group is matched to the one whose factors
    it samples, find_derivation; the sub-entries must be exactly those
    factors, in order, and a group's factor names are not solver
    parameters). The
    design, design.csv, spec.json and the Sobol' analysis use the sampled
    factors, which take the group's position in the factor order; the run
    configs receive the derived parameters. A solver parameter appears at
    most once, as a factor, an override or a derived parameter. A
    derivation may take another group's sampled factors as inputs
    (Derivation.requires): the groups are then evaluated in dependency
    order whatever their order in the file (group_evaluation_order), and
    a search space holding the dependent group without the group that
    samples the required factor is refused with a message naming it; a
    derivation may also take another group's factors only when the
    search space samples them (Derivation.optional). A
    derivation may also return extra per-row quantities
    (Derivation.extras) that go into design.csv next to the derived
    parameters but not into the run configs. Every group's checks run at
    design time against the resolved parameters of the growth stage
    (base config, overrides, defaults) and the required factors' ranges,
    and their record (the formula, the parameters the derivation depends
    on, the implied ranges) goes into spec.json under derived_groups. A
    further group is one more DERIVATIONS entry (a further factor set for
    the same parameters one more alternative of that entry); the design
    code does not name any group.
Three derivations are registered, and each shipped search space uses two:
  - "growth" derives white_matter_diffusivity and rho from the front
    speed front_speed_mm_per_day = v and the front width front_width_mm =
    lambda of the Fisher-KPP travelling wave (v = 2 sqrt(D rho),
    lambda = sqrt(D / rho)): D = v lambda / 2 and rho = v / (2 lambda)
    (growth_parameters). The design step checks that the implied ranges
    at the corners of the (v, lambda) rectangle stay within RHO_BOUNDS
    (0.001-0.2 /day) and DIFFUSIVITY_BOUNDS (0.01-2 mm^2/day), the outer
    bounds of the 2026-09-08 search space, and prints them. Sampling
    (v, lambda) instead of a (D, rho) rectangle keeps every run at a
    physiological expansion rate (the shipped 0.25 mm/day bound is above
    the fastest reported radial expansion, about 0.2 mm/day), which the
    corners of the old rectangle (v up to 1.3 mm/day) were not.
  - "seed" derives gaussian_seed_mass and gaussian_seed_diffusion_time
    from the peak density seed_peak_density and the width relative to
    the front width, seed_relative_width = s = sigma / lambda, taking
    the row's front_width_mm of the growth group (which the search space
    must therefore hold; the growth group is evaluated first): see Seed
    below. Its extras are seed_sigma_mm = s lambda and
    seed_enhancing_radius_mm = sigma sqrt(2 ln(c_peak / 0.6)), the
    radius of the seed's region at or above the 0.6 enhancing threshold
    (0 for a peak below it). This is the seed group of
    stupp_fkpp_search_space.json (deleted 2026-09-29).
  - the same "seed" parameters from seed_peak_density and the width in
    mm itself, seed_sigma_mm (a group whose sub-entries are these two
    factors; fisher_kpp_jax/search_spaces/stupp_fkpp_sigma_search_space.json
    (deleted 2026-09-29), 2026-09-13): sampling sigma in mm instead of s decouples the seed
    size from the front width, so that the seed-size and the front-width
    sensitivities are separately attributable (with sigma = s lambda the
    seed size carries lambda, and part of its effect lands on
    front_width_mm). The derivation does not take the growth group, but
    the design step checks the coupling the relative width enforced:
    with a growth group present, a seed_sigma_mm min below
    SEED_MIN_RELATIVE_WIDTH (2) times front_width_mm's max lets
    s = sigma / lambda fall below 2 for some rows (seeds narrower than
    about twice the front width are flattened by diffusion before the
    front forms and leave empty resection cavities; the three empty
    cavities of the 2026-09-12 sweep sat at s = 2.04-2.09), and the
    design step then warns with a message naming both numbers (since
    2026-09-15; it refused the space before) and counts the empty
    cavities in qoi_summary.json. Its extras
    are seed_enhancing_radius_mm and the diagnostic s = seed_sigma_mm /
    front_width_mm (NaN without a growth group); spec.json records the
    implied range of s, [sigma_min / lambda_max, sigma_max / lambda_min],
    and the printed design summary reports it.
Everything not listed comes from the base config (--config, default
fisher_kpp_jax/configs/FKPPSolver_stupp.json, the treated config of the
isotropic model; read with
fisher_kpp_jax.read_config so every run config carries absolute volume
paths), except the tissue maps: --white-matter-pbmap and
--gray-matter-pbmap (default the BraTS MNI152 atlas maps of PredictGBM,
DEFAULT_TISSUE_MAPS) replace the base config's white_matter_pbmap and
gray_matter_pbmap; an empty string keeps the base config's entry. The
base config's resection_cavity and rt_dose must be null, since they are
derived per run, and its snapshot_times is set by the run (above).

Horizon and schedule. The shipped search space fixes time_after_resection
at 120 days (a plain override): the run ends 7 days after the last dose
of the second adjuvant TMZ cycle (days 109-113 after resection), the
last point the treated stage is compared at, instead of the base
config's 260 days after the six cycles. The base config keeps the full
schedule; the design step truncates it to the horizon (truncate_schedule:
the chemotherapy sessions, with their doses, and the fractions later
than resection_time + time_after_resection are dropped, so no dose is
ever scheduled after the end of a run) and records the kept and dropped
sessions and the kept total dose in spec.json (schedule); every run
config holds the truncated schedule shifted by resection_time - base
resection_time, so the treatment block keeps its offset after surgery.
For the shipped base config 52 of the 72 sessions remain (4 900 of
8 900 mg/m^2) and all 30 fractions.

Time step. The base config (with the overrides) must set one of n_steps,
dt and steps_per_day (the design step refuses a config with all three
null; spec.json records the setting as time_step): with all three null
every run falls back to the solver's stability estimate,
max(8 D T / dx^2 + 100, 1.1 rho T) steps over the horizon T, whose step
grows with T and exceeds one day for slow tumors (14 % of the
2026-09-07 sweep). The shipped base config sets steps_per_day 12
(dt = 1/12 day). The setting is copied into every run config; the growth
stage resolves it (n_growth = ceil(resection_time steps_per_day),
dt = resection_time / n_growth, or the stability estimate's (n, dt) where
that is stricter, with the solver's warning), the treated stage inherits
its dt through align_treated_config (below) and its step count is at
least its own estimate whenever the growth stage's is (both estimates
are the same formula in their horizon). run_status.csv and qoi.csv carry
the resolved growth_dt, growth_n_steps and treated_dt of every run.

Seed. The solver's seed is a clipped Gaussian, zero outside the
solver's flux-valid tissue mask (since 2026-10-28; before, the tails
outside the tissue grew in place),
c0(r) = m / (4 pi tau)^(3/2) exp(-r^2 / (4 tau)) with r the distance from
the seed voxel's centre in mm (voxel offsets times the grid spacing;
gaussian_seed_scale, which would divide r, is fixed at 1 by the shipped
search space), values at or below gaussian_seed_floor zeroed, values
above 1 clipped: tau (gaussian_seed_diffusion_time) is in mm^2 and the
profile's standard deviation is sigma = sqrt(2 tau). Sampling m and tau
independently puts most of a design on seeds the floor erases entirely
(peak m / (4 pi tau)^(3/2) at or below the floor; 35 % of the 2026-09-07
sweep) or the clip flattens, so the shipped search space samples the
seed through the derived group "seed" on the admissible band: the peak
density seed_peak_density = c_peak in (gaussian_seed_floor, 1] (0.6-1,
so that every seed has an enhancing core) and the relative width
seed_relative_width = s = sigma / lambda (2-4, log-uniform) with lambda
the row's front width of the growth group, derived (seed_group_parameters)
as sigma = s lambda, tau = sigma^2 / 2 and m = c_peak (4 pi tau)^(3/2).
A seed wider than the front it develops into keeps the initial transient
short; with lambda in 1-5 mm the width is 2-20 mm (a 28 mm seed with
peak 1 would hold 350 cm^3 at day 0, which is why the front width is
capped at 5 mm rather than 7). The design step checks
min(seed_peak_density) > gaussian_seed_floor and max(seed_peak_density)
<= 1 against the resolved floor, that gaussian_seed_scale is 1 and that
the growth group is present, and records the implied ranges of sigma,
the enhancing radius, tau and m in spec.json.

Seed reinterpretation. The three gaussian_seed_{x,y,z}_fraction entries
must be linear factors within [0, 1], but their sampled value u is NOT the
fraction of the image axis the solver takes. The seed may lie in any
seedable voxel, the voxels with wm + gm >= min_tissue_fraction (the
solver's flux threshold as resolved from the base config, so a seed never
lands in a voxel whose faces are flux-masked), and u is mapped onto them
axis by axis in nested ranges: u_x picks a slab i uniformly over the
range of slabs holding seedable voxels, u_y a row j uniformly over the
range of seedable rows of that slab, u_z a voxel k uniformly over the
range of seedable voxels of that column, each index snapped to the
nearest seedable one when the slab, row or voxel picked is not seedable
(a hole such as a ventricle). The voxel's fractions (v + 0.5) / n go into
the config, so the Sobol' indices of the three seed factors are those of
the seed position across the tissue, u_y and u_z being positions
relative to the extent of the tissue at the chosen x and (x, y).
design.csv records u, the fractions and the voxel; spec.json the box of
the seedable voxels, their count and the tissue threshold.

The design step also reports the chemotherapy budget of the search space:
the model's total log kill over the schedule is
L = chemo_kill_rate * D_tot / chemo_decay_rate with D_tot the sum of the
chemo_doses within the horizon (after the search space's overrides and
the truncation), so the factor ranges imply [L_min, L_max] = [kill_min
D_tot / decay_max, kill_max D_tot / decay_min] (a fixed value stands in
for a range where one of the two is not a factor: the shipped search
space fixes chemo_decay_rate at 9.24 /day, temozolomide's 1.8 h plasma
half-life, since the drug clears between daily doses and only the ratio
chemo_kill_rate / chemo_decay_rate reaches the response). spec.json
holds chemo_total_dose and chemo_log_kill_range; nothing is enforced.

Design (SALib.sample.sobol: Saltelli scheme on a scrambled Sobol'
sequence). k factors, N = 2 ** log2_n base points, N (k + 2) runs
(N (2k + 2) with --second-order). SALib's row order, on which the analysis
depends and which tests/test_sensitivity_analysis.py verifies against the
installed version: N blocks of k + 2 rows; in block j, position 0 is A_j,
positions 1..k are A_B^(i) (column i of A_j replaced from B_j) in factor
order and position k + 1 is B_j (with --second-order, positions
k + 1..2k are B_A^(i) and B_j comes last). Run names are
r{row:04d}_{A | B | AB-<factor> | BA-<factor>}, row being the block j.

Output layout (--output-dir, default DEFAULT_OUTPUT_DIR
/mnt/Drive4/lucas/stupp_sensitivity_analysis_atlas; --name required):
  <output-dir>/<name>/
    search_space.json    copy of the search-space file used
    base_config.json     the base config as read (absolute volume paths,
                         the tissue maps as replaced)
    spec.json            search space, base config path, seed, N, k, factor
                         order, the derived groups (derives, factors,
                         requires, optional, extras, formula, the
                         parameters the derivation depends on, the implied
                         ranges),
                         derived_keys and extra_keys, the schedule within
                         the horizon, the snapshot offsets, the time
                         step, growth_only, SALib version, seed box,
                         seedable voxel count, the treatment derivation
                         settings
    design.csv           one line per run: run_name, index (position in the
                         SALib array), row (block), matrix (A, B, AB:<factor>),
                         u_<factor> and <factor> (the transformed value; seed
                         factors: the projected fractions) for every factor,
                         the derived solver parameters of the groups
                         (white_matter_diffusivity, rho, gaussian_seed_mass,
                         gaussian_seed_diffusion_time), their extras
                         (seed_sigma_mm and seed_enhancing_radius_mm; with
                         the width sampled in mm, seed_enhancing_radius_mm
                         and s), seed_voxel_i/j/k
    configs/<run>.json   the run configs (resection_cavity and rt_dose null,
                         the schedule truncated and shifted)
    logs/<run>.log       stdout/stderr of the runs
    runs/<run>/          the treated stage's Result.save output without the
                         initial state (config.json with the derived maps'
                         paths, the aligned time stepping and the snapshot
                         days, result.json, final_cell_density.nii.gz),
                         the growth stage's final density
                         pre_resection_cell_density.nii.gz (float32, the
                         same affine; omitted with
                         --no-keep-pre-resection-field), the treated
                         stage's snapshots mid_crt_cell_density.nii.gz and
                         end_crt_cell_density.nii.gz, all fields rounded
                         for storage (round_field), the derived maps
                         resection_cavity.nii.gz (uint8, label 1) and
                         rt_dose.nii.gz (Gy, total) with their record
                         treatment.json (settings, voxel counts, volumes,
                         the time stepping of both stages, the snapshot
                         days), and growth/ with the growth stage's
                         config.json and result.json only. The seed is not
                         kept (its voxel is in design.csv and the saved
                         configs reproduce it). Growth-only mode:
                         config.json (FKPPSolver), result.json,
                         final_cell_density.nii.gz and the pre_resection
                         symlink only.
    run_status.csv       appended as runs finish: run_name, success,
                         exit_code, wall_time_s (the subprocess), error,
                         final_time, n_steps, growth_dt, growth_n_steps,
                         treated_dt
    qoi.csv              one line per run: run_name, index, row, matrix,
                         success, the QoIs of the final field, the same
                         QoIs of the pre-resection field prefixed pre_ and
                         of the two snapshots prefixed mid_crt_ and
                         end_crt_, final_time, n_steps, wall_time_s (the
                         treated stage's solve), growth_dt, growth_n_steps,
                         treated_dt, cavity_volume_mm3, dose_volume_mm3
    qoi_summary.json     run counts (successes, empty compartments, NaNs,
                         extinct runs, empty cavities, runs without a
                         pre-resection field or without a snapshot
                         field), the mean wall time of a run-one subprocess
                         (run_status.csv) and per analysed QoI the
                         run/block accounting of the Sobol' analysis
    sobol.csv            one line per (qoi, factor): S1, S1_conf, ST, ST_conf,
                         S1_half, ST_half, n_blocks_used
    sobol_summary.json   N, k, factor order, SALib version and per QoI the
                         dropped blocks, the sum of S1, the ranking by ST and
                         the factors whose ST is not distinguishable from zero
    figures/             heatmaps of ST and S1 (factors x QoIs), per-QoI bar
                         charts of S1 and ST with confidence whiskers, per-QoI
                         scatter grids over the A and B rows (PNG + PDF)

QoIs, computed from runs/<run>/final_cell_density.nii.gz with c_v the
final density, dV the voxel volume in mm^3 (NIfTI zooms), x_v the voxel
centres in mm (index times zooms), x_seed the projected seed voxel in mm,
Omega_tau = {v: c_v >= tau} (tau_core = 0.6, tau_edema = 0.3) and
M = dV sum_v c_v:
  mass, log10_mass             M and log10 max(M, 1e-3 dV): clamped at the
                               mass floor of the mass-weighted QoIs, so an
                               extinct run stays in the analysis censored
                               at the floor instead of dropping its block
  V_core, V_edema              dV |Omega_tau| in mm^3
  log10_V_core, log10_V_edema  log10(V + dV)
  r95_core, r95_edema          95th percentile of |x_v - x_seed| over
                               Omega_tau; 0 when Omega_tau is empty (the
                               treatment eliminated that compartment, a
                               valid outcome, not a failure)
  centroid_drift               |xbar - x_seed|, xbar the mass centroid
  centroid_x_mm, centroid_y_mm, centroid_z_mm
                               the components of xbar, absolute in mm
                               along the grid axes (index times zooms, the
                               frame of every other QoI; the atlas affine
                               is a translation and axis signs of it,
                               which leave Sobol' indices unchanged): the
                               tumor's position, whose indices are meant
                               to carry the seed-position factors
  R_g                          sqrt(sum_v c_v |x_v - xbar|^2 / sum_v c_v)
  anisotropy, log10_anisotropy lambda_max / lambda_min of the mass-weighted
                               covariance of the voxel centres
  wm_fraction                  sum_v c_v p_v / sum_v c_v with p the base
                               config's white-matter probability map
  n_core, n_edema              |Omega_tau| (voxel counts)
  voxel_volume                 dV (mm^3)
The seven mass-weighted QoIs (centroid_drift, the three centroid
components, R_g, anisotropy, wm_fraction) are NaN when M < 1e-3 dV (no
mass left to locate); qoi_summary.json counts the runs at or below that
floor (n_runs_extinct). The same QoIs are computed on the snapshot
fields (same thresholds, seed voxel and white-matter map) and stored
under their prefixes (SNAPSHOT_PREFIXES): pre_ for
runs/<run>/pre_resection_cell_density.nii.gz, mid_crt_ and end_crt_ for
the treated stage's snapshots; a successful run without one of those
files (an older sweep, --no-keep-pre-resection-field, growth-only mode)
has that prefix's columns all NaN and is counted as
n_runs_without_pre_resection_field / n_runs_without_mid_crt_field /
n_runs_without_end_crt_field, not failed. final_time, n_steps and
wall_time_s are carried over from result.json, growth_dt and
growth_n_steps from growth/result.json (result.json itself in growth-only
mode), treated_dt from result.json, cavity_volume_mm3 and
dose_volume_mm3 (the derived maps, not analysed) from treatment.json.

Run/block accounting. qoi_summary.json (per_qoi) and sobol_summary.json
(qois) carry, per analysed QoI, the same fields computed by one function
(``response_accounting``): n_runs_total, n_runs_failed (no successful
result), n_runs_nan (successful but non-finite), n_blocks_total,
n_blocks_dropped, n_blocks_used and dropped_blocks. Counts prefixed
n_runs_ are runs, counts prefixed n_blocks_ are Saltelli blocks of
block_size runs; a block is dropped from a QoI's analysis when any of its
runs is failed or non-finite for that QoI, so
ceil(n_runs_nan / block_size) <= n_blocks_dropped <= n_runs_nan +
n_runs_failed. Extinct runs have a finite, floored log10_mass and
non-finite mass-weighted QoIs, so they drop blocks for centroid_drift,
the centroid components, R_g, log10_anisotropy and wm_fraction only.
Both the qoi and the analyze command print the same accounting line per
QoI.

Sobol' analysis (SALib.analyze.sobol). Analysed columns: log10_mass,
V_core, V_edema, log10_V_core, log10_V_edema, r95_core, r95_edema,
centroid_drift, centroid_x_mm, centroid_y_mm, centroid_z_mm, R_g,
log10_anisotropy, wm_fraction, and the same fourteen prefixed pre_,
mid_crt_ and end_crt_ (56 QoIs; a QoI whose blocks all drop, e.g. a
snapshot QoI of a sweep of the previous schema, is skipped and marked in
sobol_summary.json, so an older sweep directory still analyses). The
response is assembled in SALib's row order from qoi.csv (joined on
index); SALib needs complete blocks and infers N from the length, so a
block is dropped entirely when any of its runs failed or has a NaN value
(reported per QoI). SALib uses the Saltelli et al. 2010 (Comput. Phys.
Commun. 181:259) first-order and the Jansen 1999 (CPC 117:35)
total-order estimators; the *_conf values are normal-approximation 95 %
half-widths from the bootstrap standard deviation (resampling blocks),
not percentile intervals. As a convergence check the point estimates are
repeated on the first half of the blocks (S1_half, ST_half). Whether the
design holds the second-order rows is taken from spec.json, so the
--second-order flag of design/all reaches the analysis (which then
writes sobol_S2.csv as well). SALib treats seed 0 as "unseeded", so the
bootstrap is seeded with --seed + 1.

Run from the project root, e.g. (SA = /mnt/Drive4/lucas/stupp_sensitivity_analysis_atlas):
  python scripts/sensitivity_analysis.py design --name sa_atlas
  python scripts/sensitivity_analysis.py run --sweep-dir $SA/sa_atlas --gpus 1,2,3,6
  python scripts/sensitivity_analysis.py qoi --sweep-dir $SA/sa_atlas
  python scripts/sensitivity_analysis.py analyze --sweep-dir $SA/sa_atlas
  python scripts/sensitivity_analysis.py all --name sa_atlas --gpus 1,2,3,6
  python scripts/sensitivity_analysis.py all --output-dir runs/ --name check --log2-n 2 --gpus ""   (CPU only)
The run step is resumable: runs whose result.json reports success are
skipped, partial run directories are deleted and redone; a run whose
result.json reports a failure, or whose growth stage failed, counts as
partial and is redone on every run pass. The treatment derivation
settings and the snapshot offsets of a design are stored in spec.json
and handed to every run (run-one's --cavity-threshold, --rt-margin-mm,
--rt-dose-per-fraction and --snapshots), so a resumed sweep derives its
maps and records its snapshots as the first pass did. Nothing is ever
written outside <output-dir>/<name>/.

Budget: a run's process wall time on one Quadro RTX 8000 (1 mm atlas
grid, two solves compiled separately, about 0.7 GB of GPU memory and
2 GB of host memory) was 6.6 s plus 1.4 ms per time step of the two
stages together in the 2026-09-07 sweep (61 440 runs on the stability
estimate's step; a mean of 2 000 steps and 9.4 s per run; 14.1 h with 3
slots on each of GPUs 1, 2, 3 and 6), and the 2026-09-08 sweep at 12
steps/day over the 260-day post-resection horizon (30 720 runs, about
6 000 steps per run) confirmed the fit. With the 120-day horizon a run is
about 12 (T_r + 120) treated-stage steps plus 12 T_r growth-stage steps,
T_r the resection time: 4 100 steps and about 12 s at the mean
resection_time of 115 days (estimated from that fit, not measured;
the stability estimate is stricter than 12 steps/day only above
D = 1.5 mm^2/day, which the growth band's 0.625 mm^2/day never reaches).
The default design keeps --log2-n 11 (N = 2048): 28 672 runs with the
12 factors, about 8-10 h on the same 12 slots; --log2-n 12 is about
twice that. A run directory is about 4 MB: the final density, the
pre-resection field and the two snapshots about 0.9 MB each on average
(a whole-brain tumor up to 3.3 MB, a small one 0.1 MB; all rounded for
storage, see FIELD_MANTISSA_BITS, unrounded they were 3.6 MB each; drop
the pre-resection field with --no-keep-pre-resection-field), the two
maps about 0.2 MB; the seed is not kept: about 115 GB at the default. A
process spends its first seconds compiling and starting up, so several
slots per GPU pay off: 30-run sweeps gave about 29 runs/min with one
slot per GPU, 50 with two, 60 with three and 75 with four at the old
9 s per run. A growth-only sweep is one solve of resection_time days per
run.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Literal

# Keep XLA from grabbing 75% of a (possibly shared) GPU; must be set before
# jax initializes its backend, which importing fisher_kpp_jax does not do
# (the backend starts with the first array operation, in the subcommands
# that run the solver: design and run-one).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# This machine has more cores than the bundled OpenBLAS's 128-thread build
# limit; cap it so NumPy/SciPy teardown does not emit thread-region warnings.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "32")

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from SALib.analyze import sobol as sobol_analyze  # noqa: E402
from SALib.sample import sobol as sobol_sample  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

from fisher_kpp_jax import FKPPSolver, StuppFKPPSolver, read_config, solver_class, write_config  # noqa: E402

# The solver class of both stages. StuppFKPPSolver is its former name as
# the treated solver; a config or search space naming it still loads.
SOLVER_NAME = FKPPSolver.__name__
# The solver of the growth stage (seed to resection_time, no treatment).
GROWTH_SOLVER_NAME = "FKPPSolver"
SOLVER_KEY = "solver"
DEFAULT_SEARCH_SPACE = _ROOT / "fisher_kpp_jax" / "search_spaces" / "atlas_SA_v2_search_space.json"
# The treated config of the isotropic model, the base config of the sweep,
# identifiability and patient scripts.
DEFAULT_CONFIG = _ROOT / "fisher_kpp_jax" / "configs" / "FKPPSolver_stupp.json"
# The tissue maps every design uses in place of the base config's (the
# defaults of --white-matter-pbmap / --gray-matter-pbmap): the BraTS
# MNI152 atlas of PredictGBM, 182 x 218 x 182 at 1 mm.
_ATLAS_DIR = Path("/home/home/lucas/projects/live/PredictGBM/predict_gbm/data/atlas/brats_mni152")
DEFAULT_TISSUE_MAPS: dict[str, Path] = {
    "white_matter_pbmap": _ATLAS_DIR / "brats_mni152_wm_pbmap.nii.gz",
    "gray_matter_pbmap": _ATLAS_DIR / "brats_mni152_gm_pbmap.nii.gz",
}
DEFAULT_OUTPUT_DIR = Path("/mnt/Drive4/lucas/stupp_sensitivity_analysis_atlas")
DEFAULT_GPUS = "1,2,3,6"
DEFAULT_JOBS_PER_GPU = 3  # see Budget
DEFAULT_LOG2_N = 11  # N = 2048, 28 672 runs with the 12 factors: about 8-10 h, see Budget
DEFAULT_DESIGN_SEED = 1
DEFAULT_N_BOOTSTRAP = 1000
DEFAULT_BOOTSTRAP_SEED = 0
TAU_CORE = 0.6
TAU_EDEMA = 0.3
# Below this many voxel volumes of mass the mass-weighted QoIs are NaN.
MASS_FLOOR_VOXELS = 1e-3

# Treatment derivation from the growth stage's density at resection_time
# (the defaults of --cavity-threshold, --rt-margin-mm and
# --rt-dose-per-fraction).
CAVITY_THRESHOLD = 0.6  # a voxel at or above this density is resected
RT_MARGIN_MM = 15.0  # the dose region is the cavity grown by this margin
RT_DOSE_PER_FRACTION_GY = 2.0  # the map holds this times len(rt_times)
# The volumes derived per run: null in the base config, not in the search
# space.
DERIVED_VOLUME_KEYS: tuple[str, ...] = ("resection_cavity", "rt_dose")
# Files of a run directory besides the treated stage's Result.save output.
GROWTH_DIR = "growth"  # the growth stage's Result.save output
CAVITY_FILE = "resection_cavity.nii.gz"  # uint8 mask, CAVITY_LABEL inside
DOSE_FILE = "rt_dose.nii.gz"  # float32, Gy, total over all fractions
TREATMENT_FILE = "treatment.json"  # the derivation record
CAVITY_LABEL = 1
FINAL_FIELD_FILE = "final_cell_density.nii.gz"  # Result.save's final field
# The growth stage's final density (the density the cavity is thresholded
# from), float32 with the final field's affine; a symlink to the final
# field in growth-only mode.
PRE_RESECTION_FILE = "pre_resection_cell_density.nii.gz"
# The saved density fields are rounded (``round_field``) before writing:
# the float32 mantissa to FIELD_MANTISSA_BITS bits (relative error at most
# 2^-(bits+1), 0.4 %) and densities below FIELD_FLOOR to zero. Both make
# the gzip five times smaller and leave every QoI within 1e-3 of its
# spread over the design (measured on the 2026-09-08 atlas sweep); a
# lower floor keeps the diffusion residue that costs the space, a higher
# one (1e-8 and up) loses mass of the near-extinct treated tumors, whose
# mass sits at such densities.
FIELD_MANTISSA_BITS = 7
FIELD_FLOOR = 1e-10
PRE_PREFIX = "pre_"  # the QoI columns of that field
# The three time-step entries of a config (at most one set); the base
# config must set one, else every run would fall back to the solver's
# horizon-dependent stability estimate.
TIME_STEP_KEYS: tuple[str, ...] = ("n_steps", "dt", "steps_per_day")

# The three seed factors of a search space (script factors, linear on
# [0, 1], projected onto the seedable voxels): a design record holds them
# as the projected fractions, and ``seed_positions_entry`` turns them into
# the solver's SEED_POSITIONS_KEY entry when the run config is written.
SEED_KEYS: tuple[str, ...] = tuple(f"gaussian_seed_{axis}_fraction" for axis in "xyz")
SEED_POSITIONS_KEY = "gaussian_seed_positions"


def seed_positions_entry(values: dict[str, Any]) -> list[list[float]]:
    """Pop the three seed factors (``SEED_KEYS``, the projected fractions
    of a design record) from values and return the solver's
    gaussian_seed_positions entry: one [x, y, z] row."""
    return [[float(values.pop(key)) for key in SEED_KEYS]]


def single_seed_value(value: Any, key: str) -> float:
    """The value of a per-seed entry (gaussian_seed_mass,
    gaussian_seed_diffusion_time) of a single-seed config: a number or a
    one-entry sequence; several entries raise, since the scripts' seed
    derivations describe one seed."""
    values = np.asarray(value, dtype=np.float64).reshape(-1)
    if values.size != 1:
        raise ValueError(f"{key} holds {values.size} per-seed values; a single-seed config is expected.")
    return float(values[0])


# The derived factor group of the growth dynamics: the front speed v and
# the front width lambda of the Fisher-KPP travelling wave are sampled,
# white_matter_diffusivity and rho derived (see ``growth_parameters``).
GROWTH_SPEED_FACTOR = "front_speed_mm_per_day"
GROWTH_WIDTH_FACTOR = "front_width_mm"
GROWTH_DERIVED_KEYS: tuple[str, ...] = ("white_matter_diffusivity", "rho")
# The admissible ranges of the derived dynamics (the outer bounds of the
# 2026-09-08 search space, which sampled rho and the diffusivity
# directly); a growth group whose implied ranges leave them is refused.
RHO_BOUNDS: tuple[float, float] = (0.001, 0.2)  # 1/day
DIFFUSIVITY_BOUNDS: tuple[float, float] = (0.01, 2.0)  # mm^2/day
# The derived factor group of the seed: the peak density and a width are
# sampled, the solver's mass and diffusion time derived (see
# ``seed_parameters``). Two factor sets are registered for it: the width
# relative to the front width (sigma = seed_relative_width * lambda, with
# lambda the row's front_width_mm of the growth group, which that
# derivation therefore requires) or the width sigma in mm itself
# (seed_sigma_mm, independent of the growth group).
SEED_PEAK_FACTOR = "seed_peak_density"
SEED_RELATIVE_WIDTH_FACTOR = "seed_relative_width"
SEED_DERIVED_KEYS: tuple[str, ...] = ("gaussian_seed_mass", "gaussian_seed_diffusion_time")
# The seed groups' extra design.csv columns: the absolute width sigma in
# mm (a factor itself, not an extra, when sampled directly), the radius
# of the seed's enhancing region, the density at or above
# SEED_ENHANCING_THRESHOLD (0 when the peak is below it), and, for the
# width sampled in mm, the diagnostic ratio s = sigma / lambda (NaN
# without a growth group).
SEED_SIGMA_COLUMN = "seed_sigma_mm"
SEED_SIGMA_FACTOR = SEED_SIGMA_COLUMN
SEED_RADIUS_COLUMN = "seed_enhancing_radius_mm"
SEED_RATIO_COLUMN = "s"
SEED_ENHANCING_THRESHOLD = TAU_CORE
# A seed narrower than about this many front widths is flattened by
# diffusion before the front forms and leaves an empty cavity (the three
# empty cavities of the 2026-09-12 sweep sat at s = 2.04-2.09); a seed
# group sampling sigma in mm must keep sigma_min >= this times lambda_max.
SEED_MIN_RELATIVE_WIDTH = 2.0
# Event times shifted with the sampled resection time (and truncated to
# the horizon, see ``truncate_schedule``).
SHIFTED_TIME_KEYS: tuple[str, ...] = ("chemo_times", "rt_times")
# Base config entries the design needs (the tissue maps for the seed
# geometry, the times for the shift and the dose total).
BASE_KEYS_NEEDED: tuple[str, ...] = (
    "white_matter_pbmap",
    "gray_matter_pbmap",
    "resection_time",
    "time_after_resection",
    "chemo_doses",
    *SHIFTED_TIME_KEYS,
)
# The concomitant chemoradiotherapy of the base schedule: FRACTIONS_PER_WEEK
# fractions on consecutive days, then a two-day break, for CRT_WEEKS weeks
# from the first rt_time (``crt_snapshot_offsets`` checks the base
# schedule follows it). The treated stage's snapshots are the state at
# the end of the Sunday closing the third and the sixth week, days
# SNAPSHOT_SUNDAYS after the first fraction: the days with a TMZ dose
# but no fraction, so the snapshot holds that day's dose and no fraction
# of the next week (``snapshot_days``).
CRT_WEEKS = 6
FRACTIONS_PER_WEEK = 5
SNAPSHOT_SUNDAYS: dict[str, int] = {"mid_crt": 20, "end_crt": 41}
# The snapshot fields of a run directory and the prefix of their QoI
# columns, by snapshot name; the pre-resection field is the growth
# stage's, the others the treated stage's (absent in growth-only mode).
SNAPSHOT_FILES: dict[str, str] = {name: f"{name}_cell_density.nii.gz" for name in SNAPSHOT_SUNDAYS}

# The resolved time stepping of both stages, carried into run_status.csv
# and qoi.csv (``run_records``).
STAGE_COLUMNS = ["growth_dt", "growth_n_steps", "treated_dt"]
STATUS_COLUMNS = ["run_name", "success", "exit_code", "wall_time_s", "error", "final_time", "n_steps", *STAGE_COLUMNS]
QOI_NAMES = [
    "mass",
    "log10_mass",
    "V_core",
    "V_edema",
    "log10_V_core",
    "log10_V_edema",
    "r95_core",
    "r95_edema",
    "centroid_drift",
    "centroid_x_mm",
    "centroid_y_mm",
    "centroid_z_mm",
    "R_g",
    "anisotropy",
    "log10_anisotropy",
    "wm_fraction",
    "n_core",
    "n_edema",
    "voxel_volume",
]
CENTROID_QOIS: tuple[str, ...] = ("centroid_x_mm", "centroid_y_mm", "centroid_z_mm")
MASS_WEIGHTED_QOIS: tuple[str, ...] = ("centroid_drift", *CENTROID_QOIS, "R_g", "anisotropy", "wm_fraction")
# The QoI column prefixes of the snapshot fields, in column order: the
# pre-resection field (pre_) and the treated stage's snapshots (mid_crt_,
# end_crt_), each with the same QoIs as the final field.
SNAPSHOT_PREFIXES: dict[str, str] = {PRE_PREFIX: PRE_RESECTION_FILE, **{f"{name}_": file for name, file in SNAPSHOT_FILES.items()}}
# The same QoIs of the pre-resection field.
PRE_QOI_NAMES = [f"{PRE_PREFIX}{name}" for name in QOI_NAMES]
SNAPSHOT_QOI_NAMES = [f"{prefix}{name}" for prefix in SNAPSHOT_PREFIXES for name in QOI_NAMES]
# Columns carried over from result.json, growth/result.json and
# treatment.json (not analysed).
CARRIED_COLUMNS = ["final_time", "n_steps", "wall_time_s", *STAGE_COLUMNS, "cavity_volume_mm3", "dose_volume_mm3"]
QOI_COLUMNS = ["run_name", "index", "row", "matrix", "success", *QOI_NAMES, *SNAPSHOT_QOI_NAMES, *CARRIED_COLUMNS]
FINAL_ANALYSED_QOIS = [
    "log10_mass",
    "V_core",
    "V_edema",
    "log10_V_core",
    "log10_V_edema",
    "r95_core",
    "r95_edema",
    "centroid_drift",
    *CENTROID_QOIS,
    "R_g",
    "log10_anisotropy",
    "wm_fraction",
]
ANALYSED_QOIS = [*FINAL_ANALYSED_QOIS, *(f"{prefix}{name}" for prefix in SNAPSHOT_PREFIXES for name in FINAL_ANALYSED_QOIS)]
SOBOL_COLUMNS = ["qoi", "factor", "S1", "S1_conf", "ST", "ST_conf", "S1_half", "ST_half", "n_blocks_used"]

# Figure colours (a validated categorical pair and neutral inks).
COLOR_ST = "#2a78d6"
COLOR_S1 = "#eb6834"
COLOR_POINTS = "#52514e"
COLOR_TEXT = "#0b0b0b"


# --- search space ---


@dataclass(frozen=True)
class SearchSpaceParameter:
    """
    A swept parameter of the search space, a factor of the design: its
    physical range and the sampling scale.

    Attributes:
        name: The StuppFKPPSolver parameter name.
        low: Lower bound of the range.
        high: Upper bound of the range.
        scale: "linear" (uniform on [low, high]) or "log" (log10-uniform).
    """

    name: str
    low: float
    high: float
    scale: Literal["linear", "log"]

    def transform(self, u: NDArray | float) -> NDArray:
        """The physical value(s) of unit-cube coordinate(s) u."""
        return transform_factor(u, self.low, self.high, self.scale)


@dataclass(frozen=True)
class Derivation:
    """
    A registered derivation of solver parameters from sampled factors
    (``DERIVATIONS``, keyed by ``derives``; ``alternatives`` holds further
    derivations of the same parameters from other factor sets, and a
    group is matched to the one whose factors it samples,
    ``find_derivation``).

    Attributes:
        derives: The solver parameters derived, in order.
        factor_names: The sampled factors the derivation takes, in order;
            a group's sub-entries must be exactly these.
        requires: Sampled factors of other groups the derivation takes as
            well (e.g. the relative-width seed derivation takes the growth
            group's front_width_mm); a search space must hold a group
            sampling each of them, and that group is evaluated first.
        optional: Sampled factors of other groups the derivation takes
            when the search space samples them (e.g. the seed derivation
            in mm takes front_width_mm for its diagnostic ratio); that
            group, if present, is evaluated first, and ``derive`` and
            ``validate`` receive the factor only then.
        extras: Further per-row quantities the derivation returns, written
            into design.csv next to the derived parameters but not into
            the run configs (e.g. the seed's width in mm).
        derive: Maps the values of the factors, the required factors and
            the optional factors present (arrays by name, any common
            shape) to the derived parameter values and the extras (arrays
            by name).
        validate: Checks the group's factor ranges against the resolved
            parameters of the growth stage (the base config with the
            search space's overrides, defaults filled in) and the ranges
            of the required and the present optional factors, and returns
            the record spec.json keeps under derived_groups (the parameter
            values the derivation depends on, the implied ranges).
        formula: The derivation in words, for spec.json.
        alternatives: Other registered derivations of the same ``derives``
            from other factor sets.
    """

    derives: tuple[str, ...]
    factor_names: tuple[str, ...]
    derive: Callable[[Mapping[str, NDArray]], dict[str, NDArray]]
    validate: Callable[
        [Mapping[str, SearchSpaceParameter], Mapping[str, Any], Mapping[str, SearchSpaceParameter]], dict[str, Any]
    ]
    formula: str
    requires: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    extras: tuple[str, ...] = ()
    alternatives: tuple[Derivation, ...] = ()

    def inputs(self, sampled: Iterable[str]) -> tuple[str, ...]:
        """The other groups' factors the derivation takes from a search
        space sampling the given factors: ``requires`` and the
        ``optional`` factors among them."""
        present = frozenset(sampled)
        return (*self.requires, *(name for name in self.optional if name in present))


@dataclass(frozen=True)
class DerivedGroup:
    """
    A derived factor group of a search-space file: an entry whose value
    has "derives" and one {"min", "max", "scale"} sub-entry per sampled
    factor of the registered derivation.

    Attributes:
        name: The entry key (e.g. "seed"); not a solver parameter.
        derivation: The registered derivation.
        factors: The sampled factors by name, in the derivation's order.
    """

    name: str
    derivation: Derivation
    factors: dict[str, SearchSpaceParameter]


@dataclass(frozen=True)
class SearchSpace:
    """
    A loaded search-space file.

    Attributes:
        factors: The sampled factors by name, in file order (the factor
            order of the design): the plain factors, named after their
            solver parameter, and the factors of the derived groups, named
            after the group's sub-entries, at the group's position.
        overrides: Fixed values written into every run config, by name.
        groups: The derived factor groups by entry key, in evaluation
            order (``group_evaluation_order``: a group after the groups
            sampling the factors it requires).
        source: The file's entries as read, comments included.
    """

    factors: dict[str, SearchSpaceParameter]
    overrides: dict[str, Any]
    source: dict[str, Any]
    groups: dict[str, DerivedGroup] = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        """The factor order (sampled names)."""
        return list(self.factors)

    @property
    def group_factor_names(self) -> frozenset[str]:
        """The sampled factors that belong to a derived group."""
        return frozenset(name for group in self.groups.values() for name in group.factors)

    @property
    def plain_names(self) -> list[str]:
        """The factors that are solver parameters themselves, in order."""
        grouped = self.group_factor_names
        return [name for name in self.factors if name not in grouped]

    @property
    def derived_keys(self) -> list[str]:
        """The solver parameters the derived groups write, in evaluation
        order."""
        return [key for group in self.groups.values() for key in group.derivation.derives]

    @property
    def extra_keys(self) -> list[str]:
        """The groups' extra design.csv columns (not solver parameters),
        in evaluation order."""
        return [key for group in self.groups.values() for key in group.derivation.extras]

    def derive(self, values: Mapping[str, NDArray]) -> dict[str, NDArray]:
        """
        The derived solver parameters and extras of sampled factor values.

        Args:
            values: The sampled values by factor name (arrays of one
                common shape, or scalars), the groups' factors included.

        Returns:
            The derived values by name (``derived_keys`` and
            ``extra_keys``), the groups evaluated in order so that a
            derivation may take another group's factors.
        """
        derived: dict[str, NDArray] = {}
        for group in self.groups.values():
            inputs = {
                name: np.asarray(values[name], dtype=np.float64)
                for name in (*group.factors, *group.derivation.inputs(self.factors))
            }
            derived.update(group.derivation.derive(inputs))
        return derived

    def group_inputs(self, group: DerivedGroup) -> dict[str, SearchSpaceParameter]:
        """The other groups' factors a group's derivation takes from this
        search space (``Derivation.inputs``), by name."""
        return {name: self.factors[name] for name in group.derivation.inputs(self.factors)}

    def solver_values(self, record: Mapping[str, Any]) -> dict[str, float]:
        """
        The solver parameter values of one design record (``design_table``):
        the plain factors by name and the derived parameters by name.
        """
        return {key: float(record[key]) for key in (*self.plain_names, *self.derived_keys)}


def transform_factor(
    u: NDArray | float, low: float, high: float, scale: str
) -> NDArray:
    """
    Map unit-cube coordinates to a factor's physical range.

    Args:
        u: Coordinates in [0, 1], any shape.
        low: Lower bound of the range (> 0 for "log").
        high: Upper bound of the range.
        scale: "linear": low + u (high - low); "log":
            10 ** (log10 low + u (log10 high - log10 low)).

    Returns:
        The transformed values, a float64 array of u's shape.
    """
    u = np.asarray(u, dtype=np.float64)
    if scale == "log":
        lo, hi = np.log10(low), np.log10(high)
        return 10.0 ** (lo + u * (hi - lo))
    if scale == "linear":
        return low + u * (high - low)
    raise ValueError(f"scale must be 'linear' or 'log', got {scale!r}.")


def _parse_parameter(name: str, entry: Mapping[str, Any], where: str) -> SearchSpaceParameter:
    """A swept parameter from a {"min", "max", "scale"} search-space entry."""
    if set(entry) != {"min", "max", "scale"}:
        raise ValueError(
            f'{where}: {name} must be {{"min": <float>, "max": <float>, "scale": '
            f'"linear" | "log"}}, got {dict(entry)!r}.'
        )
    scale = entry["scale"]
    if scale not in ("linear", "log"):
        raise ValueError(f"{where}: {name}: scale must be 'linear' or 'log', got {scale!r}.")
    low, high = float(entry["min"]), float(entry["max"])
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError(f"{where}: {name}: min < max must be finite, got {low!r}, {high!r}.")
    if scale == "log" and low <= 0:
        raise ValueError(f"{where}: {name}: a log-scaled range needs min > 0, got {low!r}.")
    return SearchSpaceParameter(name, low, high, scale)


def growth_parameters(front_speed: NDArray | float, front_width: NDArray | float) -> dict[str, NDArray]:
    """
    The Fisher-KPP dynamics of a front speed and a front width.

    The travelling wave of du/dt = D lap u + rho u (1 - u) moves at
    v = 2 sqrt(D rho) and has the width lambda = sqrt(D / rho), so
    D = v lambda / 2 and rho = v / (2 lambda).

    Args:
        front_speed: v in mm/day.
        front_width: lambda in mm.

    Returns:
        white_matter_diffusivity (D, mm^2/day) and rho (1/day), float64
        arrays of the inputs' broadcast shape.
    """
    v = np.asarray(front_speed, dtype=np.float64)
    width = np.asarray(front_width, dtype=np.float64)
    return {"white_matter_diffusivity": v * width / 2.0, "rho": v / (2.0 * width)}


def front_parameters(diffusivity: NDArray | float, rho: NDArray | float) -> dict[str, NDArray]:
    """The inverse of ``growth_parameters``: v = 2 sqrt(D rho) and
    lambda = sqrt(D / rho)."""
    d = np.asarray(diffusivity, dtype=np.float64)
    r = np.asarray(rho, dtype=np.float64)
    return {GROWTH_SPEED_FACTOR: 2.0 * np.sqrt(d * r), GROWTH_WIDTH_FACTOR: np.sqrt(d / r)}


GROWTH_FORMULA = (
    f"white_matter_diffusivity = {GROWTH_SPEED_FACTOR} * {GROWTH_WIDTH_FACTOR} / 2 (mm^2/day) and "
    f"rho = {GROWTH_SPEED_FACTOR} / (2 {GROWTH_WIDTH_FACTOR}) (1/day): the Fisher-KPP front moves at "
    "v = 2 sqrt(D rho) and has the width lambda = sqrt(D / rho)"
)


def _validate_growth_group(
    factors: Mapping[str, SearchSpaceParameter], config: Mapping[str, Any], required: Mapping[str, SearchSpaceParameter]
) -> dict[str, Any]:
    """
    The growth group's design-time checks: positive ranges, and the
    implied rho and white_matter_diffusivity ranges (at the corners of
    the (v, lambda) rectangle) within RHO_BOUNDS and DIFFUSIVITY_BOUNDS.

    Returns:
        The spec.json record: the implied ranges and the bounds.
    """
    speed, width = factors[GROWTH_SPEED_FACTOR], factors[GROWTH_WIDTH_FACTOR]
    for factor in (speed, width):
        if factor.low <= 0:
            raise ValueError(f"{factor.name}: min must be positive, got {factor.low!r}.")
    diffusivity_range = (speed.low * width.low / 2.0, speed.high * width.high / 2.0)
    rho_range = (speed.low / (2.0 * width.high), speed.high / (2.0 * width.low))
    for key, implied, bounds in (
        ("white_matter_diffusivity", diffusivity_range, DIFFUSIVITY_BOUNDS),
        ("rho", rho_range, RHO_BOUNDS),
    ):
        if implied[0] < bounds[0] or implied[1] > bounds[1]:
            raise ValueError(
                f"the growth group implies {key} in [{implied[0]:.4g}, {implied[1]:.4g}], outside the admissible "
                f"[{bounds[0]:g}, {bounds[1]:g}]; narrow {GROWTH_SPEED_FACTOR} or {GROWTH_WIDTH_FACTOR}."
            )
    return {
        "white_matter_diffusivity_range": [float(v) for v in diffusivity_range],
        "rho_range": [float(v) for v in rho_range],
        "white_matter_diffusivity_bounds": list(DIFFUSIVITY_BOUNDS),
        "rho_bounds": list(RHO_BOUNDS),
    }


def seed_parameters(peak_density: NDArray | float, sigma_mm: NDArray | float) -> dict[str, NDArray]:
    """
    The solver's seed parameters of a peak density and a width.

    The solver's seed (clipped_gaussian with gaussian_seed_scale = 1) is
    c0(r) = m / (4 pi tau)^(3/2) exp(-r^2 / (4 tau)) with r the distance
    from the seed voxel's centre in mm (voxel offsets times the grid
    spacing), so tau is in mm^2 and the profile's standard deviation is
    sigma = sqrt(2 tau): tau = sigma^2 / 2 and m = c_peak (4 pi tau)^(3/2).

    Args:
        peak_density: c_peak, the density at the seed voxel.
        sigma_mm: The standard deviation of the profile in mm.

    Returns:
        gaussian_seed_mass (m) and gaussian_seed_diffusion_time (tau),
        float64 arrays of the inputs' broadcast shape.
    """
    peak = np.asarray(peak_density, dtype=np.float64)
    sigma = np.asarray(sigma_mm, dtype=np.float64)
    tau = sigma**2 / 2.0
    return {"gaussian_seed_mass": peak * (4.0 * np.pi * tau) ** 1.5, "gaussian_seed_diffusion_time": tau}


def seed_peak_density(mass: NDArray | float, diffusion_time: NDArray | float) -> NDArray:
    """The inverse of ``seed_parameters`` for the peak: m / (4 pi tau)^(3/2)."""
    mass = np.asarray(mass, dtype=np.float64)
    tau = np.asarray(diffusion_time, dtype=np.float64)
    return mass / (4.0 * np.pi * tau) ** 1.5


def seed_enhancing_radius(
    peak_density: NDArray | float, sigma_mm: NDArray | float, threshold: float = SEED_ENHANCING_THRESHOLD
) -> NDArray:
    """The radius in mm within which the seed's density is at or above
    threshold: sigma sqrt(2 ln(c_peak / threshold)), 0 when the peak is
    below it."""
    peak = np.asarray(peak_density, dtype=np.float64)
    sigma = np.asarray(sigma_mm, dtype=np.float64)
    return sigma * np.sqrt(2.0 * np.maximum(np.log(peak / threshold), 0.0))


def seed_group_parameters(values: Mapping[str, NDArray | float]) -> dict[str, NDArray]:
    """
    The seed group's derivation: the width in mm is
    sigma = seed_relative_width * front_width_mm (the row's front width
    of the growth group), the solver's parameters follow by
    ``seed_parameters``, and the extras are sigma (``SEED_SIGMA_COLUMN``)
    and the enhancing radius (``SEED_RADIUS_COLUMN``,
    ``seed_enhancing_radius``).

    Args:
        values: seed_peak_density, seed_relative_width and front_width_mm
            (arrays of one common shape, or scalars).

    Returns:
        gaussian_seed_mass, gaussian_seed_diffusion_time, seed_sigma_mm
        and seed_enhancing_radius_mm.
    """
    peak = np.asarray(values[SEED_PEAK_FACTOR], dtype=np.float64)
    sigma = np.asarray(values[SEED_RELATIVE_WIDTH_FACTOR], dtype=np.float64) * np.asarray(
        values[GROWTH_WIDTH_FACTOR], dtype=np.float64
    )
    derived = seed_parameters(peak, sigma)
    derived[SEED_SIGMA_COLUMN] = sigma
    derived[SEED_RADIUS_COLUMN] = seed_enhancing_radius(peak, sigma)
    return derived


SEED_FORMULA = (
    f"{SEED_SIGMA_COLUMN} = {SEED_RELATIVE_WIDTH_FACTOR} * {GROWTH_WIDTH_FACTOR} (mm; the row's front width of "
    f"the growth group); gaussian_seed_diffusion_time = {SEED_SIGMA_COLUMN}^2 / 2 (mm^2; the solver "
    "evaluates the profile exp(-r^2 / (4 tau)) with r in mm, gaussian_seed_scale = 1); "
    f"gaussian_seed_mass = {SEED_PEAK_FACTOR} * (4 pi gaussian_seed_diffusion_time)^(3/2), "
    f"so the seed's peak equals {SEED_PEAK_FACTOR}, above gaussian_seed_floor and at most 1; "
    f"{SEED_RADIUS_COLUMN} = {SEED_SIGMA_COLUMN} * sqrt(2 ln({SEED_PEAK_FACTOR} / {SEED_ENHANCING_THRESHOLD:g})), "
    "the radius of the seed's region at or above that density (0 below it)"
)


def _validate_seed_group(
    factors: Mapping[str, SearchSpaceParameter], config: Mapping[str, Any], required: Mapping[str, SearchSpaceParameter]
) -> dict[str, Any]:
    """
    The seed group's design-time checks: the peak range lies above the
    resolved gaussian_seed_floor (else a seed would be erased) and at most
    at 1 (else clipped), the relative width range is positive, and
    gaussian_seed_scale is 1 (else sigma would not be in mm).

    Args:
        factors: The group's factors.
        config: The resolved parameters of the growth stage.
        required: The required factors (front_width_mm of the growth
            group).

    Returns:
        The spec.json record: gaussian_seed_floor, gaussian_seed_scale,
        the range of sigma in mm and of the enhancing radius, and the
        ranges of the derived parameters.
    """
    peak, relative = factors[SEED_PEAK_FACTOR], factors[SEED_RELATIVE_WIDTH_FACTOR]
    width = required[GROWTH_WIDTH_FACTOR]
    floor = float(config["gaussian_seed_floor"])
    if not peak.low > floor:
        raise ValueError(
            f"{SEED_PEAK_FACTOR}: min must exceed the config's gaussian_seed_floor {floor:g} "
            f"(the solver zeroes the seed at or below it), got {peak.low!r}."
        )
    if peak.high > 1:
        raise ValueError(f"{SEED_PEAK_FACTOR}: max must be at most 1 (the solver clips above 1), got {peak.high!r}.")
    if relative.low <= 0:
        raise ValueError(f"{SEED_RELATIVE_WIDTH_FACTOR}: min must be positive, got {relative.low!r}.")
    scale = float(config["gaussian_seed_scale"])
    if scale != 1.0:
        raise ValueError(
            f"the seed derivation takes {SEED_SIGMA_COLUMN} in mm, which needs gaussian_seed_scale = 1 "
            f"(a fixed override of the search space or the base config's value), got {scale!r}."
        )
    sigma_range = (relative.low * width.low, relative.high * width.high)
    corners = seed_parameters(np.array([peak.low, peak.high]), np.array(sigma_range))
    return {
        "gaussian_seed_floor": floor,
        "gaussian_seed_scale": scale,
        f"{SEED_SIGMA_COLUMN}_range": [float(v) for v in sigma_range],
        f"{SEED_RADIUS_COLUMN}_range": [
            float(seed_enhancing_radius(peak.low, sigma_range[0])),
            float(seed_enhancing_radius(peak.high, sigma_range[1])),
        ],
        "seed_enhancing_threshold": SEED_ENHANCING_THRESHOLD,
        "gaussian_seed_diffusion_time_range": [float(v) for v in corners["gaussian_seed_diffusion_time"]],
        "gaussian_seed_mass_range": [float(v) for v in corners["gaussian_seed_mass"]],
    }


def seed_sigma_group_parameters(values: Mapping[str, NDArray | float]) -> dict[str, NDArray]:
    """
    The derivation of the seed group sampling the width in mm: the
    solver's parameters follow from seed_peak_density and seed_sigma_mm
    by ``seed_parameters``, and the extras are the enhancing radius
    (``SEED_RADIUS_COLUMN``, ``seed_enhancing_radius``) and the
    diagnostic ratio s = seed_sigma_mm / front_width_mm
    (``SEED_RATIO_COLUMN``; NaN when front_width_mm is not given, i.e.
    the search space has no growth group).

    Args:
        values: seed_peak_density and seed_sigma_mm, and front_width_mm
            when sampled (arrays of one common shape, or scalars).

    Returns:
        gaussian_seed_mass, gaussian_seed_diffusion_time,
        seed_enhancing_radius_mm and s.
    """
    peak = np.asarray(values[SEED_PEAK_FACTOR], dtype=np.float64)
    sigma = np.asarray(values[SEED_SIGMA_FACTOR], dtype=np.float64)
    derived = seed_parameters(peak, sigma)
    derived[SEED_RADIUS_COLUMN] = seed_enhancing_radius(peak, sigma)
    if GROWTH_WIDTH_FACTOR in values:
        derived[SEED_RATIO_COLUMN] = sigma / np.asarray(values[GROWTH_WIDTH_FACTOR], dtype=np.float64)
    else:
        derived[SEED_RATIO_COLUMN] = np.full(np.broadcast(peak, sigma).shape, np.nan)
    return derived


SEED_SIGMA_FORMULA = (
    f"gaussian_seed_diffusion_time = {SEED_SIGMA_FACTOR}^2 / 2 (mm^2; the solver evaluates the profile "
    "exp(-r^2 / (4 tau)) with r in mm, gaussian_seed_scale = 1); "
    f"gaussian_seed_mass = {SEED_PEAK_FACTOR} * (4 pi gaussian_seed_diffusion_time)^(3/2), "
    f"so the seed's peak equals {SEED_PEAK_FACTOR}, above gaussian_seed_floor and at most 1; "
    f"{SEED_RADIUS_COLUMN} = {SEED_SIGMA_FACTOR} * sqrt(2 ln({SEED_PEAK_FACTOR} / {SEED_ENHANCING_THRESHOLD:g})), "
    "the radius of the seed's region at or above that density (0 below it); "
    f"{SEED_RATIO_COLUMN} = {SEED_SIGMA_FACTOR} / {GROWTH_WIDTH_FACTOR} (the row's front width of the growth "
    "group, a diagnostic; NaN without a growth group), the width is sampled independently of the front width"
)


def _validate_seed_sigma_group(
    factors: Mapping[str, SearchSpaceParameter], config: Mapping[str, Any], required: Mapping[str, SearchSpaceParameter]
) -> dict[str, Any]:
    """
    The design-time checks of the seed group sampling the width in mm:
    the peak range lies above the resolved gaussian_seed_floor (else a
    seed would be erased) and at most at 1 (else clipped), the width
    range is positive, gaussian_seed_scale is 1 (else sigma would not be
    in mm), and, when the growth group is present, a warning (not an
    error) when the width floor is below SEED_MIN_RELATIVE_WIDTH times
    the front width cap, i.e. when s = sigma / lambda can fall below
    SEED_MIN_RELATIVE_WIDTH for some rows (a narrower seed is flattened by
    diffusion and leaves an empty cavity, a logged outcome).

    Args:
        factors: The group's factors.
        config: The resolved parameters of the growth stage.
        required: The optional front_width_mm of the growth group when
            the search space samples it (empty otherwise).

    Returns:
        The spec.json record: gaussian_seed_floor, gaussian_seed_scale,
        the range of sigma in mm and of the enhancing radius, the ranges
        of the derived parameters and, with the growth group, the implied
        range of s ([sigma_min / lambda_max, sigma_max / lambda_min]) and
        the floor SEED_MIN_RELATIVE_WIDTH.
    """
    peak, sigma = factors[SEED_PEAK_FACTOR], factors[SEED_SIGMA_FACTOR]
    floor = float(config["gaussian_seed_floor"])
    if not peak.low > floor:
        raise ValueError(
            f"{SEED_PEAK_FACTOR}: min must exceed the config's gaussian_seed_floor {floor:g} "
            f"(the solver zeroes the seed at or below it), got {peak.low!r}."
        )
    if peak.high > 1:
        raise ValueError(f"{SEED_PEAK_FACTOR}: max must be at most 1 (the solver clips above 1), got {peak.high!r}.")
    if sigma.low <= 0:
        raise ValueError(f"{SEED_SIGMA_FACTOR}: min must be positive, got {sigma.low!r}.")
    scale = float(config["gaussian_seed_scale"])
    if scale != 1.0:
        raise ValueError(
            f"the seed derivation takes {SEED_SIGMA_FACTOR} in mm, which needs gaussian_seed_scale = 1 "
            f"(a fixed override of the search space or the base config's value), got {scale!r}."
        )
    width = required.get(GROWTH_WIDTH_FACTOR)
    ratio: dict[str, Any] = {}
    if width is not None:
        if sigma.low < SEED_MIN_RELATIVE_WIDTH * width.high:
            warnings.warn(
                f"{SEED_SIGMA_FACTOR}: min {sigma.low:g} mm is below {SEED_MIN_RELATIVE_WIDTH:g} x the "
                f"{GROWTH_WIDTH_FACTOR} max {width.high:g} mm ({SEED_MIN_RELATIVE_WIDTH * width.high:g} mm): seeds "
                f"narrower than about {SEED_MIN_RELATIVE_WIDTH:g} front widths are flattened by diffusion before the "
                "front forms and leave empty resection cavities; raise the seed width floor or lower the front width cap.",
                stacklevel=2,
            )
        ratio = {
            f"{SEED_RATIO_COLUMN}_range": [sigma.low / width.high, sigma.high / width.low],
            f"{SEED_RATIO_COLUMN}_min": SEED_MIN_RELATIVE_WIDTH,
        }
    corners = seed_parameters(np.array([peak.low, peak.high]), np.array([sigma.low, sigma.high]))
    return {
        "gaussian_seed_floor": floor,
        "gaussian_seed_scale": scale,
        f"{SEED_SIGMA_COLUMN}_range": [sigma.low, sigma.high],
        f"{SEED_RADIUS_COLUMN}_range": [
            float(seed_enhancing_radius(peak.low, sigma.low)),
            float(seed_enhancing_radius(peak.high, sigma.high)),
        ],
        "seed_enhancing_threshold": SEED_ENHANCING_THRESHOLD,
        "gaussian_seed_diffusion_time_range": [float(v) for v in corners["gaussian_seed_diffusion_time"]],
        "gaussian_seed_mass_range": [float(v) for v in corners["gaussian_seed_mass"]],
        **ratio,
    }


# The registered derivations by the tuple of solver parameters they derive
# (a search-space entry's "derives" list). A new group is one more entry;
# a further factor set for parameters already derived is one more
# ``alternatives`` entry of that derivation (a group is matched by its
# sampled factors, ``find_derivation``); a derivation that takes another
# group's factors names them in ``requires`` (or ``optional``) and is
# evaluated after that group.
SEED_SIGMA_DERIVATION = Derivation(
    derives=SEED_DERIVED_KEYS,
    factor_names=(SEED_PEAK_FACTOR, SEED_SIGMA_FACTOR),
    derive=seed_sigma_group_parameters,
    validate=_validate_seed_sigma_group,
    formula=SEED_SIGMA_FORMULA,
    optional=(GROWTH_WIDTH_FACTOR,),
    extras=(SEED_RADIUS_COLUMN, SEED_RATIO_COLUMN),
)
DERIVATIONS: dict[tuple[str, ...], Derivation] = {
    GROWTH_DERIVED_KEYS: Derivation(
        derives=GROWTH_DERIVED_KEYS,
        factor_names=(GROWTH_SPEED_FACTOR, GROWTH_WIDTH_FACTOR),
        derive=lambda values: growth_parameters(values[GROWTH_SPEED_FACTOR], values[GROWTH_WIDTH_FACTOR]),
        validate=_validate_growth_group,
        formula=GROWTH_FORMULA,
    ),
    SEED_DERIVED_KEYS: Derivation(
        derives=SEED_DERIVED_KEYS,
        factor_names=(SEED_PEAK_FACTOR, SEED_RELATIVE_WIDTH_FACTOR),
        derive=seed_group_parameters,
        validate=_validate_seed_group,
        formula=SEED_FORMULA,
        requires=(GROWTH_WIDTH_FACTOR,),
        extras=(SEED_SIGMA_COLUMN, SEED_RADIUS_COLUMN),
        alternatives=(SEED_SIGMA_DERIVATION,),
    ),
}


def registered_derivations() -> list[Derivation]:
    """Every registered derivation: the ``DERIVATIONS`` entries and their
    alternatives."""
    return [d for entry in DERIVATIONS.values() for d in (entry, *entry.alternatives)]


def find_derivation(derives: Sequence[str], factor_names: Sequence[str], where: str) -> Derivation:
    """
    The registered derivation of the given solver parameters that samples
    the given factors (in that order).

    Raises:
        ValueError: No derivation is registered for the parameters, or
            none of those registered samples that factor set; the message
            names the registered factor sets.
    """
    entry = DERIVATIONS.get(tuple(derives))
    if entry is None:
        registered = ", ".join(str(list(key)) for key in DERIVATIONS)
        raise ValueError(f"{where}: no derivation registered for {list(derives)}; registered: {registered}.")
    candidates = (entry, *entry.alternatives)
    for derivation in candidates:
        if tuple(factor_names) == derivation.factor_names:
            return derivation
    factor_sets = " or ".join(str(list(d.factor_names)) for d in candidates)
    raise ValueError(
        f"{where}: the sampled factors of {list(derives)} must be exactly {factor_sets} in that order, "
        f"got {list(factor_names)}."
    )


def group_evaluation_order(groups: Mapping[str, DerivedGroup], where: str = "search space") -> list[str]:
    """
    The evaluation order of derived groups: file order, except that a
    group comes after the groups sampling the factors it requires.

    Raises:
        ValueError: A required factor is not sampled by any group (e.g.
            a seed group without a growth group).
    """
    provider = {factor: name for name, group in groups.items() for factor in group.factors}
    for name, group in groups.items():
        for factor in group.derivation.requires:
            if factor not in provider:
                registered = [
                    f"{list(d.derives)} (factors {list(d.factor_names)})"
                    for d in registered_derivations()
                    if factor in d.factor_names
                ]
                raise ValueError(
                    f"{where}: {name}: the derivation of {list(group.derivation.derives)} takes {factor!r}, which no "
                    f"group of the search space samples; add the group deriving {', '.join(registered) or '?'}."
                )
    # The factors a group waits for: the required ones and the optional
    # ones some group samples.
    inputs = {name: group.derivation.inputs(provider) for name, group in groups.items()}
    order: list[str] = []
    pending = list(groups)
    while pending:
        ready = [name for name in pending if all(provider[f] in order for f in inputs[name])]
        if not ready:
            raise ValueError(f"{where}: the derived groups {pending} require each other.")
        order.append(ready[0])
        pending.remove(ready[0])
    return order


def _parse_group(name: str, entry: Mapping[str, Any], known: frozenset[str], where: str) -> DerivedGroup:
    """A derived factor group from a search-space entry with "derives"."""
    derives = entry["derives"]
    if not isinstance(derives, list) or not derives or not all(isinstance(key, str) for key in derives):
        raise ValueError(f'{where}: {name}: "derives" must be a nonempty list of parameter names, got {derives!r}.')
    unknown = [key for key in derives if key not in known]
    if unknown:
        raise ValueError(f"{where}: {name}: derives unknown parameter(s) {unknown}.")
    volumes = [key for key in derives if key in DERIVED_VOLUME_KEYS]
    if volumes:
        raise ValueError(f"{where}: {name}: {volumes} are derived per run from the growth stage and cannot be in a group.")
    sub_entries = {key: value for key, value in entry.items() if key != "derives" and not key.startswith("_")}
    derivation = find_derivation(derives, list(sub_entries), f"{where}: {name}")
    factors = {key: _parse_parameter(key, value, f"{where}: {name}") for key, value in sub_entries.items()}
    return DerivedGroup(name, derivation, factors)


def names_solver(entry: Any, solver_name: str = SOLVER_NAME) -> bool:
    """Whether a "solver" entry names the solver class registered as
    solver_name. The entry is resolved through the solver registry and the
    classes are compared, so StuppFKPPSolver, the former name of
    FKPPSolver that the search spaces copied into completed sweep
    directories carry, names FKPPSolver; an unregistered name names none."""
    try:
        return solver_class(str(entry)) is solver_class(solver_name)
    except ValueError:
        return False


def load_search_space(
    source: str | Path | Mapping[str, Any],
    config_keys: Iterable[str],
    solver_name: str = SOLVER_NAME,
) -> SearchSpace:
    """
    Load and check a search space (see the module docstring).

    Args:
        source: Path of the JSON file, or its entries as a mapping.
        config_keys: The solver's parameter names (``config_keys()``);
            every non-comment key must be one of them or "solver", and
            none may be a derived volume (``DERIVED_VOLUME_KEYS``).
        solver_name: The name of the class a "solver" entry must name
            (``names_solver``).

    Returns:
        The search space: the sampled factors in file order (a derived
        group's factors at the group's position), fixed overrides, the
        derived groups, the source entries. The three seed fractions must
        be linear factors within [0, 1]. A solver parameter appears at
        most once, as a factor, an override or a derived parameter; a
        group's entry key and factor names must not be solver parameters.
    """
    if isinstance(source, Mapping):
        entries: Any = dict(source)
        where = "search space"
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"search space not found: {path}")
        entries = json.loads(path.read_text(encoding="utf-8"))
        where = f"search space {path}"
    if not isinstance(entries, Mapping):
        raise ValueError(f"{where}: must be a JSON object.")
    # The seed factors are script factors, not solver parameters: the
    # solver takes gaussian_seed_positions, which run_config builds.
    known = frozenset(config_keys) | frozenset(SEED_KEYS)
    factors: dict[str, SearchSpaceParameter] = {}
    overrides: dict[str, Any] = {}
    groups: dict[str, DerivedGroup] = {}
    written: dict[str, str] = {}  # solver parameter -> the entry writing it

    def claim(parameter: str, entry: str) -> None:
        if parameter in written:
            raise ValueError(f"{where}: {parameter} is given twice ({written[parameter]} and {entry}).")
        written[parameter] = entry

    for key, value in entries.items():
        if key.startswith("_"):
            continue
        if key == SOLVER_KEY:
            if not names_solver(value, solver_name):
                raise ValueError(f"{where}: names solver {value!r}, not {solver_name}.")
            continue
        if isinstance(value, Mapping) and "derives" in value:
            if key in known:
                raise ValueError(f"{where}: a derived group's key must not be a parameter name, got {key!r}.")
            group = _parse_group(key, value, known, where)
            for factor in group.factors:
                if factor in known or factor in factors:
                    raise ValueError(f"{where}: {key}: the factor name {factor!r} is taken (a parameter or another factor).")
            for parameter in group.derivation.derives:
                claim(parameter, f"group {key}")
            groups[key] = group
            factors.update(group.factors)
            continue
        if key not in known:
            raise ValueError(
                f"{where}: unknown key {key!r}; every key must be a {solver_name} "
                f"parameter, a derived group or {SOLVER_KEY!r}."
            )
        if key in DERIVED_VOLUME_KEYS:
            raise ValueError(
                f"{where}: {key} is derived per run from the growth stage's density "
                "and cannot be swept or overridden."
            )
        if isinstance(value, Mapping) and set(value) & {"min", "max", "scale"}:
            claim(key, "factor")
            factors[key] = _parse_parameter(key, value, where)
        else:
            claim(key, "override")
            overrides[key] = value
    for key in SEED_KEYS:
        factor = factors.get(key)
        if factor is None:
            raise ValueError(
                f"{where}: {key} must be a linear factor within [0, 1] (its value is "
                f"reinterpreted over the seedable tissue), got {entries.get(key)!r}."
            )
        if factor.scale != "linear" or factor.low < 0 or factor.high > 1:
            raise ValueError(
                f"{where}: {key} must be a linear factor within [0, 1], got "
                f"[{factor.low}, {factor.high}] {factor.scale}."
            )
    ordered = {name: groups[name] for name in group_evaluation_order(groups, where)}
    return SearchSpace(factors, overrides, dict(entries), ordered)


# --- seed geometry ---


@dataclass(frozen=True)
class SeedGeometry:
    """
    The seedable voxels of a base config: the mask ``project_seeds`` maps
    the seed factors onto, and its bounding box.

    Attributes:
        shape: The full-resolution grid shape.
        mask: The seedable voxels, a boolean array of that shape.
        voxels: The seedable voxel indices, (n, 3) int64.
        bbox_lo: Lower box bound per axis, in the (v + 0.5) / n fraction
            convention.
        bbox_hi: Upper box bound per axis, same convention.
    """

    shape: tuple[int, int, int]
    mask: NDArray
    voxels: NDArray
    bbox_lo: NDArray
    bbox_hi: NDArray

    @property
    def n_voxels(self) -> int:
        """The number of seedable voxels."""
        return int(len(self.voxels))


def seed_geometry(wm: NDArray, gm: NDArray, min_tissue_fraction: float) -> SeedGeometry:
    """
    The seedable voxels: every voxel carrying tissue
    (wm + gm >= min_tissue_fraction), so that a seed never lands in a
    voxel whose faces the solver masks from the flux.

    Args:
        wm: White-matter probability map.
        gm: Gray-matter probability map, same shape.
        min_tissue_fraction: The solver's flux threshold on wm + gm, as
            resolved from the base config (``params["min_tissue_fraction"]``).

    Returns:
        The seedable voxels and their bounding box.
    """
    wm = np.asarray(wm, dtype=np.float64)
    gm = np.asarray(gm, dtype=np.float64)
    if wm.ndim != 3 or wm.shape != gm.shape:
        raise ValueError(f"the tissue maps must be 3D and alike, got {wm.shape} and {gm.shape}.")
    seedable = (wm + gm) >= float(min_tissue_fraction)
    voxels = np.argwhere(seedable).astype(np.int64)
    if not len(voxels):
        raise ValueError(
            "no seedable voxel: no voxel carries tissue "
            f"(wm + gm >= min_tissue_fraction = {float(min_tissue_fraction):g})."
        )
    n = np.asarray(seedable.shape, dtype=np.float64)
    return SeedGeometry(
        shape=tuple(int(s) for s in seedable.shape),
        mask=seedable,
        voxels=voxels,
        bbox_lo=(voxels.min(axis=0) + 0.5) / n,
        bbox_hi=(voxels.max(axis=0) + 0.5) / n,
    )


def _pick_index(u: float, indices: NDArray) -> int:
    """
    The index chosen by a unit-interval coordinate over a sorted, nonempty
    index array: uniform over the integer range [indices[0], indices[-1]]
    (u in [0, 1) falls into one of its hi - lo + 1 equal bins), snapped to
    the nearest listed index (the lower one on a tie) when the bin's index
    is not listed.
    """
    lo, hi = int(indices[0]), int(indices[-1])
    target = min(lo + int(np.floor(float(u) * (hi - lo + 1))), hi)
    position = int(np.searchsorted(indices, target))
    candidates = indices[max(position - 1, 0) : position + 1]
    return int(candidates[np.argmin(np.abs(candidates - target))])


def project_seeds(u: NDArray, geometry: SeedGeometry) -> tuple[NDArray, NDArray]:
    """
    Map unit-cube seed coordinates onto seedable voxels in nested ranges:
    u_x picks the slab i over the range of slabs holding seedable voxels,
    u_y the row j over the range of seedable rows of that slab, u_z the
    voxel k over the range of seedable voxels of that column, each
    snapped to the nearest seedable index (``_pick_index``).

    Args:
        u: Coordinates in [0, 1], (n, 3) (or (3,) for one point).
        geometry: The seedable voxels.

    Returns:
        (fractions, voxels): the voxels' fractions in the (v + 0.5) / n
        convention, (n, 3) float64, and the voxels, (n, 3) int64, every
        one seedable.
    """
    u = np.atleast_2d(np.asarray(u, dtype=np.float64))
    if u.shape[1:] != (3,):
        raise ValueError(f"seed coordinates must be (n, 3), got {u.shape}.")
    if not np.all(np.isfinite(u)) or np.any(u < 0) or np.any(u > 1):
        raise ValueError("seed coordinates must lie in [0, 1].")
    mask = geometry.mask
    slabs = np.flatnonzero(mask.any(axis=(1, 2)))
    voxels = np.empty((len(u), 3), dtype=np.int64)
    for row, (u_x, u_y, u_z) in enumerate(u):
        i = _pick_index(u_x, slabs)
        j = _pick_index(u_y, np.flatnonzero(mask[i].any(axis=1)))
        k = _pick_index(u_z, np.flatnonzero(mask[i, j]))
        voxels[row] = (i, j, k)
    n = np.asarray(geometry.shape, dtype=np.float64)
    return (voxels + 0.5) / n, voxels


# --- Saltelli design ---


def salib_problem(names: Sequence[str]) -> dict[str, Any]:
    """The SALib problem on the unit cube for the given factor order."""
    return {"num_vars": len(names), "names": list(names), "bounds": [[0.0, 1.0]] * len(names)}


def saltelli_design(
    names: Sequence[str], log2_n: int, seed: int, second_order: bool = False
) -> NDArray:
    """
    The Saltelli sample of SALib on the unit cube.

    Args:
        names: Factor order (k names).
        log2_n: N = 2 ** log2_n base points.
        seed: Seed of the scrambled Sobol' sequence.
        second_order: Whether the B_A^(i) rows are included.

    Returns:
        The N (k + 2) x k (or N (2k + 2) x k) array in [0, 1), in SALib's
        row order (see the module docstring).
    """
    samples = sobol_sample.sample(
        salib_problem(names),
        2 ** int(log2_n),
        calc_second_order=second_order,
        scramble=True,
        seed=int(seed),
    )
    return np.asarray(samples, dtype=np.float64)


def block_size(k: int, second_order: bool = False) -> int:
    """Rows per block of the Saltelli design: k + 2, or 2k + 2 with the
    second-order rows."""
    return 2 * k + 2 if second_order else k + 2


def matrix_labels(names: Sequence[str], second_order: bool = False) -> list[str]:
    """The matrix label of every position within a block, in SALib's row
    order: A, AB:<factor> per factor, (BA:<factor> per factor,) B."""
    labels = ["A", *(f"AB:{name}" for name in names)]
    if second_order:
        labels += [f"BA:{name}" for name in names]
    return [*labels, "B"]


def run_name(row: int, label: str) -> str:
    """The run name of block row and matrix label: r{row:04d}_{A|B|AB-<factor>}."""
    return f"r{row:04d}_{label.replace(':', '-')}"


def design_table(
    samples: NDArray, space: SearchSpace, geometry: SeedGeometry, second_order: bool = False
) -> list[dict[str, Any]]:
    """
    The design bookkeeping of a Saltelli sample: one record per run.

    Args:
        samples: The SALib sample, (n_runs, k) in [0, 1) in factor order.
        space: The search space (its factor order is the column order).
        geometry: The seedable voxels the seed coordinates are mapped onto.
        second_order: Whether the sample holds the B_A rows.

    Returns:
        Records with run_name, index (position in the sample), row (the
        block), matrix, u_<factor> for every factor, <factor> transformed
        (seed factors: the projected fractions), the derived solver
        parameters and the extra columns of the groups
        (``SearchSpace.derive``) and seed_voxel_i/j/k.
    """
    names = space.names
    size = block_size(len(names), second_order)
    if samples.ndim != 2 or samples.shape[1] != len(names) or samples.shape[0] % size:
        raise ValueError(
            f"sample shape {samples.shape} does not match {len(names)} factors in "
            f"blocks of {size} rows."
        )
    labels = matrix_labels(names, second_order)
    seed_columns = [names.index(key) for key in SEED_KEYS]
    fractions, voxels = project_seeds(samples[:, seed_columns], geometry)
    values = {
        name: space.factors[name].transform(samples[:, column])
        for column, name in enumerate(names)
        if name not in SEED_KEYS
    }
    for axis, key in enumerate(SEED_KEYS):
        values[key] = fractions[:, axis]
    derived = space.derive(values)
    records = []
    for index in range(samples.shape[0]):
        block, position = divmod(index, size)
        record: dict[str, Any] = {
            "run_name": run_name(block, labels[position]),
            "index": index,
            "row": block,
            "matrix": labels[position],
        }
        record.update({f"u_{name}": float(samples[index, column]) for column, name in enumerate(names)})
        record.update({name: float(values[name][index]) for name in names})
        record.update({key: float(derived[key][index]) for key in (*space.derived_keys, *space.extra_keys)})
        record.update({f"seed_voxel_{ijk}": int(voxels[index, axis]) for axis, ijk in enumerate("ijk")})
        records.append(record)
    return records


def truncate_schedule(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """
    The treatment schedule of the base config (with the search space's
    overrides) truncated to the horizon: the chemotherapy sessions and
    the fractions later than resection_time + time_after_resection are
    dropped, so no dose falls after the horizon (the solver would warn
    and never fire it).

    Args:
        base: The base config.
        overrides: The search space's fixed overrides (time_after_resection,
            chemo_times, chemo_doses, rt_times may be among them).

    Returns:
        chemo_times, chemo_doses, rt_times (the kept sessions, as lists of
        floats, in the base clock) and the record spec.json keeps under
        "schedule": the horizon, the sessions kept and dropped per key
        and the kept total dose (chemo_total_dose).
    """
    effective = {**base, **overrides}
    horizon = float(effective["resection_time"]) + float(effective["time_after_resection"])
    chemo_times = np.asarray(effective["chemo_times"], dtype=np.float64)
    chemo_doses = np.asarray(effective["chemo_doses"], dtype=np.float64)
    rt_times = np.asarray(effective["rt_times"], dtype=np.float64)
    if chemo_times.shape != chemo_doses.shape:
        raise ValueError(f"chemo_times has {chemo_times.size} entries, chemo_doses {chemo_doses.size}.")
    keep_chemo = chemo_times <= horizon
    keep_rt = rt_times <= horizon
    return {
        "chemo_times": chemo_times[keep_chemo].tolist(),
        "chemo_doses": chemo_doses[keep_chemo].tolist(),
        "rt_times": rt_times[keep_rt].tolist(),
        "schedule": {
            "resection_time": float(effective["resection_time"]),
            "time_after_resection": float(effective["time_after_resection"]),
            "horizon": horizon,
            "n_chemo_sessions": int(keep_chemo.sum()),
            "n_chemo_sessions_dropped": int((~keep_chemo).sum()),
            "chemo_total_dose": float(chemo_doses[keep_chemo].sum()),
            "chemo_total_dose_dropped": float(chemo_doses[~keep_chemo].sum()),
            "n_fractions": int(keep_rt.sum()),
            "n_fractions_dropped": int((~keep_rt).sum()),
        },
    }


def crt_snapshot_offsets(rt_times: Sequence[float], chemo_times: Sequence[float], resection_time: float) -> dict[str, float]:
    """
    The treated stage's snapshot days as offsets after resection_time, from
    the base schedule: the first fraction starts the concomitant
    chemoradiotherapy, whose fractions must be FRACTIONS_PER_WEEK
    consecutive days then a two-day break for CRT_WEEKS weeks (the base
    schedule's 30 fractions on weekdays over six weeks), and the
    snapshot Sundays are SNAPSHOT_SUNDAYS days after the first fraction
    (the Sunday closing the third and the sixth week), on which a
    chemotherapy session must fall (TMZ is given daily, weekends
    included) and no fraction.

    Args:
        rt_times: The base schedule's fractions (base clock).
        chemo_times: The base schedule's chemotherapy sessions.
        resection_time: The base config's resection_time.

    Returns:
        The offsets in days after resection_time by snapshot name, in
        SNAPSHOT_SUNDAYS' order.

    Raises:
        ValueError: The fractions do not follow the weekly pattern, or a
            snapshot Sunday has no chemotherapy session or has a fraction.
    """
    fractions = np.asarray(rt_times, dtype=np.float64)
    sessions = np.asarray(chemo_times, dtype=np.float64)
    if fractions.size == 0:
        raise ValueError("the base schedule has no rt_times; the snapshots are defined on the fractions.")
    start = float(fractions.min())
    n_fractions = CRT_WEEKS * FRACTIONS_PER_WEEK
    pattern = start + np.array([7 * (i // FRACTIONS_PER_WEEK) + i % FRACTIONS_PER_WEEK for i in range(n_fractions)], dtype=np.float64)
    if fractions.size != n_fractions or not np.allclose(np.sort(fractions), pattern, rtol=0, atol=1e-9):
        raise ValueError(
            f"the base schedule's rt_times must be {n_fractions} fractions on {FRACTIONS_PER_WEEK} consecutive days a "
            f"week for {CRT_WEEKS} weeks from the first fraction (day {start:g}: {pattern.tolist()}), got "
            f"{np.sort(fractions).tolist()}; the snapshots are defined on that pattern."
        )
    offsets: dict[str, float] = {}
    for name, sunday in SNAPSHOT_SUNDAYS.items():
        day = start + sunday
        if not np.any(np.isclose(sessions, day, rtol=0, atol=1e-9)):
            raise ValueError(
                f"snapshot {name}: day {day:g} ({sunday} days after the first fraction) has no chemotherapy session "
                "in the base schedule's chemo_times; the snapshot is the state at the end of a TMZ day without a fraction."
            )
        if np.any(np.isclose(fractions, day, rtol=0, atol=1e-9)):
            raise ValueError(f"snapshot {name}: day {day:g} has a fraction; the snapshot day must be free of fractions.")
        offsets[name] = day - float(resection_time)
    return offsets


def snapshot_days(resection_time: float, offsets: Mapping[str, float], dt: float) -> dict[str, float]:
    """
    The days the treated stage records its snapshots on, for the solver's
    snapshot_times: the state at the end of each snapshot day (the day
    resection_time + offset, ending at resection_time + offset + 1, when
    the next fraction may fire) is the state after the last step whose end
    lies at least half a step before that moment, (m + 1/2) dt <= t_end,
    at most 3/2 dt before it. Both bounds are half a step away from any
    step end, so the state dtype's rounding of the step ends (the solver
    fires an event at t in the step (t0, t1] containing it) cannot move
    the next day's fraction before the snapshot, nor that day's
    chemotherapy session, a day earlier, after it: with dt at most half a
    day the session precedes the snapshot by more than a quarter step.

    Args:
        resection_time: The run's sampled resection_time (the one the
            schedule was shifted with).
        offsets: The snapshot offsets after resection_time
            (``crt_snapshot_offsets``).
        dt: The time step of the treated stage (the growth stage's).

    Returns:
        The days m dt by snapshot name; the solver records the state after
        the step ending nearest to each, i.e. step m.
    """
    dt = float(dt)
    if not (np.isfinite(dt) and 0 < dt <= 0.5):
        raise ValueError(f"the snapshots need a step of at most half a day, got dt={dt!r}.")
    days: dict[str, float] = {}
    for name, offset in offsets.items():
        t_end = float(resection_time) + float(offset) + 1.0
        m = int(np.floor(t_end / dt - 0.5))
        days[name] = m * dt
    return days


def run_config(
    base: Mapping[str, Any], space: SearchSpace, values: Mapping[str, Any]
) -> dict[str, Any]:
    """
    The config of one run: the base config with the fixed overrides and
    the sampled values substituted, the schedule truncated to the horizon
    (``truncate_schedule``) and chemo_times and rt_times shifted by
    resection_time - base resection_time.

    Args:
        base: The base config (``read_config``).
        space: The search space (its overrides are applied first).
        values: The solver parameter values of the run
            (``SearchSpace.solver_values`` of its design record: the plain
            factors, seed factors as the projected fractions, and the
            derived parameters of the groups).

    Returns:
        The run config, with a '_design' comment entry; resection_cavity
        and rt_dose stay null (``run_one`` derives them) and snapshot_times
        stays the base config's (``run_one`` sets the treated stage's).
    """
    config: dict[str, Any] = {
        SOLVER_KEY: base.get(SOLVER_KEY, SOLVER_NAME),
        "_design": (
            "scripts/sensitivity_analysis.py: the base config with the search space's "
            "overrides and the sampled factor values substituted, chemo_times, "
            "chemo_doses and rt_times truncated to the horizon and shifted with "
            "resection_time; resection_cavity and rt_dose are derived by the run from "
            "its growth stage (see treatment in spec.json) and the treated stage's "
            "snapshot_times are set by the run (see snapshots in spec.json); see "
            "design.csv and spec.json in the parent directory."
        ),
    }
    config.update({key: value for key, value in base.items() if key != SOLVER_KEY})
    config.update(space.overrides)
    values = dict(values)
    seed_positions = seed_positions_entry(values)
    config.update(values)
    config[SEED_POSITIONS_KEY] = seed_positions
    schedule = truncate_schedule(base, space.overrides)
    shift = float(config["resection_time"]) - float(base["resection_time"])
    config["chemo_doses"] = schedule["chemo_doses"]
    for key in SHIFTED_TIME_KEYS:
        config[key] = [float(t) + shift for t in schedule[key]]
    return config


# --- CSV / JSON helpers ---


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None) -> None:
    """Write records as CSV (columns: the given order, else the first
    record's keys); NaN is written as an empty field."""
    columns = list(columns) if columns is not None else list(rows[0]) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key)) for key in columns})


def _csv_cell(value: Any) -> Any:
    """A CSV field: NaN/None empty, numpy scalars unwrapped."""
    if value is None:
        return ""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and np.isnan(value):
        return ""
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV into records of strings."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(text: Any) -> float:
    """A CSV field as float, NaN when empty."""
    if text is None or text == "":
        return float("nan")
    return float(text)


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object file."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, record: Mapping[str, Any]) -> None:
    """Write a JSON object file (indented, numpy values converted, non-finite
    floats as null)."""
    path.write_text(json.dumps(_jsonable(record), indent=2) + "\n", encoding="utf-8")


def _jsonable(record: Any) -> Any:
    """JSON conversion of numpy values (inf/nan become null)."""
    if isinstance(record, Mapping):
        return {str(k): _jsonable(v) for k, v in record.items()}
    if isinstance(record, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in record]
    if isinstance(record, np.generic):
        record = record.item()
    if isinstance(record, float) and not np.isfinite(record):
        return None
    return record


# --- design ---


def chemo_log_kill_range(
    base: Mapping[str, Any], space: SearchSpace
) -> tuple[float, tuple[float, float]]:
    """
    The chemotherapy budget of a search space: the total dose of the
    schedule and the range of the total log kill
    L = chemo_kill_rate * D_tot / chemo_decay_rate over the factor ranges.

    Args:
        base: The base config.
        space: The search space (overrides replace the base values; a
            factor contributes its range, a fixed value stands in for a
            range otherwise).

    Returns:
        (D_tot, (L_min, L_max)) with D_tot the sum of the chemo_doses
        within the horizon (``truncate_schedule``) and
        L_min = kill_min D_tot / decay_max, L_max = kill_max D_tot / decay_min.
    """
    total_dose = float(truncate_schedule(base, space.overrides)["schedule"]["chemo_total_dose"])

    def bounds(key: str) -> tuple[float, float]:
        factor = space.factors.get(key)
        if factor is not None:
            return factor.low, factor.high
        value = float(space.overrides.get(key, base[key]))
        return value, value

    kill_lo, kill_hi = bounds("chemo_kill_rate")
    decay_lo, decay_hi = bounds("chemo_decay_rate")
    return total_dose, (kill_lo * total_dose / decay_hi, kill_hi * total_dose / decay_lo)


def treatment_settings(
    cavity_threshold: float = CAVITY_THRESHOLD,
    rt_margin_mm: float = RT_MARGIN_MM,
    rt_dose_per_fraction: float = RT_DOSE_PER_FRACTION_GY,
) -> dict[str, float]:
    """
    The checked treatment derivation settings, as stored in spec.json
    under "treatment" and handed to every run.

    Args:
        cavity_threshold: Density at or above which a voxel at
            resection_time is resected, in (0, 1].
        rt_margin_mm: Margin around the cavity of the dose region, >= 0.
        rt_dose_per_fraction: Dose per fraction in Gy, >= 0; the map holds
            it times the number of rt_times.

    Returns:
        {"cavity_threshold", "rt_margin_mm", "rt_dose_per_fraction_gy"}.
    """
    threshold, margin, dose = float(cavity_threshold), float(rt_margin_mm), float(rt_dose_per_fraction)
    if not (0 < threshold <= 1):
        raise ValueError(f"cavity_threshold must lie in (0, 1], got {threshold!r}.")
    if not (np.isfinite(margin) and margin >= 0):
        raise ValueError(f"rt_margin_mm must be a finite nonnegative number, got {margin!r}.")
    if not (np.isfinite(dose) and dose >= 0):
        raise ValueError(f"rt_dose_per_fraction must be a finite nonnegative number, got {dose!r}.")
    return {"cavity_threshold": threshold, "rt_margin_mm": margin, "rt_dose_per_fraction_gy": dose}


def spec_treatment_settings(spec: Mapping[str, Any]) -> dict[str, float]:
    """The treatment derivation settings of a spec.json record
    (``treatment_settings``; the defaults for a spec without them)."""
    treatment = spec.get("treatment") or {}
    return treatment_settings(
        treatment.get("cavity_threshold", CAVITY_THRESHOLD),
        treatment.get("rt_margin_mm", RT_MARGIN_MM),
        treatment.get("rt_dose_per_fraction_gy", RT_DOSE_PER_FRACTION_GY),
    )


def spec_snapshot_offsets(spec: Mapping[str, Any]) -> dict[str, float]:
    """The treated stage's snapshot offsets after resection_time of a
    spec.json record (``crt_snapshot_offsets``); empty for a growth-only
    design or a spec without them (an older design records no
    snapshots)."""
    snapshots = spec.get("snapshots") or {}
    return {str(name): float(offset) for name, offset in snapshots.items()}


def format_snapshot_offsets(offsets: Mapping[str, float]) -> str:
    """The --snapshots argument of run-one: "name=offset,...", '' for none."""
    return ",".join(f"{name}={offset!r}" for name, offset in offsets.items())


def parse_snapshot_offsets(text: str) -> dict[str, float]:
    """The inverse of ``format_snapshot_offsets``: the snapshot names must
    be among ``SNAPSHOT_FILES``, the offsets finite and nonnegative."""
    offsets: dict[str, float] = {}
    for item in (part.strip() for part in text.split(",") if part.strip()):
        name, _, value = item.partition("=")
        name = name.strip()
        if name not in SNAPSHOT_FILES or name in offsets:
            raise ValueError(f"--snapshots: {name!r} is not one of {sorted(SNAPSHOT_FILES)} or repeats, in {text!r}.")
        offset = float(value)
        if not (np.isfinite(offset) and offset >= 0):
            raise ValueError(f"--snapshots: {name}: the offset must be finite and nonnegative, got {value!r}.")
        offsets[name] = offset
    return offsets


def make_design(
    search_space_path: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
    name: str,
    log2_n: int = DEFAULT_LOG2_N,
    seed: int = DEFAULT_DESIGN_SEED,
    second_order: bool = False,
    cavity_threshold: float = CAVITY_THRESHOLD,
    rt_margin_mm: float = RT_MARGIN_MM,
    rt_dose_per_fraction: float = RT_DOSE_PER_FRACTION_GY,
    tissue_maps: Mapping[str, str | Path | None] | None = None,
    growth_only: bool = False,
) -> Path:
    """
    Sample the Saltelli design and write the sweep directory (everything
    but the runs). Refuses to overwrite an existing directory.

    Args:
        search_space_path: The search-space JSON.
        config_path: The base config JSON (resection_cavity and rt_dose
            null).
        output_dir: Parent of the sweep directory.
        name: The sweep directory name.
        log2_n: N = 2 ** log2_n base points.
        seed: Seed of the Sobol' sequence.
        second_order: Whether the B_A rows are sampled.
        cavity_threshold: See ``treatment_settings``.
        rt_margin_mm: See ``treatment_settings``.
        rt_dose_per_fraction: See ``treatment_settings``.
        tissue_maps: NIfTI paths replacing the base config's
            white_matter_pbmap and/or gray_matter_pbmap (an entry that is
            None or empty keeps the base config's); default none, the
            command line passes ``DEFAULT_TISSUE_MAPS``.
        growth_only: Design a growth-only sweep (recorded in spec.json;
            ``run_sweep`` then skips the treated stage): no treatment
            parameter other than resection_time (the growth horizon) may
            be a factor or a derived parameter, since none would reach
            the response.

    Returns:
        The sweep directory <output_dir>/<name>.
    """
    sweep_dir = Path(output_dir) / name
    if sweep_dir.exists():
        raise FileExistsError(f"{sweep_dir} exists; a design is never overwritten.")
    config_path = Path(config_path).resolve()
    search_space_path = Path(search_space_path).resolve()
    base = read_config(config_path, solver=StuppFKPPSolver)
    for key, path in (tissue_maps or {}).items():
        if key not in DEFAULT_TISSUE_MAPS:
            raise ValueError(f"tissue_maps: {key!r} is not one of {sorted(DEFAULT_TISSUE_MAPS)}.")
        if path is not None and str(path):
            base[key] = str(Path(path).resolve())
    missing = [key for key in BASE_KEYS_NEEDED if base.get(key) is None]
    if missing:
        raise ValueError(f"the base config {config_path} lacks {missing}, which the design needs.")
    given = [key for key in DERIVED_VOLUME_KEYS if base.get(key) is not None]
    if given:
        raise ValueError(
            f"the base config {config_path} sets {given}, which every run derives from its "
            "growth stage; set them to null."
        )
    space = load_search_space(search_space_path, StuppFKPPSolver.config_keys())
    treatment = treatment_settings(cavity_threshold, rt_margin_mm, rt_dose_per_fraction)
    # The base config with the search space's overrides: what every run
    # shares. Its growth stage's instance holds the loaded full-resolution
    # tissue maps and the resolved parameters (defaults filled in: the
    # flux threshold, the seed floor and scale, the time step) and
    # validates the entries the growth stage uses; no solve is run.
    effective = {**base, **space.overrides}
    growth = FKPPSolver(growth_config(effective))
    wm, gm = growth.params["white_matter_pbmap"], growth.params["gray_matter_pbmap"]
    min_tissue_fraction = float(growth.params["min_tissue_fraction"])
    time_step = {key: growth.params[key] for key in TIME_STEP_KEYS}
    if all(value is None for value in time_step.values()):
        raise ValueError(
            f"the base config {config_path} (with the search space's overrides) sets none of "
            f"{list(TIME_STEP_KEYS)}: every run would fall back to the solver's stability estimate, "
            "whose step depends on the horizon and the diffusivity and exceeds one day for slow "
            'tumors; set one of them (e.g. "steps_per_day": 12).'
        )
    if growth_only:
        idle = sorted((set(space.names) | set(space.derived_keys)) & (StuppFKPPSolver.TREATMENT_KEYS - {"resection_time"}))
        if idle:
            raise ValueError(
                f"growth-only design: {idle} are treatment parameters, which the growth stage "
                "never sees; drop them from the search space (resection_time, the growth horizon, is allowed)."
            )
    derived_groups = {
        group.name: {
            "derives": list(group.derivation.derives),
            "factors": list(group.factors),
            "requires": list(group.derivation.requires),
            "optional": list(group.derivation.optional),
            "extras": list(group.derivation.extras),
            "formula": group.derivation.formula,
            **group.derivation.validate(group.factors, growth.params, space.group_inputs(group)),
        }
        for group in space.groups.values()
    }
    # The schedule within the horizon, in the base clock (every run
    # shifts it), and the treated stage's snapshot days after resection
    # (defined on the whole base schedule, then checked against the
    # horizon).
    schedule = truncate_schedule(base, space.overrides)
    snapshots: dict[str, float] | None = None
    if not growth_only:
        snapshots = crt_snapshot_offsets(effective["rt_times"], effective["chemo_times"], effective["resection_time"])
        late = {name: offset for name, offset in snapshots.items() if offset + 1.0 > schedule["schedule"]["time_after_resection"]}
        if late:
            raise ValueError(
                f"the snapshots {late} (days after resection_time, ending a day later) lie beyond "
                f"time_after_resection = {schedule['schedule']['time_after_resection']:g}."
            )
    # The treated stage's entries (schedule, kill rates, dose model) are
    # validated with an empty cavity and a zero dose map.
    StuppFKPPSolver(
        {
            **effective,
            **{key: schedule[key] for key in ("chemo_times", "chemo_doses", "rt_times")},
            "resection_cavity": np.zeros(wm.shape, dtype=bool),
            "rt_dose": np.zeros(wm.shape),
        }
    )
    geometry = seed_geometry(wm, gm, min_tissue_fraction)
    samples = saltelli_design(space.names, log2_n, seed, second_order)
    table = design_table(samples, space, geometry, second_order)
    total_dose, log_kill_range = chemo_log_kill_range(base, space)
    n_fractions = schedule["schedule"]["n_fractions"]
    spec = {
        "name": name,
        "search_space_path": str(search_space_path),
        "search_space": space.source,
        "factors": {f.name: {"min": f.low, "max": f.high, "scale": f.scale} for f in space.factors.values()},
        "overrides": space.overrides,
        "derived_groups": derived_groups,
        "derived_keys": space.derived_keys,
        "extra_keys": space.extra_keys,
        "schedule": schedule["schedule"],
        "snapshots": snapshots,
        "base_config": str(config_path),
        "time_step": time_step,
        "growth_only": bool(growth_only),
        "seed": int(seed),
        "log2_n": int(log2_n),
        "N": int(2 ** int(log2_n)),
        "k": len(space.names),
        "factor_names": space.names,
        "second_order": bool(second_order),
        "block_size": block_size(len(space.names), second_order),
        "matrix_labels": matrix_labels(space.names, second_order),
        "n_runs": len(table),
        "salib_version": importlib.metadata.version("SALib"),
        "grid_shape": list(geometry.shape),
        "seed_bbox_lo": geometry.bbox_lo.tolist(),
        "seed_bbox_hi": geometry.bbox_hi.tolist(),
        "n_seedable_voxels": geometry.n_voxels,
        "seed_min_tissue_fraction": min_tissue_fraction,
        "chemo_total_dose": total_dose,
        "chemo_log_kill_range": list(log_kill_range),
        "growth_solver": GROWTH_SOLVER_NAME,
        "treatment": {
            **treatment,
            "n_fractions": n_fractions,
            "rt_total_dose_gy": treatment["rt_dose_per_fraction_gy"] * n_fractions,
        },
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": list(sys.argv),
    }
    write_design_outputs(sweep_dir, search_space_path, base, space, table, spec)
    return sweep_dir


def write_design_outputs(
    sweep_dir: Path,
    search_space_path: Path,
    base: Mapping[str, Any],
    space: SearchSpace,
    table: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
) -> None:
    """Create the sweep directory and write search_space.json,
    base_config.json, spec.json, design.csv and configs/<run>.json."""
    sweep_dir.mkdir(parents=True, exist_ok=False)
    for sub in ("configs", "logs", "runs"):
        (sweep_dir / sub).mkdir()
    shutil.copyfile(search_space_path, sweep_dir / "search_space.json")
    write_config(base, sweep_dir / "base_config.json")
    write_json(sweep_dir / "spec.json", spec)
    write_csv(sweep_dir / "design.csv", table)
    for record in table:
        write_config(run_config(base, space, space.solver_values(record)), sweep_dir / "configs" / f"{record['run_name']}.json")


# --- runs ---


def run_is_done(run_dir: Path) -> bool:
    """Whether runs/<run>/result.json exists and reports success."""
    record_path = run_dir / "result.json"
    if not record_path.is_file():
        return False
    try:
        return bool(read_json(record_path).get("success"))
    except (OSError, ValueError):
        return False


def run_records(run_dir: Path, growth_only: bool) -> dict[str, Any]:
    """
    The saved records of one run directory, as far as they exist: the
    fields run_status.csv and qoi.csv carry over.

    Args:
        run_dir: The run directory.
        growth_only: The mode the run was made in (spec.json's
            growth_only entry, which the design or the run pass records,
            see ``resolve_growth_only``): result.json is the growth stage's record in growth-only mode
            and the treated stage's otherwise. The solver name it records
            does not tell the two apart (both stages are FKPPSolver runs)
            and is carried over without being interpreted.

    Returns:
        success (False without a result.json reporting success), error,
        final_time, n_steps, dt, wall_time_s and solver of result.json (the
        treated stage, or the growth stage in growth-only mode);
        growth_dt / growth_n_steps of growth/result.json (result.json's own
        in growth-only mode) and treated_dt of result.json in two-stage
        mode; cavity_volume_mm3 / dose_volume_mm3 of treatment.json.
        Missing entries are None. A run that failed in its growth stage
        reports that stage's error, prefixed "growth stage:".
    """
    record: dict[str, Any] = {
        "success": False,
        "error": "no result.json (see log)",
        "solver": None,
        "final_time": None,
        "n_steps": None,
        "dt": None,
        "wall_time_s": None,
        "growth_dt": None,
        "growth_n_steps": None,
        "treated_dt": None,
        "cavity_volume_mm3": None,
        "dose_volume_mm3": None,
    }
    record_path = run_dir / "result.json"
    growth_path = run_dir / GROWTH_DIR / "result.json"
    if record_path.is_file():
        result = read_json(record_path)
        record.update(
            success=bool(result.get("success")),
            error=result.get("error") or "",
            solver=result.get(SOLVER_KEY),
            final_time=result.get("final_time"),
            n_steps=result.get("n_steps"),
            dt=result.get("dt"),
            wall_time_s=result.get("wall_time_s"),
        )
        if growth_only:  # the one stage
            record.update(growth_dt=result.get("dt"), growth_n_steps=result.get("n_steps"))
        else:
            record["treated_dt"] = result.get("dt")
    if growth_path.is_file():
        growth = read_json(growth_path)
        record.update(growth_dt=growth.get("dt"), growth_n_steps=growth.get("n_steps"))
        if not record_path.is_file() and not growth.get("success"):
            record["error"] = f"growth stage: {growth.get('error') or 'failed'}"
    treatment_path = run_dir / TREATMENT_FILE
    if treatment_path.is_file():
        treatment = read_json(treatment_path)
        record.update(
            cavity_volume_mm3=treatment.get("cavity_volume_mm3"), dose_volume_mm3=treatment.get("dose_volume_mm3")
        )
    return record


def run_subprocess(
    sweep_dir: Path,
    name: str,
    gpu: str | None,
    treatment: Mapping[str, float],
    keep_pre_resection_field: bool = True,
    growth_only: bool = False,
    snapshots: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """
    Run one design point in its own process (``run-one``) and read its
    result record back.

    Args:
        sweep_dir: The sweep directory.
        name: The run name.
        gpu: The CUDA device id of the slot, None for the CPU.
        treatment: The treatment derivation settings
            (``treatment_settings``).
        keep_pre_resection_field: See ``run_one``.
        growth_only: See ``run_one``.
        snapshots: The treated stage's snapshot offsets
            (``spec_snapshot_offsets``); none by default.

    Returns:
        A run_status.csv record (``STATUS_COLUMNS``; wall_time_s is the
        subprocess's). A run that failed in its growth stage reports that
        stage's error, prefixed "growth stage:".
    """
    run_dir = sweep_dir / "runs" / name
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "run-one",
        "--config",
        str(sweep_dir / "configs" / f"{name}.json"),
        "--run-dir",
        str(run_dir),
        "--cavity-threshold",
        str(treatment["cavity_threshold"]),
        "--rt-margin-mm",
        str(treatment["rt_margin_mm"]),
        "--rt-dose-per-fraction",
        str(treatment["rt_dose_per_fraction_gy"]),
        "--snapshots",
        format_snapshot_offsets(snapshots or {}),
    ]
    if not keep_pre_resection_field:
        command.append("--no-keep-pre-resection-field")
    if growth_only:
        command.append("--growth-only")
    env = dict(os.environ)
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if gpu is None:
        env["JAX_PLATFORMS"] = "cpu"
    else:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    start = time.perf_counter()
    with open(sweep_dir / "logs" / f"{name}.log", "w", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    own = {"run_name": name, "exit_code": code, "wall_time_s": round(time.perf_counter() - start, 3)}
    saved = run_records(run_dir, growth_only)
    return {key: own[key] if key in own else saved[key] for key in STATUS_COLUMNS}


def resolve_growth_only(sweep_dir: Path, spec: dict[str, Any], growth_only: bool) -> bool:
    """
    The mode of a run pass: spec.json's growth_only where the design
    recorded it (then a --growth-only request on a two-stage design is
    refused, and a two-stage request on a growth-only design follows the
    design); for a spec without the entry (an older design) the request,
    which is then recorded in spec.json.
    """
    if "growth_only" in spec:
        recorded = bool(spec["growth_only"])
        if growth_only and not recorded:
            raise ValueError(f"{sweep_dir} was designed as a two-stage sweep; --growth-only needs a growth-only design.")
        return recorded
    spec["growth_only"] = bool(growth_only)
    write_json(sweep_dir / "spec.json", spec)
    return bool(growth_only)


def run_sweep(
    sweep_dir: str | Path,
    gpus: Sequence[str],
    jobs_per_gpu: int = 1,
    keep_pre_resection_field: bool = True,
    growth_only: bool = False,
) -> dict[str, int]:
    """
    Run every design point that is not done yet, one subprocess per run,
    on the given GPU slots (a thread per slot pulling from a queue). The
    treatment derivation settings and the mode (two-stage or growth-only,
    ``resolve_growth_only``) come from the sweep's spec.json.

    Args:
        sweep_dir: The sweep directory of ``make_design``.
        gpus: CUDA device ids; empty for the CPU (JAX_PLATFORMS=cpu), then
            with jobs_per_gpu parallel workers.
        jobs_per_gpu: Slots per GPU.
        keep_pre_resection_field: Whether every run keeps its density at
            resection time (``run_one``).
        growth_only: Request the growth-only mode (must agree with the
            design, see ``resolve_growth_only``).

    Returns:
        Counts: skipped (already successful), ok, failed.
    """
    sweep_dir = Path(sweep_dir)
    spec = read_json(sweep_dir / "spec.json")
    treatment = spec_treatment_settings(spec)
    growth_only = resolve_growth_only(sweep_dir, spec, growth_only)
    snapshots = {} if growth_only else spec_snapshot_offsets(spec)
    pending: list[str] = []
    counts = {"skipped": 0, "ok": 0, "failed": 0}
    for record in read_csv(sweep_dir / "design.csv"):
        run_dir = sweep_dir / "runs" / record["run_name"]
        if run_is_done(run_dir):
            counts["skipped"] += 1
        else:
            if run_dir.exists():
                shutil.rmtree(run_dir)  # a partial run directory is redone
            pending.append(record["run_name"])
    slots: list[str | None] = [gpu for gpu in gpus for _ in range(jobs_per_gpu)] or [None] * max(1, jobs_per_gpu)
    queue: Queue[str] = Queue()
    for name in pending:
        queue.put(name)
    print(
        f"{len(pending)} runs to do ({counts['skipped']} done already) on "
        f"{len(slots)} slot(s): {'CPU' if not gpus else 'GPU ' + ','.join(gpus)}"
        f"{'; growth-only' if growth_only else ''}",
        flush=True,
    )
    status_path = sweep_dir / "run_status.csv"
    # An older run_status.csv keeps its columns (a resumed sweep appends).
    columns = list(STATUS_COLUMNS)
    if status_path.is_file() and status_path.stat().st_size:
        with open(status_path, newline="", encoding="utf-8") as existing:
            columns = next(csv.reader(existing))
    lock = threading.Lock()
    start = time.perf_counter()
    with open(status_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        if handle.tell() == 0:
            writer.writeheader()

        def worker(gpu: str | None) -> None:
            while True:
                try:
                    name = queue.get_nowait()
                except Empty:
                    return
                record = run_subprocess(sweep_dir, name, gpu, treatment, keep_pre_resection_field, growth_only, snapshots)
                with lock:
                    writer.writerow({key: _csv_cell(record.get(key)) for key in columns})
                    handle.flush()
                    counts["ok" if record["success"] else "failed"] += 1
                    done = counts["ok"] + counts["failed"]
                    status = "ok" if record["success"] else f"FAILED ({record['error']})"
                    print(f"  {name}: {status} in {record['wall_time_s']:.0f} s ({done}/{len(pending)})", flush=True)

        threads = [threading.Thread(target=worker, args=(gpu,), daemon=True) for gpu in slots]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    print(
        f"runs: {counts['ok']} ok, {counts['failed']} failed, {counts['skipped']} skipped, "
        f"{(time.perf_counter() - start) / 60:.1f} min",
        flush=True,
    )
    return counts


def growth_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """
    The growth stage's config of a run config: the entries of the treated
    config other than the treatment (tissue maps, dynamics, seed, grid,
    time step, stopping settings) with stopping_time = resection_time, so
    the stage ends at the moment of surgery, and no snapshots (the treated
    stage's are after resection). The treatment parameters and
    time_after_resection are dropped, so the stage runs with the solver's
    neutral treatment defaults: an untreated run.

    Args:
        config: A treated FKPPSolver config (``read_config``).

    Returns:
        The untreated FKPPSolver config, "solver" entry included.
    """
    keys = FKPPSolver.config_keys() - FKPPSolver.TREATMENT_KEYS - {"stopping_time", "time_after_resection", "snapshot_times"}
    growth: dict[str, Any] = {SOLVER_KEY: GROWTH_SOLVER_NAME}
    growth.update({key: value for key, value in config.items() if key in keys})
    growth["stopping_time"] = float(config["resection_time"])
    growth["snapshot_times"] = None
    return growth


def treatment_maps(
    density: NDArray,
    zooms: Sequence[float],
    cavity_threshold: float,
    rt_margin_mm: float,
    rt_total_dose_gy: float,
) -> tuple[NDArray, NDArray]:
    """
    The resection cavity and the total dose map of a cell density at
    resection_time.

    Args:
        density: The cell density on the full-resolution grid.
        zooms: Voxel size per axis in mm.
        cavity_threshold: The cavity is density >= it.
        rt_margin_mm: The dose region is the cavity grown by this margin:
            every voxel whose centre lies within it of a cavity voxel's
            centre (Euclidean distance in mm).
        rt_total_dose_gy: The dose of the region, the solver's TOTAL dose
            over all fractions.

    Returns:
        (cavity, dose): a boolean mask and a float32 map in Gy of the
        density's shape; both empty (all False, all zero) when no voxel
        reaches the threshold.
    """
    density = np.asarray(density, dtype=np.float64)
    if density.ndim != 3:
        raise ValueError(f"the density must be 3D, got shape {density.shape}.")
    cavity = density >= float(cavity_threshold)
    dose = np.zeros(density.shape, dtype=np.float32)
    if cavity.any():
        distance = distance_transform_edt(~cavity, sampling=np.asarray(zooms, dtype=np.float64))
        dose[distance <= float(rt_margin_mm)] = rt_total_dose_gy
    return cavity, dose


def align_treated_config(config: Mapping[str, Any], n_growth: int, dt: float) -> dict[str, Any]:
    """
    The treated stage's config stepped on the growth stage's grid of
    times: n_steps = n_growth + ceil(time_after_resection / dt), the
    horizon rounded up to (n_steps) dt, resection_time stated as the
    midpoint of step n_growth so that step fires the resection (see the
    module docstring).

    The growth stage's (n_growth, dt) may come from the base config's
    steps_per_day / dt (n_growth = ceil(resection_time steps_per_day),
    dt = resection_time / n_growth) or from the solver's stability
    estimate when that is stricter; either way the treated stage, given
    n_steps only, keeps the same dt, and its n_steps is at least its own
    stability estimate whenever n_growth is at least the growth stage's
    (both estimates are max(8 D T / dx^2 + 100, 1.1 rho T) in their
    horizon T, and n_growth (T_r + T_a) / T_r >= the treated estimate).

    Args:
        config: The run config (resection_cavity and rt_dose set).
        n_growth: The growth stage's step count.
        dt: The growth stage's step, days.

    Returns:
        The config with resection_time, time_after_resection and n_steps
        replaced and dt / steps_per_day unset.
    """
    n_growth, dt = int(n_growth), float(dt)
    if n_growth < 1 or not (np.isfinite(dt) and dt > 0):
        raise ValueError(f"the growth stage must have run: n_steps={n_growth}, dt={dt}.")
    n_after = int(np.ceil(float(config["time_after_resection"]) / dt - 1e-9))
    aligned = dict(config)
    aligned["resection_time"] = (n_growth - 0.5) * dt
    aligned["time_after_resection"] = (n_after + 0.5) * dt
    aligned["n_steps"] = n_growth + n_after
    aligned["dt"] = None
    aligned["steps_per_day"] = None
    return aligned


def round_field(
    volume: NDArray, mantissa_bits: int = FIELD_MANTISSA_BITS, floor: float = FIELD_FLOOR
) -> NDArray:
    """
    A density field rounded for storage: float32 with the mantissa rounded
    to mantissa_bits bits (round half to even) and every value below
    floor, negative values included, set to zero. The result is a plain
    float32 volume, so a NIfTI of it reads back without any decoding; the
    zeroed mantissa bits and the zeroed residue are what gzip removes
    (see FIELD_MANTISSA_BITS).

    Args:
        volume: The field, any float dtype.
        mantissa_bits: Mantissa bits kept, 1 to 23.
        floor: Values below it become zero.

    Returns:
        The rounded float32 field of volume's shape.
    """
    if not 1 <= mantissa_bits <= 23:
        raise ValueError(f"mantissa_bits must be 1 to 23, got {mantissa_bits}.")
    kept = np.where(np.asarray(volume) >= floor, volume, 0.0).astype(np.float32)
    if mantissa_bits == 23:
        return kept
    bits = np.ascontiguousarray(kept).view(np.uint32).astype(np.uint64)
    dropped = np.uint64(23 - mantissa_bits)
    one = np.uint64(1)
    half = one << (dropped - one)
    mask = ~((one << dropped) - one)
    # Round half to even: add half minus one plus the lowest kept bit,
    # then clear the dropped bits; a carry into the exponent is a
    # correct rounding up.
    rounded = (bits + half - one + ((bits >> dropped) & one)) & mask
    return rounded.astype(np.uint32).view(np.float32).reshape(kept.shape)


def _save_snapshots(run_dir: Path, result: Any, days: Mapping[str, float], affine: NDArray) -> dict[str, float]:
    """
    Save the treated stage's recorded snapshot frames: for every snapshot
    whose requested day (``snapshot_days``) the solver recorded
    (``Result.snapshot_times``; a frame after an early stop is missing),
    the cell density frame as run_dir/<name>_cell_density.nii.gz (float32,
    rounded for storage, the given affine).

    Returns:
        The recorded day by snapshot name, for the ones saved.
    """
    recorded_days = np.asarray(result.snapshot_times, dtype=np.float64)
    frames = result.time_series["cell_density"]
    recorded: dict[str, float] = {}
    for name, day in days.items():
        matches = np.flatnonzero(np.isclose(recorded_days, day, rtol=1e-9, atol=1e-9))
        if matches.size == 0:
            continue
        image = nib.Nifti1Image(round_field(frames[int(matches[0])]), affine)
        image.set_data_dtype(np.float32)
        nib.save(image, str(run_dir / SNAPSHOT_FILES[name]))
        recorded[name] = float(recorded_days[int(matches[0])])
    return recorded


def _print_stage(stage: str, result: Any) -> None:
    """The console line of one stage's Result."""
    status = "ok" if result.success else f"FAILED: {result.error}"
    print(
        f"{stage}: {status} (final_time={result.final_time:g}, n_steps={result.n_steps}, "
        f"wall={result.wall_time_s:.1f} s)",
        flush=True,
    )


def run_one(
    config_path: str | Path,
    run_dir: str | Path,
    cavity_threshold: float = CAVITY_THRESHOLD,
    rt_margin_mm: float = RT_MARGIN_MM,
    rt_dose_per_fraction: float = RT_DOSE_PER_FRACTION_GY,
    keep_pre_resection_field: bool = True,
    growth_only: bool = False,
    snapshots: Mapping[str, float] | None = None,
) -> int:
    """
    Solve one run config into run_dir in two stages: the growth stage
    (``growth_config``; its config and result record saved into
    run_dir/growth, not its volumes), its final density saved as
    pre_resection_cell_density.nii.gz (float32, the final field's
    affine) unless keep_pre_resection_field is off, the treatment maps
    derived from that density (``treatment_maps``, saved as
    resection_cavity.nii.gz, rt_dose.nii.gz and treatment.json) and the
    treated stage with those maps on the growth stage's time steps
    (``align_treated_config``; ``Result.save`` into run_dir without the
    initial state; its config.json references the maps) recording the
    snapshots (``snapshot_days``; each frame saved as
    <name>_cell_density.nii.gz, ``SNAPSHOT_FILES``, the days recorded in
    treatment.json). All saved density fields are rounded for storage
    (``round_field``); the maps and the treatment record derive from the
    unrounded density.

    In growth-only mode the growth stage is the run: ``Result.save`` of
    the growth stage into run_dir itself (config.json is the FKPPSolver
    config, final_cell_density.nii.gz its final density) and
    pre_resection_cell_density.nii.gz is a symlink to that field (with
    keep_pre_resection_field); no maps, no growth/ directory, no
    treatment.json.

    Args:
        config_path: The run config (resection_cavity and rt_dose null).
        run_dir: The run directory.
        cavity_threshold: See ``treatment_settings``.
        rt_margin_mm: See ``treatment_settings``.
        rt_dose_per_fraction: See ``treatment_settings``.
        keep_pre_resection_field: Whether the density at resection time
            is kept (about 0.5 MB per run on the atlas grid).
        growth_only: Skip the treated stage.
        snapshots: The treated stage's snapshot offsets after the sampled
            resection_time by name (``spec_snapshot_offsets``); none by
            default, ignored in growth-only mode.

    Returns:
        0 on success, 1 if either stage reports a failure.
    """
    treatment = treatment_settings(cavity_threshold, rt_margin_mm, rt_dose_per_fraction)
    snapshots = dict(snapshots or {})
    unknown = sorted(set(snapshots) - set(SNAPSHOT_FILES))
    if unknown:
        raise ValueError(f"snapshots: unknown name(s) {unknown}; the snapshots are {sorted(SNAPSHOT_FILES)}.")
    run_dir = Path(run_dir).resolve()
    config = read_config(config_path, solver=StuppFKPPSolver)
    given = [key for key in DERIVED_VOLUME_KEYS if config.get(key) is not None]
    if given:
        raise ValueError(f"run config {config_path} sets {given}, which the run derives; set them to null.")
    run_dir.mkdir(parents=True, exist_ok=True)
    growth_solver = FKPPSolver(growth_config(config))
    growth = growth_solver.solve()
    _print_stage("growth stage", growth)
    growth.initial_state = {}  # the seed is not kept, see the module docstring
    if growth_only:
        growth.final_state = {key: round_field(value) for key, value in growth.final_state.items()}
        growth.save(run_dir)
        if growth.success and keep_pre_resection_field:
            (run_dir / PRE_RESECTION_FILE).symlink_to(FINAL_FIELD_FILE)
        return 0 if growth.success else 1
    if not growth.success:
        growth.save(run_dir / GROWTH_DIR)  # the record, for run_status.csv
        return 1
    density = np.asarray(growth.final_state["cell_density"], dtype=np.float64)
    zooms = tuple(float(v) for v in growth_solver.params["voxel_size_mm"])
    affine = np.eye(4) if growth.affine is None else np.asarray(growth.affine, dtype=np.float64)
    if keep_pre_resection_field:
        # Written as Result.save writes the final field: float32, the affine.
        image = nib.Nifti1Image(round_field(density), affine)
        image.set_data_dtype(np.float32)
        nib.save(image, str(run_dir / PRE_RESECTION_FILE))
    n_fractions = len(config["rt_times"])
    total_dose = treatment["rt_dose_per_fraction_gy"] * n_fractions
    cavity, dose = treatment_maps(
        density, zooms, treatment["cavity_threshold"], treatment["rt_margin_mm"], total_dose
    )
    nib.save(nib.Nifti1Image(cavity.astype(np.uint8) * CAVITY_LABEL, affine), str(run_dir / CAVITY_FILE))
    nib.save(nib.Nifti1Image(dose, affine), str(run_dir / DOSE_FILE))
    voxel_volume = float(np.prod(zooms))
    n_cavity, n_dose = int(cavity.sum()), int(np.count_nonzero(dose))
    # The growth stage's record and config are kept in growth/, its
    # volumes are not (the density at surgery is the run directory's
    # pre-resection field, the seed is the treated stage's too).
    growth.final_state = {}
    growth.save(run_dir / GROWTH_DIR)
    record = {
        **treatment,
        "n_fractions": n_fractions,
        "rt_total_dose_gy": total_dose,
        "resection_time": float(config["resection_time"]),
        "growth_final_time": growth.final_time,
        "growth_n_steps": growth.n_steps,
        "growth_dt": growth.dt,
        "max_density_at_resection": float(density.max()),
        "voxel_volume_mm3": voxel_volume,
        "n_cavity_voxels": n_cavity,
        "n_dose_voxels": n_dose,
        "cavity_volume_mm3": voxel_volume * n_cavity,
        "dose_volume_mm3": voxel_volume * n_dose,
        "cavity_file": CAVITY_FILE,
        "dose_file": DOSE_FILE,
        "pre_resection_file": PRE_RESECTION_FILE if keep_pre_resection_field else None,
    }
    write_json(run_dir / TREATMENT_FILE, record)
    print(
        f"treatment: cavity {n_cavity} voxels (density >= {treatment['cavity_threshold']:g}, max "
        f"{record['max_density_at_resection']:.3f}), dose region {n_dose} voxels at {total_dose:g} Gy",
        flush=True,
    )
    config["resection_cavity"] = {"segmentation": str(run_dir / CAVITY_FILE), "label": CAVITY_LABEL}
    config["rt_dose"] = str(run_dir / DOSE_FILE)
    treated = align_treated_config(config, growth.n_steps, growth.dt)
    # The snapshot days on the treated stage's grid of times, from the
    # sampled resection_time (the schedule's, not the aligned one).
    days = snapshot_days(float(config["resection_time"]), snapshots, growth.dt)
    horizon = treated["resection_time"] + treated["time_after_resection"]
    late = {name: day for name, day in days.items() if day > horizon}
    if late:
        raise ValueError(f"the snapshots {late} lie beyond the treated stage's horizon {horizon:g}.")
    treated["snapshot_times"] = sorted(days.values()) if days else None
    result = StuppFKPPSolver(treated).solve()
    result.initial_state = {}  # the seed is not kept, see the module docstring
    result.final_state = {key: round_field(value) for key, value in result.final_state.items()}
    recorded = {} if result.snapshot_times is None else _save_snapshots(run_dir, result, days, affine)
    result.time_series = None  # written above, not by Result.save
    result.save(run_dir)
    _print_stage("treated stage", result)
    record.update(
        resection_step=int(growth.n_steps),
        resection_time_config=treated["resection_time"],
        time_after_resection_config=treated["time_after_resection"],
        growth_dt=growth.dt,
        treated_dt=result.dt,
        treated_n_steps=result.n_steps,
        snapshots={
            name: {
                "offset_days": float(snapshots[name]),
                "day": float(config["resection_time"]) + float(snapshots[name]),
                "requested_day": days[name],
                "recorded_day": recorded.get(name),
                "file": SNAPSHOT_FILES[name] if name in recorded else None,
            }
            for name in snapshots
        },
    )
    write_json(run_dir / TREATMENT_FILE, record)
    if recorded:
        print(
            "snapshots: " + ", ".join(f"{name} at day {day:.4f}" for name, day in recorded.items()),
            flush=True,
        )
    if result.dt is not None and abs(result.dt - growth.dt) > 1e-9 * growth.dt:
        print(
            f"WARNING: the treated stage's step {result.dt:g} differs from the growth stage's "
            f"{growth.dt:g} (the solver raised it to its stability estimate).",
            flush=True,
        )
    return 0 if result.success else 1


# --- quantities of interest ---


def compute_qois(
    density: NDArray,
    zooms: Sequence[float],
    seed_voxel: Sequence[int],
    wm: NDArray,
    tau_core: float = TAU_CORE,
    tau_edema: float = TAU_EDEMA,
) -> dict[str, float]:
    """
    The QoIs of one final cell-density field (see the module docstring).

    Args:
        density: The final cell density on the full-resolution grid.
        zooms: Voxel size per axis in mm.
        seed_voxel: The (projected) seed voxel index.
        wm: The white-matter probability map, same shape as density.
        tau_core: Density threshold of the core compartment.
        tau_edema: Density threshold of the edema compartment.

    Returns:
        The QoIs by name (``QOI_NAMES``); the mass-weighted ones are NaN
        below ``MASS_FLOOR_VOXELS`` voxel volumes of mass, and log10_mass
        is clamped at that floor (never NaN). Moments run over the nonzero
        voxels only, in one pass.
    """
    density = np.asarray(density, dtype=np.float64)
    wm = np.asarray(wm, dtype=np.float64)
    if wm.shape != density.shape:
        raise ValueError(f"white-matter map shape {wm.shape} differs from the field's {density.shape}.")
    zooms = np.asarray(zooms, dtype=np.float64)
    voxel_volume = float(np.prod(zooms))
    nonzero = np.nonzero(density > 0)
    c = density[nonzero]
    x = np.stack(nonzero, axis=1).astype(np.float64) * zooms  # voxel centres, mm
    x_seed = np.asarray(seed_voxel, dtype=np.float64) * zooms
    total = float(c.sum())
    mass = voxel_volume * total
    mass_floor = MASS_FLOOR_VOXELS * voxel_volume
    out: dict[str, float] = {
        "mass": mass,
        "log10_mass": float(np.log10(max(mass, mass_floor))),
        "voxel_volume": voxel_volume,
    }
    for label, tau in (("core", tau_core), ("edema", tau_edema)):
        selected = c >= tau
        n_selected = int(selected.sum())
        out[f"V_{label}"] = voxel_volume * n_selected
        out[f"log10_V_{label}"] = float(np.log10(voxel_volume * (n_selected + 1)))
        distances = np.linalg.norm(x[selected] - x_seed, axis=1)
        out[f"r95_{label}"] = float(np.percentile(distances, 95)) if n_selected else 0.0
        out[f"n_{label}"] = n_selected
    if total < MASS_FLOOR_VOXELS:
        out.update({key: np.nan for key in (*MASS_WEIGHTED_QOIS, "log10_anisotropy")})
        return out
    weights = c / total
    centroid = weights @ x
    offsets = x - centroid
    out["centroid_drift"] = float(np.linalg.norm(centroid - x_seed))
    out.update({key: float(centroid[axis]) for axis, key in enumerate(CENTROID_QOIS)})
    out["R_g"] = float(np.sqrt(weights @ np.einsum("ij,ij->i", offsets, offsets)))
    covariance = (offsets * weights[:, None]).T @ offsets
    eigenvalues = np.linalg.eigvalsh(covariance)
    anisotropy = float(eigenvalues[-1] / eigenvalues[0]) if eigenvalues[0] > 0 else np.nan
    out["anisotropy"] = anisotropy
    out["log10_anisotropy"] = float(np.log10(anisotropy)) if np.isfinite(anisotropy) else np.nan
    out["wm_fraction"] = float(weights @ wm[nonzero])
    return out


_WM_CACHE: dict[str, tuple[NDArray, tuple[float, float, float]]] = {}


def _load_wm(path: str) -> tuple[NDArray, tuple[float, float, float]]:
    """The white-matter map and its zooms, cached per process."""
    if path not in _WM_CACHE:
        image = nib.load(path)
        zooms = tuple(float(z) for z in image.header.get_zooms()[:3])
        _WM_CACHE[path] = (np.asarray(image.get_fdata(), dtype=np.float64), zooms)
    return _WM_CACHE[path]


def qoi_record(
    sweep_dir: Path,
    design_record: Mapping[str, Any],
    wm: NDArray,
    wm_zooms: Sequence[float],
    tau_core: float,
    tau_edema: float,
    growth_only: bool = False,
) -> dict[str, Any]:
    """
    The qoi.csv record of one run: the design bookkeeping, the carried
    columns of the saved records (``run_records``: final_time, n_steps,
    wall_time_s, the time stepping of both stages, the derived maps'
    volumes) and, for a successful run, the QoIs of its final field and,
    prefixed per snapshot (``SNAPSHOT_PREFIXES``: pre_, mid_crt_,
    end_crt_), of its snapshot fields (NaN, i.e. absent, for a run
    without that file: an older sweep, --no-keep-pre-resection-field or
    growth-only mode; qoi_summary.json counts them). The fields' shape
    and zooms must match the base config's white-matter map. growth_only
    is the sweep's mode, which ``run_records`` needs.
    """
    name = design_record["run_name"]
    run_dir = sweep_dir / "runs" / name
    record: dict[str, Any] = {
        "run_name": name,
        "index": int(design_record["index"]),
        "row": int(design_record["row"]),
        "matrix": design_record["matrix"],
        "success": False,
    }
    saved = run_records(run_dir, growth_only)
    record.update({key: saved[key] for key in CARRIED_COLUMNS})
    field_path = run_dir / FINAL_FIELD_FILE
    if not saved["success"] or not field_path.is_file():
        return record
    seed_voxel = tuple(int(design_record[f"seed_voxel_{ijk}"]) for ijk in "ijk")
    density, zooms = _load_field(field_path, wm.shape, wm_zooms)
    record.update(compute_qois(density, zooms, seed_voxel, wm, tau_core, tau_edema))
    for prefix, file in SNAPSHOT_PREFIXES.items():
        snapshot_path = run_dir / file
        if not snapshot_path.is_file():
            continue
        if snapshot_path.resolve() == field_path.resolve():  # growth-only: one field under two names
            snapshot = {key: record[key] for key in QOI_NAMES}
        else:
            snapshot_density, snapshot_zooms = _load_field(snapshot_path, wm.shape, wm_zooms)
            snapshot = compute_qois(snapshot_density, snapshot_zooms, seed_voxel, wm, tau_core, tau_edema)
        record.update({f"{prefix}{key}": value for key, value in snapshot.items()})
    record["success"] = True
    return record


def _load_field(path: Path, shape: Sequence[int], wm_zooms: Sequence[float]) -> tuple[NDArray, tuple[float, ...]]:
    """A saved density field and its zooms, checked against the base
    white-matter map's shape and zooms."""
    image = nib.load(str(path))
    zooms = tuple(float(z) for z in image.header.get_zooms()[:3])
    density = np.asarray(image.get_fdata(), dtype=np.float64)
    if density.shape != tuple(shape) or not np.allclose(zooms, wm_zooms, rtol=1e-4, atol=0):
        raise ValueError(
            f"{path}: shape {density.shape} / zooms {zooms} differ from the base "
            f"white-matter map's {tuple(shape)} / {tuple(wm_zooms)}."
        )
    return density, zooms


def _qoi_job(job: tuple[str, dict[str, Any], str, float, float, bool]) -> dict[str, Any]:
    """Worker of ``qoi_table``: (sweep_dir, design record, wm path, taus,
    growth-only mode)."""
    sweep_dir, design_record, wm_path, tau_core, tau_edema, growth_only = job
    wm, zooms = _load_wm(wm_path)
    return qoi_record(Path(sweep_dir), design_record, wm, zooms, tau_core, tau_edema, growth_only)


def qoi_table(
    sweep_dir: str | Path, tau_core: float = TAU_CORE, tau_edema: float = TAU_EDEMA, workers: int = 1
) -> list[dict[str, Any]]:
    """
    The QoIs of every run of a sweep directory, in design order. The
    sweep's mode (two-stage or growth-only), which tells what a run's
    result.json is, is read from spec.json's growth_only entry; a spec
    without the entry (a design older than it that no run pass has
    recorded a mode for) counts as two-stage. Nothing is written into the
    sweep directory: recording the mode in spec.json is left to the run
    pass (``resolve_growth_only``).

    Args:
        sweep_dir: The sweep directory.
        tau_core: Density threshold of the core compartment.
        tau_edema: Density threshold of the edema compartment.
        workers: Processes reading the fields (1: in this process).

    Returns:
        The qoi.csv records.
    """
    sweep_dir = Path(sweep_dir)
    design = read_csv(sweep_dir / "design.csv")
    wm_path = str(read_json(sweep_dir / "base_config.json")["white_matter_pbmap"])
    growth_only = bool(read_json(sweep_dir / "spec.json").get("growth_only", False))
    jobs = [(str(sweep_dir), record, wm_path, tau_core, tau_edema, growth_only) for record in design]
    records: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            iterator = pool.map(_qoi_job, jobs, chunksize=4)
            for record in iterator:
                records.append(record)
                if len(records) % 500 == 0:
                    print(f"  {len(records)}/{len(jobs)} fields read", flush=True)
    else:
        for job in jobs:
            records.append(_qoi_job(job))
            if len(records) % 500 == 0:
                print(f"  {len(records)}/{len(jobs)} fields read", flush=True)
    return records


ACCOUNTING_NOTE = (
    "Counts prefixed n_runs_ are runs (the unprefixed global counts are runs as "
    "well); counts prefixed n_blocks_ are Saltelli blocks of block_size runs. A "
    "block is dropped from a QoI's Sobol' analysis when any of its runs is failed "
    "or non-finite for that QoI, so ceil(n_runs_nan / block_size) <= "
    "n_blocks_dropped <= n_runs_nan + n_runs_failed. Extinct runs (mass at or "
    "below mass_floor) have a finite, floored log10_mass and non-finite "
    "mass-weighted QoIs, so they drop blocks for centroid_drift, R_g, "
    "the centroid components, log10_anisotropy and wm_fraction only. QoIs prefixed "
    "pre_, mid_crt_ and end_crt_ are those of the pre-resection field and of the "
    "treated stage's snapshots; a successful run without that file (an older "
    "sweep, growth-only mode) is NaN for all of them."
)


def _is_success(record: Mapping[str, Any]) -> bool:
    """The success flag of a qoi record, as a bool or as the CSV string."""
    value = record.get("success")
    return value is True or value == "True"


def qoi_values(records: Sequence[Mapping[str, Any]], qoi: str) -> dict[int, float]:
    """The values of one QoI column of the successful runs, by design
    index (NaN where the value is missing or non-finite)."""
    return {int(r["index"]): as_float(r.get(qoi)) for r in records if _is_success(r)}


def _dropped_blocks(values: Mapping[int, float], n_blocks: int, size: int) -> list[int]:
    """The blocks with any missing or non-finite value: THE rule of the
    response assembly and of the accounting."""
    return [
        block
        for block in range(n_blocks)
        if not all(np.isfinite(values.get(index, np.nan)) for index in range(block * size, (block + 1) * size))
    ]


def response_accounting(
    records: Sequence[Mapping[str, Any]], qoi: str, n_blocks: int, size: int
) -> dict[str, Any]:
    """
    The run/block accounting of one analysed QoI column.

    Args:
        records: The qoi.csv records (parsed or as CSV strings).
        qoi: The column.
        n_blocks: N, the number of blocks of the design.
        size: Rows per block (``block_size``).

    Returns:
        n_runs_total, n_runs_failed (no successful result), n_runs_nan
        (successful but non-finite), n_blocks_total, n_blocks_dropped,
        n_blocks_used and dropped_blocks, by the rule ``assemble_response``
        applies: a block is dropped iff any of its runs is missing, failed
        or non-finite for the QoI.
    """
    n_runs_total = n_blocks * size
    values = {index: value for index, value in qoi_values(records, qoi).items() if index < n_runs_total}
    dropped = _dropped_blocks(values, n_blocks, size)
    return {
        "n_runs_total": n_runs_total,
        "n_runs_failed": n_runs_total - len(values),
        "n_runs_nan": sum(1 for value in values.values() if not np.isfinite(value)),
        "n_blocks_total": n_blocks,
        "n_blocks_dropped": len(dropped),
        "n_blocks_used": n_blocks - len(dropped),
        "dropped_blocks": dropped,
    }


def accounting_line(qoi: str, accounting: Mapping[str, Any]) -> str:
    """The console line of one QoI's accounting."""
    return (
        f"  {qoi}: {accounting['n_runs_nan']} NaN runs, {accounting['n_runs_failed']} failed runs "
        f"-> {accounting['n_blocks_dropped']}/{accounting['n_blocks_total']} blocks dropped"
    )


def mean_run_wall_time(status_records: Sequence[Mapping[str, Any]]) -> float | None:
    """
    The mean wall_time_s of the run_status.csv records, over each run's
    last successful record (a redone run appends a new record): the whole
    run-one subprocess, both stages, compilation and file I/O included.
    None without successful records.
    """
    latest: dict[str, float] = {}
    for record in status_records:
        if _is_success(record):
            latest[record["run_name"]] = as_float(record.get("wall_time_s"))
    times = [value for value in latest.values() if np.isfinite(value)]
    return round(float(np.mean(times)), 3) if times else None


def qoi_summary(
    records: Sequence[Mapping[str, Any]],
    tau_core: float,
    tau_edema: float,
    n_blocks: int,
    size: int,
    status_records: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """
    The qoi_summary.json record: the global run counts (successes, empty
    compartments per threshold, NaN mass-weighted QoIs, extinct runs at or
    below the mass floor, runs whose derived cavity is empty, successful
    runs without a pre-resection field or without a treated-stage
    snapshot field), the mean wall time of a run-one subprocess
    (``mean_run_wall_time`` of the run_status.csv records) and, per
    analysed QoI, ``response_accounting``. The counts other than the
    snapshot ones are of the final field.
    """
    successes = [r for r in records if _is_success(r)]
    return {
        "_note": ACCOUNTING_NOTE,
        "n_runs": len(records),
        "n_success": len(successes),
        "n_failed": len(records) - len(successes),
        "mean_run_wall_time_s": mean_run_wall_time(status_records),
        "block_size": size,
        "n_blocks_total": n_blocks,
        "tau_core": tau_core,
        "tau_edema": tau_edema,
        "n_empty_core": sum(1 for r in successes if as_float(r["n_core"]) == 0),
        "n_empty_edema": sum(1 for r in successes if as_float(r["n_edema"]) == 0),
        "n_nan_mass_weighted": sum(1 for r in successes if not np.isfinite(as_float(r["centroid_drift"]))),
        "n_nan_anisotropy": sum(1 for r in successes if not np.isfinite(as_float(r["anisotropy"]))),
        "mass_floor_voxels": MASS_FLOOR_VOXELS,
        "n_runs_extinct": sum(
            1 for r in successes if as_float(r["mass"]) <= MASS_FLOOR_VOXELS * as_float(r["voxel_volume"])
        ),
        "n_runs_empty_cavity": sum(1 for r in successes if as_float(r.get("cavity_volume_mm3")) == 0),
        "n_runs_without_pre_resection_field": sum(
            1 for r in successes if not np.isfinite(as_float(r.get(f"{PRE_PREFIX}voxel_volume")))
        ),
        **{
            f"n_runs_without_{name}_field": sum(
                1 for r in successes if not np.isfinite(as_float(r.get(f"{name}_voxel_volume")))
            )
            for name in SNAPSHOT_FILES
        },
        "per_qoi": {qoi: response_accounting(records, qoi, n_blocks, size) for qoi in ANALYSED_QOIS},
    }


# --- Sobol' analysis ---


def assemble_response(
    values: Mapping[int, float], n_blocks: int, size: int
) -> tuple[NDArray, list[int], list[int]]:
    """
    Assemble a response in SALib's row order from values keyed by design
    index, dropping every block with a missing or non-finite value.

    Args:
        values: QoI value by design index (missing indices count as NaN).
        n_blocks: N, the number of blocks of the design.
        size: Rows per block (``block_size``).

    Returns:
        (Y, kept, dropped): the response of the kept blocks, concatenated
        in order, and the kept and dropped block indices.
    """
    dropped = _dropped_blocks(values, n_blocks, size)
    kept = [block for block in range(n_blocks) if block not in set(dropped)]
    chunks = [
        np.array([values[index] for index in range(block * size, (block + 1) * size)], dtype=np.float64)
        for block in kept
    ]
    response = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
    return response, kept, dropped


def sobol_indices(
    response: NDArray,
    names: Sequence[str],
    second_order: bool = False,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, NDArray]:
    """
    The Sobol' indices of a response in SALib's row order.

    SALib.analyze.sobol.analyze: the Saltelli et al. 2010 first-order and
    the Jansen 1999 total-order estimators; S1_conf / ST_conf are
    normal-approximation 95 % half-widths from the bootstrap standard
    deviation over resampled blocks. SALib treats seed 0 as "unseeded",
    so seed + 1 is passed.

    Args:
        response: Y, length N' (k + 2) (or N' (2k + 2)).
        names: Factor order.
        second_order: Whether the design holds the B_A rows (S2 is then
            returned as well).
        n_bootstrap: Bootstrap resamples of the confidence intervals.
        seed: Bootstrap seed.

    Returns:
        S1, S1_conf, ST, ST_conf (and S2, S2_conf), float64 arrays.
    """
    result = sobol_analyze.analyze(
        salib_problem(names),
        np.asarray(response, dtype=np.float64),
        calc_second_order=second_order,
        num_resamples=int(n_bootstrap),
        conf_level=0.95,
        seed=int(seed) + 1,
        print_to_console=False,
    )
    keys = ["S1", "S1_conf", "ST", "ST_conf"] + (["S2", "S2_conf"] if second_order else [])
    return {key: np.asarray(result[key], dtype=np.float64) for key in keys}


def base_rows_constant(response: NDArray, size: int) -> bool:
    """
    Whether the A and B rows of a response in SALib's row order (the
    first and the last row of every block of ``size`` rows) all hold one
    value. The estimators divide by the variance of those rows: with one
    value on all of them the indices are undefined, and SALib's
    estimators return a one-element array for the case, which numpy 2.4
    and later refuse to store as a scalar (SALib 1.5.2 raises).
    """
    blocks = np.asarray(response, dtype=np.float64).reshape(-1, size)
    return bool(np.ptp(blocks[:, [0, -1]]) == 0)


def analyze_response(
    values: Mapping[int, float],
    names: Sequence[str],
    n_blocks: int,
    second_order: bool = False,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any] | None:
    """
    Sobol' indices of one QoI with the block bookkeeping and the
    half-design convergence check.

    Returns:
        A record with the index arrays (S1, S1_conf, ST, ST_conf, S1_half,
        ST_half, S2/S2_conf with second_order), kept/dropped blocks and
        n_blocks_used; None if fewer than two blocks survive or the
        kept blocks' A and B rows all hold one value (zero variance: the
        indices are undefined, ``base_rows_constant``). The half-design
        indices are NaN when the first half is too small or constant in
        that sense.
    """
    size = block_size(len(names), second_order)
    response, kept, dropped = assemble_response(values, n_blocks, size)
    if len(kept) < 2 or base_rows_constant(response, size):
        return None
    indices: dict[str, Any] = sobol_indices(response, names, second_order, n_bootstrap, seed)
    n_half = len(kept) // 2
    if n_half >= 2 and not base_rows_constant(response[: n_half * size], size):
        half = sobol_indices(response[: n_half * size], names, second_order, n_bootstrap, seed)
        indices["S1_half"], indices["ST_half"] = half["S1"], half["ST"]
    else:
        indices["S1_half"] = indices["ST_half"] = np.full(len(names), np.nan)
    indices.update(kept_blocks=kept, dropped_blocks=dropped, n_blocks_used=len(kept), n_blocks_half=n_half)
    return indices


def analyze_sweep(
    sweep_dir: str | Path, n_bootstrap: int = DEFAULT_N_BOOTSTRAP, seed: int = DEFAULT_BOOTSTRAP_SEED
) -> dict[str, dict[str, Any]]:
    """
    Analyse every QoI of a sweep directory: sobol.csv, sobol_summary.json
    and the figures.

    Args:
        sweep_dir: The sweep directory with qoi.csv.
        n_bootstrap: Bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        The analysis records by QoI (``analyze_response``).
    """
    sweep_dir = Path(sweep_dir)
    spec = read_json(sweep_dir / "spec.json")
    names: list[str] = list(spec["factor_names"])
    qoi_records = read_csv(sweep_dir / "qoi.csv")
    results: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    n_blocks, size = int(spec["N"]), int(spec["block_size"])
    summary: dict[str, Any] = {"_note": ACCOUNTING_NOTE}
    summary.update({key: spec[key] for key in ("N", "k", "factor_names", "second_order", "salib_version")})
    summary.update(
        block_size=size, n_blocks_total=n_blocks, n_bootstrap=int(n_bootstrap), seed=int(seed),
        analysed_qois=list(ANALYSED_QOIS), qois={},
    )
    for qoi in ANALYSED_QOIS:
        accounting = response_accounting(qoi_records, qoi, n_blocks, size)
        print(accounting_line(qoi, accounting), flush=True)
        values = qoi_values(qoi_records, qoi)
        result = analyze_response(values, names, n_blocks, bool(spec["second_order"]), n_bootstrap, seed)
        if result is None:
            print(
                f"  {qoi}: fewer than two complete blocks, or one value on every A and B row (zero variance, the "
                "indices are undefined): skipped",
                flush=True,
            )
            summary["qois"][qoi] = {**accounting, "skipped": True}
            continue
        assert result["dropped_blocks"] == accounting["dropped_blocks"]  # one rule, two callers
        results[qoi] = result
        rows.extend(sobol_rows(qoi, names, result))
        summary["qois"][qoi] = qoi_summary_entry(names, result, accounting)
        ranking = ", ".join(summary["qois"][qoi]["ranking_ST"][:3])
        print(f"  {qoi}: {result['n_blocks_used']} blocks, sum S1 = {summary['qois'][qoi]['sum_S1']:.2f}, top ST: {ranking}", flush=True)
    write_csv(sweep_dir / "sobol.csv", rows, SOBOL_COLUMNS)
    if spec["second_order"]:
        write_csv(sweep_dir / "sobol_S2.csv", second_order_rows(names, results))
    write_json(sweep_dir / "sobol_summary.json", summary)
    make_figures(sweep_dir / "figures", results, names, spec, read_csv(sweep_dir / "design.csv"), qoi_records)
    return results


def sobol_rows(qoi: str, names: Sequence[str], result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The sobol.csv records of one QoI, one per factor."""
    return [
        {
            "qoi": qoi,
            "factor": name,
            "S1": float(result["S1"][i]),
            "S1_conf": float(result["S1_conf"][i]),
            "ST": float(result["ST"][i]),
            "ST_conf": float(result["ST_conf"][i]),
            "S1_half": float(result["S1_half"][i]),
            "ST_half": float(result["ST_half"][i]),
            "n_blocks_used": int(result["n_blocks_used"]),
        }
        for i, name in enumerate(names)
    ]


def second_order_rows(names: Sequence[str], results: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The sobol_S2.csv records: one per (qoi, factor pair)."""
    rows = []
    for qoi, result in results.items():
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                rows.append(
                    {
                        "qoi": qoi,
                        "factor_i": names[i],
                        "factor_j": names[j],
                        "S2": float(result["S2"][i, j]),
                        "S2_conf": float(result["S2_conf"][i, j]),
                    }
                )
    return rows


def qoi_summary_entry(
    names: Sequence[str], result: Mapping[str, Any], accounting: Mapping[str, Any]
) -> dict[str, Any]:
    """The sobol_summary.json entry of one QoI: the accounting of
    ``response_accounting`` copied as is, then the indices."""
    st, st_conf = result["ST"], result["ST_conf"]
    order = np.argsort(-st)
    finite_half = np.isfinite(result["ST_half"])
    return {
        **accounting,
        "n_blocks_half": int(result["n_blocks_half"]),
        "sum_S1": float(np.sum(result["S1"])),
        "S1": {name: float(result["S1"][i]) for i, name in enumerate(names)},
        "ST": {name: float(st[i]) for i, name in enumerate(names)},
        "ranking_ST": [names[i] for i in order],
        "ST_not_distinguishable_from_zero": [names[i] for i in range(len(names)) if st[i] - st_conf[i] <= 0],
        "max_abs_change_S1_half": float(np.max(np.abs(result["S1"] - result["S1_half"])[finite_half])) if finite_half.any() else None,
        "max_abs_change_ST_half": float(np.max(np.abs(st - result["ST_half"])[finite_half])) if finite_half.any() else None,
    }


# --- figures ---


def _save_figure(figure: Any, stem: Path) -> list[Path]:
    """Save a figure as PNG and PDF and close it."""
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    figure.savefig(paths[0], dpi=150)
    figure.savefig(paths[1])
    plt.close(figure)
    return paths


def make_figures(
    figure_dir: Path,
    results: Mapping[str, Mapping[str, Any]],
    names: Sequence[str],
    spec: Mapping[str, Any],
    design: Sequence[Mapping[str, str]],
    qoi_records: Sequence[Mapping[str, str]],
) -> list[Path]:
    """
    Write the figures: heatmaps of ST and S1 (factors x QoIs), a bar chart
    of S1 and ST with confidence whiskers per QoI, and a scatter grid of
    every QoI against every factor over the A and B rows.

    Returns:
        The files written.
    """
    figure_dir.mkdir(exist_ok=True)
    written: list[Path] = []
    if not results:
        return written
    for key in ("ST", "S1"):
        written += _save_figure(_heatmap(results, names, key), figure_dir / f"heatmap_{key}")
    for qoi, result in results.items():
        written += _save_figure(_bar_chart(qoi, names, result), figure_dir / f"bars_{qoi}")
    ab_indices = [int(r["index"]) for r in design if r["matrix"] in ("A", "B")]
    x_by_name = {name: {int(r["index"]): as_float(r[name]) for r in design} for name in names}
    factor_specs = spec["factors"]
    for qoi in results:
        y_by_index = {int(r["index"]): as_float(r.get(qoi)) for r in qoi_records if r.get("success") == "True"}
        figure = _scatter_grid(qoi, names, factor_specs, x_by_name, y_by_index, ab_indices)
        written += _save_figure(figure, figure_dir / f"scatter_{qoi}")
    return written


def _heatmap(results: Mapping[str, Mapping[str, Any]], names: Sequence[str], key: str) -> Any:
    """Factors x QoIs heatmap of one index (single-hue sequential map,
    values annotated)."""
    qois = list(results)
    matrix = np.array([[float(results[qoi][key][i]) for qoi in qois] for i in range(len(names))])
    figure, axis = plt.subplots(figsize=(1.0 + 0.75 * len(qois), 0.9 + 0.42 * len(names)))
    image = axis.imshow(np.clip(matrix, 0, 1), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(len(qois)), qois, rotation=45, ha="right", fontsize=8)
    axis.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(qois)):
            value = matrix[i, j]
            axis.text(
                j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                color="white" if value > 0.55 else COLOR_TEXT,
            )
    axis.set_title(f"Sobol' {key} index", fontsize=10)
    figure.colorbar(image, ax=axis, fraction=0.03, pad=0.02, label=key)
    figure.tight_layout()
    return figure


def _bar_chart(qoi: str, names: Sequence[str], result: Mapping[str, Any]) -> Any:
    """Grouped bars of S1 and ST per factor with 95 % whiskers."""
    positions = np.arange(len(names))
    width = 0.38
    figure, axis = plt.subplots(figsize=(1.5 + 0.55 * len(names), 3.6))
    axis.bar(
        positions - width / 2, result["S1"], width, yerr=result["S1_conf"], color=COLOR_S1,
        label="S1 (first order)", error_kw={"elinewidth": 1, "capsize": 2, "ecolor": COLOR_TEXT},
    )
    axis.bar(
        positions + width / 2, result["ST"], width, yerr=result["ST_conf"], color=COLOR_ST,
        label="ST (total order)", error_kw={"elinewidth": 1, "capsize": 2, "ecolor": COLOR_TEXT},
    )
    axis.axhline(0, color=COLOR_POINTS, linewidth=0.8)
    axis.set_xticks(positions, names, rotation=45, ha="right", fontsize=8)
    axis.set_ylabel("Sobol' index")
    axis.set_title(f"{qoi} ({result['n_blocks_used']} blocks, 95 % bootstrap whiskers)", fontsize=10)
    axis.legend(frameon=False, fontsize=8)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    return figure


def _binned_median(x: NDArray, y: NDArray, n_bins: int = 20) -> tuple[NDArray, NDArray]:
    """Median of y in equal-count bins along x (x-position: the bin's
    median x)."""
    order = np.argsort(x)
    bins = np.array_split(order, max(1, min(n_bins, len(order) // 10)))
    x_med = np.array([np.median(x[b]) for b in bins if len(b)])
    y_med = np.array([np.median(y[b]) for b in bins if len(b)])
    return x_med, y_med


def _scatter_grid(
    qoi: str,
    names: Sequence[str],
    factor_specs: Mapping[str, Mapping[str, Any]],
    x_by_name: Mapping[str, Mapping[int, float]],
    y_by_index: Mapping[int, float],
    indices: Sequence[int],
) -> Any:
    """One QoI against every factor over the given (A and B) rows,
    rasterised points with a binned-median line; log-x for log factors."""
    n_cols = min(4, len(names))
    n_rows = int(np.ceil(len(names) / n_cols))
    figure, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.6 * n_rows), squeeze=False)
    y = np.array([y_by_index.get(i, np.nan) for i in indices])
    for axis, name in zip(axes.flat, names):
        x = np.array([x_by_name[name].get(i, np.nan) for i in indices])
        valid = np.isfinite(x) & np.isfinite(y)
        axis.scatter(x[valid], y[valid], s=6, alpha=0.25, color=COLOR_POINTS, linewidths=0, rasterized=True)
        if valid.sum() >= 10:
            x_med, y_med = _binned_median(x[valid], y[valid])
            axis.plot(x_med, y_med, color=COLOR_ST, linewidth=2)
        if factor_specs[name]["scale"] == "log":
            axis.set_xscale("log")
        axis.set_xlabel(name, fontsize=8)
        axis.tick_params(labelsize=7)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.flat[len(names):]:
        axis.set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel(qoi, fontsize=8)
    figure.suptitle(f"{qoi} over the A and B rows ({int(np.isfinite(y).sum())} runs); line: binned median", fontsize=10)
    figure.tight_layout()
    return figure


# --- command line ---


def _add_design_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--search-space", default=str(DEFAULT_SEARCH_SPACE), help="search-space JSON")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="base config JSON")
    for key, path in DEFAULT_TISSUE_MAPS.items():
        parser.add_argument(
            f"--{key.replace('_', '-')}",
            default=str(path),
            help=f"NIfTI replacing the base config's {key} ('' keeps the base config's)",
        )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="parent of the sweep directory")
    parser.add_argument("--name", required=True, help="sweep directory name")
    parser.add_argument("--log2-n", type=int, default=DEFAULT_LOG2_N, help="N = 2 ** log2_n base points")
    parser.add_argument("--seed", type=int, default=DEFAULT_DESIGN_SEED, help="seed of the Sobol' sequence")
    parser.add_argument("--second-order", action="store_true", help="sample the B_A rows too (N (2k + 2) runs)")
    _add_growth_only_arg(parser)
    _add_treatment_args(parser)


def _add_growth_only_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--growth-only",
        action="store_true",
        help="growth stage only: no treated stage, no derived maps; the final field is the density at resection_time",
    )


def _add_treatment_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cavity-threshold",
        type=float,
        default=CAVITY_THRESHOLD,
        help="cell density at or above which a voxel at resection_time is resected",
    )
    parser.add_argument(
        "--rt-margin-mm", type=float, default=RT_MARGIN_MM, help="margin around the cavity of the dose region, mm"
    )
    parser.add_argument(
        "--rt-dose-per-fraction",
        type=float,
        default=RT_DOSE_PER_FRACTION_GY,
        help="dose per fraction in Gy; the dose map holds it times len(rt_times)",
    )


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gpus", default=DEFAULT_GPUS, help="comma-separated CUDA device ids; '' = CPU only")
    parser.add_argument(
        "--jobs-per-gpu", type=int, default=DEFAULT_JOBS_PER_GPU, help="slots per GPU (CPU: parallel workers)"
    )
    _add_keep_pre_resection_arg(parser)


def _add_keep_pre_resection_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--keep-pre-resection-field",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"keep every run's density at resection_time as runs/<run>/{PRE_RESECTION_FILE} (about 0.5 MB per run)",
    )


def _add_qoi_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tau-core", type=float, default=TAU_CORE, help="core density threshold")
    parser.add_argument("--tau-edema", type=float, default=TAU_EDEMA, help="edema density threshold")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="processes reading the fields")


def _add_analyze_args(parser: argparse.ArgumentParser, seed_flag: str) -> None:
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP, help="bootstrap resamples")
    parser.add_argument(seed_flag, dest="bootstrap_seed", type=int, default=DEFAULT_BOOTSTRAP_SEED, help="bootstrap seed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    _add_design_args(commands.add_parser("design", help="sample the design and write the run configs"))
    run = commands.add_parser("run", help="run the design points (resumable)")
    run.add_argument("--sweep-dir", required=True)
    _add_run_args(run)
    _add_growth_only_arg(run)
    one = commands.add_parser("run-one", help="solve one run config into a run directory (both stages)")
    one.add_argument("--config", required=True)
    one.add_argument("--run-dir", required=True)
    _add_treatment_args(one)
    one.add_argument(
        "--snapshots",
        default="",
        help=(
            "the treated stage's snapshots as name=days after resection_time, comma-separated "
            f"(names: {', '.join(SNAPSHOT_FILES)}; the run pass passes spec.json's); '' for none"
        ),
    )
    _add_keep_pre_resection_arg(one)
    _add_growth_only_arg(one)
    qoi = commands.add_parser("qoi", help="compute the QoIs of the finished runs")
    qoi.add_argument("--sweep-dir", required=True)
    _add_qoi_args(qoi)
    analyze = commands.add_parser("analyze", help="Sobol' indices and figures")
    analyze.add_argument("--sweep-dir", required=True)
    _add_analyze_args(analyze, "--seed")
    everything = commands.add_parser("all", help="design, run, qoi and analyze in one go")
    _add_design_args(everything)
    _add_run_args(everything)
    _add_qoi_args(everything)
    _add_analyze_args(everything, "--bootstrap-seed")
    return parser


def design_command(args: argparse.Namespace) -> Path:
    """The design subcommand: on the CPU (JAX_PLATFORMS=cpu while the
    solver is imported; the previous value is restored for the runs)."""
    previous = os.environ.get("JAX_PLATFORMS")
    os.environ["JAX_PLATFORMS"] = "cpu"
    try:
        sweep_dir = make_design(
            args.search_space,
            args.config,
            args.output_dir,
            args.name,
            args.log2_n,
            args.seed,
            args.second_order,
            args.cavity_threshold,
            args.rt_margin_mm,
            args.rt_dose_per_fraction,
            {key: getattr(args, key) for key in DEFAULT_TISSUE_MAPS},
            args.growth_only,
        )
    finally:
        if previous is None:
            os.environ.pop("JAX_PLATFORMS", None)
        else:
            os.environ["JAX_PLATFORMS"] = previous
    spec = read_json(sweep_dir / "spec.json")
    base = read_json(sweep_dir / "base_config.json")
    print(f"design directory: {sweep_dir}")
    print(f"tissue maps: {base['white_matter_pbmap']}, {base['gray_matter_pbmap']}")
    print(
        f"N = {spec['N']} (2^{spec['log2_n']}), k = {spec['k']}, {spec['n_runs']} runs "
        f"(seed {spec['seed']}, SALib {spec['salib_version']}"
        f"{', second order' if spec['second_order'] else ''})"
    )
    print(f"factors: {', '.join(spec['factor_names'])}")
    for name, group in spec["derived_groups"].items():
        taken = [*group.get("requires", []), *(f for f in group.get("optional", []) if f in spec["factor_names"])]
        requires = f" (with {', '.join(taken)})" if taken else ""
        print(f"derived group {name}: {', '.join(group['factors'])}{requires} -> {', '.join(group['derives'])}; {group['formula']}")
        for key, value in group.items():
            if key.endswith("_range"):
                label = key[: -len("_range")]
                if label == SEED_RATIO_COLUMN:
                    label = f"{SEED_RATIO_COLUMN} = {SEED_SIGMA_FACTOR} / {GROWTH_WIDTH_FACTOR}"
                print(f"  implied {label} in [{value[0]:.4g}, {value[1]:.4g}]")
    time_step = {key: value for key, value in spec["time_step"].items() if value is not None}
    print(f"time step: {time_step} (raised to the solver's stability estimate where that is stricter)")
    if spec["growth_only"]:
        print("growth-only: the growth stage is the run, no treated stage")
    print(
        f"seedable voxels: {spec['n_seedable_voxels']} in the box "
        f"{[round(v, 4) for v in spec['seed_bbox_lo']]} .. {[round(v, 4) for v in spec['seed_bbox_hi']]} "
        f"(fractions of the grid {spec['grid_shape']}; wm + gm >= {spec['seed_min_tissue_fraction']:g})"
    )
    schedule = spec["schedule"]
    print(
        f"horizon: resection_time + {schedule['time_after_resection']:g} days; schedule within it: "
        f"{schedule['n_chemo_sessions']} chemotherapy sessions ({schedule['n_chemo_sessions_dropped']} dropped, "
        f"{schedule['chemo_total_dose_dropped']:g} mg/m^2), {schedule['n_fractions']} fractions "
        f"({schedule['n_fractions_dropped']} dropped)"
    )
    low, high = spec["chemo_log_kill_range"]
    print(
        f"chemotherapy: total dose {spec['chemo_total_dose']:g} mg/m^2, total log kill "
        f"kill * dose / decay in [{low:.3g}, {high:.3g}] over the factor ranges"
    )
    treatment = spec["treatment"]
    if not spec["growth_only"]:
        print(
            f"treatment maps per run from the {spec['growth_solver']} growth stage at resection_time: cavity = "
            f"density >= {treatment['cavity_threshold']:g}, dose region = cavity + {treatment['rt_margin_mm']:g} mm at "
            f"{treatment['rt_total_dose_gy']:g} Gy ({treatment['n_fractions']} x {treatment['rt_dose_per_fraction_gy']:g} Gy)"
        )
        print(
            "snapshots (end of the day, days after resection_time): "
            + ", ".join(f"{name} +{offset:g}" for name, offset in spec["snapshots"].items())
        )
    return sweep_dir


def qoi_command(sweep_dir: Path, tau_core: float, tau_edema: float, workers: int) -> None:
    """The qoi subcommand: qoi.csv and qoi_summary.json."""
    spec = read_json(sweep_dir / "spec.json")
    records = qoi_table(sweep_dir, tau_core, tau_edema, workers)
    write_csv(sweep_dir / "qoi.csv", records, QOI_COLUMNS)
    status_path = sweep_dir / "run_status.csv"
    status_records = read_csv(status_path) if status_path.is_file() else []
    summary = qoi_summary(records, tau_core, tau_edema, int(spec["N"]), int(spec["block_size"]), status_records)
    write_json(sweep_dir / "qoi_summary.json", summary)
    print(
        f"qoi.csv: {summary['n_success']}/{summary['n_runs']} successful runs; empty core "
        f"{summary['n_empty_core']}, empty edema {summary['n_empty_edema']}, NaN mass-weighted "
        f"{summary['n_nan_mass_weighted']}, NaN anisotropy {summary['n_nan_anisotropy']}, extinct "
        f"{summary['n_runs_extinct']}, empty cavity {summary['n_runs_empty_cavity']}, without pre-resection "
        f"field {summary['n_runs_without_pre_resection_field']}; mean wall time "
        f"{summary['mean_run_wall_time_s']} s per run",
        flush=True,
    )
    for qoi, accounting in summary["per_qoi"].items():
        print(accounting_line(qoi, accounting), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run-one":
        try:
            return run_one(
                args.config,
                args.run_dir,
                args.cavity_threshold,
                args.rt_margin_mm,
                args.rt_dose_per_fraction,
                args.keep_pre_resection_field,
                args.growth_only,
                parse_snapshot_offsets(args.snapshots),
            )
        except Exception:  # noqa: BLE001 - the log gets the traceback, the parent the exit code
            traceback.print_exc()
            return 1
    if args.command == "design":
        design_command(args)
        return 0
    if args.command == "run":
        gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
        counts = run_sweep(args.sweep_dir, gpus, args.jobs_per_gpu, args.keep_pre_resection_field, args.growth_only)
        return 1 if counts["failed"] else 0
    if args.command == "qoi":
        qoi_command(Path(args.sweep_dir), args.tau_core, args.tau_edema, args.workers)
        return 0
    if args.command == "analyze":
        analyze_sweep(args.sweep_dir, args.n_bootstrap, args.bootstrap_seed)
        return 0
    # all
    sweep_dir = design_command(args)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    counts = run_sweep(sweep_dir, gpus, args.jobs_per_gpu, args.keep_pre_resection_field, args.growth_only)
    qoi_command(sweep_dir, args.tau_core, args.tau_edema, args.workers)
    analyze_sweep(sweep_dir, args.n_bootstrap, args.bootstrap_seed)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
