# mselec

Analysis of molten-salt electrolysis experiments on Al | melt | Al cells, mainly current-interrupt runs:

- **Read** data-logger records, find each current pulse and interrupt, and cut out the relaxations.
- **Fit** transport from the interrupts: mass-transfer coefficient K, boundary-layer thickness δ, diffusivity D_Al,
  ohmic resistance R_Ω, and the limiting current, with uncertainty.
- **Model** salt-film growth above the limiting current, the anode salt mass balance and the 3D current
  distribution in the test cell.
- **Rank baths** by the current they can sustain (with the companion thermodynamics package).

The thermodynamics come from [mqmqa-uncertainty-estimation](https://github.com/derek-slack/mqmqa-uncertainty-estimation)
(`mqmqa_uq`) through one file: an **activity table** (`.npz`) written by `mqmqa_uq`'s `export/jax_activity_table`.
No measurement data is included in this repository.

---

## Install

```bash
pip install "mselec @ git+https://github.com/derek-slack/molten-salt-electrolysis.git"
# extras: [bath] score_objective (installs mqmqa_uq), [laplace] pyamg for the 3D cell models, [test] pytest
```

Python ≥ 3.10. Dependencies: numpy, scipy, pandas, matplotlib, jax, diffrax and
[simul-solve](https://github.com/derek-slack/simul-solve-PDE) (the collocation/shooting solver behind the
full-transient fits), all installed automatically. `fit_elt_dshape` (and the FoKL option of `electrolysis_interrupt`)
also needs the FoKL-GPy fork, installed by hand.

For development: `git clone ...`, then `pip install -e ".[bath,laplace,test]"` and run `pytest`.

## Running the tools

Every script is a module with a command-line interface:

```bash
python -m mselec.data_prep.trim_interrupts RUN.CSV --pre 10 --post 120     # -> RUN_interrupts.csv.gz
python -m mselec.fit_elt RUN_interrupts.csv.gz --pulses 1-5 --table act.npz --T-C 650 --x-b 0.44 --c-T 3.0e4 --area 30e-4
python -m mselec.fit_elt --help
```

The classes and functions can also be imported, e.g. `from mselec import load_graphtec, ElectrochemicalSystem`.

---

## How the pieces fit together

```
 data-logger CSV (current, voltage, temperature)
        │ graphtec  (load, merge, find pulses, classify each interrupt)
        ├────────────────────────────────┐
        ▼                                ▼
 data_prep/trim_interrupts          graphtec.to_run → run.csv + run_meta.json
   → <run>_interrupts.csv.gz             │
        │                                ▼
        │                        Route A: inverse interrupt procedure (fast, analytic)
        │                          system.ElectrochemicalSystem + thermo_table (+ mc for uncertainty)
        ▼
 Route B: full-transient fits (physics model of each relaxation, JAX)
   electrolysis_interrupt (the model) → transient_fit (fit one window)
   → fit_elt (per pulse), fit_elt_joint (shared D), fit_elt_cathode, fit_elt_dshape (D varies with composition)
        │
        ├─► salt_film, salt_knee, anode_salt_balance   (behaviour above the limiting current)
        ├─► laplace_cell, laplace_conc                 (3D cell: effective area, cell constant, R_Ω)
        ├─► transient3d                                (3D cell, transient: the relaxations themselves)
        └─► plotting/*, diagnostics/*                  (figures and checks)

 activity table .npz (from mqmqa_uq) ──► thermo_table / load_gamma, used by both routes
 bath_objective, optimization/score_objective          (rank baths; score_objective needs mqmqa_uq)
```

- **Route A** is the procedure note's inverse method. It is fast, with closed-form steady states per interrupt, and
  `validation/validate_electrochem` checks it end to end on synthetic data from `simulate`.
- **Route B** fits the whole voltage relaxation with a two-boundary-layer diffusion-migration model. It is slower,
  but it separates D_Al from δ and handles composition-dependent transport. `electrolysis_recovery_shooting` checks it
  end to end on a simulated interrupt (about 10 s on a CPU).

### Files you provide

| File | Read by | Contents |
|---|---|---|
| logger export CSV | `graphtec`, `trim_interrupts`, `plotting/current_schedule` | Graphtec GL260 export: time, current, voltage, temperature |
| `<run>_interrupts.csv.gz` | `fit_elt*`, `salt_*`, plots, diagnostics | written by `trim_interrupts`: `pulse, status, t_star, t_rel, V, I` |
| `run.csv` + `run_meta.json` | Route A (`io.load_run`) | `t_s, V`; JSON with `T_K, x_b, w_O, area_m2, name, cycles=[{t_star, I_on, Q}]` |
| calibration CSV | Route A (`io.load_calib`) | `T_K, R_ohm, kappa_S_m` (reference melt) |
| activity table `.npz` | both routes | `x, T_C, gamma, lna` (+ draws); from `mqmqa_uq.export.jax_activity_table`, trimmed with `crop_activity_table` |

To read a different logger or format, change only `graphtec.py` or `io.py`; everything downstream uses their
outputs. Composition `x` is the AlF3 fraction on the charge-equivalent basis of the method note:
x = n_AlF3 / (n_AlF3 + n_R), with R counted per charge equivalent.

---

## Package layout

### `mselec/`: models, loaders and fits

| Module | Purpose |
|---|---|
| `graphtec` | Loads Graphtec GL260 exports, merges files, detects pulses and classifies interrupts; builds a `Run` |
| `io` | Loaders for calibration files and lab runs (defines the file formats) |
| `runs` | Data containers: `Run`, `InterruptCycle`, `InterruptResult` |
| `system` | `ElectrochemicalSystem`: the inverse interrupt procedure (K_c and R_Ω per interrupt) |
| `thermo_table` | Activity-table provider: Φ(x), Φ'(x) and the η integrals from Γ(x) |
| `mc` | Monte Carlo propagation of uncertainty through the inverse procedure |
| `simulate` | Synthetic lab run with known truth, in the real file format |
| `electrolysis_interrupt` | The two-boundary-layer relaxation model (JAX, collocation) |
| `transient_fit` | Fits one interrupt window with the model (single shooting) |
| `fit_elt` | Per-pulse full-transient fits of a run, with t_Al from conductivity |
| `fit_elt_joint` | Joint fit of several early pulses with one shared D_eff |
| `fit_elt_cathode` | Per-pulse cathode fits with the anode held at the first interrupt |
| `fit_elt_dshape` | Joint fit with a composition-dependent D_Al(Φ), a FoKL (BSS-ANOVA) expansion; needs the FoKL fork |
| `electrolysis_recovery_shooting` | Identifiability check: simulates a noisy interrupt and fits R, D_eff and δ back (no data needed) |
| `salt_film` | Porous salt film on the cathode above the limiting current: nucleation, growth, dissolution |
| `salt_knee` | Limiting current from the end of salt dissolution in each rest (needs no area, D or δ) |
| `anode_salt_balance` | Anode mass change predicted from the current record: Al dissolved vs salt left behind |
| `laplace_cell` | 3D current distribution in the cell: cell constant, effective area, where the current goes |
| `laplace_conc` | Same, with a concentration-overpotential boundary condition and an optional surface resistance (`--r-int`) |
| `transient3d` | 3D current-interrupt transients: the 1D layer model on every patch of the electrode surface, coupled through the 3D melt; fits and predicts the measured relaxations and hold voltages (`--check`: against the full 3D solve) |
| `bath_objective` | Transport-limited current of a bath from conductivity and Al transference |
| `crop_activity_table` | Crops an activity table to the composition range where Γ > 0 |
| `_util` | Small shared helpers (`parse_pulses`, `bin_mean`, `load_gamma`) |

### Subpackages

| Module | Purpose |
|---|---|
| `data_prep/trim_interrupts` | Cuts every interrupt out of a logger record into a small file |
| `validation/validate_electrochem` | End-to-end check of Route A on this machine (`--selftest` needs no data) |
| `optimization/score_objective` | Ranks baths by the thermodynamic current window (needs `mqmqa_uq`) |
| `plotting/current_schedule` | Every current segment of a raw record, to check nothing was missed |
| `plotting/compare_bracket_voltage` | Measured hold voltages (R_Ω and the overpotential 40 ms after the interrupt) against `laplace_conc` at several δ, one column per run |
| `plotting/elt_timeseries` | Per-interrupt voltages, overpotentials, R_Ω, K and surface compositions of one run |
| `plotting/plot_params_vs_i` | Fit results against current density, one colour per method |
| `plotting/plot_k_delta_r_vs_i` | K, δ and R_Ω per pulse against current density |
| `plotting/plot_single_relaxation` | One relaxation and its fit by each method |
| `plotting/plot_holdout_traces` | Fits with held-out pulses: trained vs predicted relaxations |
| `plotting/plot_dshape_fits` | Compares `fit_elt_dshape` fits: data, residuals, D(x) |
| `plotting/plot_film_dissolution` | Salt-film growth and dissolution, predicted vs measured |
| `plotting/plot_hold_traces` | Raw voltage during every hold and rest |
| `plotting/plot_param_sweeps` | Surface composition, concentration voltage and limiting current vs parameters |
| `diagnostics/film_checks` | Is the cathode surface past the liquidus; do relaxations show a film? |
| `diagnostics/memory_checks` | Does the cell remember earlier pulses? (model-free) |
| `diagnostics/analyze_hold_noise` | Voltage fluctuations during holds above the limiting current |
| `diagnostics/diag_solver` | Why forward solves fail at some parameter perturbations |

### `tests/`

`pytest` runs the suite, in a few seconds with no data needed:

| Test | Covers |
|---|---|
| `test_inverse` | Round trip of the inverse procedure on a closed-form model (also provides synthetic helpers) |
| `test_mc` | The Monte Carlo layer |
| `test_simulate` | Simulated runs analysed back to their own truth through the file loaders |
| `test_graphtec` | Logger parsing, file merging, pulse classification, `Run` construction |

---

## Conventions

- Imports use the package (`from mselec import ...`, `from mselec.fit_elt import ...`); scripts run with `python -m`.
- No measurement data, run files or results in the repository.
- Method details, equations and assumptions are in each module's docstring. Choices not fixed by the method are
  in `system.ProcedureConfig`, marked ASSUMED.

## Known issues

- Docstrings refer to a "method note", "procedure note" and "equations write-up" for equation numbers. These
  documents are not in the repository.
- `fit_elt_dshape` needs the FoKL-GPy fork, installed by hand.
- `transient3d` and `plotting/compare_bracket_voltage` read the hold time from the interrupts file, so trim with a
  `--pre` longer than the longest hold (plus 5 s for the open-circuit voltage before it).
- `transient3d` fits are slow on a CPU (a few seconds per forward solve of all pulses; the steady `--check` uses a
  hold of 30 diffusion times). A GPU helps.

## License

Copyright (c) 2026 Derek Slack. All rights reserved.

No license is granted at this time: the code may be read, but not used, copied, modified or distributed without
written permission from the author.
