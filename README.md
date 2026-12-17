# mselec

Molten-salt electrolysis analysis: current-interrupt (ELT) runs on Al | melt | Al cells, transport fits
(K, R_Omega, D_Al), salt-film growth above the limiting current, and 3D Laplace models of the test cell.

## Install

```bash
pip install -e .            # core
pip install -e ".[bath]"    # + score_objective (needs mqmqa_uq)
pip install -e ".[laplace]" # + pyamg for the 3D cell models
pip install -e ".[test]" && pytest
```

The collocation fits (`electrolysis_interrupt`, `transient_fit`, `electrolysis_recovery_shooting`) also need
`simul_solve`, and the FoKL option in `electrolysis_interrupt` needs the FoKL-GPy fork. Install both by hand for now.

## Inputs from mqmqa_uq

The thermodynamics enter through one file: an activity table `.npz` (x, T_C, gamma, lna) written by
`mqmqa_uq`'s `jax_activity_table.py`. Everything here reads that file; nothing else from the salt model is needed,
except `optimization/score_objective.py`.

## Layout

| Path | What |
|---|---|
| `mselec/` | Core models and fits: `graphtec` (GL260 loader), `system`, `runs`, `io`, `fit_elt*`, `transient_fit`, `electrolysis_interrupt`, `salt_film`, `salt_knee`, `laplace_cell`, `laplace_conc`, `bath_objective`, `simulate`, `mc` |
| `mselec/plotting/` | ELT figures |
| `mselec/diagnostics/` | Film, memory, hold-noise and solver checks |
| `mselec/validation/` | `validate_electrochem`: end-to-end check of the inverse procedure |
| `mselec/optimization/` | `score_objective`: bath ranking by thermodynamic current window |
| `mselec/data_prep/` | `trim_interrupts`: cut interrupts out of raw Graphtec logs |
| `tests/` | pytest suite |

No measurement data is included in this repository.
