# Numerical experiments: An improved output error bound for the Reduced Basis Method

Code and results of the numerical experiments in

> M. Feuerle and K. Urban, *An improved output error bound for the Reduced Basis Method*.

| Experiment | Script | In the paper |
|---|---|---|
| Comparison of the error bounds on common reduced models | [`fair_comparison.py`](fair_comparison.py) | Tables 1 and 2, Figure 1 |
| Weak greedy driven by each error bound | [`greedy_comparison.py`](greedy_comparison.py) | Table 3, Figure 2 |

Both use the instationary thermal block defined in [`problem.py`](problem.py).

| File | Content |
|---|---|
| `<experiment>.dat` | results (pickle) |
| `<experiment>.log` | output of the run |
| `plot_<experiment>.py` | plots the results to `<experiment>*.pdf` and prints them as a table |
| [`export_paper_data.py`](export_paper_data.py) | exports the results to [`paper_data`](paper_data) |
| [`paper_data`](paper_data) | text tables with all numbers used in the paper |

In the scripts, the bounds `std-pr` and `std-du` of the paper are called `std` and `std-pd`.

## Repeating the experiments

Set up the environment from the root of this repository:

```bash
conda env create -f environment.yml
conda activate ulmRBM
```

The results were computed with

| Package | Version |
|---|---|
| `python` | 3.12.13 |
| `numpy` | 2.4.3 |
| `scipy` | 1.17.1 |
| `mkl` (BLAS/LAPACK) | 2025.3.1 |
| `highspy` | 1.16.1 |
| `petsc`, `petsc4py` | 3.25.0 |
| `mumps-mpi` | 5.8.2 |
| `mpich` | 5.0.0 |
| `mpi4py` | 4.1.1 |
| `fenics-dolfinx`, `fenics-basix` | 0.10.0 |
| `fenics-ffcx` | 0.10.1 |
| `fenics-ufl` | 2025.2.1 |
| `matplotlib` | 3.10.8 |

Run both experiments one after the other, which overwrites the `.dat` and `.log` files:

```bash
cd scripts
./run_all.sh
```

Plot the results and export the data of the paper:

```bash
python plot_fair_comparison.py
python plot_greedy_comparison.py
python export_paper_data.py
```

The problem size is set by `n` in `problem.py`, with (n + 1) n² degrees of freedom. The experiments of the paper use `n = 29`, i.e. 25230. For a quick test, use e.g. `n = 5` and reduce `n_grid`, `N`, `n_eval` and `n_test` in the scripts.
