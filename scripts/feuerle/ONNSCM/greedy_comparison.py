# Experiment E2: overall impact of the output error bounds, each approach with its full own machinery.
#
# For each bound (primal: std, pr, GO; primal-dual: std-pd, du) separately:
#   1. an own NaturalNormSCMCore, trained by the certified natural-norm SCM greedy (Chen 2016) on the indicator of the
#      estimator of the bound's own constant (std, std-pd: NaturalNormSCMStability; pr, GO, du: NaturalNormDualError;
#      during the training the basis is empty, so GO and du are trained on the indicator of C^pr),
#      (the primal-dual greedy also evaluates state bounds, by the NaturalNormSCMStability on the same core),
#      the training is the same for std and std-pd, and for pr, GO and du: it is done once per kind and the core is
#      shared (it is not changed after the training), its measured time is charged to each of them; GO and du get own
#      NaturalNormDualError on the trained core, as they follow a basis (their assembly is part of their greedy time),
#   2. a weak greedy for the reduced model driven by the bound itself (primal: greedy_rbm on the output bound;
#      primal-dual: primaldual_greedy_rbm, primal and dual parameter selected by the output bound),
# until the maximal bound on the training set, a tensor grid, is below the tolerance (or the training set is exhausted).
# We record the decay of the maximal bound and of the maximal true output error on the training set and the offline
# time: the whole training of the error estimator (core and estimator, incl. all LPs) plus the greedy. For the final
# reduced model we measure the online time per parameter (reduced solve and bound) on random parameters. The anchors
# cache their LP results per parameter, also within the weak greedy.
#
# Efficiency, without influence on the measured times: the FOM outputs of the training set are computed once, in
# parallel; the true errors are evaluated after each enrichment, and the time of this evaluation is not counted.
#
# The problem is defined in problem.py. Results are stored in greedy_comparison.dat (pickle), plotted by plot_greedy_comparison.py.

import ctypes
import multiprocessing as mp
import os
import pickle
import time
import warnings
from pathlib import Path

import numpy as np

from ulmRBM.rom import ROM, PrimalDualROM
from ulmRBM.rom.estimators import (NaturalNormSCMCore, NaturalNormSCMStability, NaturalNormDualError, StabilityDualError,
                                   ResidualStateEstimator, ResidualOutputEstimator, OrthogonalResidualOutputEstimator,
                                   PrimalDualResidualOutputEstimator, certified_natural_norm_scm_greedy)
from ulmRBM.reductors import greedy_rbm, primaldual_greedy_rbm

from problem import fom, sample, grid, settings

warnings.filterwarnings('ignore')

########################################
# Settings of the algorithms (the problem is defined in problem.py)
########################################

tol     = 1e-2       # target tolerance of the maximal output bound on the training set
n_time  = 20         # random parameters for the online times  (e.g. 100)
workers = max(1, int(0.9 * os.cpu_count()) - 1)   # processes for the untimed FOM outputs of the training set
n_grid  = 6          # points per parameter of the tensor grid, the training set of greedies and NN-SCM  (e.g. 8-10)
scm_tol, scm_global_tol = np.inf, 0.5   # NN-SCM training: local (an anchor is finished once its covered set stops growing) and global tolerance of the relative gap
# TODO test: limit of the rounds. The limit only affects the sharpness, the bounds are guaranteed for any number of
# rounds, and one round already gives tau_LB > 0 on the whole training set. With None, the training stops at scm_global_tol.
# Alternative to test: phi=lambda mu, mu_bar: 0.1, so that one round already gives tau_LB > 0.1 on the training set.
scm_rounds = 2
eigsh_options = dict(tol=1e-4, ncv=40)   # NN-SCM core: tau and box by shift-invert, error about tol * (eigenvalue - shift)
M       = 10          # nearest anchors evaluated online, further ones until enough have tau_LB > 0  (e.g. 10-20)

# TODO test: distance of the logarithms instead of the Euclidean distance to select the nearest anchors, since the
# parameter domain is logarithmic
# def log_dist(mu, mus):
#     return np.linalg.norm((np.log(np.asarray(mus)) - np.log(mu)).reshape(len(mus), -1), axis=1)

rng = np.random.default_rng(0)
mu_train = grid(n_grid)

########################################
# Untimed precomputation, in parallel: FOM outputs of the training set, for the true errors
########################################

def _single_thread_blas():
    r"""Restrict the BLAS (MKL or OpenBLAS) of a worker to one thread, so that the workers do not oversubscribe the cores."""
    for lib, name in (('libmkl_rt.so.2', 'MKL_Set_Num_Threads'), ('libmkl_rt.so', 'MKL_Set_Num_Threads'),
                      ('libopenblas.so.0', 'openblas_set_num_threads'), ('libscipy_openblas64_.so', 'scipy_openblas_set_num_threads64_')):
        try:
            getattr(ctypes.CDLL(lib), name)(1)
        except (AttributeError, OSError):
            pass

def _output(mu):
    return fom.output(mu, fom.solve(mu))

pool = mp.get_context('fork').Pool(workers, initializer=_single_thread_blas)
s_train = np.array(pool.map(_output, list(mu_train)))
pool.close()   # close and join instead of terminate, which makes PETSc report the signal
pool.join()
print("FOM outputs of the training set done", flush=True)

########################################
# One run per bound
########################################

primal = ['std', 'pr', 'GO']
pd = ['std-pd', 'du']

trainings = {}   # kind -> (core, trained estimator, training time), trained once per kind

def setup(x):
    r"""Own core (a copy of the trained one of its kind), the reduced model of ``x``, its estimator of the constant, the training time and the time of the setup of the estimator."""
    kind = 'stability' if x in ('std', 'std-pd') else 'dual'
    if kind not in trainings:
        tic = time.perf_counter()
        core = NaturalNormSCMCore(fom, M=M, box='exact', eigenvalues='shift-invert', tau='shift-invert', eigsh_options=eigsh_options)   # TODO test: dist=log_dist
        trained = NaturalNormSCMStability(core) if kind == 'stability' else NaturalNormDualError(core)
        certified_natural_norm_scm_greedy(trained, mu_train, scm_tol, scm_global_tol, max_rounds=scm_rounds)
        trainings[kind] = (core, trained, time.perf_counter() - tic)
        fom.U.dual.discard_factorization(last=True)   # U^{-1} is only needed for the norms gamma_q of the box
        if kind == 'stability':   # its bounds need no more solves with B(anchor): release the factorizations of the anchors
            fom.discard_factorization()
    core, trained, train_time = trainings[kind]
    tic = time.perf_counter()
    if kind == 'stability':
        dual = StabilityDualError(trained)
    else:
        dual = trained if x == 'pr' else NaturalNormDualError(core)
    dual.assemble()
    bound_time = time.perf_counter() - tic
    output = {'std': ResidualOutputEstimator, 'pr': ResidualOutputEstimator, 'GO': OrthogonalResidualOutputEstimator,
              'std-pd': PrimalDualResidualOutputEstimator, 'du': PrimalDualResidualOutputEstimator}[x](dual)
    if x in pd:   # the primal-dual greedy also evaluates the state bounds; they use the stability bound on the same core
        stability = trained if x == 'std-pd' else NaturalNormSCMStability(core)
        rom = PrimalDualROM(fom, output=output, state=ResidualStateEstimator(stability),
                            dual_state=ResidualStateEstimator(stability))
    else:
        rom = ROM(fom, output=output)
    return core, rom, dual, train_time, bound_time

results = {}

def save():
    r"""Store the results so far, called after each bound."""
    data = {
        'settings': settings | dict(tol=tol, n_train=len(mu_train), n_grid=n_grid, M=M, scm_tol=scm_tol, scm_global_tol=scm_global_tol,
                                    scm_rounds=scm_rounds),
        'primal': primal, 'pd': pd,
        'results': results,   # per bound: n, maximal bound and true error on the training set per iteration; training time of the
                              # error estimator (core_time), assembly specific to the bound (bound_time), anchors, total offline time, online times per parameter (solve, bound, sum)
    }
    path = Path(__file__).with_suffix('.dat')
    with open(path, 'wb') as file:
        pickle.dump(data, file)
    print(f"saved {path}: {list(results)}", flush=True)

for x in primal + pd:
    print(f"--- {x} ---", flush=True)
    core, rom, dual, core_time, setup_time = setup(x)

    # after each enrichment (primal-dual: after the dual one): maximal true output error on the training set; the
    # reduced model is assembled before, as the greedy needs it anyway, only the evaluation is not counted
    err, eval_time, bound_time = [], {'s': 0.0}, {'s': setup_time}   # bound_time: setup and assembly of the estimator of the constant
    def callback(r, mu, u_mu):
        if x in pd and r is not rom.dual:
            return
        tic = time.perf_counter()
        dual.assemble()   # part of rom.assemble(), done before to measure it
        bound_time['s'] += time.perf_counter() - tic
        rom.assemble()
        tic_eval = time.perf_counter()
        if x in pd:
            s_n = [rom.output(m, rom.solve(m), rom.dual.solve(m)) for m in mu_train]
        else:
            s_n = [rom.output(m, rom.solve(m)) for m in mu_train]
        err.append(np.max(np.abs(s_train - np.array(s_n))))
        eval_time['s'] += time.perf_counter() - tic_eval

    tic = time.perf_counter()
    N = len(mu_train)   # no limit of the basis size, only the tolerance stops the greedy
    if x in pd:
        flag, (bound, _, _), _ = primaldual_greedy_rbm(rom, mu_train, N, tol, mu_select_mode=1, display=True,
                                                       callback=callback)
    else:
        flag, bound, _ = greedy_rbm(rom, mu_train, N, tol, use_output=True, display=True, callback=callback)
    greedy_time = time.perf_counter() - tic - eval_time['s'] + setup_time
    print(f"n = {rom.shape[1]}, tolerance reached: {flag == 0}", flush=True)

    # online times of the final reduced model, reduced solve (primal-dual: both solves) and bound separately, on new
    # parameters (the anchors cache LPs)
    online_solve = online_bound = 0.0
    for m in sample(n_time, rng):
        tic = time.perf_counter()
        sol = (rom.solve(m), rom.dual.solve(m)) if x in pd else (rom.solve(m),)
        toc = time.perf_counter()
        rom.output_error_bound(m, *sol)
        online_bound += (time.perf_counter() - toc) / n_time
        online_solve += (toc - tic) / n_time
    print(f"online: solve {online_solve:.2e}s, bound {online_bound:.2e}s; greedy {greedy_time:.0f}s, of which assembly of the bound {bound_time['s']:.1f}s", flush=True)

    # bound[i], err[i]: maximal bound and maximal true output error on the training set for the basis size i + 1, nan if
    # not computed
    err = np.array([err[i] if i < len(err) else np.nan for i in range(len(bound))])
    results[x] = dict(n=np.arange(1, len(bound) + 1), bound=bound, err=err, n_final=rom.shape[1], reached=flag == 0,
                      online=online_solve + online_bound, online_solve=online_solve, online_bound=online_bound,
                      core_time=core_time, bound_time=bound_time['s'], n_anchors=len(core.anchors), total_time=core_time + greedy_time)
    save()
