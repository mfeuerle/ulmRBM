# Experiment E1: fair comparison of the output error bounds on common reduced models and one common NN-SCM core.
#
# Two reduced basis hierarchies are built by strong greedies on the state errors, so the reduced models do not depend
# on any error bound: a primal one (for the primal output s_n = <l, u_n>) and a primal-dual one (primal and dual basis,
# for the primal-dual output). The bounds are only compared within each group. All bounds share one NaturalNormSCMCore,
# trained jointly for the stability and the primal dual norm estimator (the indicator of a dual norm estimator is the
# one of C^pr, also for GO and du). For the basis sizes n_eval we evaluate on an independent random test set,
# and at the final basis size also on a 1D parameter slice,
#
#   primal group:       true error rho and the bounds  std = ||r|| ||l|| / beta_LB,  pr = ||r|| C^pr-bound,
#                       GO = ||r|| C^GO-bound (Galerkin orthogonality),
#   primal-dual group:  true error rho and the bounds  std-pd = ||r|| ||r_dual|| / beta_LB,  du = ||r|| C^du-bound,
#
# and on the test set the same bounds with the exact constants instead of their SCM bounds,
#   std exact = ||r|| ||l|| / beta,  pr exact = ||r|| ||B^{-*} l||,  GO exact = ||r|| min_v ||B^{-*} l - V_n v||,
#   std-pd exact = ||r|| ||r_dual|| / beta,  du exact = ||r|| ||B^{-*} r_dual||,
# to split each effectivity bound / rho into the loss of the SCM (bound / exact) and the structural loss of the
# estimate (exact / rho); e.g. std exact / pr exact = ||l|| / (beta ||B^{-*} l||) is the loss of the stability estimate.
# Times: shared offline cost (core training), individual offline cost of each bound (assembly on the core and after
# each basis update), online time per parameter (reduced solve, each bound) at the final basis size, measured on own
# fresh parameters (the anchors cache their LP results per parameter).
#
# Efficiency, without influence on the measured times: the FOM solutions of
# the training and evaluation parameters and the exact beta are computed once, in parallel; the exact dual norms come
# from the precomputed dual solutions.
#
# The problem is defined in problem.py. Results are stored in fair_comparison.dat (pickle), plotted by plot_fair_comparison.py.

import ctypes
import multiprocessing as mp
import os
import pickle
import time
import warnings
from pathlib import Path

import numpy as np

T0 = time.perf_counter()
def log(msg):
    print(f"{time.perf_counter() - T0:8.1f}s: {msg}", flush=True)

from ulmRBM.core import NO_MU
from ulmRBM.rom import ROM, PrimalDualROM
from ulmRBM.rom.estimators import (NaturalNormSCMCore, NaturalNormSCMStability, NaturalNormDualError,
                                   StabilityDualError, ResidualOutputEstimator, OrthogonalResidualOutputEstimator,
                                   PrimalDualResidualOutputEstimator, joint_natural_norm_scm_greedy)
from ulmRBM.reductors import greedy_rbm, primaldual_greedy_rbm

from problem import fom, mu_min, mu_max, nblocks, P, sample, grid, settings

warnings.filterwarnings('ignore')

########################################
# Settings of the algorithms (the problem is defined in problem.py)
########################################

N          = 100     # maximal basis size
n_eval     = range(10, N + 1, 10)   # basis sizes evaluated on the test set, the last one is N
n_slice    = 40      # points of the 1D slice                 (e.g. 100)
n_time     = 20      # fresh parameters per bound for the online times  (e.g. 100)
n_grid  = 6          # points per parameter of the tensor grid, the training set of greedies and NN-SCM  (e.g. 8-10)
n_test  = 100        # independent random test set, at most ~30% of the training set
workers    = max(1, int(0.9 * os.cpu_count()) - 1)   # processes for the untimed precomputations
scm_tol, scm_global_tol = np.inf, 0.5   # NN-SCM training: local (an anchor is finished once its covered set stops growing) and global tolerance of the relative gap
# TODO test: limit of the rounds. The limit only affects the sharpness, the bounds are guaranteed for any number of
# rounds, and one round already gives tau_LB > 0 on the whole training set. With None, the training stops at scm_global_tol.
# Alternative to test: phi=lambda mu, mu_bar: 0.1, so that one round already gives tau_LB > 0.1 on the training set.
scm_rounds = 3
eigsh_options = dict(tol=1e-4, ncv=40)   # NN-SCM core: tau and box by shift-invert, error about tol * (eigenvalue - shift)
M       = 8          # nearest anchors evaluated online, further ones until enough have tau_LB > 0  (e.g. 10-20)

# TODO test: distance of the logarithms instead of the Euclidean distance to select the nearest anchors, since the
# parameter domain is logarithmic
# def log_dist(mu, mus):
#     return np.linalg.norm((np.log(np.asarray(mus)) - np.log(mu)).reshape(len(mus), -1), axis=1)

rng = np.random.default_rng(0)
mu_train = grid(n_grid)
mu_test  = sample(n_test, rng)
# slice: first parameter varies, the others are fixed to 1
t_slice  = np.logspace(np.log10(mu_min), np.log10(mu_max), n_slice)
mu_slice = np.ones((n_slice, *nblocks))
mu_slice.reshape(n_slice, P)[:, 0] = t_slice

########################################
# Untimed precomputations, in parallel
########################################

def _single_thread_blas():
    r"""Restrict the BLAS (MKL or OpenBLAS) of a worker to one thread, so that the workers do not oversubscribe the cores."""
    for lib, name in (('libmkl_rt.so.2', 'MKL_Set_Num_Threads'), ('libmkl_rt.so', 'MKL_Set_Num_Threads'),
                      ('libopenblas.so.0', 'openblas_set_num_threads'), ('libscipy_openblas64_.so', 'scipy_openblas_set_num_threads64_')):
        try:
            getattr(ctypes.CDLL(lib), name)(1)
        except (AttributeError, OSError):
            pass

def _solutions(mu):
    return fom.solve(mu), fom.dual.solve(mu)

def _stability(mu):
    return fom.stability(mu)

def parallel(func, mus):
    pool = mp.get_context('fork').Pool(workers, initializer=_single_thread_blas)
    result = pool.map(func, list(mus))
    pool.close()   # close and join instead of terminate, which makes PETSc report the signal
    pool.join()
    return result

tic = time.perf_counter()
sol_train = parallel(_solutions, mu_train)
u_train = np.array([u for u, _ in sol_train])
z_train = np.array([z for _, z in sol_train])
mu_eval = np.concatenate([mu_test, mu_slice])
sol_eval = parallel(_solutions, mu_eval)
beta_test = np.array(parallel(_stability, mu_test))   # exact beta only for the exact-constant bounds on the test set
log("precomputations done")

def eval_set(mus, sols, betas=None):
    u = np.array([u for u, _ in sols])
    z = np.array([z for _, z in sols])
    return {'mu': mus, 'z': z, 'beta': betas,
            's': np.array([fom.output(mu, u_mu) for mu, u_mu in zip(mus, u)]),
            'C pr': np.array([fom.V.norm(NO_MU, z_mu) for z_mu in z])}   # ||B^{-*} l||_V = ||z||_V

sets = {'test': eval_set(mu_test, sol_eval[:n_test], beta_test),
        'slice': eval_set(mu_slice, sol_eval[n_test:])}

########################################
# Common core, trained jointly
########################################

core = NaturalNormSCMCore(fom, M=M, box='exact', eigenvalues='shift-invert', tau='shift-invert', eigsh_options=eigsh_options)   # TODO test: dist=log_dist
stability = NaturalNormSCMStability(core)
dual_pr = NaturalNormDualError(core)
_, train_times = joint_natural_norm_scm_greedy([stability, dual_pr], mu_train, scm_tol, scm_global_tol,
                                               max_rounds=scm_rounds)
n_anchors = len(core.anchors)
fom.U.dual.discard_factorization(last=True)   # U^{-1} is only needed for the norms gamma_q of the box
log(f"core trained: {n_anchors} anchors, times {train_times}")

# GO and du follow a basis (test basis, dual trial basis), so they need own estimators, also std and std-pd (no basis,
# dual trial basis). All of them use the trained core and stability estimator.
dual_go = NaturalNormDualError(core)
dual_du = NaturalNormDualError(core)
dual_std = StabilityDualError(stability)
dual_pdstd = StabilityDualError(stability)

offline = {'core': train_times['core'],   # eigenvalue problems and pool of the core
           'training': train_times['core'] + train_times['select'].sum() + train_times['assemble'].sum(),   # whole training
           'assemble': {'stability': train_times['assemble'][0], 'pr': train_times['assemble'][1]}}   # part of the training: assembly of the bounds std and pr
# additional offline time of each bound on top of the training (which contains the assembly of stability and dual_pr):
# its assembly on the trained core and after the basis updates
offline_ind = {x: 0.0 for x in ('std', 'pr', 'GO', 'std-pd', 'du')}
dual_of = {'std': dual_std, 'pr': dual_pr, 'GO': dual_go, 'std-pd': dual_pdstd, 'du': dual_du}

def assemble_estimators(variants):
    for x in variants:
        tic = time.perf_counter()
        dual_of[x].assemble()
        offline_ind[x] += time.perf_counter() - tic

########################################
# Reduced models, all bounds of a group linked to its model
########################################

primal = ['std', 'pr', 'GO']
pd = ['std-pd', 'du']
groups = {'primal': primal, 'pd': pd}
rom = ROM(fom)
pdrom = PrimalDualROM(fom)
est = {'std': ResidualOutputEstimator(dual_std),
       'pr': ResidualOutputEstimator(dual_pr),
       'GO': OrthogonalResidualOutputEstimator(dual_go),
       'std-pd': PrimalDualResidualOutputEstimator(dual_pdstd),
       'du': PrimalDualResidualOutputEstimator(dual_du)}
for x in primal:
    est[x].rom = rom
for x in pd:
    est[x].rom = pdrom
assemble_estimators(primal + pd)

########################################
# Evaluation
########################################

def evaluate(group, data, exact=True):
    r"""True errors and bounds of one group on one evaluation set, optionally the exact-constant bounds."""
    m = len(data['mu'])
    res = {key: np.zeros(m) for key in ['err'] + groups[group]}
    for i, mu in enumerate(data['mu']):
        z = data['z'][i]
        if group == 'primal':
            u = rom.solve(mu)
            res['err'][i] = abs(data['s'][i] - rom.output(mu, u))
            for x in primal:
                res[x][i] = est[x](mu, u)
            if exact:
                residual = res['std'][i] / dual_std(mu, 0)     # ||r||, as std = ||r|| ||l|| / beta_LB
                # exact constants: ||B^{-*} l||_V = ||z||_V and min_v ||B^{-*} l - V_n v||_V by projection of z
                W = np.asarray(rom.V_basis(mu))
                c = np.linalg.solve(fom.V.inner(NO_MU, W), fom.V.inner(NO_MU, W, z))
                res.setdefault('pr exact', np.zeros(m))[i] = residual * data['C pr'][i]
                res.setdefault('GO exact', np.zeros(m))[i] = residual * fom.V.norm(NO_MU, z - W @ c)
        else:
            u, z_n = pdrom.solve(mu), pdrom.dual.solve(mu)
            res['err'][i] = abs(data['s'][i] - pdrom.output(mu, u, z_n))
            for x in pd:
                res[x][i] = est[x](mu, u, z_n)
            if exact:
                residual = res['std-pd'][i] / dual_pdstd(mu, -z_n)   # std-pd = ||r|| ||r_dual|| / beta_LB
                res.setdefault('du exact', np.zeros(m))[i] = residual * fom.V.norm(NO_MU, z - pdrom.dual.U_basis @ z_n)
    if exact:   # std with beta instead of beta_LB
        x_std = 'std' if group == 'primal' else 'std-pd'
        res[x_std + ' exact'] = res[x_std] * np.array([stability(mu) for mu in data['mu']]) / data['beta']
    return res

results = {g: {'n': [], 'test': [], 'slice': None} for g in groups}
greedy_time = {}

def record(group, n):
    if n not in n_eval:
        return
    assemble_estimators(groups[group])
    log(f"{group}, n = {n}: evaluating test set" + (" and slice" if n == N else ""))
    results[group]['n'].append(n)
    results[group]['test'].append(evaluate(group, sets['test']))
    if n == N:
        results[group]['slice'] = evaluate(group, sets['slice'], exact=False)

def callback_primal(r, mu, u_mu):
    record('primal', rom.shape[1])

def callback_pd(r, mu, u_mu):
    if r is pdrom.dual:   # after the dual enrichment both bases have size n
        record('pd', pdrom.shape[1])

tic = time.perf_counter()
greedy_rbm(rom, mu_train, N, tol=0.0, strong=u_train, display=False, callback=callback_primal)
greedy_time['primal'] = time.perf_counter() - tic
tic = time.perf_counter()
primaldual_greedy_rbm(pdrom, mu_train, N, tol=0.0, strong=(u_train, z_train), display=False, callback=callback_pd)
greedy_time['pd'] = time.perf_counter() - tic
log("greedies and evaluations done")
fom.discard_factorization()   # the anchors are not changed any more and GO and du follow no further basis

# online times at the final basis size, each bound on own fresh parameters (the LP results of the anchors are cached)
online = {g: {} for g in groups}
for g in groups:
    for x in ['solve'] + groups[g]:
        mus = sample(n_time, rng)
        tic = time.perf_counter()
        for mu in mus:
            if g == 'primal':
                u = rom.solve(mu)
                if x != 'solve':
                    est[x](mu, u)
            else:
                u, z_n = pdrom.solve(mu), pdrom.dual.solve(mu)
                if x != 'solve':
                    est[x](mu, u, z_n)
        online[g][x] = (time.perf_counter() - tic) / n_time
    for x in groups[g]:
        online[g][x] -= online[g]['solve']   # without the reduced solve

########################################
# Save
########################################

def stack(group):
    return {x: np.array([r[x] for r in results[group]['test']]) for x in results[group]['test'][0]}

data = {
    'settings': settings | dict(N=N, n_train=len(mu_train), n_grid=n_grid, n_test=n_test, M=M, scm_tol=scm_tol, scm_global_tol=scm_global_tol,
                                scm_rounds=scm_rounds),
    'primal': primal, 'pd': pd,
    'n': {g: np.array(results[g]['n']) for g in groups},
    'test': {g: stack(g) for g in groups},              # [group][quantity][n, test parameter]
    'slice': {g: results[g]['slice'] for g in groups},  # [group][quantity][slice parameter], at n = N
    't_slice': t_slice,
    'n_anchors': n_anchors,
    'offline_shared': offline,          # core: eigenvalue problems; training: whole joint training incl. LPs (s)
    'offline_individual': offline_ind,  # per bound (s)
    'greedy_time': greedy_time,         # strong greedies incl. untimed evaluations (s)
    'online': online,                   # [group][solve or bound]: mean time per parameter at n = N (s)
}
path = Path(__file__).with_suffix('.dat')
with open(path, 'wb') as file:
    pickle.dump(data, file)
log(f"saved {path}")
