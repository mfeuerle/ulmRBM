# Common test problem of fair_comparison.py and greedy_comparison.py: full-order model and parameter domain.
# Instationary thermal block, output: total heat leaving through the top.

import numpy as np

from ulmRBM.core import NO_MU
import ulmRBM.solver
from ulmRBM.solver import DirectSolver
from ulmRBM.products import MatrixInnerProduct
from ulmRBM.fenicsx import norms, SpaceTimeKey
from ulmRBM.fenicsx.problems import instationary_thermal_block
from ulmRBM.fom import PrimalDualFOM

ulmRBM.solver.settings.direct_backend = 'mumps'   # sparse LU/LDL^T by MUMPS (petsc4py), needed for tau='shift-invert'

SPACE = SpaceTimeKey.SPACE
TIME  = SpaceTimeKey.TIME

########################################
# Settings (in brackets: suggestion for a meaningful run)
########################################

n       = 29         # time cells K = n and space cells n x n, (n + 1) n^2 dofs  (e.g. 21: 10k, 36: 50k, 46: 100k dofs)
K, nh   = n, [n, n]
nblocks = [2, 2]     # thermal blocks (three layers), one parameter each   (e.g. [2, 2])
T       = 1.0        # final time
h       = 1.0        # heat flux entering at the bottom
mu_min, mu_max = 0.1, 10.0   # parameter range of each block

########################################
# Parameter domain
########################################

P = int(np.prod(nblocks))   # number of parameters

def sample(n, rng):
    r"""``n`` random parameters, log-uniform in the parameter domain, drawn with the generator ``rng``."""
    return 10**rng.uniform(np.log10(mu_min), np.log10(mu_max), (n, *nblocks))

def grid(n):
    r"""Tensor grid of the parameter domain, log-uniform with ``n`` points per parameter, incl. the corners."""
    points = np.logspace(np.log10(mu_min), np.log10(mu_max), n)
    return np.array(np.meshgrid(*[points] * P, indexing='ij')).reshape(P, -1).T.reshape(-1, *nblocks)

########################################
# Full-order model
########################################

B, f, U_fnx, V_fnx, l, s0 = instationary_thermal_block(K, nh, nblocks, T, h, output_mode=3)
U = norms.space_time(U_fnx, [{TIME: 'l2',  SPACE: 'h10'},
                             {TIME: 'h10', SPACE: 'h10 dual'},
                             {TIME: 'end', SPACE: 'l2'}], solver=DirectSolver())
V = norms.space_time(V_fnx, [{TIME: 'l2', SPACE: 'h10'}], solver=DirectSolver())
# sparse (CSR) matrices, sparse direct solvers, iterative eigenvalue solvers; U (with the dense H^{-1} part) stays a
# SchurInnerProduct, applied and inverted by sparse factorizations
V = MatrixInnerProduct(V(NO_MU).assemble().tocsr(), DirectSolver())
B = B.apply2data(lambda B_q: B_q.assemble().tocsr())

fom = PrimalDualFOM(B, f, U, V, l=l, stability='iterative', continuity='iterative', solver=DirectSolver())

settings = dict(problem='thermal block', K=K, nh=nh, nblocks=nblocks, T=T, mu_range=(mu_min, mu_max), dofs=fom.shape)
