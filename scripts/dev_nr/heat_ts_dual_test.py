import numpy as np
import matplotlib.pyplot as plt
import time

from ulmRBM.fenicsx import norms, SpaceTimeKey
from ulmRBM.fenicsx.problems import *
from ulmRBM.solver import DirectSolver
from ulmRBM.fom import *
from ulmRBM.rom import *
from ulmRBM.reductors import greedy_rbm, primaldual_greedy_rbm

# def heat(K, nx, output_mode):
#     SPACE = SpaceTimeKey.SPACE
#     TIME  = SpaceTimeKey.TIME
#     B, f, U_fnx, V_fnx, l, s0 = simple_heat(K, nx, output_mode=output_mode)
#     U = norms.space_time(U_fnx, 
#                         [{TIME: 'l2',  SPACE: 'h10'}, 
#                          {TIME: 'h10', SPACE: 'h10 dual'}], 
#                         solver=DirectSolver(factorize=True))
#     V = norms.space_time(V_fnx, 
#                         [{TIME: 'l2',  SPACE: 'h10'}], 
#                         solver=DirectSolver(factorize=True))
#     fom_p = FOM(B, f, U, V, l, stability='direct', continuity='direct', solver=DirectSolver())
#     fom_pd = PrimalDualFOM(B, f, U, V, l, stability='direct', continuity='direct', solver=[DirectSolver(), DirectSolver()],)
#     # rom = ROM(fom, stability=ExactStability(fom), continuity=ExactContinuity(fom), solver=DirectSolver())
#     return fom_p, fom_pd, s0

def heat_timestepping(K, nx, output_mode, method):
    LI, LE, b, u0, t, W_fnx, M, A, l, s0 = simple_heat_timestepping(K, nx, output_mode=output_mode, method=method)
    W = norms.h10(W_fnx, DirectSolver(factorize=True))
    LI = ParametricGalerkinOperator(LI, W, stability='direct', continuity='direct')
    LE = ParametricGalerkinOperator(LE, W, stability='direct', continuity='direct')
    # fom = StationaryTimeSteppingGalerkinFOM(LI, LE, b, u0, t, l=l)
    fom_pd = PrimalDualStationaryTimeSteppingGalerkinFOM(LI, LE, b, u0, t, l, M, A)
    return fom_pd, b, LE 

#########################
# OVERALL CONFIG
#########################

K = 30
nx = [30, 30]

output_mode = 1
method = 'IE'

mu_range = [1e-2, 1]
N_test = 1000

fom_ts, rhs, LE = heat_timestepping(K, nx, output_mode, method)

mu_test = np.random.uniform(mu_range[0], mu_range[1], N_test)
err = np.zeros_like(mu_test)

for k in range(N_test):
    mu = mu_test[k]
    sol = fom_ts.solve(mu)
    primal = fom_ts.output(mu, sol)

    dual_sol = fom_ts.dual.solve(mu)
    rhs_mu = rhs(mu)
    dual = dual_sol.u[:,1] @ LE.B(mu) @ sol.u[:,0] + np.sum(np.sum(rhs_mu * dual_sol.u[:,1:]))
    
    err[k] = np.abs(primal-dual)

print(np.max(err))