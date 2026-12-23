import numpy as np
import matplotlib.pyplot as plt
import time

from ulmRBM.affine import wrap_affinelinear
from ulmRBM.fenicsx import norms, SpaceTimeKey
from ulmRBM.fenicsx.problems import *
from ulmRBM.solver import DirectSolver
from ulmRBM.fom import *
from ulmRBM.rom import *
from ulmRBM.rom.estimators import *
from ulmRBM.reductors import greedy_rbm, primaldual_pod_greedy_rbm

#########################
# OVERALL CONFIG
#########################

K = 40
nx = [30, 30]

output_mode = 1
method = 'IE'

mu_range = [1e-2, 1]
n_train = 1000

N_test = 10

##################################
# FOM
##################################

LI, LE, b, u0, t, W_fnx, A, M, l, s0 = simple_heat_timestepping(K, nx, output_mode=output_mode, method=method)
W = norms.h1(W_fnx, DirectSolver(factorize=True))
L2 = norms.l2(W_fnx, DirectSolver(factorize=True))
LI = ParametricGalerkinOperator(LI, W, stability='direct', continuity='direct', coercive=True)
LE = ParametricGalerkinOperator(LE, W, stability='direct', continuity='direct', coercive=True)
A_ = A
M_ = wrap_affinelinear(M)
A = ParametricGalerkinOperator(A, W, stability='direct', continuity='direct', coercive=True)
M = ParametricGalerkinOperator(M, L2, stability='direct', continuity='direct', coercive=True)

fom_ts = PrimalDualStationaryTimeSteppingGalerkinFOM(LI, LE, b, u0, t, l, M, A)

##################################
# ROM Setup
##################################

rom = PrimalDualSTSGalerkinROM(fom_ts,
                               LI_stability=ExactStability(LI),
                               LE_continuity=ExactContinuity(LE),
                               M_stability=ExactStability(M),
                               M_continuity=ExactContinuity(M),
                               A_stability=ExactStability(A))

mu_train = np.linspace(mu_range[0], mu_range[1], n_train)

err_decay = primaldual_pod_greedy_rbm(rom, mu_train, 15, strong=True)

##################################
# ROM Test
##################################

mu_test = np.random.uniform(mu_range[0], mu_range[1], N_test)
mu_test = np.sort(mu_test)

out = np.zeros_like(mu_test)
err_out_bound = np.zeros_like(mu_test)
out_primalonly = np.zeros_like(mu_test)
err_out_bound_primalonly = np.zeros_like(mu_test)
out_fom = np.zeros_like(mu_test)

for k in range(N_test):
    mu = mu_test[k]

    u_fom = fom_ts.solve(mu)
    u_rom = rom.solve(mu)

    err = rom.error(mu, u_rom, u_fom)
    err_bound = rom.error_bound(mu)

    err_primalonly = rom.error_state(mu, u_rom, u_fom)
    err_bound_primalonly = rom.error_bound_state(mu)

    if np.nanmin(err_bound - err)<0: raise ValueError('Primal bound < primal error.')

    z_fom = fom_ts.dual.solve(mu)
    z_rom = rom.dual.solve(mu)

    dual_err = rom.dual.error(mu, z_rom, z_fom)
    dual_err_bound = rom.dual.error_bound(mu)

    if np.nanmin(dual_err_bound - dual_err)<0: raise ValueError('Dual bound < dual error.')

    out[k] = rom.output(mu)
    out_primalonly[k] = super(type(rom), rom).output(mu)
    out_fom[k] = fom_ts.output(mu)

    err_out_bound[k] = rom.output_error_bound(mu)
    err_out_bound_primalonly[k] = super(type(rom), rom).output_error_bound(mu)

    fig = plt.figure()
    fig.suptitle(f"mu = {mu}")
    plt.subplot(121)
    plt.semilogy(u_fom.t, err,'ko:',label='err')
    plt.semilogy(u_fom.t, err_bound,'ro:',label='err bound')
    plt.xlabel('t')
    plt.legend()
    plt.title('Primal')
    plt.subplot(122)
    plt.semilogy(z_fom.t, dual_err,'ko:',label='err')
    plt.semilogy(z_fom.t, dual_err_bound,'ro:',label='err bound')
    plt.xlabel('t')
    plt.legend()
    plt.title('Dual')
    # plt.subplot(122)
    # plt.semilogy(u_fom.t, err_primalonly,'ko:',label='err')
    # plt.semilogy(u_fom.t, err_bound_primalonly,'ro:',label='err bound')
    # plt.xlabel('t')
    # plt.legend()
    # plt.title('Primal only')

fig = plt.figure()
fig.suptitle(f"Output")
# plt.subplot(221)
# plt.plot(mu_test, out,'ko:',label='rom')
# plt.plot(mu_test, out_fom,'bo:',label='fom')
# plt.xlabel('mu')
# plt.legend()
# plt.title('Primal-dual')
# plt.subplot(222)
# plt.plot(mu_test, out_primalonly,'ko:',label='rom')
# plt.plot(mu_test, out_fom,'bo:',label='fom')
# plt.xlabel('mu')
# plt.legend()
# plt.title('Primal only')
# plt.subplot(223)
plt.semilogy(mu_test, np.abs(out-out_fom),'ko:',label='err')
plt.semilogy(mu_test, err_out_bound,'ro:',label='err bound')
plt.semilogy(mu_test, np.abs(out_primalonly-out_fom),'bo:',label='err primalonly')
plt.xlabel('mu')
plt.legend()
# plt.subplot(224)
# plt.semilogy(mu_test, np.abs(out_primalonly-out_fom),'ko:',label='err')
# plt.semilogy(mu_test, err_out_bound_primalonly,'ro:',label='err bound')
# plt.xlabel('mu')
# plt.legend()

plt.show()