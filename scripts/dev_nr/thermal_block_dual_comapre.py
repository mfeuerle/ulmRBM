import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
import time

from ulmRBM.core import NO_MU
from ulmRBM.fenicsx import utils, norms
from ulmRBM.fenicsx.problems import thermal_block
from ulmRBM.solver import DirectSolver, IterativeSolver
from ulmRBM.fom import GalerkinFOM, FOM, PrimalDualGalerkinFOM
from ulmRBM.rom import *
from ulmRBM.reductors import primaldual_greedy_rbm, greedy_rbm

nblocks = [2, 2]
mu_range = (0.05, 2.0)
n_dofs = [150, 150] # total dofs: n_dofs[0]*n_dofs[1]
solver_V = DirectSolver()
solver_B = DirectSolver()

tol = 1e-5
strong = False
ortho = True
N_train = 1000
N_test = 50
Nmax = 50

#########################
# FULL-ORDER MODEL
#########################

B, f, U, V, l, s0 = thermal_block(n_dofs, nblocks, output_mode=2)

print(f"System matrix shape: {B.shape}")
print(f"Number of affine terms in B: {len(B)}")
print(f"Number of affine terms in f: {len(f)}")
print(f"Number of affine terms in bcs: {sum(len(bc) for bc in U.bcs)}")

U_H10 = norms.h10(U, solver_V)
coercivity_analytic = lambda mu, *args: np.min(mu)
continuity_analytic = lambda mu, *args: np.max(mu)

fom_p = GalerkinFOM(B, f, U_H10, solver=solver_B, 
                stability =coercivity_analytic, 
                continuity=continuity_analytic,
                l=l)

fom_pd = PrimalDualGalerkinFOM(B, f, U_H10, l,
                               solver=[solver_B, solver_B],
                               stability =coercivity_analytic, 
                               continuity=continuity_analytic,)
    
#########################
# ROM: CONFIG
#########################

mu_train = np.asarray([np.random.uniform(*mu_range, size=nblocks) for _ in range(N_train)])

rom_p = GalerkinROM(fom_p, stability=ExactStability(fom_p), continuity=ExactContinuity(fom_p))
rom_pd_m0 = PrimalDualGalerkinROM(fom_pd, stability=ExactStability(fom_pd), continuity=ExactContinuity(fom_pd))
rom_pd_m1 = PrimalDualGalerkinROM(fom_pd, stability=ExactStability(fom_pd), continuity=ExactContinuity(fom_pd))

#########################
# ROM: BUILD
#########################

start_time = time.time()
err_decay_p = greedy_rbm(rom_p, mu_train, Nmax, tol, strong=strong, ortho=ortho)[1]
time_offline_p = time.time() - start_time

start_time = time.time()
err_decay_pd_m0 = primaldual_greedy_rbm(rom_pd_m0, mu_train, Nmax, tol, strong=strong, ortho=ortho, mu_select_mode=0)[1]
time_offline_pd_m0 = time.time() - start_time

start_time = time.time()
err_decay_pd_m1 = primaldual_greedy_rbm(rom_pd_m1, mu_train, Nmax, tol, strong=strong, ortho=ortho, mu_select_mode=1)[1]
time_offline_pd_m1 = time.time() - start_time

#########################
# TIME AND ERROR
#########################

mu_test = np.asarray([np.random.uniform(*mu_range, size=nblocks) for _ in range(N_test)])

s_fom_p = np.empty(N_test)
s_rom_p = np.empty(N_test)
s_fom_pd = np.empty(N_test)
s_rom_pd_m0 = np.empty(N_test)
s_rom_pd_m1 = np.empty(N_test)

err_exact_p = np.empty(N_test)
err_bound_p = np.empty(N_test)
err_exact_pd_m0 = np.empty(N_test)
err_bound_pd_m0 = np.empty(N_test)
err_exact_pd_m1 = np.empty(N_test)
err_bound_pd_m1 = np.empty(N_test)
err_diff_fom = np.empty(N_test)

start_time = time.time()
for i in range(N_test):
    s_fom_pd[i] = fom_pd.output(mu_test[i])
time_s_fom_pd = time.time() - start_time

start_time = time.time()
for i in range(N_test):
    s_fom_p[i] = fom_p.output(mu_test[i])
time_s_fom_p = time.time() - start_time

start_time = time.time()
for i in range(N_test):
    s_rom_pd_m0[i] = rom_pd_m0.output(mu_test[i])
time_s_rom_pd_m0 = time.time() - start_time

start_time = time.time()
for i in range(N_test):
    s_rom_pd_m1[i] = rom_pd_m1.output(mu_test[i])
time_s_rom_pd_m1 = time.time() - start_time

start_time = time.time()
for i in range(N_test):
    s_rom_p[i] = rom_p.output(mu_test[i])
time_s_rom_p = time.time() - start_time

for i in range(N_test):
    err_bound_p[i] = rom_p.output_error_bound(mu_test[i])
    err_bound_pd_m0[i] = rom_pd_m0.output_error_bound(mu_test[i])
    err_bound_pd_m1[i] = rom_pd_m1.output_error_bound(mu_test[i])
err_exact_p = np.abs(s_fom_p - s_rom_p)
err_exact_pd_m0 = np.abs(s_fom_pd - s_rom_pd_m0)
err_exact_pd_m1 = np.abs(s_fom_pd - s_rom_pd_m1)
err_diff_fom = np.abs(s_fom_p - s_fom_pd)

########################################
# Text Output
########################################

print("Primal:")
print(f"\tTime for building ROM: {time_offline_p:.2f}s")
print(f"\tFull-order dimension: {fom_p.shape}")
print(f"\tReduced-order dimension: {rom_p.shape}")
print(f"\tAverage time FOM solve: {time_s_fom_p/N_test}s")
print(f"\tAverage time ROM solve: {time_s_rom_p/N_test}s")
print(f"\tAverage speed up: {time_s_fom_p/time_s_rom_p}.1f")
print(f"\tMax output error: {np.max(err_exact_p):.2e}")
print(f"\tMax output error bound: {np.max(err_bound_p):.2e}")
print(f"\tMax overestimation of error: {np.max(err_bound_p / err_exact_p):.1f}")

print("Primal-dual Mode=0:")
print(f"\tTime for building ROM: {time_offline_pd_m0:.2f}s")
print(f"\tFull-order dimension: {fom_pd.shape}")
print(f"\tReduced-order dimension: {rom_pd_m0.shape}")
print(f"\tAverage time FOM solve: {time_s_fom_pd/N_test}s")
print(f"\tAverage time ROM solve: {time_s_rom_pd_m0/N_test}s")
print(f"\tAverage speed up: {time_s_fom_pd/time_s_rom_pd_m0}.1f")
print(f"\tMax output error: {np.max(err_exact_pd_m0):.2e}")
print(f"\tMax output error bound: {np.max(err_bound_pd_m0):.2e}")
print(f"\tMax overestimation of error: {np.max(err_bound_pd_m0 / err_exact_pd_m0):.1f}")

print("Primal-dual Mode=1:")
print(f"\tTime for building ROM: {time_offline_pd_m1:.2f}s")
print(f"\tFull-order dimension: {fom_pd.shape}")
print(f"\tReduced-order dimension: {rom_pd_m1.shape}")
print(f"\tAverage time FOM solve: {time_s_fom_pd/N_test}s")
print(f"\tAverage time ROM solve: {time_s_rom_pd_m1/N_test}s")
print(f"\tAverage speed up: {time_s_fom_pd/time_s_rom_pd_m1}.1f")
print(f"\tMax output error: {np.max(err_exact_pd_m1):.2e}")
print(f"\tMax output error bound: {np.max(err_bound_pd_m1):.2e}")
print(f"\tMax overestimation of error: {np.max(err_bound_pd_m1 / err_exact_pd_m1):.1f}")

########################################
# PLOT SOLUTION
########################################

fig = plt.figure()
fig.suptitle("Error")
plt.subplot(221)
plt.semilogy(range(N_test), tol*np.ones(N_test),'--',c='0.7')
plt.semilogy(range(N_test), err_exact_p,'ko:',label='err exact')
plt.semilogy(range(N_test), err_bound_p,'ro:',label='err bound')
plt.title("Primal")
plt.xlabel('test mu')
plt.legend()
plt.subplot(223)
plt.semilogy(range(N_test), tol*np.ones(N_test),'--',c='0.7')
plt.semilogy(range(N_test), err_exact_pd_m0,'ko:',label='err exact')
plt.semilogy(range(N_test), err_bound_pd_m0,'ro:',label='err bound')
plt.title("Primal-dual mode pd")
plt.xlabel('test mu')
plt.legend()
plt.subplot(224)
plt.semilogy(range(N_test), tol*np.ones(N_test),'--',c='0.7')
plt.semilogy(range(N_test), err_exact_pd_m1,'ko:',label='err exact')
plt.semilogy(range(N_test), err_bound_pd_m1,'ro:',label='err bound')
plt.title("Primal-dual mode out")
plt.xlabel('test mu')
plt.legend()

fig = plt.figure()
fig.suptitle("Error (bound) decay")
plt.semilogy(range(Nmax), tol*np.ones(N_test),'--',c='0.7')
plt.semilogy(err_decay_p,linestyle=':',marker='o',label='primal')
plt.semilogy(err_decay_pd_m0,linestyle=':',marker='o',label='primal-dual mode pd')
plt.semilogy(err_decay_pd_m1,linestyle=':',marker='o',label='primal-dual mode out')
plt.xlabel('ROM size')
plt.legend()

plt.show()

print("\nDone.")