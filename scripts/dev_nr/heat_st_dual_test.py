import numpy as np
import matplotlib.pyplot as plt
import time

from ulmRBM.fenicsx import norms, SpaceTimeKey
from ulmRBM.fenicsx.problems import *
from ulmRBM.solver import DirectSolver
from ulmRBM.fom import *
from ulmRBM.rom import *
from ulmRBM.reductors import greedy_rbm, primaldual_greedy_rbm

def heat(K, nx, output_mode):
    SPACE = SpaceTimeKey.SPACE
    TIME  = SpaceTimeKey.TIME
    B, f, U_fnx, V_fnx, l, s0 = simple_heat(K, nx, output_mode=output_mode)
    U = norms.space_time(U_fnx, 
                        [{TIME: 'l2',  SPACE: 'h10'}, 
                         {TIME: 'h10', SPACE: 'h10 dual'}], 
                        solver=DirectSolver(factorize=True))
    V = norms.space_time(V_fnx, 
                        [{TIME: 'l2',  SPACE: 'h10'}], 
                        solver=DirectSolver(factorize=True))
    fom_p = FOM(B, f, U, V, l, stability='direct', continuity='direct', solver=DirectSolver())
    fom_pd = PrimalDualFOM(B, f, U, V, l, stability='direct', continuity='direct', solver=[DirectSolver(), DirectSolver()],)
    # rom = ROM(fom, stability=ExactStability(fom), continuity=ExactContinuity(fom), solver=DirectSolver())
    return fom_p, fom_pd, s0

def heat_timestepping(K, nx, output_mode):
    LI, LE, b, u0, t, W_fnx, l, s0 = simple_heat_timestepping(K, nx, output_mode=output_mode)
    W = norms.h10(W_fnx, DirectSolver(factorize=True))
    LI = ParametricGalerkinOperator(LI, W, stability='direct', continuity='direct')
    LE = ParametricGalerkinOperator(LE, W, stability='direct', continuity='direct')
    fom = StationaryTimeSteppingGalerkinFOM(LI, LE, b, u0, t, l=l)
    fom_pd = PrimalDualStationaryTimeSteppingGalerkinFOM(LI, LE, b, u0, t, l=l)
    return fom, fom_pd

#########################
# OVERALL CONFIG
#########################

K = 30
nx = [30, 30]

output_mode = 1

mu_range = [1e-2, 1]
N_train = 500
Nmax = 40
tol = 1e-5
N_test = 50
strong = False
ortho = True

#########################
# FOM: CONFIG
#########################

print("Config FOMs ...")

_, fom_st, _ = heat(K, nx, output_mode)
_, fom_ts = heat_timestepping(K, nx, output_mode)

# cranck-nicolson coincides with space time: use faster solver
err_primal = lambda mu: fom_st.U.norm(mu, fom_st.solve(mu) - fom_ts.solve(mu).u[:,1:].flatten())
err_dual = lambda mu: fom_st.dual.U.norm(mu, fom_st.dual.solve(mu) - fom_ts.dual.solve(mu).u.flatten())

err_primal(1)

# #########################
# # ROM: CONFIG
# #########################

# print("Config ROMs ...")

# mu_train = np.linspace(mu_range[0], mu_range[1], N_train)

# rom_p = ROM(fom_p, stability=ExactStability(fom_p), continuity=ExactContinuity(fom_p))
# rom_pd_m0 = PrimalDualROM(fom_pd, stability=ExactStability(fom_pd), continuity=ExactContinuity(fom_pd))
# rom_pd_m1 = PrimalDualROM(fom_pd, stability=ExactStability(fom_pd), continuity=ExactContinuity(fom_pd))

# #########################
# # ROM: BUILD
# #########################

# start_time = time.time()
# err_decay_p = greedy_rbm(rom_p, mu_train, Nmax, tol, strong=strong, ortho=ortho, use_output=True)[1]
# time_offline_p = time.time() - start_time

# start_time = time.time()
# err_decay_pd_m0 = primaldual_greedy_rbm(rom_pd_m0, mu_train, Nmax, tol, strong=strong, ortho=ortho, mu_select_mode=0)[1]
# time_offline_pd_m0 = time.time() - start_time

# start_time = time.time()
# err_decay_pd_m1 = primaldual_greedy_rbm(rom_pd_m1, mu_train, Nmax, tol, strong=strong, ortho=ortho, mu_select_mode=1)[1]
# time_offline_pd_m1 = time.time() - start_time

#########################
# TIME AND ERROR
#########################

mu_test = np.random.uniform(mu_range[0], mu_range[1], N_test)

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




