import numpy as np
import matplotlib.pyplot as plt
import time

from ulmRBM.affine import AffineFunction, AffineObject
from ulmRBM.fenicsx import norms
from ulmRBM.fenicsx.problems import simple_heat_timestepping
from ulmRBM.solver import DirectSolver
from ulmRBM.fom import *
from ulmRBM.rom import *
from ulmRBM.rom.estimators import *
from ulmRBM.reductors import pod_greedy_rbm

# Omega = [0, 1]
# nx = 500

Omega = [[0,0], [1,1]]
nx = [50,50]

I = [0,1]
K = 50

mu_range = (0.01, 1.0)

strong = True
ortho = True
N_train = 200
N_test = 20
Nmax = 20

#########################
# FOM
#########################

f = AffineFunction([1.0], [lambda t,x: np.ones(x.shape[1])])
u0 = AffineObject([1.0], [lambda x:  np.sin(np.pi*x[0])])

LI, LE, b, u0, t, W_fnx = simple_heat_timestepping(K, nx, f, u0)
W = norms.h10(W_fnx, DirectSolver())
LI = ParametricGalerkinOperator(LI, W, stability='direct', continuity='direct', coercive=True, solver=DirectSolver())
# LE = M - dt/2 A (Crank-Nicolson) is symmetric, but not coercive
LE = ParametricGalerkinOperator(LE, W, stability='direct', continuity='direct')

fom = StationaryTimeSteppingGalerkinFOM(LI, LE, b, u0, t)

def solve_fom(mu):
    u = fom.solve(mu)
    u_full = np.zeros((W_fnx.dim, len(u.t)))
    for k in range(len(u.t)):
        u_full[:,k] = W_fnx.set_dirichletbcs(mu, u.u[:,k])
    return TimeSteppingSolution(u.t, u_full)

print(f"FOM dimension: {fom.n}")
print(f"Number of time steps: {fom.K+1}")
print(f"Number of affine terms in LI: {len(LI.B)}")
print(f"Number of affine terms in LE: {len(LE.B)}")
print(f"Number of affine terms in b: {len(b)}")

#########################
# ROM: SETUP
#########################

mu_train = np.asarray([np.random.uniform(*mu_range) for _ in range(N_train)])

LI_coercivity = MinThetaStability(LI)
LE_continuity = SCMContinuity(LE, mu_train, eigenvalues='direct')

rom = StationaryTimeSteppingGalerkinROM(fom, state=TimeSteppingResidualStateEstimator(LI_coercivity, LE_continuity))

def solve_rom(mu):
    u = rom.reconstruct(mu)
    u_full = np.zeros((W_fnx.dim, len(u.t)))
    for k in range(len(u.t)):
        u_full[:,k] = W_fnx.set_dirichletbcs(mu, u.u[:,k])
    return TimeSteppingSolution(u.t, u_full)

#########################
# ROM: BUILD
#########################
start_time = time.time()

greedy_constant_estimator(LI_coercivity, mu_train, N=5)
greedy_constant_estimator(LE_continuity, mu_train, N=5)

ec_0 = LE_continuity(mu_range[0])/LI_coercivity(mu_range[0])
ec_1 = LE_continuity(mu_range[1])/LI_coercivity(mu_range[1])
print(f"Exponential coefficent C^E/beta^I ranges from {ec_1:.1f} to {ec_0:.1f}")
print(f"thus, expect the error bound at the final time to range between {ec_1**K:.2e} and {ec_0**K:.2e} times the initial error\n")

err_decay = pod_greedy_rbm(rom, mu_train, Nmax, strong=strong, ortho=ortho)[1]

time_buildin_rom = time.time() - start_time
print(f"Time for building ROM: {time_buildin_rom:.1f}s")


print(f"Full-order dimension: {fom.n}")
print(f"Reduced-order dimension: {rom.n}")


#########################
# TIME AND ERROR
#########################

mu_test = np.asarray([np.random.uniform(*mu_range) for _ in range(N_test)])

u_fom = np.empty(N_test, dtype=object)
u_rom = np.empty(N_test, dtype=object)
err_exact = np.empty((N_test, K+1))
err_bound = np.empty((N_test, K+1))

start_time = time.time()
for i in range(N_test):
    u_fom[i] = fom.solve(mu_test[i])
fom_time = time.time() - start_time
print(f"\nAverage time for FOM solve: {fom_time / N_test:.2e}s")

start_time = time.time()
for i in range(N_test):
    u_rom[i] = rom.solve(mu_test[i])
rom_time = time.time() - start_time
print(f"Average time for ROM solve: {rom_time / N_test:.2e}s")
print(f"Speedup: {fom_time / rom_time:.1f}x")

start_time = time.time()
for i in range(N_test):
    err_exact[i] = rom.error(mu_test[i], u_fom=u_fom[i])
error_exact_time = time.time() - start_time

start_time = time.time()
for i in range(N_test):
    err_bound[i] = rom.error_bound(mu_test[i])
error_bound_time = time.time() - start_time   
print(f"Average time for ROM solve + error bound: {(rom_time+error_bound_time) / N_test:.2e}s")
print(f"Speedup: {fom_time / (rom_time+error_bound_time):.1f}x")

print(f"\nMax error of ROM: {np.max(err_exact):.2e}")
print(f"Average error of ROM: {np.mean(err_exact):.2e}")

print(f"\nMax overestimation of error: {np.max(err_bound / err_exact):.2e}")
print(f"Average overestimation of error: {np.mean(err_bound / err_exact):.2e}")

########################################
# PLOT SOLUTION
########################################
mus = [mu_range[0], (mu_range[1]-mu_range[0])/2 + mu_range[0], mu_range[1]]

if np.isscalar(nx) or len(nx) == 1:
    T, X = np.meshgrid(t,W_fnx.space.mesh.geometry.x[:,0])
    for mu in mus:
        u_fom = solve_fom(mu)
        u_rom = solve_rom(mu)

        fig = plt.figure(fr'solution $\mu = {mu:.2f}$')
        ax = fig.add_subplot(1, 3, 1, projection='3d')
        ax.plot_surface(T, X, u_fom.u)
        ax.set_xlabel('$t$')
        ax.set_ylabel('$x$')
        ax.set_zlabel('$u(t,x)$')
        
        ax = fig.add_subplot(1, 3, 2, projection='3d')
        ax.plot_surface(T, X, u_rom.u)
        ax.set_xlabel('$t$')
        ax.set_ylabel('$x$')
        ax.set_zlabel('$u(t,x)$')
        
        ax = fig.add_subplot(1, 3, 3)
        ax.semilogy(t, rom.error(mu), "-")
        tmp = rom.error_bound(mu)
        idx = tmp < 1e100
        ax.semilogy(t[idx], tmp[idx], "--")
        ax.legend(['exact error', 'error bound'])
        ax.set_xlabel('$t$')
        ax.set_ylabel(r'$\|u^\delta(t) - u^N(t)\|$')
        
        plt.show(block=False)
else:
    for i,mu in enumerate(mus):
        fig = plt.figure(fr'error vs error-bound')
        ax = fig.add_subplot(1, 3, i+1)
        ax.title.set_text(fr'$\mu = {mu:.2f}$')
        ax.semilogy(t, rom.error(mu), "-")
        tmp = rom.error_bound(mu)
        idx = tmp < 1e100
        ax.semilogy(t[idx], tmp[idx], "--")
        ax.legend(['exact error', 'error bound'])
        ax.set_xlabel('$t$')
        ax.set_ylabel(r'$\|u^\delta(t) - u^N(t)\|$')
    plt.show(block=False)

########################################
# PLOT ERROR DECAY
########################################
    
start = 3
stop = len(err_decay)-1
C, b = np.polyfit(range(start,stop), np.log(err_decay[start:stop]), 1)
y_exp = np.exp(b) * np.exp(C * np.arange(start,stop))

plt.figure('error decay')
plt.semilogy(err_decay, label="POD-greedy error decay")
plt.semilogy(range(start,stop), y_exp, "--", label=fr"$e^{{{C:.3f}N}}$")
plt.xlabel('POD-greedy iteration $N$')
plt.ylabel('max. error over training set')
plt.legend()

plt.show()

print("\nDone.")