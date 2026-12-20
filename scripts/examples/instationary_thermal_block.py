import numpy as np
import pyvista as pv

from ulmRBM.solver import DirectSolver
from ulmRBM.fenicsx import utils, norms, SpaceTimeKey
from ulmRBM.fenicsx.problems import instationary_thermal_block
from ulmRBM.fom import FOM

SPACE = SpaceTimeKey.SPACE
TIME  = SpaceTimeKey.TIME

########################################
# Model Parameters
########################################

K       = 5        # time cells
nh      = [5, 5]  # space cells
nblocks = [2, 2]    # thermal blocks
T       = 1.0       # final time
h       = 1.0       # heat flux entering at the bottom

# h = lambda t, x: np.sin(np.pi * t) * np.ones(x.shape[1])

########################################
# Assemble discrete problem
########################################

# output_mode=3: total heat leaving through the top over (0,T)
B, f, U_fnx, V_fnx, l, s0 = instationary_thermal_block(K, nh, nblocks, T, h, output_mode=3)

# trial norm  ||u||^2_{L2(H10)} + ||u_t||^2_{L2(H^-1)} + ||u(T)||^2_{L2}
U = norms.space_time(U_fnx, [{TIME: 'l2',  SPACE: 'h10'},
                             {TIME: 'h10', SPACE: 'h10 dual'},
                             {TIME: 'end', SPACE: 'l2'}], solver=DirectSolver())
V = norms.space_time(V_fnx, [{TIME: 'l2', SPACE: 'h10'}], solver=DirectSolver())

fom = FOM(B, f, U, V, l=l, stability='direct', continuity='direct', solver=DirectSolver())

########################################
# Solve
########################################

mu = np.ones(nblocks)
u  = fom.solve(mu)
s  = fom.output(mu, u) + s0(mu)
print(f"mu = {mu.ravel()}: heat through top = {s:.6f}, heat in at bottom = {h * T:.6f}")
print(f"stability = {fom.stability(mu):.4f}, continuity = {fom.continuity(mu):.4f}")

mu = np.array([[1.0, 1.0], [0.1, 0.1]])   # poorly conducting upper half
u  = fom.solve(mu)
s  = fom.output(mu, u) + s0(mu)
print(f"mu = {mu.ravel()}: heat through top = {s:.6f}")
print(f"stability = {fom.stability(mu):.4f}, continuity = {fom.continuity(mu):.4f}")

########################################
# Plot solution at final time
########################################

u = U_fnx.set_dirichletbcs(mu, u, True)
plotter = pv.Plotter()
utils.plot_pyvista(u[:, -1], U_fnx.space[SPACE], f"u(T), mu = {mu.ravel()}", plotter)
plotter.show()
