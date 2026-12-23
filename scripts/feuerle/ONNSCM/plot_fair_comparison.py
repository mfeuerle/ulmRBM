# Plots and table of experiment E1 (fair_comparison.py):
#   figure 1: median and maximal effectivity  Delta^x(mu) / rho(mu)  over the test set, over the basis size n,
#   figure 2: true output error rho(mu) and the bounds Delta^x(mu) along the 1D parameter slice at the final n,
#   table:    effectivities, split into SCM and structural factor, and the times, at basis size n (argument, default N).

import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

########################################
# Settings
########################################

n_table = None   # basis size of the table, None for the final one

name = 'fair_comparison'
path = Path(__file__).with_name(name + '.dat')
with open(path, 'rb') as file:
    d = pickle.load(file)

n_fix = n_table if n_table is not None else int(d['n']['primal'][-1])
i_fix = {g: int(np.flatnonzero(d['n'][g] == n_fix)[0]) for g in d['n']}

groups = [(r'primal output $s_n = \langle \ell, u_n \rangle$', d['primal'], 'primal'),
          (r'primal-dual output $s_n = \langle \ell, u_n \rangle - \langle r_n, z_{\tilde n} \rangle$', d['pd'], 'pd')]
color = {'std': 'C0', 'pr': 'C1', 'GO': 'C2', 'std-pd': 'C0', 'du': 'C1'}
bound = {   # the bound Delta^x = C^x-bound * delta^x
    'std':    r'$\|\ell\|_{U^\prime}\,\|r_n\|_{V^\prime} / \beta_{LB}$',
    'pr':     r'$\min_{\bar\mu} \|B(\bar\mu)^{-*}\ell\|_V / \tau^{LB}_{\bar\mu} \cdot \|r_n\|_{V^\prime}$',
    'GO':     r'$\min_{\bar\mu} \min_{v\in V_n} \|B(\bar\mu)^{-*}(\ell - B^* v)\|_V / \tau^{LB}_{\bar\mu} \cdot \|r_n\|_{V^\prime}$',
    'std-pd': r'$\|\tilde r_{\tilde n}\|_{U^\prime}\,\|r_n\|_{V^\prime} / \beta_{LB}$',
    'du':     r'$\min_{\bar\mu} \|B(\bar\mu)^{-*}\tilde r_{\tilde n}\|_V / \tau^{LB}_{\bar\mu} \cdot \|r_n\|_{V^\prime}$',
}
rho = r'$\varrho_n = |s - s_n|$'

########################################
# Figure 1: effectivity over n
########################################

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, (title, variants, g) in zip(axes, groups):
    for x in variants:
        eff = d['test'][g][x] / d['test'][g]['err']
        ax.semilogy(d['n'][g], np.median(eff, axis=1), '-o', color=color[x], label=f'median {x}, ' + r'$\Delta^{\rm ' + x + r'}_n / \varrho_n$ with $\Delta^{\rm ' + x + '}_n = $' + bound[x])
        ax.semilogy(d['n'][g], np.max(eff, axis=1), '--', color=color[x], label=f'max {x}')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('basis size $n$' + ('' if g == 'primal' else r' $= \tilde n$'))
    ax.grid(True, which='major', alpha=0.3)
    ax.legend(fontsize=8)
axes[0].set_ylabel(r'effectivity $\Delta_n / \varrho_n$ over the test set')
fig.tight_layout()
fig.savefig(path.with_name(name + '_effectivity.pdf'))

########################################
# Figure 2: 1D slice at the final n
########################################

n_last = int(d['n']['primal'][-1])
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
t = d['t_slice']
for ax, (title, variants, g) in zip(axes, groups):
    ax.loglog(t, d['slice'][g]['err'], 'k-', label='true error ' + rho)
    for x in variants:
        ax.loglog(t, d['slice'][g][x], '-o', color=color[x], markersize=4, label=r'$\Delta^{\rm ' + x + r'}_n = $' + bound[x])
    ax.set_title(f'{title}, $n={n_last}$', fontsize=10)
    ax.set_xlabel(r'$\mu_1$' + ('' if np.prod(d['settings']['nblocks']) == 1 else r' ($\mu_2 = \dots = 1$)'))
    ax.grid(True, which='major', alpha=0.3)
    ax.legend(fontsize=8)
axes[0].set_ylabel('output error and bounds')
fig.tight_layout()
fig.savefig(path.with_name(name + '_slice.pdf'))

########################################
# Table at n_fix
########################################

s = d['settings']
print(f"E1, {s.get('problem', 'thermal block')} {s['nblocks']}, dofs {s['dofs'][:2]}, {d['n_anchors']} anchors, "
      f"{s['n_test']} test parameters, n = {n_fix}")
train = d['offline_shared'].get('training', d['offline_shared']['core'])
print(f"shared offline: training of the core {train:.2f}s (eigenvalue problems {d['offline_shared']['core']:.2f}s); online reduced solve (n = {n_last}) "
      f"primal {1e3 * d['online']['primal']['solve']:.2f}ms, primal-dual {1e3 * d['online']['pd']['solve']:.2f}ms")
header = f"{'bound':>7} | {'Delta':>8} {'rho':>8} | {'eta min':>8} {'median':>8} {'max':>8} | {'SCM':>6} {'struct':>8} {'stab':>7} | {'offline':>8} {'% train':>7} | {'online':>8}"
print(header)
print('-' * len(header))
for title, variants, g in groups:
    for x in variants:
        Delta = d['test'][g][x][i_fix[g]]
        exact = d['test'][g][x + ' exact'][i_fix[g]]
        err = d['test'][g]['err'][i_fix[g]]
        eta = Delta / err
        off = d['offline_individual'][x]
        # loss of the stability estimate: exact std over exact pr (primal), exact std-pd over exact du (primal-dual)
        std = d['test'][g][variants[0] + ' exact'][i_fix[g]]
        stab = '' if x == variants[0] else f"{np.median(std / exact):7.1f}"
        print(f"{x:>7} | {np.median(Delta):8.1e} {np.median(err):8.1e} | {eta.min():8.2f} {np.median(eta):8.2f} {eta.max():8.2f} | "
              f"{np.median(Delta / exact):6.2f} {np.median(exact / err):8.2f} {stab:>7} | "
              f"{off:7.3f}s {100 * off / train:6.1f}% | {1e3 * d['online'][g][x]:6.2f}ms")
print("Delta, rho = medians of bound and true error; eta = Delta / rho; SCM = Delta / Delta with exact constants (beta, ||B^{-*} g||); "
      "struct = Delta with exact constants / rho; stab = std exact / x exact, for pr: ||l|| / (beta ||B^{-*} l||), "
      "the loss of the worst-case stability estimate (medians);\noffline = individual cost of the bound, % of the training of the core; "
      "online = mean time per fresh parameter at the final n.")

plt.show()
