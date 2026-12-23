# Plot and table of experiment E2 (greedy_comparison.py):
#   figure: decay of the maximal output bound on the training set over the basis size n of the weak greedy of each bound,
#           until the target tolerance (red) is reached, primal and primal-dual group,
#   table:  per bound the training of the error estimator (NN-SCM, anchors, time), the final basis size, the whole
#           offline time (training + greedy) and the online time per parameter of the final reduced model.

import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

name = 'greedy_comparison'
path = Path(__file__).with_name(name + '.dat')
with open(path, 'rb') as file:
    d = pickle.load(file)
res = d['results']
s = d['settings']

groups = [(r'primal output $s_n = \langle \ell, u_n \rangle$', d['primal']),
          (r'primal-dual output $s_n = \langle \ell, u_n \rangle - \langle r_n, z_{\tilde n} \rangle$', d['pd'])]
color = {'std': 'C0', 'pr': 'C1', 'GO': 'C2', 'std-pd': 'C0', 'du': 'C1'}

########################################
# Figure: weak greedy, bound and error over n
########################################

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, (title, variants) in zip(axes, groups):
    for x in variants:
        r = res[x]
        ax.semilogy(r['n'], r['bound'], '-o', color=color[x], markersize=3, label=x)
    ax.axhline(s['tol'], color='red', linewidth=1, label='tolerance')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('basis size $n$')
    ax.grid(True, which='major', alpha=0.3)
    ax.legend(fontsize=8)
axes[0].set_ylabel(r'max. over the training set of $\Delta_n$')
fig.tight_layout()
fig.savefig(path.with_name(name + '.pdf'))

########################################
# Table
########################################

print(f"E2, thermal block {s['nblocks']}, dofs {s['dofs'][:2]}, {s['n_train']} training parameters, "
      f"tol = {s['tol']:.0e}")
header = (f"{'bound':>7} | {'anchors':>7} {'training':>9} | {'n':>4} {'reached':>7} {'offline':>9} | "
          f"{'online':>8} | {'max bound':>9}")
print(header)
print('-' * len(header))
for title, variants in groups:
    for x in variants:
        r = res[x]
        print(f"{x:>7} | {r['n_anchors']:7d} {r['core_time']:8.1f}s | {r['n_final']:4d} {str(r['reached']):>7} "
              f"{r['total_time']:8.1f}s | {1e3 * r['online']:6.2f}ms | {r['bound'][-1]:9.2e}")
print("training = whole training of the error estimator (NN-SCM core and estimator, incl. LPs); n = final basis size; "
      "reached = tolerance reached on the training set;\noffline = training + greedy; online = reduced solve and bound "
      "per fresh parameter, final reduced model; max bound over the training set at the final n.")

plt.show()
