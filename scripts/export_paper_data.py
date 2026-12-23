# Exports the results of fair_comparison.py (E1) and greedy_comparison.py (E2) as text tables for the paper, which
# loads all its numbers, plots and tables from them:
#   python export_paper_data.py [<output folder> [<folder of E1> [<folder of E2>]]]
# The output folder defaults to paper_data/, the others to the folder of this file.
# Only what the paper uses is exported; the bounds are named as in the paper (std-pr, pr, GO, std-du, du).
#
#   problem.dat                             key, value: problem, discretization, training and test sets, tolerance of E2
#   fair_comparison.dat                     E1, per bound at the final n: effectivities (total, NN-SCM, struc),
#                                           offline time of the assembly specific to the bound relative to the training
#                                           of the core without any such assembly (time_s), online time,
#                                           gain: classical bound of the group over the bound, also with exact constants;
#                                           all over the test parameters with finite bounds, i.e. without the ones no
#                                           anchor covers (n_infinite in fair_comparison_core.dat)
#   fair_comparison_core.dat                key, value: E1, common NN-SCM core: anchors, training time, range of the
#                                           median NN-SCM effectivity, median of the bound pr over GO, maximal offline
#                                           percentage of the new bounds pr and du, n_infinite: number of test
#                                           parameters with infinite bounds, left out in all statistics
#   fair_comparison_slice_{primal,du}.dat   E1, true error and bounds along the parameter slice at the final n
#   greedy_comparison.dat                   E2, per bound: anchors, offline time of the NN-SCM incl. the assembly specific to the
#                                           bound (scm_s) and of the training alone (core_s), final n, offline and
#                                           online times (online_scm_ms: bound, online_ms: with the reduced solve), rate, fit_c: a, c of the fit c exp(-a n) to the bound, over the
#                                           common n <= fit_n of the group
#   greedy_comparison_<bound>.dat           E2, per bound: maximal bound and maximal true error on the training set over n

import pickle
import re
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).parent
fair_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else here
greedy_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else fair_dir
out = Path(sys.argv[1]) if len(sys.argv) > 1 else here / 'paper_data'
out.mkdir(parents=True, exist_ok=True)

name = {'std': 'std-pr', 'pr': 'pr', 'GO': 'GO', 'std-pd': 'std-du', 'du': 'du'}   # names of the bounds in the paper
group_name = {'primal': 'primal', 'pd': 'du'}

def load(path):
    with open(path, 'rb') as file:
        return pickle.load(file)

def write(file_name, header, rows):
    fmt = lambda v: f'{v:.8g}' if isinstance(v, (float, np.floating)) else str(v)
    lines = [' '.join(header)] + [' '.join(fmt(v) for v in row) for row in rows]
    (out / file_name).write_text('\n'.join(lines) + '\n')

fair, greedy = load(fair_dir / 'fair_comparison.dat'), load(greedy_dir / 'greedy_comparison.dat')

########################################
# Problem configuration
########################################

s, sg = fair['settings'], greedy['settings']
assert all(s[key] == sg[key] for key in ('problem', 'K', 'nh', 'nblocks', 'T', 'mu_range', 'dofs')), \
    'E1 and E2 were run on different problems'

write('problem.dat', ['key', 'value'], [
    ('blocks_x', s['nblocks'][0]), ('blocks_y', s['nblocks'][1]), ('n_mu', int(np.prod(s['nblocks']))),
    ('mu_min', s['mu_range'][0]), ('mu_max', s['mu_range'][1]),
    ('dt_inv', s['K'] / s['T']), ('hx_inv', s['nh'][0]), ('hy_inv', s['nh'][1]), ('N', s['dofs'][0]),
    ('fair_n_train', s['n_train']), ('fair_n_test', s['n_test']), ('fair_n', s['N']),
    ('greedy_n_train', sg['n_train']), ('greedy_tol', sg['tol'])])

########################################
# E1: fair comparison
########################################

def training_assembly():
    r"""Times of the assemblies of the bounds std and pr during the joint training, from the log of E1 for runs that did not store them."""
    shared = fair['offline_shared']
    if 'assemble' in shared:
        return shared['assemble']['stability'], shared['assemble']['pr']
    match = re.search(r"'assemble': array\(\[\s*([\d.]+),\s*([\d.]+)\s*\]\)", (fair_dir / 'fair_comparison.log').read_text())
    return float(match[1]), float(match[2])

assemble_std, assemble_pr = training_assembly()
train = fair['offline_shared']['training'] - assemble_std - assemble_pr   # common core only
offline_bound = dict(fair['offline_individual'])   # after the training; std, std-du and pr are mostly assembled during it
for x, time_s in (('std', assemble_std), ('std-pd', assemble_std), ('pr', assemble_pr)):
    offline_bound[x] += time_s
rows = []
for g in ('primal', 'pd'):
    test = {key: value[-1] for key, value in fair['test'][g].items()}   # at the final n
    std = fair[g][0]
    finite = np.all([np.isfinite(test[x]) for x in fair[g]], axis=0)
    n_infinite = int(np.sum(~finite))
    test = {key: value[finite] for key, value in test.items()}
    for x in fair[g]:
        eta = test[x] / test['err']
        scm, struc = test[x] / test[x + ' exact'], test[x + ' exact'] / test['err']
        gain, gain_exact = test[std] / test[x], test[std + ' exact'] / test[x + ' exact']
        rows.append((name[x], *[stat(e) for e in (eta, scm, struc) for stat in (np.min, np.median, np.max)],
                     100 * offline_bound[x] / train, 1e3 * fair['online'][g][x],
                     *[stat(e) for e in (gain, gain_exact) for stat in (np.min, np.median, np.max)]))
    data = fair['slice'][g]
    write(f'fair_comparison_slice_{group_name[g]}.dat', ['mu1', 'error', *[name[x] for x in fair[g]]],
          zip(fair['t_slice'], data['err'], *[data[x] for x in fair[g]]))
scm_median = [row[5] for row in rows]
offline_percent = {row[0]: row[10] for row in rows}
write('fair_comparison_core.dat', ['key', 'value'], [
    ('anchors', fair['n_anchors']), ('time_s', train), ('scm_median_min', min(scm_median)), ('scm_median_max', max(scm_median)),
    ('pr_over_GO', np.nanmedian(fair['test']['primal']['pr'][-1] / fair['test']['primal']['GO'][-1])),
    ('new_offline_percent_max', max(offline_percent['pr'], offline_percent['du'])),
    ('n_infinite', n_infinite)])
write('fair_comparison.dat', ['key', 'total_min', 'total_median', 'total_max', 'scm_min', 'scm_median', 'scm_max',
                              'struc_min', 'struc_median', 'struc_max', 'offline_percent', 'online_ms',
                              'gain_min', 'gain', 'gain_max', 'gain_exact_min', 'gain_exact', 'gain_exact_max'], rows)

########################################
# E2: greedy comparison
########################################

assert all(r['reached'] for r in greedy['results'].values()), 'E2 did not reach the tolerance for all bounds'

def extension_times(file_name):
    r"""Per bound the seconds of each extension of the basis (incl. all assemblies), from the time stamps of the log of E2."""
    times, start = {}, None
    for line in open(file_name):
        if line.startswith('--- '):
            x, start = line.split()[1], None
            times[x] = []
        match = re.match(r'\s*([\d.]+)s:\s+(extending rom|computing errors|Computing errors)', line)
        if match and match[2] == 'extending rom':
            start = float(match[1]) if start is None else start   # primal-dual: start of the primal extension
        elif match and start is not None:
            times[x].append(float(match[1]) - start)
            start = None
    return times

def bound_time(x):
    r"""
    Offline time of the assembly specific to the bound, without the training. Runs without this measurement: difference of
    the extension times to the bound of the same group without such an assembly, at the same n (accurate to some seconds).
    """
    if 'bound_time' in greedy['results'][x]:
        return greedy['results'][x]['bound_time']
    if x not in ('GO', 'du'):
        return 0.0   # milliseconds
    times = extension_times(greedy_dir / 'greedy_comparison.log')
    own, reference = times[x], times[{'GO': 'pr', 'du': 'std-pd'}[x]]
    return sum(a - b for a, b in zip(own, reference, strict=False))

rows = []
for x in greedy['primal'] + greedy['pd']:
    r = greedy['results'][x]
    group = greedy['primal'] if x in greedy['primal'] else greedy['pd']
    m = min(len(greedy['results'][y]['n']) for y in group)   # common range of the group
    slope, intercept = np.polyfit(r['n'][:m], np.log(r['bound'][:m]), 1)
    rows.append((name[x], r['n_anchors'], r['core_time'] + bound_time(x), r['core_time'], r['n_final'], r['total_time'], 1e3 * r['online_bound'], 1e3 * r['online'],
                 -slope, np.exp(intercept), r['n'][m-1]))
    write(f'greedy_comparison_{name[x]}.dat', ['n', 'bound', 'error'], zip(r['n'], r['bound'], r['err']))
write('greedy_comparison.dat', ['key', 'anchors', 'scm_s', 'core_s', 'n', 'offline_s', 'online_scm_ms', 'online_ms', 'rate', 'fit_c', 'fit_n'], rows)
