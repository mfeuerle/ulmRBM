"""
Algorithms for training estimators.
"""

from __future__ import annotations

__all__ = [
    'greedy_estimator',
    'natural_norm_scm_greedy',
    'certified_natural_norm_scm_greedy',
    'joint_natural_norm_scm_greedy',
]

from collections.abc import Callable, Generator, Sequence
from itertools import count
from numbers import Integral

import time
import numpy as np

from ulmRBM.core import Mu

from ._enrichable import _Enrichable
from ._mixins import _Assessable, _TwoSided, _AnchorBased, _TrainableAnchor
from ._constants._natural_norm_scm import _NaturalNormSCMEstimator


class TrainableEstimator(_Assessable, _Enrichable[Mu]):
    r"""
    An estimator that can be trained using a greedy algorithm.
    """
    pass


class AnchorBasedTrainableEstimator[Anchor: _TrainableAnchor](_Assessable, _AnchorBased[Anchor]):
    r"""
    An estimator on anchors that can be trained by a natural-norm SCM algorithm: each anchor has guaranteed bounds and is enrichable.
    """
    pass



def _logger(display: bool, start_time: float | None = None) -> Callable[[str], None]:
    r"""
    Progress output with the elapsed time, printed at once (also into a pipe).

    Parameters
    ----------
    display
        Whether to print, otherwise the messages are discarded.
    start_time
        Optional, start of the time measurement (`time.time`), defaults to now.

    Returns
    -------
    The function printing a message.
    """
    start_time = time.time() if start_time is None else start_time
    def log(message: str):
        if display:
            print(f"{time.time() - start_time:7.1f}s: {message}", flush=True)
    return log


def _get_max_indicator(estimator: _Assessable, mu_train: np.ndarray) -> tuple[float, int]:
    r"""
    Largest indicator of ``estimator`` over ``mu_train``, see `_Assessable.indicator`.
    
    Parameters
    ----------
    estimator
        The estimator.
    mu_train
        Training set of parameter values.
    
    Returns
    -------
    The largest indicator and the index of its parameter in ``mu_train``. Among infinite indicators of a two-sided estimator, the one with the largest absolute error bound.
    """
    err = np.array([estimator.indicator(mu) for mu in mu_train])
    idx = int(np.argmax(err))
    if np.isinf(err[idx]) and isinstance(estimator, _TwoSided):
        inf_idx = np.flatnonzero(np.isinf(err))
        abs_err = [estimator.error_bounds(mu_train[i], abs=True) for i in inf_idx]
        idx = int(inf_idx[np.argmax(abs_err)])
    return err[idx], idx


def greedy_estimator(
    estimator: TrainableEstimator[Mu],
    mu_train: list[Mu],
    N: int = 100,
    tol: float = 1e-1,
    callback: Callable[[_Enrichable[Mu], Mu], None] | None = None,
    display: bool = True,
) -> tuple[int, np.ndarray, np.ndarray]:
    r"""Greedy algorithm to train an estimator.
    
    Iteratively enriches the estimator using the parameter in ``mu_train`` with the largest indicator, see `_Assessable.indicator`.
    
    Parameters
    ----------
    estimator
        The estimator to enrich, it must provide an indicator and be enrichable, otherwise a ``TypeError`` is raised.
    mu_train
        Training set of parameter values.
    N
        Maximum number of iterations / samples added to the estimator (not maximum total number of samples, which is ``estimator.num_samples + N``).
    tol
        Tolerance of the largest indicator for the stopping criterion.
    callback
        Optional, callback called after each enrichment with signature ``(estimator, mu)``, where ``mu`` is the parameter value of the last enrichment.
    display
        Whether to print the progress.
            
    Returns
    -------
    Tuple ``(flag, err, idx)`` with
    
    - ``flag``: 0 if the tolerance is reached, 1 if ``N`` is reached, 2 if the training set is exhausted,
    - ``err``: array, ``err[i]`` is the largest indicator over the training set at iteration ``i``. The last entry might be ``np.nan``, if the error of the last iteration was not computed (e.g. if ``N`` is reached),
    - ``idx``: array of the selected parameter indices, i.e. ``mu_train[idx]`` gives the selected parameter values.
    """
    
    if not (isinstance(estimator, _Assessable) and isinstance(estimator, _Enrichable)):
        raise TypeError(f"{estimator.__class__.__name__} cannot be trained: it needs an indicator and an enrich method.")
    
    log = _logger(display)
    log(f"Greedy for {estimator.__class__.__name__}, {len(mu_train)} training points")
    
    mu_train = np.array(mu_train)
    
    err_decay = []
    selected_mu_idx = []
    original_idx = np.arange(len(mu_train))
    
    flag = 1
    start = 0
    
    if estimator.num_samples == 0:
        start = 1
    
        log(f"Iteration {0:3d}: initializing & enriching estimator at mu_train[{0}]...")
        estimator.enrich(mu_train[0])
        
        if callback is not None:
            callback(estimator, mu_train[0])
        
        original_idx = np.delete(original_idx, 0)
        mu_train = np.delete(mu_train, 0, axis=0)
        selected_mu_idx.append(0)
        
        err = np.nan


    for n in range(start, N):
        
        if len(mu_train) == 0:
            flag = 2
            break
    
        log(f"Iteration {n:3d}: evaluating the indicator on {len(mu_train)} points...")
        err, idx = _get_max_indicator(estimator, mu_train)
        err_decay.append(err)
        mu_idx = original_idx[idx]
        
        if err <= tol:
            flag = 0
            break
        
        log(f"Iteration {n:3d}{f" (n={estimator.num_samples:3d})" if not start else ""}: max. error={err:.2e}, enriching estimator at mu_train[{mu_idx}]...")
        
        estimator.enrich(mu_train[idx])
        
        if callback is not None:
            callback(estimator, mu_train[idx])
        
        original_idx = np.delete(original_idx, idx)
        mu_train = np.delete(mu_train, idx, axis=0)
        selected_mu_idx.append(mu_idx)
        
    codes= {0: "tolerance reached", 1: "Nmax reached", 2: "training set exhausted"}
        
    log(f"Iteration {len(selected_mu_idx):3d}{f" (n={estimator.num_samples:3d})" if not start else ""}: stopping due to {codes[flag]}, max. error={err:.2e}")
    
    if flag != 0:
        err_decay.append(np.nan)

    return flag, np.array(err_decay),  np.array(selected_mu_idx, dtype=int)


def _check_nn_scm(estimator, tol: float, global_tol: float | None = None, max_rounds: int | None = None):
    r"""
    Check the arguments of the natural-norm SCM algorithms.

    Parameters
    ----------
    estimator
        The estimator, it must be anchor based, and assessable if ``global_tol`` is given.
    tol, global_tol, max_rounds
        See `certified_natural_norm_scm_greedy`.
    """
    if not isinstance(estimator, _AnchorBased):
        raise TypeError(f"{estimator.__class__.__name__} cannot be trained by the natural-norm SCM: it has no anchors.")
    if global_tol is not None and not isinstance(estimator, _Assessable):
        raise TypeError(f"{estimator.__class__.__name__} cannot be trained by the certified natural-norm SCM: it needs an indicator.")
    if not tol > 0:
        raise ValueError("tol must be positive.")
    if global_tol is not None and not global_tol >= 0:
        raise ValueError("global_tol must be non-negative.")
    if max_rounds is not None and (isinstance(max_rounds, bool) or not isinstance(max_rounds, Integral) or max_rounds < 1):
        raise ValueError("max_rounds must be a positive integer or None.")


def _local_step(
    anchor: _TrainableAnchor,
    mus: list[Mu],
    idx: set[int],
    tol: float,
    phi: Callable[[Mu, Mu], float],
    previous: set[int] | None,
) -> tuple[dict[int, float], set[int], float, int | None]:
    r"""
    One step of the local enrichment of an anchor :math:`\bar\mu` on the remaining training set :math:`\Xi`: the covered set

    .. math::
        R^* = \{\mu \in \Xi : \tau^{\text{LB}}(\mu) > \varphi(\mu, \bar\mu)\},

    and the next sample, the largest indicator among the candidates :math:`\mu \in \Xi` with :math:`\tau^{\text{UB}}(\mu) > 0` that are no samples yet. The enrichment stops if :math:`R^* = \Xi`, if there is no candidate, or if :math:`R^*` did not grow and the largest indicator is at most ``tol``.

    Parameters
    ----------
    anchor
        The anchor.
    mus
        Training set.
    idx
        Indices of :math:`\Xi` in ``mus``.
    tol
        Tolerance of the indicator.
    phi
        Threshold :math:`\varphi(\mu, \bar\mu)`.
    previous
        :math:`R^*` of the previous step, ``None`` in the first one.

    Returns
    -------
    Tuple ``(lower, covered, quality, sample)``: :math:`\tau^{\text{LB}}` for each index of :math:`\Xi`, the indices of :math:`R^*`, the largest indicator of the candidates (``nan`` if not computed) and the index of the next sample, ``None`` to stop.
    """
    lower = {i: anchor.bounds(mus[i], lower=True) for i in idx}
    covered = {i for i in idx if lower[i] > phi(mus[i], anchor.anchor)}
    if covered == idx:
        return lower, covered, np.nan, None
    candidates = [i for i in sorted(idx)
                  if not anchor._has_sample(mus[i]) and anchor.bounds(mus[i], upper=True) > 0]
    if not candidates:
        return lower, covered, np.nan, None
    quality, j = _get_max_indicator(anchor, [mus[i] for i in candidates])
    if covered == previous and quality <= tol:
        return lower, covered, quality, None
    return lower, covered, quality, candidates[j]


def _decomposition_round(
    estimator: AnchorBasedTrainableEstimator,
    mus: list[Mu],
    start: int,
    tol: float,
    phi: Callable[[Mu, Mu], float],
    log: Callable[[str], None] = lambda message: None,
) -> tuple[list[int], list[float]]:
    r"""
    One decomposition of the training set :math:`\Xi` (Algorithm 1 of Chen 2016): starting with the control point ``mus[start]``, add the anchor, enrich it locally (see `_local_step`), remove the covered points from :math:`\Xi` and continue with the smallest lower bound of the last anchor over the rest, until :math:`\Xi` is empty.

    Parameters
    ----------
    estimator
        The estimator, enriched in place.
    mus
        Training set.
    start
        Index of the first control point.
    tol
        Tolerance of the local indicator.
    phi
        Threshold :math:`\varphi(\mu, \bar\mu)`, with :math:`\varphi(\bar\mu, \bar\mu) < 1`.
    log
        Optional, progress output, see `_logger`.

    Returns
    -------
    The indices of the control points in ``mus`` and the largest local indicator before each enrichment.
    """
    idx = set(range(len(mus)))
    ctrl = start
    controls: list[int] = []
    err: list[float] = []
    while idx:
        if phi(mus[ctrl], mus[ctrl]) >= 1:
            raise ValueError("phi(anchor, anchor) must be less than 1 to cover each control point.")
        log(f"adding anchor {len(estimator.anchors)} at mu_train[{ctrl}], {len(idx)} points left...")
        k = estimator.add_anchor(mus[ctrl])
        controls.append(ctrl)
        anchor = estimator.anchors[k]
        previous = None
        while True:
            lower, covered, quality, sample = _local_step(anchor, mus, idx, tol, phi, previous)
            if sample is None:
                break
            log(f"  anchor {k}: covers {len(covered)}/{len(idx)}, indicator={quality:.2e}, enriching at mu_train[{sample}]...")
            anchor.enrich(mus[sample])
            err.append(quality)
            previous = covered
        log(f"  anchor {k}: covers {len(covered)}/{len(idx)} with {anchor.num_samples} samples")
        idx -= covered  # contains ctrl: tau(anchor) = 1 > phi
        if idx:
            ctrl = min(sorted(idx), key=lower.__getitem__)
    return controls, err


def _training_state(estimator: AnchorBasedTrainableEstimator) -> tuple[int, int]:
    r"""
    Number of anchors and of their samples, to detect a round without progress.

    Parameters
    ----------
    estimator
        The estimator.

    Returns
    -------
    The number of anchors and the total number of samples.
    """
    return len(estimator.anchors), sum(anchor.num_samples for anchor in estimator.anchors)


def natural_norm_scm_greedy(
    estimator: AnchorBasedTrainableEstimator,
    mu_train: Sequence[Mu],
    tol: float = 1e-1,
    phi: Callable[[Mu, Mu], float] | None = None,
    display: bool = True,
) -> tuple[int, np.ndarray, np.ndarray]:
    r"""Natural-norm SCM greedy algorithm (Algorithm 1 of Chen 2016).

    Decomposes ``mu_train`` into the domains of anchors :math:`\bar\mu_k`: each anchor is enriched at the points of its domain of relevance (:math:`\tau_k^{\text{UB}} > 0`) with the largest indicator, until its covered set
    :math:`\{\mu : \tau_k^{\text{LB}}(\mu) > \varphi(\mu, \bar\mu_k)\}` stops growing and the largest indicator is at most ``tol``; the next anchor is the uncovered point with the smallest :math:`\tau_k^{\text{LB}}`.

    See
        D. Huynh, D. Knezevic, Y. Chen, J. Hesthaven, and A. Patera. A natural-norm Successive Constraint Method for inf-sup lower bounds. Computer Methods in Applied Mechanics and Engineering 199 (2010), pp. 1963-1975.

    Parameters
    ----------
    estimator
        The estimator, e.g. a `NaturalNormSCMCore`, `NaturalNormSCMStability` or `NaturalNormDualError`, enriched in place.
    mu_train
        Training set of parameter values.
    tol
        Tolerance of the local indicator of the anchors.
    phi
        Optional threshold :math:`\varphi(\mu, \bar\mu) < 1` of the covered set, defaults to :math:`0`.
    display
        Whether to print the progress.

    Returns
    -------
    Tuple ``(flag, err, idx)`` with

    - ``flag``: always 0, the whole training set is covered,
    - ``err``: the largest local indicator before each enrichment,
    - ``idx``: indices of the control points in ``mu_train``.
    """
    phi = (lambda mu, mu_bar: 0.0) if phi is None else phi
    _check_nn_scm(estimator, tol)
    log = _logger(display)
    log(f"Natural-norm SCM for {estimator.__class__.__name__}, {len(mu_train)} training points")
    controls, err = _decomposition_round(estimator, list(mu_train), 0, tol, phi, log)
    log(f"finished with {len(estimator.anchors)} anchors")
    return 0, np.array(err), np.array(controls, dtype=int)


def certified_natural_norm_scm_greedy(
    estimator: AnchorBasedTrainableEstimator,
    mu_train: Sequence[Mu],
    tol: float = 1e-1,
    global_tol: float = 1e-1,
    phi: Callable[[Mu, Mu], float] | None = None,
    max_rounds: int | None = None,
    display: bool = True,
) -> tuple[int, np.ndarray, np.ndarray]:
    r"""Certified natural-norm SCM greedy algorithm (Algorithm 2 of Chen 2016).

    Repeats the decomposition of `natural_norm_scm_greedy` until the largest indicator of the estimator over ``mu_train`` is at most ``global_tol``; each further round starts at the parameter with the largest indicator.

    See
        Y. Chen. A certified natural-norm successive constraint method for parametric inf-sup lower bounds. Applied Numerical Mathematics 99 (2016), pp. 98-108.

    Parameters
    ----------
    estimator
        The estimator, e.g. `NaturalNormSCMStability` or `NaturalNormDualError`, enriched in place.
    mu_train
        Training set of parameter values.
    tol
        Tolerance of the local indicator of the anchors.
    global_tol
        Tolerance of the indicator of the estimator.
    phi
        Optional threshold :math:`\varphi(\mu, \bar\mu) < 1` of the covered set, defaults to :math:`0`.
    max_rounds
        Optional maximum number of decompositions.
    display
        Whether to print the progress.

    Returns
    -------
    Tuple ``(flag, err, idx)`` with

    - ``flag``: 0 if ``global_tol`` is reached, 1 if ``max_rounds`` is reached, 2 if a round added nothing,
    - ``err``: the largest indicator of the estimator after each round,
    - ``idx``: indices of the control points in ``mu_train``.
    """
    phi = (lambda mu, mu_bar: 0.0) if phi is None else phi
    _check_nn_scm(estimator, tol, global_tol, max_rounds)
    mus = list(mu_train)
    log = _logger(display)
    log(f"Certified natural-norm SCM for {estimator.__class__.__name__}, {len(mus)} training points")

    start = 0
    err: list[float] = []
    controls: list[int] = []
    for n in count(1):
        before = _training_state(estimator)
        log(f"round {n}")
        controls += _decomposition_round(estimator, mus, start, tol, phi, log)[0]
        log(f"round {n}: evaluating the indicator on {len(mus)} points...")
        quality, start = _get_max_indicator(estimator, mus)
        err.append(quality)
        log(f"round {n} ({len(estimator.anchors)} anchors): max. indicator={quality:.2e}")
        if quality <= global_tol:
            flag = 0
        elif max_rounds is not None and n >= max_rounds:
            flag = 1
        elif _training_state(estimator) == before:
            flag = 2
        else:
            continue
        return flag, np.array(err), np.array(controls, dtype=int)


def _certified_steps(
    estimator: AnchorBasedTrainableEstimator,
    mus: list[Mu],
    tol: float,
    global_tol: float,
    phi: Callable[[Mu, Mu], float],
    max_rounds: int | None,
    log: Callable[[str], None] = lambda message: None,
) -> Generator[tuple, int | None, tuple[int, np.ndarray, np.ndarray]]:
    r"""
    `certified_natural_norm_scm_greedy` step by step: instead of changing the anchors, it yields each change,

    - ``('anchor', mu)``: add the anchor :math:`\mu`, its index :math:`k` is sent back,
    - ``('enrich', k, mu)``: enrich anchor :math:`k` at :math:`\mu`,

    and expects it to be done before the next step.

    Parameters
    ----------
    estimator, mus, tol, global_tol, phi, max_rounds
        See `certified_natural_norm_scm_greedy`.
    log
        Optional, progress output, see `_logger`.

    Returns
    -------
    The result of `certified_natural_norm_scm_greedy`.
    """
    start = 0
    err: list[float] = []
    controls: list[int] = []
    for n in count(1):
        before = _training_state(estimator)
        log(f"round {n}")
        idx = set(range(len(mus)))
        ctrl = start
        while idx:
            if phi(mus[ctrl], mus[ctrl]) >= 1:
                raise ValueError("phi(anchor, anchor) must be less than 1 to cover each control point.")
            log(f"adding anchor at mu_train[{ctrl}], {len(idx)} points left...")
            k = yield ('anchor', mus[ctrl])
            controls.append(ctrl)
            previous = None
            while True:
                lower, covered, quality, sample = _local_step(estimator.anchors[k], mus, idx, tol, phi, previous)
                if sample is None:
                    break
                log(f"  anchor {k}: covers {len(covered)}/{len(idx)}, indicator={quality:.2e}, enriching at mu_train[{sample}]...")
                yield ('enrich', k, mus[sample])
                previous = covered
            log(f"  anchor {k}: covers {len(covered)}/{len(idx)} with {estimator.anchors[k].num_samples} samples")
            idx -= covered
            if idx:
                ctrl = min(sorted(idx), key=lower.__getitem__)
        log(f"round {n}: evaluating the indicator on {len(mus)} points...")
        quality, start = _get_max_indicator(estimator, mus)
        log(f"round {n} ({len(estimator.anchors)} anchors): max. indicator={quality:.2e}")
        err.append(quality)
        if quality <= global_tol:
            flag = 0
        elif max_rounds is not None and n >= max_rounds:
            flag = 1
        elif _training_state(estimator) == before:
            flag = 2
        else:
            continue
        return flag, np.array(err), np.array(controls, dtype=int)


def joint_natural_norm_scm_greedy(
    estimators: Sequence[_NaturalNormSCMEstimator],
    mu_train: Sequence[Mu],
    tol: float = 1e-1,
    global_tol: float | Sequence[float] = 1e-1,
    phi: Callable[[Mu, Mu], float] | None = None,
    max_rounds: int | None = None,
    display: bool = True,
) -> tuple[list[tuple[int, np.ndarray, np.ndarray]], dict]:
    r"""Train several estimators on the same `NaturalNormSCMCore` by `certified_natural_norm_scm_greedy`, taking turns.

    In turn, each estimator that has not reached its tolerance makes one step: it adds an anchor or enriches one; then all of them are assembled. The time is measured separately for

    - ``'core'``: the computations of the core (anchors, enrichments, pool of vectors),
    - ``'assemble'``: the computations of each estimator on top of the core,
    - ``'select'``: the evaluations of the indicators of each estimator to select its steps.

    Parameters
    ----------
    estimators
        The estimators, all on the same core, enriched in place.
    mu_train
        Training set of parameter values.
    tol, phi, max_rounds
        See `certified_natural_norm_scm_greedy`.
    global_tol
        Tolerance of the indicator of each estimator, one for all or one per estimator.
    display
        Whether to print the progress, with the number of the estimator.

    Returns
    -------
    Tuple ``(results, times)``: the result of `certified_natural_norm_scm_greedy` for each estimator, and the times in seconds, ``times['core']`` a float, ``times['assemble']`` and ``times['select']`` arrays with one entry per estimator.
    """
    phi = (lambda mu, mu_bar: 0.0) if phi is None else phi
    n = len(estimators)
    global_tol = np.broadcast_to(np.asarray(global_tol, dtype=float), (n,))
    for estimator, gtol in zip(estimators, global_tol):
        if not isinstance(estimator, _NaturalNormSCMEstimator):
            raise TypeError(f"{estimator.__class__.__name__} is not an estimator on a natural-norm SCM core.")
        _check_nn_scm(estimator, tol, gtol, max_rounds)
    core = estimators[0].core
    if any(estimator.core is not core for estimator in estimators):
        raise ValueError("All estimators must use the same core.")
    mus = list(mu_train)

    log = _logger(display)
    log(f"Joint natural-norm SCM for {n} estimators ({', '.join(f'{e}: {estimator.__class__.__name__}' for e, estimator in enumerate(estimators))}), "
        f"{len(mus)} training points")
    def prefixed(e: int) -> Callable[[str], None]:
        return lambda message: log(f"estimator {e}: {message}")

    times = {'core': 0.0, 'assemble': np.zeros(n), 'select': np.zeros(n)}
    results: list = [None] * n
    steps = [_certified_steps(estimators[e], mus, tol, global_tol[e], phi, max_rounds, prefixed(e)) for e in range(n)]
    answers: list[int | None] = [None] * n
    active = list(range(n))
    while active:
        for e in list(active):
            tic = time.perf_counter()
            try:
                action = steps[e].send(answers[e])
            except StopIteration as stop:
                results[e] = stop.value
                active.remove(e)
                codes = {0: "tolerance reached", 1: "max_rounds reached", 2: "round without progress"}
                prefixed(e)(f"finished ({codes[stop.value[0]]})")
                continue
            finally:
                times['select'][e] += time.perf_counter() - tic

            tic = time.perf_counter()
            if action[0] == 'anchor':
                answers[e] = core.add_anchor(action[1])
            else:
                core.anchors[action[1]].enrich(action[2])
                answers[e] = None
            times['core'] += time.perf_counter() - tic

            for f in active:
                tic = time.perf_counter()
                estimators[f].assemble()
                times['assemble'][f] += time.perf_counter() - tic

    for f in range(n):  # estimators finished early catch up
        tic = time.perf_counter()
        estimators[f].assemble()
        times['assemble'][f] += time.perf_counter() - tic
    log(f"finished with {len(core.anchors)} anchors; times: core {times['core']:.1f}s, "
        f"assemble {np.round(times['assemble'], 1)}s, select {np.round(times['select'], 1)}s")
    return results, times
