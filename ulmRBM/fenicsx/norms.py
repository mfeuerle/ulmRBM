r""" Collection of some standard norms created with FEniCSx.

Norms
-----------------
.. autosummary::
    :toctree: generated/
    
    l2
    h10
    h1
    space_time
"""

__all__ = [
    'l2',
    'h10',
    'h1',
    'space_time'
    ]

from collections.abc import Callable

import numpy as np
from scipy.sparse import csr_array, eye_array, kron

import ufl

from ulmRBM.core import Matrix, Vector, NO_MU
from ulmRBM.affine import affine_kron
from ulmRBM.fenicsx import FEniCSxSpaceWithDirichletBCs, SpaceTimeKey, SpaceTimeFEniCSxSpaceWithDirichletBCs
from ulmRBM.fenicsx.utils import assemble_matrix, point_functional
from ulmRBM.solver import Solver, DirectSolver
from ulmRBM.products import MatrixInnerProduct, SchurInnerProduct

SPACE = SpaceTimeKey.SPACE
TIME  = SpaceTimeKey.TIME


def l2(U: FEniCSxSpaceWithDirichletBCs,
       solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] | None = None, 
       bcs: bool = True) -> MatrixInnerProduct:
    r""":math:`L^2` inner product matrix.

    .. math::
        (u,v)_{L^2(\Omega)} = \int_\Omega u\,v\,dx.

    Parameters
    ----------
    U
        Function space including Dirichlet boundary conditions.
    solver
        Optional, solver used by ``MatrixInnerProduct`` for dual operations.
    bcs
        If ``True``, the inner product is restricted to the free dofs ``U.dofs``.
    
    Returns
    -------
    The inner product :math:`(\cdot,\cdot)_{L^2(\Omega)}`.
    """
    if not isinstance(U, FEniCSxSpaceWithDirichletBCs):
        if bcs: raise ValueError("bcs=True is only valid for FEniCSxSpaceWithDirichletBCs.")
        space = U
    else:
        space = U.space
           
    u = ufl.TrialFunction(space)
    v = ufl.TestFunction(space)
    product = assemble_matrix(ufl.inner(u, v)*ufl.dx)
    if bcs: product = product[U.dofs,:][:,U.dofs]
    return MatrixInnerProduct(product, solver)

def h10(U: FEniCSxSpaceWithDirichletBCs,
        solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] | None = None,
        bcs: bool = True) -> MatrixInnerProduct:
    r""":math:`H^1_0` inner product matrix.

    .. math::
        (u,v)_{H^1_0(\Omega)} = \int_\Omega \nabla u \cdot \nabla v\,dx.

    Parameters
    ----------
    U
        Function space including Dirichlet boundary conditions.
    solver
        Optional, solver used by ``MatrixInnerProduct`` for dual operations.
    bcs
        If ``True``, the inner product is restricted to the free dofs ``U.dofs``.
    
    Returns
    -------
    The inner product :math:`(\cdot,\cdot)_{H^1_0(\Omega)}`.
    """
    
    
    
    if not isinstance(U, FEniCSxSpaceWithDirichletBCs):
        if bcs: raise ValueError("bcs=True is only valid for FEniCSxSpaceWithDirichletBCs.")
        space = U
    else:
        space = U.space
        
    if space.ufl_element().basix_element.degree < 1:
        raise ValueError("H1 norm is not defined for elements of degree < 1.")
            
    u = ufl.TrialFunction(space)
    v = ufl.TestFunction(space)
    product = assemble_matrix(ufl.inner(ufl.grad(u), ufl.grad(v))*ufl.dx)
    if bcs: product = product[U.dofs,:][:,U.dofs]
    return MatrixInnerProduct(product, solver)

def h1(U: FEniCSxSpaceWithDirichletBCs,
       solver: Solver | Callable[[Matrix, Vector, Vector|None], Vector] | None = None, 
       bcs: bool = True) -> MatrixInnerProduct:
    r""":math:`H^1` inner product matrix.

    .. math::
        (u,v)_{H^1(\Omega)} = \int_\Omega u\,v\,dx + \int_\Omega \nabla u \cdot \nabla v\,dx.

    Parameters
    ----------
    U
        Function space including Dirichlet boundary conditions.
    solver
        Optional, solver used by ``MatrixInnerProduct`` for dual operations.
    bcs
        If ``True``, the inner product is restricted to the free dofs ``U.dofs``.
    
    Returns
    -------
    The inner product :math:`(\cdot,\cdot)_{H^1(\Omega)}`.
    """
    
    if not isinstance(U, FEniCSxSpaceWithDirichletBCs):
        if bcs: raise ValueError("bcs=True is only valid for FEniCSxSpaceWithDirichletBCs.")
        space = U
    else:
        space = U.space
        
    if space.ufl_element().basix_element.degree < 1:
        raise ValueError("H1 norm is not defined for elements of degree < 1.")
            
    u = ufl.TrialFunction(space)
    v = ufl.TestFunction(space)
    product = assemble_matrix(ufl.inner(u, v)*ufl.dx + ufl.inner(ufl.grad(u), ufl.grad(v))*ufl.dx)
    if bcs: product = product[U.dofs,:][:,U.dofs]
    return MatrixInnerProduct(product, solver)


def space_time(U: SpaceTimeFEniCSxSpaceWithDirichletBCs, norm: list[dict[SpaceTimeKey, str]], solver=None, bcs=True):
    r"""Space-time inner product matrix.
    
    Let :math:`V_i^{SPACE}` and :math:`V_i^{TIME}`, :math:`i=1,\ldots,N`, be a collection of space and time inner product matrices, respectively. Then the space-time inner product matrix is defined
    
    .. math::
        V_{SPACE \otimes TIME} = \sum_{i=1}^N V_i^{SPACE} \otimes V_i^{TIME}.
    
    The temporal option ``'end'`` is the point evaluation :math:`e_T e_T^T` at the final time :math:`T`, i.e.
    ``{TIME: 'end', SPACE: 'l2'}`` adds :math:`\|u(T)\|^2_{L^2(\Omega)}`.
    
    The suffix ``'dual'`` gives the dual norm with respect to :math:`L^2`, the matrix :math:`M X^{-1} M` with the inner product matrix :math:`X` and the :math:`L^2` matrix :math:`M`, e.g. ``'h10 dual'`` for :math:`H^{-1}(\Omega)`. With dual terms, the inner product is a `SchurInnerProduct`: its matrix and inverse are applied by factorizations of sparse matrices, without assembling the dense :math:`X^{-1}`.
        
    Parameters
    ----------
    U
        Space-time function space
    norm
        List of dictionaries specifying the space and time inner product matrices, with ``norm[i][KEY]`` being one of the norms provided in this module, such as``'l2'``, ``'h10'``, or ``'h1'``, or ``'end'`` for ``KEY = TIME``, optionally with the suffix ``'dual'``, and ``KEY`` being a `SpaceTimeKey`.
    solver
        Optional, solver used by the inner product for its dual, and for the systems with :math:`X` of the dual terms.
    bcs
        If ``True``, the inner product is restricted to the free dofs of ``U``.
    
    Returns
    -------
    The inner product, a `MatrixInnerProduct` without dual terms, otherwise a `SchurInnerProduct`.
    """
    
    def matrix(name: str, KEY: SpaceTimeKey):
        if name == 'end':
            if KEY != TIME: raise ValueError("'end' is only available for TIME.")
            t_end = np.max(U.space[TIME].mesh.geometry.x, axis=0)
            eT = np.asarray(point_functional(U.space[TIME], np.array([t_end]))).reshape(-1)
            M = csr_array(np.outer(eT, eT))
        elif name.startswith('l2'):
            M = l2(FEniCSxSpaceWithDirichletBCs(U.space[KEY], []), bcs=False)._M(NO_MU)
        elif name.startswith('h10'):
            M = h10(FEniCSxSpaceWithDirichletBCs(U.space[KEY], []), bcs=False)._M(NO_MU)
        elif name.startswith('h1'):
            M = h1(FEniCSxSpaceWithDirichletBCs(U.space[KEY], []), bcs=False)._M(NO_MU)
        else:
            raise ValueError(f"Unknown norm {name} for {KEY}.")
        return M[:, U.dofs[KEY]][U.dofs[KEY], :] if bcs else M
    
    names = [{KEY: n[KEY].lower() for KEY in SpaceTimeKey} for n in norm]
    if not any(n[KEY].endswith('dual') for n in names for KEY in SpaceTimeKey):
        M = sum([affine_kron(matrix(n[SPACE], SPACE), matrix(n[TIME], TIME)) for n in names])(NO_MU)
        return MatrixInnerProduct(M, solver)
    
    # a dual factor M X^{-1} M is written as L X^{-1} R with L = R = M, another factor F as L = X = I, R = F
    K, terms = None, []
    for n in names:
        factors = {}
        for KEY in SpaceTimeKey:
            name = n[KEY].removesuffix('dual').strip()
            if n[KEY].endswith('dual'):
                if name == 'end': raise ValueError("'end' has no dual.")
                M = matrix('l2', KEY)
                factors[KEY] = (M, matrix(name, KEY), M)
            else:
                F = matrix(name, KEY)
                I = eye_array(F.shape[0], format='csr')
                factors[KEY] = (I, I, F)
        (Ls, Xs, Rs), (Lt, Xt, Rt) = factors[SPACE], factors[TIME]
        if any(n[KEY].endswith('dual') for KEY in SpaceTimeKey):
            terms.append((kron(Ls, Lt, format='csr'), kron(Xs, Xt, format='csc'), kron(Rs, Rt, format='csr')))
        else:
            K = kron(Rs, Rt, format='csr') if K is None else K + kron(Rs, Rt, format='csr')
    if K is None:
        K = csr_array((terms[0][0].shape[0],) * 2)
    return SchurInnerProduct(K, terms, solver)
