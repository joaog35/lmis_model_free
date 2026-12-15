"""Somente as LMIs do Problema 4 para os casos 4 e 9.

Executar: conda run -n lmis python scripts/lqr_lmi_exemplos.py
Exibe a saída detalhada do CVXPY/Clarabel; não grava arquivos.
Convenção do ganho: u = Kx.
"""
import cvxpy as cp
import numpy as np
from scipy.linalg import block_diag

from lqr_lmi import simulate


def resolver_caso(numero, A, Q):
    B = np.eye(4)
    R = np.eye(4)
    x0 = np.array([1., 2., 3., 4.])
    entradas = 0.1 * np.random.default_rng(42).standard_normal((8, 4))
    estados, entradas = simulate(A, B, x0, entradas)
    X_minus = estados[:-1].T
    X_plus = estados[1:].T
    U_minus = entradas.T
    D = np.vstack([X_minus, U_minus])
    assert estados.shape == (9, 4) and np.linalg.matrix_rank(D) == 8

    print(f'\nCaso {numero} — Problema 4; posto(D) = 8', flush=True)
    n, m = 4, 4
    H = cp.Variable((n + m, n + m), symmetric=True)
    W = cp.Variable((n, n), symmetric=True)
    H11 = H[:n, :n]
    H12 = H[:n, n:]
    H22 = H[n:, n:]
    Lambda = block_diag(Q, R)

    M1 = cp.bmat([[H11 - W, H12],
                  [H12.T, H22]])
    T = X_plus.T @ H12
    M2 = cp.bmat([
        [X_plus.T @ H11 @ X_plus - D.T @ (H - Lambda) @ D, T],
        [T.T, H22],
    ])
    problema = cp.Problem(cp.Maximize(cp.trace(W)), [M1 >> 0, M2 >> 0])
    problema.solve(solver=cp.CLARABEL, verbose=True, max_iter=300,
                   tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)

    print('Status =', problema.status)
    print('Objetivo =', problema.value)
    if H.value is not None and problema.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        K = -np.linalg.solve(H22.value, H12.value.T)
        print('K_LMI (u = Kx) =\n', K)
    else:
        raise RuntimeError(f'Caso {numero}: o solver não retornou uma solução utilizável.')


def main():
    resolver_caso(4,
        np.array([[0.3, 0.4, 0.0, 0.0],
                  [0.0, 0.3, 0.3, 0.0],
                  [0.0, 0.0, 0.4, 0.4],
                  [0.4, 0.0, 0.0, 0.4]]),
        np.eye(4))
    resolver_caso(9,
        np.array([[0.3, 0.4, 0.2, 0.2],
                  [0.2, 0.3, 0.3, 0.2],
                  [0.2, 0.2, 0.4, 0.4],
                  [0.4, 0.2, 0.2, 0.4]]),
        np.array([[3., -1., 0., -1.],
                  [-1., 3., -1., 0.],
                  [0., -1., 3., -1.],
                  [-1., 0., -1., 3.]]))


if __name__ == '__main__':
    main()
