import cvxpy as cp
import numpy as np

A = np.array([[0.0, 1.0], [-2.0, -3.0]])
I = np.eye(A.shape[0])

P = cp.Variable(A.shape, symmetric=True)
L = A.T @ P + P @ A

restricoes = [P >> I, L << -I]
problema = cp.Problem(cp.Minimize(0), restricoes)
problema.solve(solver=cp.CLARABEL)

print("Status =", problema.status)
if P.value is not None:
    print("P =\n", P.value)
    print("Menor autovalor de P =", np.linalg.eigvalsh(P.value)[0])
    print("Maior autovalor de L =", np.linalg.eigvalsh(L.value)[-1])