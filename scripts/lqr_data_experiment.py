"""Experimento LQR discreto com dados exatos e certificados matriciais."""
import argparse
import json
import warnings
from pathlib import Path

import cvxpy as cp
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov

from .lqr_lmi import mineig, original_lmis, reference, rho, simulate


SYSTEMS = (
    (np.array([[.3, .4, 0, 0], [0, .3, .3, 0], [0, 0, .4, .4], [.4, 0, 0, .4]]),
     np.eye(4)),
    (np.array([[.3, .4, .2, .2], [.2, .3, .3, .2], [.2, .2, .4, .4], [.4, .2, .2, .4]]),
     np.array([[3, -1, 0, -1], [-1, 3, -1, 0], [0, -1, 3, -1], [-1, 0, -1, 3]])),
)
REFERENCES = (
    (.72558496, 4.58785540, 38.59739131, 61.96119014),
    (1.12671647, 12.91172003, 63.42038036, 894.08682848),
)
X0 = np.arange(1., 5.)
COLLECTION_SEED = 42
COLLECTION_STEPS = 8
COLLECTION_STD = .1


def relative(estimate, ref):
    return float(np.linalg.norm(estimate - ref) / max(1., np.linalg.norm(ref)))


def psd(matrix):
    symmetric = (matrix + matrix.T) / 2
    minimum = mineig(symmetric)
    return dict(lambda_min=minimum, violacao=max(0., -minimum) /
                max(1., float(np.linalg.norm(symmetric, 2))))


def guaranteed_sdp(D, X_plus, Q, R, *, gamma=None, beta=None, eps=1e-8, eliminate_G=False):
    n, p = Q.shape[0], D.shape[0]
    ip, ix = np.eye(p), np.eye(n)
    eigenvalues, vectors = np.linalg.eigh(block_diag(Q, R))
    S = (vectors * np.sqrt(eigenvalues)) @ vectors.T
    Y = cp.Variable((p, p), symmetric=True)
    if eliminate_G:
        # Para D quadrada e inversível, DG=Y determina G de modo único.
        G = np.linalg.solve(D, ip) @ Y
        Z = np.linalg.solve(D.T, X_plus.T).T @ Y
        equalities = []
    else:
        G = cp.Variable((D.shape[1], p))
        Z = X_plus @ G
        equalities = [D @ G == Y]
    Gamma = cp.Variable((n, n), symmetric=True) if gamma is None else cp.Constant(gamma)
    Y11 = Y[:n, :n]
    M = cp.bmat([[Y, Z.T, Y @ S],
                 [Z, Y11, np.zeros((n, p))],
                 [S @ Y, np.zeros((p, n)), ip]])
    L = cp.bmat([[Gamma, ix], [ix, Y11]])
    lmis = dict(Y_menos_epsI=Y - eps * ip, M=M, L=L)
    values = dict(Y=Y, G=G, Gamma=Gamma, Z=Z)
    objective = cp.trace(Gamma) if gamma is None else 0
    if beta is not None:
        W_H = cp.Variable((p, p), symmetric=True)
        lmis["epigrafe"] = cp.bmat([[W_H, ip], [ip, Y]])
        values["W_H"] = W_H
        objective += beta * cp.trace(W_H)
    problem = cp.Problem(cp.Minimize(objective),
                         [*equalities, *(matrix >> 0 for matrix in lmis.values())])
    return problem, values, lmis


def original_sdp(D, X_plus, Q, R, *, eps=1e-8, condition_M2=False):
    H, W, H22, M1, M2 = original_lmis(D, X_plus, Q, R)
    lmis = dict(H22_menos_epsI=H22 - eps * np.eye(R.shape[0]), M1=M1, M2=M2)
    constraints = lmis.copy()
    if condition_M2:
        # Congruência inversível para a coleta quadrada de posto completo.
        C = block_diag(np.linalg.solve(D, np.eye(D.shape[0])), np.eye(R.shape[0]))
        constraints["M2"] = C.T @ M2 @ C
    problem = cp.Problem(cp.Maximize(cp.trace(W)), [matrix >> 0 for matrix in constraints.values()])
    return problem, dict(H=H, W=W), lmis


def stage_cost(states, inputs, Q, R):
    return (np.einsum("ki,ij,kj->k", states, Q, states)
            + np.einsum("ki,ij,kj->k", inputs, R, inputs))


def quadratic(x, P):
    return float(x @ P @ x)


def evaluate_gain(A, B, Q, R, K, states, inputs, horizon):
    A_K = A + B @ K
    radius = rho(A_K)
    if radius >= 1:
        raise ValueError(f"Ganho instável, raio espectral {radius}")
    stage = Q + K.T @ R @ K
    P_K = solve_discrete_lyapunov(A_K.T, stage)
    collection = stage_cost(states[:-1], inputs, Q, R)
    row = dict(rho_malha_fechada=radius, residuo_lyapunov=relative(
        P_K - A_K.T @ P_K @ A_K, stage))
    curves = {}
    for name, initial, prefix in (
        ("direto", states[0], np.empty(0)), ("apos_coleta", states[-1], collection)
    ):
        xs, us = simulate(A, B, initial, K=K, steps=horizon - len(prefix))
        cumulative = np.r_[0., np.cumsum(np.r_[prefix, stage_cost(xs[:-1], us, Q, R)])]
        tail = quadratic(xs[-1], P_K)
        total = float(prefix.sum()) + quadratic(initial, P_K)
        row.update({f"custo_{name}": total, f"cauda_{name}": tail,
                    f"erro_truncamento_{name}": abs(cumulative[-1] + tail - total)})
        curves[name] = cumulative
    return P_K, row, curves


def check_candidate(method, values, lmis, context, args, *, save_matrices=False):
    A, B, Q, R, D, states, inputs, P_star, K_star, H_star, riccati = context
    n = A.shape[0]
    matrices = {key: expr.value for key, expr in values.items()}
    diagnostics = {key: psd(expr.value) for key, expr in lmis.items()}
    row = dict(lmis=diagnostics)
    residuals = [metric["violacao"] for metric in diagnostics.values()]
    errors = {}
    if method == "original":
        H = matrices["H"]
        K = -np.linalg.solve(H[n:, n:], H[:n, n:].T)
        P_H = H[:n, :n] + H[:n, n:] @ K
        errors.update(W=relative(matrices["W"], P_star), P_H=relative(P_H, P_star))
        positive = mineig(H[n:, n:]) > 0
        row["lambda_min_H22"] = mineig(H[n:, n:])
    else:
        Y, G, Gamma, Z = (matrices[key] for key in ("Y", "G", "Gamma", "Z"))
        P_bar = np.linalg.solve(Y[:n, :n], np.eye(n))
        K = Y[:n, n:].T @ P_bar
        row["lambda_min_Y"] = mineig(Y)
        positive = row["lambda_min_Y"] > 0
        row["residuo_DG_Y"] = relative(D @ G, Y)
        row["residuo_A_K_dados"] = relative(Z[:, :n] @ P_bar, A + B @ K)
        residuals.extend([row["residuo_DG_Y"], row["residuo_A_K_dados"]])
        row.update(tr_Gamma=float(np.trace(Gamma)), limite_direto=quadratic(states[0], Gamma),
                   limite_apos_coleta=float(stage_cost(states[:-1], inputs, Q, R).sum())
                   + quadratic(states[-1], Gamma))
        errors.update(Gamma=relative(Gamma, P_star), P_bar=relative(P_bar, P_star),
                      tr_Gamma=abs(np.trace(Gamma) - np.trace(P_star)) / np.trace(P_star))
        if method == "epigrafica":
            H = np.linalg.solve(Y, np.eye(Y.shape[0]))
            errors.update(H=relative(H, H_star), W_H=relative(matrices["W_H"], H_star))
    P_K, evaluation, curves = evaluate_gain(A, B, Q, R, K, states, inputs, args.horizon)
    row.update(evaluation)
    residuals.append(row["residuo_lyapunov"])
    for panel in curves:
        residuals.append(row[f"erro_truncamento_{panel}"] / max(1., row[f"custo_{panel}"]))
    order = dict(P_K_menos_P_star=psd(P_K - P_star))
    if method != "original":
        order.update(P_bar_menos_P_K=psd(P_bar - P_K), Gamma_menos_P_bar=psd(Gamma - P_bar))
    row["ordem_loewner"] = order
    # Use a escala do par na ordem de Loewner, inclusive para diferenças quase nulas.
    pairs = [(P_K, P_star)] if method == "original" else [
        (P_K, P_star), (P_bar, P_K), (Gamma, P_bar)]
    for metric, (upper, lower) in zip(order.values(), pairs):
        metric["violacao_escala_par"] = max(0., -metric["lambda_min"]) / max(
            1., float(np.linalg.norm(upper, 2)), float(np.linalg.norm(lower, 2)))
        residuals.append(metric["violacao_escala_par"])
    errors.update(K=relative(K, K_star), P_K=relative(P_K, P_star))
    for panel in curves:
        key = f"custo_{panel}"
        errors[key] = abs(row[key] - riccati[key]) / max(1., riccati[key])
    row["erros_riccati"] = errors
    row["residuo_maximo"] = max(residuals)
    row["ganho"] = K.tolist()
    if save_matrices:
        matrices.update(P_K=P_K)
        if method == "original":
            matrices["P_H"] = P_H
        else:
            matrices["P_bar"] = P_bar
        row["matrizes"] = {name: matrix.tolist() for name, matrix in matrices.items()}
        row["matrizes_lmi"] = {name: expr.value.tolist() for name, expr in lmis.items()}
    valid = (positive and max(residuals) <= args.residual_tol
             and (method == "gamma_mais" or max(errors.values()) <= args.opt_tol))
    return valid, row, curves


def solve_case(method, problem, values, lmis, context, args, *, save_matrices=False,
               accept_infeasible=False):
    attempts = []
    schedules = [(cp.CLARABEL, 1e-9, True), (cp.CLARABEL, 1e-11, True),
                 (cp.CLARABEL, 1e-10, False)]
    if cp.SCS in cp.installed_solvers():
        schedules.append((cp.SCS, 1e-9, True))
    row = {}
    for solver, tol, equilibrate in schedules:
        attempt = dict(solver=solver, tolerancia=tol, equilibracao=equilibrate)
        attempts.append(attempt)
        options = (dict(tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol,
                        equilibrate_enable=equilibrate, max_iter=300)
                   if solver == cp.CLARABEL else dict(eps=tol, max_iters=100000))
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                problem.solve(solver=solver, warm_start=False, **options)
            attempt["avisos"] = [str(item.message) for item in caught]
            attempt["status"] = problem.status
            if (method == "gamma_menos" or accept_infeasible) and problem.status == cp.INFEASIBLE:
                return dict(status=problem.status, solver=solver, resultado="validado", objetivo=None,
                            tentativas=attempts), None
            if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                if method == "gamma_menos":
                    continue
                valid, row, curves = check_candidate(method, values, lmis, context, args,
                                                     save_matrices=save_matrices)
                row.update(status=problem.status, solver=solver, objetivo=float(problem.value))
                attempt["residuo_maximo"] = row["residuo_maximo"]
                attempt["erro_riccati_maximo"] = max(row["erros_riccati"].values())
                if valid and (problem.status == cp.OPTIMAL or len(attempts) > 1):
                    return dict(row, resultado="validado", tentativas=attempts), curves
        except (cp.error.SolverError, np.linalg.LinAlgError, ValueError) as error:
            attempt["erro"] = str(error)
            attempt.setdefault("status", "solver_error")
    row.setdefault("status", attempts[-1]["status"])
    row.setdefault("solver", attempts[-1]["solver"])
    return dict(row,
                resultado="inconclusivo", tentativas=attempts), None


def prepare_system(index, args):
    A, Q = SYSTEMS[index]
    B = R = np.eye(4)
    inputs = np.random.default_rng(COLLECTION_SEED).normal(
        0., COLLECTION_STD, size=(COLLECTION_STEPS, B.shape[1]))
    states, _ = simulate(A, B, X0, inputs.copy())
    X_minus, X_plus = states[:-1].T, states[1:].T
    D = np.vstack((X_minus, inputs.T))
    singular = np.linalg.svd(D, compute_uv=False)
    rank_tol = singular[0] * max(D.shape) * np.finfo(float).eps
    data = dict(posto=int(np.count_nonzero(singular > rank_tol)),
                valores_singulares=singular.tolist(), tolerancia_posto=rank_tol,
                condicionamento=float(singular[0] / singular[-1]),
                residuo_projecao=relative(X_plus @ np.linalg.pinv(D) @ D, X_plus),
                residuo_dinamica=relative(A @ X_minus + B @ inputs.T, X_plus),
                rho_A=rho(A), custo_coleta=float(stage_cost(states[:-1], inputs, Q, R).sum()))
    if data["posto"] != D.shape[0] or max(
        data["residuo_projecao"], data["residuo_dinamica"]
    ) > args.residual_tol:
        raise ValueError(f"Dados inválidos para o sistema {index + 1}: {data}")

    P_star, K_star = reference(A, B, Q, R)
    F = np.hstack((A, B))
    H_star = block_diag(Q, R) + F.T @ P_star @ F
    P_K, riccati, riccati_curves = evaluate_gain(A, B, Q, R, K_star, states, inputs, args.horizon)
    direct = quadratic(X0, P_star)
    after_collection = data["custo_coleta"] + quadratic(states[-1], P_star)
    np.testing.assert_allclose([data["rho_A"], np.trace(P_star), direct, after_collection],
                               REFERENCES[index], atol=5.1e-9, rtol=0)
    reference_error = relative(P_K, P_star)
    riccati_valid = max(reference_error, riccati["residuo_lyapunov"], *(
        riccati[f"erro_truncamento_{panel}"] / max(1., riccati[f"custo_{panel}"])
        for panel in riccati_curves)) <= args.residual_tol
    riccati.update(status="referencia", resultado="validado" if riccati_valid else "inconclusivo",
                   objetivo=None, tr_P_star=float(np.trace(P_star)), J_star=direct,
                   J_coleta_mais_J_star=after_collection, erros_riccati=dict(P_K=reference_error),
                   ganho=K_star.tolist())
    context = (A, B, Q, R, D, states, inputs, P_star, K_star, H_star, riccati)
    return context, data, riccati_curves


def run_system(index, args):
    context, data, riccati_curves = prepare_system(index, args)
    _, _, Q, R, D, states, _, P_star, _, _, riccati = context
    X_plus = states[1:].T
    direct = riccati["J_star"]
    rows = dict(riccati=riccati)
    curves = dict(riccati=riccati_curves)
    gamma_less = .90 * P_star
    for method, builder, options in (
        ("proposta", guaranteed_sdp, {}),
        ("original", original_sdp, {}),
        ("epigrafica", guaranteed_sdp, dict(beta=args.beta)),
        ("gamma_mais", guaranteed_sdp, dict(gamma=1.10 * P_star)),
        ("gamma_menos", guaranteed_sdp, dict(gamma=gamma_less)),
    ):
        problem, values, lmis = builder(D, X_plus, Q, R, eps=args.eps, **options)
        rows[method], curves[method] = solve_case(method, problem, values, lmis, context, args)
    rows["gamma_menos"].update(lambda_min_Gamma_menos_P_star=mineig(gamma_less - P_star),
                               lambda_max_Gamma_menos_P_star=-mineig(P_star - gamma_less),
                               limite_direto=quadratic(X0, gamma_less), J_star=direct)
    return dict(sistema=index + 1, dados=data, metodos=rows), curves


def plot_system(report, curves, out, horizon):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    system = report["sistema"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    styles = (
        ("proposta", "LMI proposta", "#0072B2", "-", "o", 0),
        ("original", "LMI original", "#D55E00", "--", "s", 1),
        ("riccati", "Riccati", "#222222", ":", "^", 2),
        ("gamma_mais", "LMI proposta (Γ₊ fixada)", "#009E73", "-.", "D", 3),
    )
    for ax, panel, title in zip(axes, ("direto", "apos_coleta"),
                                ("Controle desde k = 0", "Controle após a coleta")):
        for method, label, color, line, marker, offset in styles:
            if curves[method] is None:
                continue
            row = report["metodos"][method]
            label += f"  {row[f'custo_{panel}']:.8f}"
            if f"limite_{panel}" in row:
                label += f" (limite {row[f'limite_{panel}']:.8f})"
            ax.plot(np.arange(horizon + 1), curves[method][panel], label=label,
                    color=color, linestyle=line, marker=marker, markersize=4,
                    markevery=(offset, 5), markerfacecolor="white")
        if panel == "apos_coleta":
            ax.axvline(8, color="0.45", linestyle="--", linewidth=1)
            ax.text(8, .25, "  k = 8", transform=ax.get_xaxis_transform())
        ax.set(title=title, xlabel="Passo k", ylabel="Custo acumulado")
        ax.grid(alpha=.2)
        ax.legend(loc="lower right", fontsize=8, title="Custos totais em horizonte infinito")
    fig.suptitle(f"Sistema {system} · LQR discreto")
    for extension in ("png", "pdf"):
        fig.savefig(out / f"sistema_{system}.{extension}", dpi=180)
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/lqr_data_experiment"))
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--beta", type=float, default=1.)
    parser.add_argument("--residual-tol", type=float, default=1e-7)
    parser.add_argument("--opt-tol", type=float, default=1e-4)
    args = parser.parse_args(argv)
    if args.horizon < 40:
        parser.error("O horizonte deve ter pelo menos 40 passos.")
    for value in (args.eps, args.beta, args.residual_tol, args.opt_tol):
        if not np.isfinite(value) or value <= 0:
            parser.error("Epsilon, beta e tolerâncias devem ser positivos e finitos.")
    return args


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reports = []
    for index in range(len(SYSTEMS)):
        report, curves = run_system(index, args)
        plot_system(report, curves, args.out, args.horizon)
        reports.append(report)
        for method, row in report["metodos"].items():
            print(f"Sistema {index + 1} | {method:12} | {row['status']:20} | {row['resultado']}")
    settings = {key: value for key, value in vars(args).items() if key != "out"}
    (args.out / "resultados.json").write_text(
        json.dumps(dict(configuracao=settings, sistemas=reports), indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    return int(any(row["resultado"] != "validado" for report in reports
                   for row in report["metodos"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
