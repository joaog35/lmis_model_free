"""Gera os dados, as figuras e as tabelas de resíduos da comparação dos três SDPs."""
import argparse
import json
import platform
from pathlib import Path
from types import SimpleNamespace

import clarabel
import cvxpy as cp
import numpy as np
import scipy
from scipy.linalg import block_diag

from .lqr_data_experiment import (
    COLLECTION_SEED, COLLECTION_STD, COLLECTION_STEPS, guaranteed_sdp, original_sdp,
    prepare_system, psd, quadratic, solve_case, stage_cost,
)
from .lqr_lmi import mineig, simulate
from .lqr_lmi_figures import render_gamma_gap, render_state_comparison


PROBLEMS = ((9, 1), (4, 0))
METHODS = (("original", "Original"), ("gamma_mais", "Custo garantido"),
           ("proposta", "Ótimo recuperado"))
OUTPUT = Path("results/experimentos_numericos")
GAMMA_FACTOR = 2
LOWER_GAMMA_FACTOR = .9
RICCATI_SCALES = range(1, 13)
HORIZON = 16


def difference(upper, lower):
    result = psd(upper - lower)
    scale = max(1., float(np.linalg.norm(upper, 2)), float(np.linalg.norm(lower, 2)))
    return dict(lambda_min=result["lambda_min"], escala=scale,
                violacao=max(0., -result["lambda_min"]) / scale)


def inspect_solution(method, row, context, args):
    A, B, Q, R, D, states, _, P_star, K_star, _, riccati = context
    if not row.get("matrizes"):
        return
    matrices = {name: np.array(matrix) for name, matrix in row["matrizes"].items()}
    K = np.array(row["ganho"])
    P_K = matrices["P_K"]
    A_K = A + B @ K
    stage = Q + K.T @ R @ K
    x, u = simulate(A, B, states[0], K=K, steps=args.horizon)
    finite_cost = float(stage_cost(x[:-1], u, Q, R).sum())
    row.update(trajetoria=dict(x=x.tolist(), u=u.tolist()), custo_finito=finite_cost,
               erro_relativo_K=float(np.linalg.norm(K - K_star) / np.linalg.norm(K_star)),
               excesso_relativo_J=(row["custo_direto"] - riccati["J_star"]) / riccati["J_star"])
    errors = [abs(finite_cost + quadratic(x[-1], P_K) - row["custo_direto"])
              / max(1., row["custo_direto"])]
    if method == "original":
        F = np.hstack((A, B))
        H, W, P_H = (matrices[key] for key in ("H", "W", "P_H"))
        weight = block_diag(Q, R)
        X_plus = states[1:].T
        diagnostics = dict(
            Bellman=difference(weight + F.T @ P_H @ F, H),
            Bellman_dados=difference(D.T @ weight @ D + X_plus.T @ P_H @ X_plus, D.T @ H @ D),
            P_H_menos_W=difference(P_H, W), P_star_menos_P_H=difference(P_star, P_H),
        )
        row["cota_inferior_direto"] = quadratic(x[0], W)
    else:
        Gamma, P_bar, G, Y = (matrices[key] for key in ("Gamma", "P_bar", "G", "Y"))
        diagnostics = dict(Bellman=difference(P_bar, A_K.T @ P_bar @ A_K + stage),
                           Gamma_menos_P_bar=difference(Gamma, P_bar),
                           P_bar_menos_P_K=difference(P_bar, P_K),
                           Gamma_menos_P_K=difference(Gamma, P_K))
        row["residuo_DG_Y_absoluto"] = float(np.linalg.norm(D @ G - Y, "fro"))
        row["folga_cota_direto"] = row["limite_direto"] - row["custo_direto"]
        errors.append(max(0., -row["folga_cota_direto"]) / max(1., row["custo_direto"]))
    row["auditoria_certificados"] = diagnostics
    row["residuo_maximo_relatorio"] = max(row["residuo_maximo"], *errors,
                                           *(test["violacao"] for test in diagnostics.values()))
    if row["residuo_maximo_relatorio"] > args.residual_tol:
        row["resultado"] = "inconclusivo"


def solve_problem(number, index, args):
    context, data, _ = prepare_system(index, args)
    A, B, Q, R, D, states, inputs, P_star, _, _, riccati = context
    X_plus = states[1:].T
    gamma = GAMMA_FACTOR * Q
    result = dict(problema=number, dados=data, riccati=dict(riccati, P_star=P_star.tolist()),
                  Gamma_prescrita=gamma.tolist(), metodos={},
                  matrizes={name: array.tolist() for name, array in
                            dict(A=A, B=B, Q=Q, R=R, D=D, X_menos=states[:-1].T,
                                 X_mais=X_plus, U_menos=inputs.T).items()})
    for method, builder, options in (("original", original_sdp, {}),
                                      ("gamma_mais", guaranteed_sdp, dict(gamma=gamma)),
                                      ("proposta", guaranteed_sdp, {})):
        problem, values, lmis = builder(D, X_plus, Q, R, eps=args.eps, **options)
        row, _ = solve_case(method, problem, values, lmis, context, args, save_matrices=True)
        inspect_solution(method, row, context, args)
        if method == "original" and row["resultado"] != "validado":
            result["original_sem_congruencia"] = row
            problem, values, lmis = original_sdp(D, X_plus, Q, R, eps=args.eps, condition_M2=True)
            row, _ = solve_case(method, problem, values, lmis, context, args, save_matrices=True)
            inspect_solution(method, row, context, args)
            row["congruencia_M2"] = True
        result["metodos"][method] = row
    return result


def experiment_settings():
    return SimpleNamespace(horizon=HORIZON, eps=1e-8, residual_tol=1e-7, opt_tol=1e-4)


def test_prescribed_gamma(gamma, context, args):
    _, _, Q, R, D, states, _, P_star, _, _, riccati = context
    problem, values, lmis = guaranteed_sdp(D, states[1:].T, Q, R, gamma=gamma, eps=args.eps)
    solution, _ = solve_case("gamma_mais", problem, values, lmis, context, args,
                             accept_infeasible=True)
    initial_attempts = solution["tentativas"]
    eliminated = solution["resultado"] != "validado"
    if eliminated:
        problem, values, lmis = guaranteed_sdp(D, states[1:].T, Q, R, gamma=gamma,
                                               eps=args.eps, eliminate_G=True)
        solution, _ = solve_case("gamma_mais", problem, values, lmis, context, args,
                                 accept_infeasible=True)
    delta = gamma - P_star
    lower, upper = mineig(delta), -mineig(-delta)
    observed = "inconclusivo"
    cost = None
    if solution["resultado"] == "validado":
        if solution["status"] == cp.INFEASIBLE:
            observed = "inviável"
        else:
            observed = "viável"
            cost = solution["custo_direto"]
    expected = "viável" if lower >= 0. else "inviável"
    conclusion = "inconclusivo"
    if observed == expected:
        conclusion = "confirmado"
    elif observed == "inconclusivo" and difference(gamma, P_star)["violacao"] > args.residual_tol:
        # Qualquer ganho certificado exigiria Gamma >= P_K >= P_star.
        conclusion = "inviável pela ordem matricial"
    J_star = riccati["J_star"]
    row = dict(Gamma=gamma.tolist(), lambda_min_Gamma_menos_P_star=lower,
               lambda_max_Gamma_menos_P_star=upper, esperado=expected, observado=observed,
               resultado=conclusion, status=solution["status"], solver=solution["solver"],
               residuo_maximo=solution.get("residuo_maximo"), J_star=J_star, J_K=cost,
               excesso_relativo=None if cost is None else cost / J_star - 1.,
               tentativas=solution["tentativas"], eliminacao_G=eliminated)
    if eliminated:
        row["tentativas_sem_eliminacao_G"] = initial_attempts
    return row


def test_scaled_pstar(context, args):
    P_star = context[7]
    return [dict(alpha=alpha, **test_prescribed_gamma(alpha * P_star, context, args))
            for alpha in RICCATI_SCALES]


def test_lower_gamma(context, args):
    P_star = context[7]
    return test_prescribed_gamma(LOWER_GAMMA_FACTOR * P_star, context, args)


def markdown_table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(fields) + " |" for fields in lines)


def formatted(value, fmt=".4e"):
    return "—" if value is None else format(value, fmt)


def residual_tables(case):
    methods = case["metodos"]
    lmi_rows = []
    certificate_rows = []
    for method, label in METHODS:
        row = methods[method]
        lmis = row.get("lmis", {})
        first, second, positive = (("M1", "M2", "lambda_min_H22") if method == "original"
                                   else ("M", "L", "lambda_min_Y"))
        lmi_rows.append([label, *(formatted(lmis.get(key, {}).get("lambda_min"))
                                  for key in (first, second)),
                         formatted(row.get(positive)), formatted(row.get("residuo_DG_Y")),
                         formatted(row.get("rho_malha_fechada"), ".4f"),
                         f"`{row['status']}`", row["resultado"]])
        checks = row.get("auditoria_certificados", {})
        cost_order = row.get("ordem_loewner", {})
        keys = ("Bellman", "P_H_menos_W", "P_star_menos_P_H", "P_bar_menos_P_K",
                "Gamma_menos_P_bar", "Gamma_menos_P_K")
        certificate_rows.append([label, *(formatted(checks.get(key, {}).get("lambda_min"))
                                          for key in keys),
                                 formatted(cost_order.get("P_K_menos_P_star", {}).get("lambda_min")),
                                 formatted(row.get("folga_cota_direto")),
                                 formatted(row.get("residuo_maximo_relatorio"))])
    lmi_header = ("Método", "λ₁", "λ₂", "λ₊", "δ(DG − Y)", "ρ(A + BK)", "Status", "Verificação")
    certificate_header = ("Método", "Bellman", "P_H − W", "P★ − P_H", "P̄ − P_K",
                          "Γ − P̄", "Γ − P_K", "P_K − P★", "x₀ᵀΓx₀ − J_K(x₀)", "Máx. escalado")
    lines = ["**LMIs, igualdade e estabilidade**", markdown_table(lmi_header, lmi_rows),
             "**Bellman e cotas de custo**", markdown_table(certificate_header, certificate_rows)]
    original = case.get("original_sem_congruencia")
    if original is not None:
        margin = original.get("auditoria_certificados", {}).get("Bellman", {}).get("lambda_min")
        lines.append(f"O original sem congruência foi inconclusivo (margem de Bellman {formatted(margin)}). "
                     "A linha final usa o controlador obtido com a congruência equivalente em M₂. "
                     "A margem de M₂ é avaliada no bloco original.")
    return "\n\n".join(lines)


def scaled_pstar_table(tests):
    rows = [[str(test["alpha"]), formatted(test["lambda_min_Gamma_menos_P_star"], ".4f"),
             f"{test['solver']} (`{test['status']}`)", test["observado"],
             formatted(test["residuo_maximo"]), formatted(test["J_K"], ".4f"),
             formatted(test["excesso_relativo"])] for test in tests]
    headers = ("α", "λ mín.(Γ − P★)", "Solver e status", "Viabilidade numérica",
               "Máx. escalado", "J_K(x₀)", "J_K/J★ − 1")
    table = ("A cota Γ = αP★ admite o controlador ótimo para α ≥ 1. "
             "Os custos da tabela são dos ganhos obtidos pelo SDP.\n\n"
             + markdown_table(headers, rows))
    unconfirmed = [str(test["alpha"]) for test in tests if test["observado"] != "viável"]
    if unconfirmed:
        table += "\n\nO solver não confirmou uma solução viável para α = " + ", ".join(unconfirmed) + "."
    retried = [str(test["alpha"]) for test in tests if test["eliminacao_G"]]
    if retried:
        table += ("\n\nPara α = " + ", ".join(retried) + ", a primeira síntese foi inconclusiva. "
                  "A nova tentativa substituiu G = D⁻¹Y no SDP, o que é equivalente para D inversível.")
    return table


def lower_gamma_table(test):
    headers = ("Γ prescrita", "λ máx.(Γ − P★)", "Status", "Viabilidade")
    rows = [[f"{LOWER_GAMMA_FACTOR:g} P★", formatted(test["lambda_max_Gamma_menos_P_star"], ".4f"),
             f"`{test['status']}`", test["observado"]]]
    return markdown_table(headers, rows)


def write_results(cases, args, out):
    config = dict(vars(args), semente=COLLECTION_SEED, desvio_coleta=COLLECTION_STD,
                  transicoes_coleta=COLLECTION_STEPS, fator_Gamma=GAMMA_FACTOR,
                  escalas_Gamma_P_star=list(RICCATI_SCALES), fator_Gamma_abaixo=LOWER_GAMMA_FACTOR,
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  cvxpy=cp.__version__, clarabel=clarabel.__version__)
    (out / "resultados.json").write_text(json.dumps(dict(configuracao=config, problemas=cases),
                                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    description = [
        "# Resíduos dos experimentos LQR",
        "λ₁ e λ₂ são os menores autovalores da parte simétrica dos blocos M₁ e M₂ no método original, "
        "e dos blocos M (Bellman) e L (cota) nos dois métodos alternativos. λ₊ é a margem de H₂₂ "
        "ou Y antes do deslocamento por εI. O resíduo δ(DG − Y) usa a norma de Frobenius de DG − Y "
        "dividida por max(1, ‖Y‖_F). Estabilidade exige ρ(A + BK) < 1.",
        "As colunas matriciais da tabela de certificados também apresentam o menor autovalor simetrizado. "
        "O resíduo de Bellman original é diag(Q, R) + [A B]ᵀP_H[A B] − H. "
        "Nas formulações alternativas, é P̄ − (A + BK)ᵀP̄(A + BK) − (Q + KᵀRK), com P̄ = Y₁₁⁻¹. "
        "A folga escalar compara a cota x₀ᵀΓx₀ com o custo realizado por Lyapunov.",
        f"Margens negativas indicam violações. O critério de aceitação para os resíduos escalados "
        f"é {args.residual_tol:.0e}, com ε = {args.eps:.0e} nas condições de positividade estrita. "
        "A escala é max(1, ‖M_s‖₂) para um bloco simetrizado e max(1, ‖S‖₂, ‖T‖₂) para diferenças S − T. "
        "Um travessão indica condição inaplicável ou valor indisponível para uma solução inconclusiva. "
        "As tolerâncias e os status de cada tentativa do solver estão em [`resultados.json`](resultados.json).",
    ]
    for case in cases:
        description.extend([f"## Caso {case['problema']}", residual_tables(case),
                            "### Viabilidade com Γ = αP★",
                            scaled_pstar_table(case["teste_gamma_P_star"]),
                            "### Viabilidade com Γ ≺ P★",
                            lower_gamma_table(case["teste_gamma_abaixo"])])
    (out / "residuos.md").write_text("\n\n".join(description) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    args = experiment_settings()
    cases = []
    for number, index in PROBLEMS:
        case = solve_problem(number, index, args)
        context, _, _ = prepare_system(index, args)
        case["teste_gamma_P_star"] = test_scaled_pstar(context, args)
        case["teste_gamma_abaixo"] = test_lower_gamma(context, args)
        cases.append(case)
    write_results(cases, args, out)
    failed = False
    for case in cases:
        for method, row in case["metodos"].items():
            print(f"Problema {case['problema']} | {method:10} | {row['status']:18} | {row['resultado']}")
            failed |= row["resultado"] != "validado"
        sweep = case["teste_gamma_P_star"]
        for test in sweep:
            if test["alpha"] == 1 or test["observado"] != "viável":
                print(f"Problema {case['problema']} | alpha={test['alpha']:g} | "
                      f"{test['solver']} {test['status']} | {test['observado']}")
        below = case["teste_gamma_abaixo"]
        print(f"Problema {case['problema']} | Gamma < P_star | {below['status']} | {below['resultado']}")
        failed |= (below["resultado"] != "confirmado" or below["observado"] != "inviável"
                   or below["lambda_max_Gamma_menos_P_star"] >= 0.)
        failed |= any(test["observado"] != "viável" for test in sweep)
        if all(row["resultado"] == "validado" for row in case["metodos"].values()):
            render_state_comparison(case, out)
        render_gamma_gap(case, out)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
