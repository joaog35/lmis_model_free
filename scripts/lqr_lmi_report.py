"""Relatório dos casos centralizados 9 e 4, derivado dos resultados salvos."""
import json
from html import escape
import numpy as np
from lqr_lmi_figures import read


def report(out):
    cases=read(out,'comparacao_casos.csv')
    meta=json.loads((out/'metadados.json').read_text())
    lines=['# LQR centralizado — casos 9 e 4',
        'Farjadnasab e Babazadeh (2022), *Model-free LQR design by Q-function learning*, seção 5.1.1. [DOI](https://doi.org/10.1016/j.automatica.2021.110060). Matrizes e valores publicados conforme especificação desta reprodução; caso 4: Tabela 5 e pesos do apêndice.',
        '## Protocolo',
        'Convenção **u = Kx**. Ambos os casos usam o mesmo solver do Problema 4, sem identificação de A/B, regularização ou substituição pelo ganho DARE. A e B servem para simular e avaliar. A referência usa solve_discrete_are e K_DARE = -solve(R+B.T@P@B, B.T@P@A).',
        '```text\nmax trace(W)\nD = vstack([X_minus, U_minus]); Lambda = block_diag(Q,R)\nM1 = [[H11-W, H12], [H12.T, H22]] >= 0\nT = X_plus.T @ H12\nM2 = [[X_plus.T @ H11 @ X_plus - D.T @ (H-Lambda) @ D, T],\n      [T.T, H22]] >= 0\nK_LMI = -solve(H22, H12.T)\n```',
        'Clarabel: max_iter=300; tol_gap_abs, tol_gap_rel e tol_feas = 1e-9. Os CSVs preservam status, avisos, autovalores mínimos e violações relativas das LMIs. residual_acceptable exige H22 positiva definida e violações relativas de no máximo 1e-7.',
        'Escolhas desta reprodução, para ambos os casos: x0 de coleta = [1,2,3,4] e entradas `0.1 * np.random.default_rng(42).standard_normal((8,4))`. São oito transições e nove estados: X_minus e X_plus têm dimensão 4×8; D tem dimensão 8×8 e posto 8. Estas sementes e entradas não são atribuídas ao artigo.',
        'Durante a coleta (k=0,…,7), cada componente de u_k é uma amostra pseudoaleatória gaussiana independente, de média zero e desvio padrão 0,1 (variância 0,01). A semente 42 torna a sequência reproduzível e idêntica nos dois casos. Os estados são gerados pela dinâmica determinística x_{k+1}=A x_k+B u_k, sem ruído adicional. A partir de k=8, usa-se u_k=K x_k por 32 transições, separadamente com K_LMI e K_DARE, partindo do mesmo x_8.',
        'A amostra de avaliação já configurada foi preservada: `np.random.default_rng(2026).normal(0,np.sqrt(5),(20,4))`, ou seja, 20 condições N(0,5I_4). A mesma amostra é usada nos dois casos e para ambos os ganhos. Os CSVs de custos preservam cada condição inicial.',
        'O custo de horizonte infinito é calculado sem truncamento: P_K = solve_discrete_lyapunov((A+BK).T,Q+K.T@R@K), J(x0)=x0.T@P_K@x0. A tabela mostra a média amostral dos 20 custos.',
        '## Experimento 1 — caso 9',
        'A configuração existente foi preservada. A figura mostra os quatro estados durante a coleta e após u_8=Kx_8, seguindo o protocolo da Figura 1 do artigo. LMI e DARE partem do mesmo x_8; são exibidas 32 transições de controle.',
        '![Quatro estados do caso 9](caso9_trajetorias.png)',
        '![Controle do caso 9](caso9_controle.png)',
        '## Experimento 2 — caso 4',
        'Usa A da Tabela 5 fornecida e B=Q=R=I_4. As verificações conferem rho(A) ≈ 0,725585 e rho(A+BK_DARE) ≈ 0,314853.',
        '![Quatro estados do caso 4](caso4_trajetorias.png)',
        '![Controle do caso 4](caso4_controle.png)',
        '## Comparação conjunta — custo médio infinito',
        'Os valores da Tabela 2 do artigo são identificados separadamente. A comparação principal é a concordância LMI/DARE na mesma amostra; não se espera reproduzir a média publicada usando condições iniciais diferentes.',
        '| Caso | LMI reprodução | DARE reprodução | LMI publicado | DARE publicado | ΔJ relativo |',
        '|---|---:|---:|---:|---:|---:|']
    for c in cases:
        lines.append(f"| {c['plant']} | {float(c['mean_cost_LMI']):.10f} | {float(c['mean_cost_DARE']):.10f} | {float(c['published_cost_LMI']):.4f} | {float(c['published_cost_DARE']):.4f} | {float(c['cost_relative_difference']):.3e} |")
    lines += ['## Raios espectrais e normas dos ganhos',
        'A referência esperada é a solução DARE (Riccati). Ambos os raios abaixo são de A+BK; valores menores que 1 confirmam estabilidade. Todas as normas dos ganhos são de Frobenius. O erro relativo é ||K_LMI−K_DARE||_F / ||K_DARE||_F.',
        '| Caso | ρ DARE (esperado) | ρ LMI | Norma K_DARE | Norma K_LMI | Norma da diferença | Erro relativo K |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for c in cases:
        lines.append('| '+c['plant']+' | '+' | '.join(f"{float(c[k]):.10g}" for k in
            ('spectral_radius_DARE','spectral_radius','gain_norm_DARE','gain_norm_LMI','gain_difference_norm','gain_relative_error'))+' |')
    lines += ['## Custo das trajetórias exibidas',
        'Para cada caso, LMI e DARE partem do mesmo estado x_8 ao terminar a coleta. O custo de trajetória é J_32(x_8) = soma de k=8 a 39 de (x_k.T Q x_k + u_k.T R u_k), sem custo terminal. A coleta k=0,…,7 não entra nesta comparação; o último estado mostrado é x_40. Este custo finito de uma trajetória difere da média de horizonte infinito nas 20 condições de avaliação. ΔJ relativo = (J_LMI−J_DARE)/J_DARE.',
        '| Caso | J_32 DARE | J_32 LMI | ΔJ relativo |',
        '|---|---:|---:|---:|']
    for c in cases:
        lines.append(f"| {c['plant']} | {float(c['trajectory_cost_DARE']):.12f} | {float(c['trajectory_cost_LMI']):.12f} | {float(c['trajectory_cost_relative_difference']):.3e} |")
    from lqr_lmi_numerics import section
    lines += section(out,meta)
    lines+=['## Matrizes e diagnósticos',
        'As matrizes de coleta abaixo vêm dos arquivos NPZ salvos. X_minus=[x_0 … x_7], U_minus=[u_0 … u_7], D=[X_minus; U_minus] e X_plus=[x_1 … x_8]. Cada coluna corresponde a uma transição: as quatro primeiras linhas de D contêm o estado de origem e as quatro últimas, a entrada aplicada. D tem dimensão 8×8 e X_plus, 4×8. Os valores exibidos são arredondados a nove casas decimais; os NPZs preservam a precisão original.']
    for c in cases:
        m=np.load(out/f"{c['plant']}_matrizes.npz")
        lines += [f"### {c['plant']}"]
        for key in ('A','B','Q','R','D','X_plus','K_LMI','K_DARE'):
            lines += [f'**{key}**', '```text\n'+np.array2string(m[key],precision=9,max_line_width=160)+'\n```']
        lines += [f"Posto D: {c['rank']}; status: {c['solver_status']}; resíduos aceitáveis: {c['residual_acceptable']}. rho(A)={max(abs(np.linalg.eigvals(m['A']))):.9f}; rho(A+BK_LMI)={float(c['spectral_radius']):.9f}; rho(A+BK_DARE)={float(c['spectral_radius_DARE']):.9f}. Erro relativo de ganho: {float(c['gain_relative_error']):.3e}."]
    lines += ['## Saída completa do solver de LMIs',
        'Cada tabela transcreve todas as linhas do log da execução correspondente, incluindo compilação CVXPY, configuração Clarabel, iterações, término, resumo e avisos. Linhas vazias também são preservadas. Os tempos e horários podem variar entre execuções.']
    for c in cases:
        name=f"{c['plant']}_solver.log"
        log_lines=(out/name).read_text(encoding='utf-8').splitlines()
        lines += [f"### Solver — {c['plant']}",f'[Log completo em texto]({name})',
                  '| Linha | Saída CVXPY / Clarabel |','|---:|---|']
        for i,line in enumerate(log_lines,1):
            cell=escape(line).replace('|','&#124;').replace(' ','&#32;').replace('\t','&#32;'*4)
            lines.append(f'| {i} | <code>{cell}</code> |')
    lines += ['## Reprodução e arquivos',
        '```bash\nconda run -n lmis python scripts/lqr_lmi.py\n```',
        f"Python {meta['python']}; NumPy {meta['numpy']}; SciPy {meta['scipy']}; CVXPY {meta['cvxpy']}; Clarabel {meta['clarabel']}. Matplotlib pode ser carregado da instalação local compatível util_calc quando ausente no ambiente lmis.",
        'Em `results/lqr_lmi/`: `comparacao_casos.csv` contém a tabela conjunta; `caso9_metricas.csv` e `caso4_metricas.csv` contêm diagnósticos; `caso9_custos_pareados.csv` e `caso4_custos_pareados.csv` contêm 20 pares cada; `caso9_trajetorias.csv` e `caso4_trajetorias.csv` contêm 82 linhas cada, com estados, controles, custo por etapa e acumulado (incluindo a coleta). Os arquivos `caso9_matrizes.npz` e `caso4_matrizes.npz` guardam matrizes, ganhos, LMIs e amostra de avaliação. `caso9_trajetorias`, `caso4_trajetorias`, `caso9_controle` e `caso4_controle`, em PNG e PDF, são gerados dos CSVs. `metadados.json` registra sementes e versões; `verificacao.json` registra a auditoria dos arquivos salvos.',
        'A auditoria reconstrói as coletas, confere oito transições e nove estados, posto 8, blocos das LMIs, ganhos, custos pareados, estabilidade, trajetórias e presença dos artefatos. Diferenças de custo na precisão de máquina podem ter sinal negativo por arredondamento.']
    text=''
    for i,line in enumerate(lines):
        text+= ('\n' if i and line.startswith('|') and lines[i-1].startswith('|') else '\n\n' if i else '')+line
    (out/'RELATORIO_LQR_LMI.md').write_text(text+'\n',encoding='utf-8')
