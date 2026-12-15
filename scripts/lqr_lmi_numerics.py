"""Verificação das LMIs originais com H e W salvos em precisão completa."""
import numpy as np
from scipy.linalg import block_diag
from lqr_lmi import evaluate, mineig
from lqr_lmi_figures import read


def verify(out):
    residuals=[]
    gains=[]
    for number in (9,4):
        plant=f'caso{number}'
        with np.load(out/f'{plant}_matrizes.npz') as data:
            A,B,Q,R,H,W,K,Kref=[data[k] for k in ('A','B','Q','R','H','W','K_LMI','K_DARE')]
            D,xp=data['D'],data['X_plus']
            n=A.shape[0]
            h11,h12,h22=H[:n,:n],H[:n,n:],H[n:,n:]
            # Checagem de positividade antes de extrair novamente o ganho.
            minimum=mineig(h22)
            if minimum<=0:
                raise ValueError(f'{plant}: H22 não positiva definida: {minimum}')
            extracted=-np.linalg.solve(h22,h12.T)
            np.testing.assert_allclose(extracted,K,rtol=1e-13,atol=1e-14)
            matrices=[np.block([[h11-W,h12],[h12.T,h22]]),
                      np.block([[xp.T@h11@xp-D.T@(H-block_diag(Q,R))@D,xp.T@h12],
                                [h12.T@xp,h22]])]
            saved=read(out,f'{plant}_metricas.csv')[0]
            for i,M in enumerate(matrices,1):
                np.testing.assert_allclose(M,data[f'M{i}'],rtol=1e-12,atol=1e-12)
                S=(M+M.T)/2
                eig=float(np.linalg.eigvalsh(S)[0])
                violation=max(0.,-eig)
                scale=max(1.,float(np.linalg.norm(S,2)))
                residuals.append(dict(plant=plant,LMI=f'M{i}',min_eig=eig,
                    absolute_violation=violation,scale=scale,scaled_violation=violation/scale))
                np.testing.assert_allclose(eig,float(saved[f'min_eig_M{i}']),rtol=1e-7,atol=1e-13)
                # Fórmula histórica: norma de M, sem simetrização no denominador.
                old=violation/max(1.,np.linalg.norm(M,2))
                np.testing.assert_allclose(old,float(saved[f'residual_M{i}_relative']),rtol=1e-7,atol=1e-15)
            metrics,js,jrefs=evaluate(A,B,Q,R,extracted,Kref,data['initials'])
            for key in ('gain_relative_error','spectral_radius','spectral_radius_DARE',
                        'mean_cost_LMI','mean_cost_DARE'):
                np.testing.assert_allclose(metrics[key],float(saved[key]),rtol=1e-12)
            paired=read(out,f'{plant}_custos_pareados.csv')
            np.testing.assert_allclose(js,[float(r['J_LMI']) for r in paired],rtol=1e-12)
            np.testing.assert_allclose(jrefs,[float(r['J_DARE']) for r in paired],rtol=1e-12)
            gains.append(dict(plant=plant,min_eig_H22=minimum,solver_status=saved['solver_status'],
                gain_relative_error=metrics['gain_relative_error'],
                spectral_radius_LMI=metrics['spectral_radius'],spectral_radius_DARE=metrics['spectral_radius_DARE'],
                mean_cost_LMI=metrics['mean_cost_LMI'],mean_cost_DARE=metrics['mean_cost_DARE'],
                absolute_relative_cost_difference=abs(metrics['cost_relative_difference'])))
    # out explícito: permite regenerar relatórios em outro diretório de resultados.
    import csv
    for name,rows in [('verificacao_lmis.csv',residuals),('verificacao_ganhos.csv',gains)]:
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return residuals,gains


def section(out,meta):
    residuals,gains=verify(out)
    lines=['### Verificação numérica das soluções',
        'As duas LMIs originais foram remontadas com H e W completos dos NPZs, antes de qualquer arredondamento. Os campos existentes min_eig_M1, min_eig_M2 e min_eig_H22 são menores autovalores da parte simétrica, com sinal: um valor positivo indica satisfação da restrição de positividade. Os campos residual_M1_relative e residual_M2_relative são magnitudes não negativas de violação: max(0,−λ_min((M+M.T)/2))/max(1,‖M‖₂); um valor positivo indica violação, não margem de satisfação.',
        'Nesta checagem usa-se S_i=(M_i+M_i.T)/2, r_i=max(0,−λ_min(S_i)) e r_i,esc=r_i/max(1,‖S_i‖₂). r_i,esc é uma checagem calculada nas matrizes originais, distinta dos resíduos internos do solver. residual_acceptable usa o critério próprio de violação escalada ≤1e-7 e H22 positiva; esse limiar não é a tolerância pedida ao solver.',
        f"Solver: {meta['solver']} {meta['clarabel']} via CVXPY {meta['cvxpy']}; tol_gap_abs=tol_gap_rel=tol_feas={meta['tol']:.1e}, max_iter={meta['max_iter']}. Em ambos os logs, Clarabel terminou como AlmostSolved e o CVXPY retornou optimal_inaccurate; portanto a tolerância nominal solicitada não é uma certificação de viabilidade exata. Os demais ajustes e as tolerâncias reduzidas do Clarabel constam nos logs completos.",
        '| Caso | LMI | Menor autovalor com sinal | Violação absoluta r_i | Violação escalada r_i,esc |',
        '|---|---|---:|---:|---:|']
    for r in residuals:
        lines.append(f"| {r['plant']} | {r['LMI']} | {r['min_eig']:+.9e} | {r['absolute_violation']:.9e} | {r['scaled_violation']:.9e} |")
    lines += ['H22 foi conferida positiva definida antes de recalcular K=−solve(H22,H12.T), na convenção u=Kx. O critério de estabilidade é ρ(A+BK)<1. Os custos abaixo são de horizonte infinito, nas mesmas 20 condições N(0,5I_4), semente 2026, preservadas nos NPZs e CSVs pareados; a diferença relativa absoluta é abs(J̄_LMI−J̄_DARE)/J̄_DARE.',
        '| Caso | Status CVXPY | λ_min(H22) | Erro relativo K (Frobenius) | ρ LMI | ρ DARE | Custo médio LMI | Custo médio DARE | Diferença relativa absoluta de custo |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in gains:
        lines.append(f"| {g['plant']} | {g['solver_status']} | "+' | '.join(f'{g[k]:.12e}' for k in
            ('min_eig_H22','gain_relative_error','spectral_radius_LMI','spectral_radius_DARE',
             'mean_cost_LMI','mean_cost_DARE','absolute_relative_cost_difference'))+' |')
    for g in gains:
        violated=[r for r in residuals if r['plant']==g['plant'] and r['absolute_violation']>0]
        details='; '.join(f"{r['LMI']}: violação {r['absolute_violation']:.3e}, escala {r['scale']:.3e}, razão {r['scaled_violation']:.3e}" for r in violated) or 'nenhuma violação observada'
        lines.append(f"{g['plant']}: {details}. As demais LMIs têm menor autovalor positivo. H22 tem λ_min={g['min_eig_H22']:.6e}; erro relativo do ganho={g['gain_relative_error']:.6e}; raios LMI/DARE={g['spectral_radius_LMI']:.9f}/{g['spectral_radius_DARE']:.9f}, ambos menores que 1; diferença relativa absoluta de custo={g['absolute_relative_cost_difference']:.6e}. Esses resultados sustentam que a reprodução é numericamente confiável na precisão observada, apesar das pequenas violações e do status optimal_inaccurate; não constituem uma solução exatamente viável das LMIs.")
    lines.append('Diagnósticos recalculados salvos em `verificacao_lmis.csv` e `verificacao_ganhos.csv`; os autovalores e resíduos históricos e os custos pareados foram conferidos contra os resultados salvos, sem discrepância relevante nas tolerâncias numéricas da auditoria.')
    return lines
