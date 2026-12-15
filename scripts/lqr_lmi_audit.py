"""Auditoria independente dos arquivos salvos, sem executar síntese."""
import json
from html import escape
import numpy as np
from scipy.linalg import block_diag
from lqr_lmi import simulate, evaluate, rho
from lqr_lmi_figures import read


def audit_case(out,number):
    case=np.load(out/f'caso{number}_matrizes.npz')
    A,B,Q,R,H,W,K,Kref=[case[k] for k in ('A','B','Q','R','H','W','K_LMI','K_DARE')]
    xs,us=simulate(A,B,np.arange(1.,5.),.1*np.random.default_rng(42).standard_normal((8,4)))
    xm,xp=xs[:-1].T,xs[1:].T
    D=np.vstack([xm,us.T]);h11,h12,h22=H[:4,:4],H[:4,4:],H[4:,4:]
    M1=np.block([[h11-W,h12],[h12.T,h22]])
    T=xp.T@h12
    M2=np.block([[xp.T@h11@xp-D.T@(H-block_diag(Q,R))@D,T],[T.T,h22]])
    np.testing.assert_allclose(M1,case['M1'],atol=1e-12)
    np.testing.assert_allclose(M2,case['M2'],atol=1e-12)
    assert np.linalg.eigvalsh((h22+h22.T)/2)[0]>0
    np.testing.assert_allclose(K,-np.linalg.solve(h22,h12.T),atol=1e-14)
    residuals=[r for r in read(out,'verificacao_lmis.csv') if r['plant']==f'caso{number}']
    assert len(residuals)==2
    report=(out/'RELATORIO_LQR_LMI.md').read_text()
    for r,M in zip(residuals,(M1,M2)):
        S=(M+M.T)/2
        eig=np.linalg.eigvalsh(S)[0]
        violation=max(0.,-eig)
        scale=max(1.,np.linalg.norm(S,2))
        np.testing.assert_allclose([float(r[k]) for k in ('min_eig','absolute_violation','scale','scaled_violation')],
                                   [eig,violation,scale,violation/scale],rtol=1e-12,atol=1e-18)
        assert f"| caso{number} | {r['LMI']} | {eig:+.9e} | {violation:.9e} | {violation/scale:.9e} |" in report

    assert xs.shape==(9,4) and D.shape==(8,8) and np.linalg.matrix_rank(D)==8
    np.testing.assert_array_equal(case['collection_states'],xs)
    np.testing.assert_array_equal(case['collection_inputs'],us)
    np.testing.assert_array_equal(case['D'],D)
    np.testing.assert_array_equal(case['X_plus'],xp)
    initials=case['initials']
    np.testing.assert_array_equal(initials,np.random.default_rng(2026).normal(0,np.sqrt(5),(20,4)))
    metrics,js,jrefs=evaluate(A,B,Q,R,K,Kref,initials)
    assert metrics['stable'] and rho(A+B@Kref)<1
    paired=read(out,f'caso{number}_custos_pareados.csv')
    assert len(paired)==20
    for i,p in enumerate(paired):
        np.testing.assert_array_equal(json.loads(p['initial_state']),initials[i])
        np.testing.assert_allclose([float(p['J_LMI']),float(p['J_DARE'])],[js[i],jrefs[i]],rtol=1e-12)
    row=read(out,f'caso{number}_metricas.csv')[0]
    for key in ('mean_cost_LMI','mean_cost_DARE','spectral_radius','gain_relative_error'):
        np.testing.assert_allclose(float(row[key]),metrics[key],rtol=1e-12)
    verified=[r for r in read(out,'verificacao_ganhos.csv') if r['plant']==f'caso{number}']
    assert len(verified)==1
    g=verified[0]
    expected=[np.linalg.eigvalsh((h22+h22.T)/2)[0],metrics['gain_relative_error'],
              metrics['spectral_radius'],metrics['spectral_radius_DARE'],
              metrics['mean_cost_LMI'],metrics['mean_cost_DARE'],abs(metrics['cost_relative_difference'])]
    keys=('min_eig_H22','gain_relative_error','spectral_radius_LMI','spectral_radius_DARE',
          'mean_cost_LMI','mean_cost_DARE','absolute_relative_cost_difference')
    np.testing.assert_allclose([float(g[k]) for k in keys],expected,rtol=1e-12)
    assert g['solver_status']==row['solver_status']
    assert f"| caso{number} | {g['solver_status']} | "+' | '.join(f'{v:.12e}' for v in expected)+' |' in report
    tr=read(out,f'caso{number}_trajetorias.csv')
    assert len(tr)==82
    for key,value in [('gain_norm_LMI',np.linalg.norm(K,'fro')),
                      ('gain_norm_DARE',np.linalg.norm(Kref,'fro')),
                      ('gain_difference_norm',np.linalg.norm(K-Kref,'fro'))]:
        np.testing.assert_allclose(float(row[key]),value,rtol=1e-12)
    for method,gain in [('LMI',K),('DARE',Kref)]:
        rows=[r for r in tr if r['method']==method]
        xx=np.array([[float(r[f'x{i}']) for i in range(1,5)] for r in rows])
        uu=np.array([[float(r[f'u{i}']) for i in range(1,5)] for r in rows[:-1]])
        np.testing.assert_array_equal(xx[:9],xs)
        np.testing.assert_allclose(uu[:8],us,atol=1e-14)
        np.testing.assert_allclose(uu[8:],xx[8:-1]@gain.T,atol=1e-13)
        np.testing.assert_allclose(xx[1:],xx[:-1]@A.T+uu@B.T,atol=1e-13)
        stage=np.einsum('bi,ij,bj->b',xx[:-1],Q,xx[:-1])+np.einsum('bi,ij,bj->b',uu,R,uu)
        np.testing.assert_allclose([float(r['stage_cost']) for r in rows[:-1]],stage,rtol=1e-12)
        np.testing.assert_allclose([float(r['cumulative_cost']) for r in rows],np.r_[0.,np.cumsum(stage)],rtol=1e-12)
        np.testing.assert_allclose(float(row[f'trajectory_cost_{method}']),stage[8:].sum(),rtol=1e-12)




def audit(out):
    for number in (9,4):
        audit_case(out,number)
    comparison=read(out,'comparacao_casos.csv')
    assert len(comparison)==2
    for row in comparison:
        saved=read(out,f"{row['plant']}_metricas.csv")[0]
        assert row['mean_cost_LMI']==saved['mean_cost_LMI']
        assert row['mean_cost_DARE']==saved['mean_cost_DARE']
    report=(out/'RELATORIO_LQR_LMI.md').read_text()
    for number in (9,4):
        log=(out/f'caso{number}_solver.log').read_text(encoding='utf-8')
        for marker in ('CVXPY','Clarabel','iter','Terminated with status','Problem status:','Avisos:'):
            assert marker in log,(number,marker)
        for i,line in enumerate(log.splitlines(),1):
            cell=escape(line).replace('|','&#124;').replace(' ','&#32;').replace('\t','&#32;'*4)
            assert f'| {i} | <code>{cell}</code> |' in report
        for kind in ('trajetorias','controle'):
            assert f'caso{number}_{kind}.png' in report
            for ext in ('png','pdf'):
                assert (out/f'caso{number}_{kind}.{ext}').stat().st_size>1000
    assert (out/'RELATORIO_LQR_LMI.md').stat().st_size>1000
    assert not list(out.glob('integrador_*'))
    result=dict(cases=[9,4],paired_costs=40,passed=True,
        checks=['coletas 8 transições / 9 estados','posto 8','blocos e sinais das LMIs',
                'ganhos e normas','custos pareados','estabilidade','trajetórias e controles',
                'custos de trajetória','artefatos e referências no relatório','logs completos nas tabelas',
                'autovalores e violações originais nas tabelas','validação numérica dos ganhos e custos'])
    (out/'verificacao.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('Auditoria dos dois casos e artefatos: OK',flush=True)


if __name__=='__main__':
    from lqr_lmi import OUT
    audit(OUT)
