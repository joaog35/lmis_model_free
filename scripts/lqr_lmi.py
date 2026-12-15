"""LQR discreto centralizado: Problema 4, Farjadnasab e Babazadeh (2022).
Executar: conda run -n lmis python scripts/lqr_lmi.py
"""
from pathlib import Path
import csv
from contextlib import redirect_stdout, redirect_stderr
import json
import platform
import warnings
import time
import numpy as np
import scipy
from scipy.linalg import block_diag, solve_discrete_are, solve_discrete_lyapunov
import cvxpy as cp
import clarabel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/lqr_lmi'


def simulate(A, B, x0, inputs=None, K=None, steps=None):
    """Estados em linhas; entrada u_k = K x_k ou sequência em linhas."""
    if inputs is None:
        inputs = np.empty((steps, B.shape[1]))
    xs = np.empty((len(inputs)+1, len(x0)))
    xs[0] = x0
    for k in range(len(inputs)):
        if K is not None:
            inputs[k] = K @ xs[k]
        xs[k+1] = A @ xs[k] + B @ inputs[k]
    return xs, inputs


def reference(A, B, Q, R):
    P = solve_discrete_are(A, B, Q, R)
    return P, -np.linalg.solve(R+B.T@P@B, B.T@P@A)


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def mineig(M):
    return float(np.linalg.eigvalsh((M+M.T)/2)[0])


def original_lmis(D, X_plus, Q, R):
    """Blocos do Problema 4 compartilhados pelos experimentos."""
    n, m = Q.shape[0], R.shape[0]
    H = cp.Variable((n+m,n+m), symmetric=True)
    W = cp.Variable((n,n), symmetric=True)
    H11, H12, H22 = H[:n,:n], H[:n,n:], H[n:,n:]
    Lambda = block_diag(Q,R)
    M1 = cp.bmat([[H11-W,H12],[H12.T,H22]])
    T = X_plus.T@H12
    M2 = cp.bmat([[X_plus.T@H11@X_plus-D.T@(H-Lambda)@D,T],[T.T,H22]])
    return H, W, H22, M1, M2


def synthesize(X_minus, U_minus, X_plus, Q, R, *, verbose=False):
    """Síntese somente com dados, sem identificação e sem acesso a A ou B.

    LMIs originais sem normalização, regularização ou compressão dos dados.
    Status do Clarabel preservado; sem tentativas alternativas ocultas.
    """
    n, ell = X_minus.shape
    m = U_minus.shape[0]
    assert X_plus.shape == (n, ell) and U_minus.shape[1] == ell
    D = np.vstack([X_minus, U_minus])
    s = np.linalg.svd(D, compute_uv=False)
    rank = int(np.linalg.matrix_rank(D))
    row = dict(rank=rank, singular_values=json.dumps(s.tolist()),
               s_min=float(s[-1]) if len(s) == n+m else 0.,
               cond_D=float(s[0]/s[-1]) if rank == n+m else float('inf'),
               rank_tolerance=float(s[0]*max(D.shape)*np.finfo(float).eps),
               solver_status='posto_insuficiente', warning='', error='',
               min_eig_H22=np.nan, min_eig_M1=np.nan, min_eig_M2=np.nan,
               residual_M1_relative=np.nan, residual_M2_relative=np.nan,
               residual_acceptable=False, objective=np.nan, solve_seconds=0.)
    if rank < n+m:
        return None, row, None
    H, W, H22, M1, M2 = original_lmis(D, X_plus, Q, R)
    H12 = H[:n, n:]
    problem = cp.Problem(cp.Maximize(cp.trace(W)), [M1 >> 0, M2 >> 0])
    start = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            problem.solve(solver=cp.CLARABEL, verbose=verbose, max_iter=300,
                          tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
        row['warning'] = ' | '.join(str(w.message) for w in captured)
        row['solver_status'] = problem.status
        if H.value is None or problem.status not in ('optimal','optimal_inaccurate'):
            return None, row, None
        h22 = H22.value
        row.update(min_eig_H22=mineig(h22), min_eig_M1=mineig(M1.value),
                   min_eig_M2=mineig(M2.value), objective=float(problem.value))
        for name, mat in [('M1',M1.value),('M2',M2.value)]:
            row[f'residual_{name}_relative'] = max(0.,-row[f'min_eig_{name}'])/max(1.,np.linalg.norm(mat,2))
        row['residual_acceptable'] = bool(row['min_eig_H22']>0 and max(row['residual_M1_relative'],row['residual_M2_relative'])<=1e-7)
        K = -np.linalg.solve(h22,H12.value.T)
        if not np.all(np.isfinite(K)):
            raise ValueError('Ganho não finito')
        return K, row, dict(H=H.value,W=W.value,M1=M1.value,M2=M2.value)
    except (cp.error.SolverError, np.linalg.LinAlgError, ValueError) as e:
        row['error'] = str(e)
        if row['solver_status']=='posto_insuficiente':
            row['solver_status']='solver_error'
        return None,row,None
    finally:
        row['solve_seconds']=time.perf_counter()-start


def evaluate(A,B,Q,R,K,Kref,initials):
    Pref = solve_discrete_lyapunov((A+B@Kref).T,Q+Kref.T@R@Kref)
    jref = np.einsum('bi,ij,bj->b',initials,Pref,initials)
    row = dict(gain_available=K is not None, gain=json.dumps(K.tolist()) if K is not None else '',
               gain_relative_error=np.nan, spectral_radius=np.nan,
               spectral_radius_DARE=rho(A+B@Kref), stable=False,
               mean_cost_LMI=np.nan, mean_cost_DARE=float(jref.mean()), cost_relative_difference=np.nan)
    costs = np.full(len(initials),np.nan)
    if K is not None:
        row.update(gain_relative_error=float(np.linalg.norm(K-Kref,'fro')/np.linalg.norm(Kref,'fro')),
                   spectral_radius=rho(A+B@K))
        row['stable']=row['spectral_radius']<1
        if row['stable']:
            P = solve_discrete_lyapunov((A+B@K).T,Q+K.T@R@K)
            costs = np.einsum('bi,ij,bj->b',initials,P,initials)
            row.update(mean_cost_LMI=float(costs.mean()),cost_relative_difference=float((costs.mean()-jref.mean())/jref.mean()))
    return row,costs,jref


def write_csv(name, rows):
    rows=list(rows)
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cost_rows(plant,seed,ell,sigma,initials,js,jrefs):
    return [dict(plant=plant,seed=seed,ell=ell,sigma=sigma,evaluation_seed=2026,initial_id=i,
                 initial_state=json.dumps(x.tolist()),J_LMI=j,J_DARE=jr,
                 relative_difference=(j-jr)/jr) for i,(x,j,jr) in enumerate(zip(initials,js,jrefs))]


def run_case(number,A,Q,initials):
    """Coleta, síntese, referência e avaliação idênticas para os dois casos."""
    B=np.eye(4); R=np.eye(4)
    P,Kref=reference(A,B,Q,R)
    xs,us=simulate(A,B,np.array([1.,2.,3.,4.]),
                   .1*np.random.default_rng(42).standard_normal((8,4)))
    xm,xp=xs[:-1].T,xs[1:].T
    D=np.vstack([xm,us.T])
    assert xs.shape==(9,4) and D.shape==(8,8) and np.linalg.matrix_rank(D)==8
    log_path=OUT/f'caso{number}_solver.log'
    # O logger do CVXPY possui um stream próprio, além de stdout/stderr.
    with log_path.open('w',encoding='utf-8') as log:
        handlers=[(h,h.stream) for h in cp.settings.LOGGER.handlers if hasattr(h,'setStream')]
        try:
            for handler,_ in handlers:
                handler.setStream(log)
            with redirect_stdout(log),redirect_stderr(log):
                K,diag,matrices=synthesize(xm,us.T,xp,Q,R,verbose=True)
                if diag['warning']:
                    print('Avisos:',diag['warning'])
                if diag['error']:
                    print('Erro:',diag['error'])
        finally:
            for handler,stream in handlers:
                handler.setStream(stream)
    metrics,js,jrefs=evaluate(A,B,Q,R,K,Kref,initials)
    published={9:450.7323,4:149.6543}[number]
    case=dict(plant=f'caso{number}',seed=42,ell=8,sigma=.1,evaluation_seed=2026,
              published_cost_LMI=published,published_cost_DARE=published,**diag,**metrics)
    assert K is not None and metrics['stable'] and diag['residual_acceptable'],case
    assert metrics['gain_relative_error']<.01 and abs(metrics['cost_relative_difference'])<1e-6,case
    expected={9:(1.126716,.398697),4:(.725585,.314853)}[number]
    np.testing.assert_allclose([rho(A),rho(A+B@Kref)],expected,atol=1e-6,rtol=0)
    write_csv(f'caso{number}_custos_pareados.csv',cost_rows(f'caso{number}',42,8,.1,initials,js,jrefs))
    np.savez(OUT/f'caso{number}_matrizes.npz',A=A,B=B,Q=Q,R=R,P_DARE=P,
             K_DARE=Kref,K_LMI=K,initials=initials,collection_states=xs,
             collection_inputs=us,D=D,X_plus=xp,**matrices)
    trajectory=[]
    trajectory_costs={}
    for method,gain in [('LMI',K),('DARE',Kref)]:
        tail,control=simulate(A,B,xs[-1],K=gain,steps=32)
        xx=np.vstack([xs[:-1],tail]); uu=np.vstack([us,control])
        stage=np.einsum('bi,ij,bj->b',xx[:-1],Q,xx[:-1])+np.einsum('bi,ij,bj->b',uu,R,uu)
        cumulative=np.r_[0.,np.cumsum(stage)]
        trajectory_costs[method]=float(stage[8:].sum())
        for t,x in enumerate(xx):
            trajectory.append(dict(method=method,k=t,phase='coleta' if t<8 else 'realimentacao',
                **{f'x{i+1}':v for i,v in enumerate(x)},
                **{f'u{i+1}':(uu[t,i] if t<len(uu) else np.nan) for i in range(4)},
                stage_cost=stage[t] if t<len(stage) else np.nan,
                cumulative_cost=cumulative[t]))
    case.update(gain_norm_LMI=float(np.linalg.norm(K,'fro')),
                gain_norm_DARE=float(np.linalg.norm(Kref,'fro')),
                gain_difference_norm=float(np.linalg.norm(K-Kref,'fro')),
                trajectory_cost_LMI=trajectory_costs['LMI'],
                trajectory_cost_DARE=trajectory_costs['DARE'],
                trajectory_cost_relative_difference=(trajectory_costs['LMI']-trajectory_costs['DARE'])/trajectory_costs['DARE'],
                trajectory_start=8,trajectory_steps=32)
    write_csv(f'caso{number}_trajetorias.csv',trajectory)
    write_csv(f'caso{number}_metricas.csv',[case])
    print(f"Caso {number}: LMI={js.mean():.12f}; DARE={jrefs.mean():.12f}; "
          f"rho LMI={metrics['spectral_radius']:.9f}; status={diag['solver_status']}",flush=True)
    return case


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    initials=np.random.default_rng(2026).normal(0,np.sqrt(5),(20,4))
    cases=[run_case(9,
        np.array([[.3,.4,.2,.2],[.2,.3,.3,.2],[.2,.2,.4,.4],[.4,.2,.2,.4]]),
        np.array([[3.,-1.,0.,-1.],[-1.,3.,-1.,0.],[0.,-1.,3.,-1.],[-1.,0.,-1.,3.]]),initials),
        run_case(4,
        np.array([[.3,.4,0.,0.],[0.,.3,.3,0.],[0.,0.,.4,.4],[.4,0.,0.,.4]]),
        np.eye(4),initials)]
    write_csv('comparacao_casos.csv',cases)
    metadata=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        cvxpy=cp.__version__,clarabel=clarabel.__version__,solver='CLARABEL',tol=1e-9,
        max_iter=300,total_runs=2,collection_seed=42,evaluation_seed=2026,evaluation_count=20,cases=cases)
    (OUT/'metadados.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    # Limpeza dos artefatos da varredura descontinuada.
    for path in OUT.glob('integrador_*'):
        if path.suffix in ('.csv','.npz','.png','.pdf'):
            path.unlink()
    for ext in ('png','pdf'):
        (OUT/f'caso9_custos.{ext}').unlink(missing_ok=True)
    # Importação tardia: toda a síntese usa o ambiente lmis. Matplotlib pode ser fornecido por outro Python.
    from lqr_lmi_figures import render
    render(OUT)
    from lqr_lmi_report import report
    report(OUT)
    from lqr_lmi_audit import audit
    audit(OUT)


if __name__=='__main__':
    main()
