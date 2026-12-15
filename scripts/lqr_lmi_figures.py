"""Figuras dos experimentos LQR a partir dos resultados numéricos."""
import csv
import os
import sys
from pathlib import Path
from shutil import copyfile
import numpy as np


def read(out,name):
    with (out/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def setup_plotting():
    os.environ.setdefault('MPLCONFIGDIR','/tmp/lqr_lmi_mpl')
    try:
        import matplotlib
    except ModuleNotFoundError:
        # Reutiliza instalação local compatível com o mesmo Python (sem alterar Conda).
        candidate=Path.home()/f'miniconda3/envs/util_calc/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
        if not (candidate/'matplotlib').exists():
            raise RuntimeError('Instale matplotlib no ambiente usado para gerar as figuras.')
        sys.path.append(str(candidate))
        import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.25,'pdf.fonttype':42,'savefig.dpi':220})
    return plt


def render(out):
    plt = setup_plotting()
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','pdf'):
            fig.savefig(out/f'{name}.{ext}',bbox_inches='tight')
        plt.close(fig)
    for number in (9,4):
        tr=read(out,f'caso{number}_trajetorias.csv')
        for kind,prefix,label in [('trajetorias','x','Estado'),('controle','u','Controle')]:
            fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True)
            for i,ax in enumerate(axes.flat,1):
                for method,style in [('LMI','-'),('DARE','--')]:
                    rows=[r for r in tr if r['method']==method
                          and (method=='LMI' or int(r['k'])>=8)
                          and np.isfinite(float(r[f'{prefix}{i}']))]
                    times=[int(r['k']) for r in rows]
                    values=[float(r[f'{prefix}{i}']) for r in rows]
                    if prefix=='u':
                        ax.step(times,values,where='post',ls=style,label=method,lw=1.8)
                    else:
                        ax.plot(times,values,style,label=method,lw=1.8)
                ax.axvline(8,color='k',ls=':',label='Início da realimentação')
                ax.set(xlabel='Instante k',ylabel=f'{label} ${prefix}_{i}$')
            axes[0,0].legend(fontsize=8)
            fig.suptitle(f'Caso {number}: coleta em malha aberta e controle a partir de k = 8')
            save(fig,f'caso{number}_{kind}')


def save_report_pdf(fig, out, name):
    path = out / name
    fig.savefig(path, bbox_inches="tight")
    report_dir = out / "figuras_relatorio"
    report_dir.mkdir(parents=True, exist_ok=True)
    copyfile(path, report_dir / name)


def render_state_comparison(case, out):
    plt = setup_plotting()
    styles = (
        ("original", "Original", "#D55E00", "--", "s", 0, 2),
        ("gamma_mais", "Custo garantido", "#009E73", "-.", "D", 2, 3),
        ("proposta", r"Ótimo recuperado ($\Gamma\approx P^\star$)", "#0072B2", "-", "o", 1, 1),
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.0), sharex=True)
    legend = []
    for method, name, color, linestyle, marker, offset, order in styles:
        row = case["metodos"][method]
        trajectory = np.asarray(row["trajetoria"]["x"])
        cost = f"{row['custo_direto']:.4f}".replace(".", "{,}")
        for component, ax in enumerate(axes.flat):
            line, = ax.plot(np.arange(len(trajectory)), trajectory[:, component],
                            label=f"{name}\n$J_{{\\infty}}={cost}$", color=color,
                            linestyle=linestyle, marker=marker, markevery=(offset, 4),
                            markerfacecolor="white", markersize=3.0, linewidth=1.35, zorder=order)
            ax.set_ylabel(rf"$x_{{{component + 1}}}(k)$")
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_xlim(0, len(trajectory) - 1)
            ax.set_xticks(np.arange(0, len(trajectory), 2))
            if component >= axes.shape[1]:
                ax.set_xlabel("Passo $k$")
            if component == 0:
                legend.append(line)
    optimal_cost = f"{case['riccati']['J_star']:.4f}".replace(".", "{,}")
    fig.suptitle(rf"Caso {case['problema']} · Custo ótimo $J^\star(x_0)=x_0^\top P^\star x_0={optimal_cost}$")
    fig.tight_layout(rect=(0, 0, 1, .81))
    fig.legend(handles=legend, ncols=3, loc="upper center", bbox_to_anchor=(.5, .915), frameon=False)
    save_report_pdf(fig, out, f"problema{case['problema']}_estados.pdf")
    plt.close(fig)
    return fig


def render_gamma_gap(case, out):
    plt = setup_plotting()
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    points = case["teste_gamma_P_star"]
    alphas = [point["alpha"] for point in points]
    excess = [point["excesso_relativo"] if point["excesso_relativo"] is not None else np.nan
              for point in points]
    fig, ax = plt.subplots(figsize=(7.2, 3.25), layout="constrained")
    ax.axvline(1, linestyle=":", linewidth=1, color="0.35", label=r"$\Gamma=P^\star$")
    ax.plot(alphas, excess, marker="o", color="#009E73",
            label=r"Custo garantido ($\Gamma=\alpha P^\star$)")
    ax.set(title=rf"Caso {case['problema']} · Custo relativo com $\Gamma=\alpha P^\star$",
           xlabel=r"$\alpha$ em $\Gamma=\alpha P^\star$",
           ylabel=r"$J_K(x_0)/J^\star(x_0)-1$ (em $10^{-4}$)", xticks=alphas,
           xlim=(min(alphas) - .25, max(alphas) + .25))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 3, 4, 5, 6, 8, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y * 1e4:.4f}".replace(".", ",")))
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower right")
    save_report_pdf(fig, out, f"problema{case['problema']}_gamma_pstar.pdf")
    plt.close(fig)
    return fig
