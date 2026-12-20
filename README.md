# Reprodução dos experimentos numéricos de LQR

## SDPs usados

Os casos 9 e 4 seguem a Seção 5.1.1, a Tabela 5 e o apêndice do artigo de [Farjadnasab e Babazadeh (2022)](https://doi.org/10.1016/j.automatica.2021.110060).

Para $x_{k+1}=Ax_k+Bu_k$ e $u_k=Kx_k$, defina $`D=\begin{bmatrix}X_-\\U_-\end{bmatrix}`$, $`X_+=[x_1\;\cdots\;x_\ell]`$ e $\Lambda=\mathop{\mathrm{diag}}(Q,R)$.

### Método original

Maximiza-se $\mathop{\mathrm{tr}}(W)$ sobre $H=H^\top$ e $W=W^\top$, com $H_{22}\succ0$ e

```math
M_1=\begin{bmatrix} H_{11}-W & H_{12}\\ H_{12}^\top & H_{22}\end{bmatrix}\succeq0,\qquad
M_2=\begin{bmatrix}
X_+^\top H_{11}X_+ - D^\top(H-\Lambda)D & X_+^\top H_{12}
\\ H_{12}^\top X_+ & H_{22}
\end{bmatrix}\succeq0.
```

Recupera-se $K=-H_{22}^{-1}H_{12}^\top$. Quando a auditoria de Bellman excede a tolerância, repete-se a síntese usando a congruência de $M_2$ com $\mathop{\mathrm{diag}}(D^{-1},I_m)$. As margens são medidas no bloco original.

### Custo garantido e ótimo recuperado

Com $S=\Lambda^{1/2}$, $Z=X_+G$ e $Y_{11}$ o bloco de estados de $Y$, usam-se $DG=Y$, $Y\succ0$ e

```math
M=\begin{bmatrix}
Y & Z^\top & YS
\\ Z & Y_{11} & 0
\\ SY & 0 & I_{n+m}
\end{bmatrix}\succeq0,\qquad
L=\begin{bmatrix}\Gamma & I_n\\ I_n & Y_{11}\end{bmatrix}\succeq0.
```

- **Custo garantido.** Resolve-se a viabilidade com $\Gamma=2Q$ fixada e objetivo constante zero. O múltiplo de $Q$ segue a escala de custo dos estados e deixa folga no orçamento de custo.
- **Ótimo recuperado.** Minimiza-se $\mathop{\mathrm{tr}}(\Gamma)$, com $\Gamma$ variável.

Em ambos, recupera-se $K=Y_{21}Y_{11}^{-1}$. O deslocamento numérico é $\varepsilon I$ com $\varepsilon=10^{-8}$ apenas nas condições $H_{22}\succ0$ e $Y\succ0$. Cada margem de LMI é $\lambda_{\min}((M+M^\top)/2)$, e a tolerância para os resíduos escalados é $10^{-7}$. Os blocos $\lambda_1,\lambda_2$ são $(M_1,M_2)$ ou $(M,L)$, conforme o método. A margem $\lambda_+$ se refere a $H_{22}$ ou $Y$, e $`\delta(DG-Y)=\|DG-Y\|_F/\max(1,\|Y\|_F)`$.

### Protocolo de reprodução

Para reproduzir os experimentos, use o kernel do ambiente do projeto na raiz do repositório e execute em ordem as células do [notebook de experimentos](experimentos_lqr.ipynb).

São usadas oito transições determinísticas por planta, com $x_0=(1,2,3,4)^\top$ e exploração gaussiana de desvio padrão $0{,}1$, semente 42. A avaliação começa no mesmo $x_0$ para os três ganhos. Os gráficos exibem 16 passos. A legenda usa $J_K(x_0)=x_0^\top P_Kx_0$, obtido da equação de Lyapunov $P_K-(A+BK)^\top P_K(A+BK)=Q+K^\top RK$. O título dá $J^\star(x_0)$, a referência independente de Riccati. As tabelas registram estabilidade, margens de Bellman e as cotas dos SDPs.

### Testes de viabilidade com cota prescrita

Um ganho certificado deve satisfazer $P^\star\preceq P_K\preceq\Gamma$. A varredura usa $\Gamma=\alpha P^\star$, com $\alpha=1,\ldots,12$. Para $\alpha\ge1$, o controlador ótimo satisfaz a cota no problema exato. O valor de Riccati fixa a cota e serve de referência de custo. As curvas usam os ganhos retornados pelos SDPs, cujos status e resíduos são registrados na tabela. Como o objetivo de viabilidade é constante, o custo realizado pode variar com a folga na cota.

Na comparação dos ganhos, os erros espectrais absoluto e relativo são $`\|K-K^\star\|_2`$ e $`\|K-K^\star\|_2/\|K^\star\|_2`$, com $`\|M\|_2=\sigma_{\max}(M)`$. Os erros usam os ganhos antes do arredondamento.

## Caso 9

A planta é instável em malha aberta. A Tabela 5 e o apêndice fornecem $B=R=I_4$ e

```math
A_9=\begin{bmatrix}
0{,}3 & 0{,}4 & 0{,}2 & 0{,}2
\\ 0{,}2 & 0{,}3 & 0{,}3 & 0{,}2
\\ 0{,}2 & 0{,}2 & 0{,}4 & 0{,}4
\\ 0{,}4 & 0{,}2 & 0{,}2 & 0{,}4
\end{bmatrix},\qquad
Q_9=\begin{bmatrix}3&-1&0&-1\\-1&3&-1&0\\0&-1&3&-1\\-1&0&-1&3\end{bmatrix}.
```

A condição inicial é a da demonstração do caso 9 no artigo e a cota matricial prescrita é $\Gamma_9=2Q_9$.

### Matriz ótima e ganhos

$$
P^\star = \begin{bmatrix}
3{,}2168 & -0{,}8066 & 0{,}1783 & -0{,}7788 \\
-0{,}8066 & 3{,}2159 & -0{,}8142 & 0{,}1906 \\
0{,}1783 & -0{,}8142 & 3{,}2158 & -0{,}7794 \\
-0{,}7788 & 0{,}1906 & -0{,}7794 & 3{,}2631
\end{bmatrix}
$$

$$
K^\star = \begin{bmatrix}
-0{,}1944 & -0{,}2733 & -0{,}1228 & -0{,}1185 \\
-0{,}1224 & -0{,}1933 & -0{,}1932 & -0{,}1175 \\
-0{,}1190 & -0{,}1226 & -0{,}2731 & -0{,}2688 \\
-0{,}2756 & -0{,}1206 & -0{,}1206 & -0{,}2710
\end{bmatrix}
$$

$$
K_{\mathrm{orig}} = \begin{bmatrix}
-0{,}1944 & -0{,}2733 & -0{,}1228 & -0{,}1185 \\
-0{,}1224 & -0{,}1933 & -0{,}1932 & -0{,}1175 \\
-0{,}1190 & -0{,}1226 & -0{,}2731 & -0{,}2688 \\
-0{,}2756 & -0{,}1206 & -0{,}1206 & -0{,}2710
\end{bmatrix}
$$

$$
K_{\mathrm{gar}} = \begin{bmatrix}
-0{,}1905 & -0{,}2649 & -0{,}1215 & -0{,}1186 \\
-0{,}1211 & -0{,}1875 & -0{,}1903 & -0{,}1174 \\
-0{,}1180 & -0{,}1186 & -0{,}2684 & -0{,}2652 \\
-0{,}2722 & -0{,}1165 & -0{,}1198 & -0{,}2686
\end{bmatrix}
$$

$$
K_{\mathrm{rec}} = \begin{bmatrix}
-0{,}1944 & -0{,}2733 & -0{,}1228 & -0{,}1185 \\
-0{,}1224 & -0{,}1933 & -0{,}1932 & -0{,}1175 \\
-0{,}1190 & -0{,}1226 & -0{,}2731 & -0{,}2688 \\
-0{,}2756 & -0{,}1206 & -0{,}1206 & -0{,}2710
\end{bmatrix}
$$

| Método | Erro espectral absoluto do ganho K | Erro espectral relativo do ganho K |
| --- | --- | --- |
| Original | 1.2431e-05 | 1.7011e-05 |
| Custo garantido | 1.3632e-02 | 1.8654e-02 |
| Ótimo recuperado | 1.1595e-07 | 1.5868e-07 |

### Evolução dos estados e resíduos

Posto de `D` = 8 · Menor valor singular = 0.0363 · Raio espectral em malha aberta = 1.1267

![Caso 9. Evolução dos quatro estados com os três ganhos LQR](results/experimentos_numericos/problema9_estados.png)

[PDF vetorial da evolução dos estados no caso 9](results/experimentos_numericos/problema9_estados.pdf)

**LMIs, igualdade e estabilidade**

| Método | λ₁ | λ₂ | λ₊ | δ(DG − Y) | ρ(A + BK) | Status | Verificação |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 8.2061e-12 | -1.3808e-12 | 8.9854e-01 | — | 0.3987 | `optimal` | validado |
| Custo garantido | 7.7697e-03 | 2.3219e-02 | 9.6156e-02 | 1.4280e-14 | 0.4103 | `optimal_inaccurate` | validado |
| Ótimo recuperado | -3.0711e-09 | -2.3982e-09 | 9.8047e-02 | 1.6622e-14 | 0.3987 | `optimal` | validado |

**Bellman e cotas de custo**

| Método | Bellman | P_H − W | P★ − P_H | P̄ − P_K | Γ − P̄ | Γ − P_K | P_K − P★ | x₀ᵀΓx₀ − J_K(x₀) | Máx. escalado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | -3.9520e-11 | 1.2041e-11 | 1.1812e-10 | — | — | — | 3.0111e-13 | — | 6.5024e-12 |
| Custo garantido | 5.2614e-02 | — | — | 6.3424e-02 | 1.1050e-01 | 1.7600e-01 | 1.1610e-06 | 2.0569e+01 | 3.0574e-14 |
| Ótimo recuperado | -9.2202e-08 | — | — | -9.2207e-08 | -5.6865e-08 | -1.4776e-07 | -1.9094e-14 | -2.8674e-07 | 2.9539e-08 |

O original sem congruência foi inconclusivo (margem de Bellman -3.3590e-05). A linha final usa o controlador obtido com a congruência equivalente em M₂. A margem de M₂ é avaliada no bloco original.

### Custo relativo com $\Gamma=\alpha P^\star$

O ponto $\alpha=1$ testa a fronteira de viabilidade. O gráfico usa $J_K(x_0)/J^\star(x_0)-1$, com custo de horizonte infinito do ganho recuperado pelo SDP. Resultados sem viabilidade numérica confirmada aparecem na tabela e ficam sem ponto na curva.

![Caso 9. Custo relativo do ganho LQR em função de α](results/experimentos_numericos/problema9_gamma_pstar.png)

[PDF vetorial do custo relativo no caso 9](results/experimentos_numericos/problema9_gamma_pstar.pdf)

A cota Γ = αP★ admite o controlador ótimo para α ≥ 1. Os custos da tabela são dos ganhos obtidos pelo SDP.

| α | λ mín.(Γ − P★) | Solver e status | Viabilidade numérica | Máx. escalado | J_K(x₀) | J_K/J★ − 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.0000 | SCS (`optimal`) | viável | 2.8655e-10 | 63.4204 | -4.4409e-16 |
| 2 | 1.8216 | CLARABEL (`optimal_inaccurate`) | viável | 2.6772e-09 | 63.4275 | 1.1227e-04 |
| 3 | 3.6431 | CLARABEL (`optimal_inaccurate`) | viável | 7.6073e-09 | 63.4328 | 1.9511e-04 |
| 4 | 5.4647 | CLARABEL (`optimal_inaccurate`) | viável | 2.1535e-09 | 63.4330 | 1.9859e-04 |
| 5 | 7.2863 | CLARABEL (`optimal_inaccurate`) | viável | 8.1924e-09 | 63.4322 | 1.8687e-04 |
| 6 | 9.1078 | CLARABEL (`optimal_inaccurate`) | viável | 1.0031e-08 | 63.4314 | 1.7444e-04 |
| 7 | 10.9294 | CLARABEL (`optimal_inaccurate`) | viável | 1.8303e-08 | 63.4309 | 1.6554e-04 |
| 8 | 12.7510 | CLARABEL (`optimal_inaccurate`) | viável | 7.8167e-09 | 63.4304 | 1.5822e-04 |
| 9 | 14.5725 | CLARABEL (`optimal_inaccurate`) | viável | 1.0520e-09 | 63.4298 | 1.4877e-04 |
| 10 | 16.3941 | CLARABEL (`optimal_inaccurate`) | viável | 3.4189e-09 | 63.4296 | 1.4534e-04 |
| 11 | 18.2157 | CLARABEL (`optimal_inaccurate`) | viável | 5.7515e-09 | 63.4294 | 1.4183e-04 |
| 12 | 20.0372 | CLARABEL (`optimal_inaccurate`) | viável | 4.5894e-09 | 63.4291 | 1.3749e-04 |

### Teste final com $\Gamma\prec P^\star$

Fixa-se $\Gamma=0{,}9P^\star$ e executa-se o mesmo SDP de viabilidade. Uma margem máxima negativa de $\Gamma-P^\star$ confirma a desigualdade estrita em todas as direções.

| Γ prescrita | λ máx.(Γ − P★) | Status | Viabilidade |
| --- | --- | --- | --- |
| 0.9 P★ | -0.1822 | `infeasible` | inviável |

## Caso 4

A planta é estável em malha aberta. A Tabela 5 e o apêndice fornecem $B=Q_4=R=I_4$ e

```math
A_4=\begin{bmatrix}
0{,}3 & 0{,}4 & 0 & 0
\\ 0 & 0{,}3 & 0{,}3 & 0
\\ 0 & 0 & 0{,}4 & 0{,}4
\\ 0{,}4 & 0 & 0 & 0{,}4
\end{bmatrix}.
```

Usa-se a mesma condição inicial do caso 9, como na coleta do projeto, e $\Gamma_4=2I_4$ para o custo garantido.

### Matriz ótima e ganhos

$$
P^\star = \begin{bmatrix}
1{,}1388 & 0{,}0682 & 0{,}0044 & 0{,}0917 \\
0{,}0682 & 1{,}1364 & 0{,}0509 & 0{,}0044 \\
0{,}0044 & 0{,}0509 & 1{,}1354 & 0{,}0893 \\
0{,}0917 & 0{,}0044 & 0{,}0893 & 1{,}1773
\end{bmatrix}
$$

$$
K^\star = \begin{bmatrix}
-0{,}1672 & -0{,}2169 & -0{,}0044 & -0{,}0078 \\
-0{,}0044 & -0{,}1653 & -0{,}1638 & -0{,}0044 \\
-0{,}0076 & -0{,}0033 & -0{,}2156 & -0{,}2199 \\
-0{,}2216 & -0{,}0078 & -0{,}0077 & -0{,}2233
\end{bmatrix}
$$

$$
K_{\mathrm{orig}} = \begin{bmatrix}
-0{,}1672 & -0{,}2169 & -0{,}0044 & -0{,}0078 \\
-0{,}0044 & -0{,}1653 & -0{,}1638 & -0{,}0044 \\
-0{,}0076 & -0{,}0033 & -0{,}2156 & -0{,}2199 \\
-0{,}2216 & -0{,}0078 & -0{,}0077 & -0{,}2233
\end{bmatrix}
$$

$$
K_{\mathrm{gar}} = \begin{bmatrix}
-0{,}1635 & -0{,}2143 & -0{,}0028 & -0{,}0043 \\
-0{,}0027 & -0{,}1620 & -0{,}1618 & -0{,}0029 \\
-0{,}0046 & -0{,}0023 & -0{,}2149 & -0{,}2169 \\
-0{,}2177 & -0{,}0045 & -0{,}0048 & -0{,}2188
\end{bmatrix}
$$

$$
K_{\mathrm{rec}} = \begin{bmatrix}
-0{,}1672 & -0{,}2169 & -0{,}0044 & -0{,}0078 \\
-0{,}0044 & -0{,}1653 & -0{,}1638 & -0{,}0044 \\
-0{,}0076 & -0{,}0033 & -0{,}2156 & -0{,}2199 \\
-0{,}2216 & -0{,}0078 & -0{,}0077 & -0{,}2233
\end{bmatrix}
$$

| Método | Erro espectral absoluto do ganho K | Erro espectral relativo do ganho K |
| --- | --- | --- |
| Original | 5.5362e-06 | 1.3212e-05 |
| Custo garantido | 1.1094e-02 | 2.6476e-02 |
| Ótimo recuperado | 4.4608e-06 | 1.0645e-05 |

### Evolução dos estados e resíduos

Posto de `D` = 8 · Menor valor singular = 0.0125 · Raio espectral em malha aberta = 0.7256

![Caso 4. Evolução dos quatro estados com os três ganhos LQR](results/experimentos_numericos/problema4_estados.png)

[PDF vetorial da evolução dos estados no caso 4](results/experimentos_numericos/problema4_estados.pdf)

**LMIs, igualdade e estabilidade**

| Método | λ₁ | λ₂ | λ₊ | δ(DG − Y) | ρ(A + BK) | Status | Verificação |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 1.8605e-10 | -2.7553e-12 | 9.3834e-01 | — | 0.3148 | `optimal` | validado |
| Custo garantido | 4.0094e-02 | 1.1237e-01 | 1.7356e-01 | 5.3007e-15 | 0.3253 | `optimal` | validado |
| Ótimo recuperado | -4.9600e-10 | -4.3307e-10 | 2.1155e-01 | 9.0172e-15 | 0.3149 | `optimal` | validado |

**Bellman e cotas de custo**

| Método | Bellman | P_H − W | P★ − P_H | P̄ − P_K | Γ − P̄ | Γ − P_K | P_K − P★ | x₀ᵀΓx₀ − J_K(x₀) | Máx. escalado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | -4.3291e-11 | 1.8717e-10 | 5.0123e-12 | — | — | — | 1.7651e-12 | — | 1.4326e-11 |
| Custo garantido | 2.1890e-01 | — | — | 2.4625e-01 | 4.4268e-01 | 6.8944e-01 | 7.7517e-08 | 2.1395e+01 | 5.3007e-15 |
| Ótimo recuperado | -1.3285e-09 | — | — | -1.4620e-09 | -1.1548e-09 | -2.6130e-09 | 7.8542e-15 | -7.1793e-08 | 1.9943e-09 |

O original sem congruência foi inconclusivo (margem de Bellman -2.7452e-07). A linha final usa o controlador obtido com a congruência equivalente em M₂. A margem de M₂ é avaliada no bloco original.

### Custo relativo com $\Gamma=\alpha P^\star$

O ponto $\alpha=1$ testa a fronteira de viabilidade. O gráfico usa $J_K(x_0)/J^\star(x_0)-1$, com custo de horizonte infinito do ganho recuperado pelo SDP. Resultados sem viabilidade numérica confirmada aparecem na tabela e ficam sem ponto na curva.

![Caso 4. Custo relativo do ganho LQR em função de α](results/experimentos_numericos/problema4_gamma_pstar.png)

[PDF vetorial do custo relativo no caso 4](results/experimentos_numericos/problema4_gamma_pstar.pdf)

A cota Γ = αP★ admite o controlador ótimo para α ≥ 1. Os custos da tabela são dos ganhos obtidos pelo SDP.

| α | λ mín.(Γ − P★) | Solver e status | Viabilidade numérica | Máx. escalado | J_K(x₀) | J_K/J★ − 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.0000 | CLARABEL (`optimal_inaccurate`) | viável | 3.3239e-08 | 38.5974 | 1.8709e-11 |
| 2 | 1.0003 | CLARABEL (`optimal`) | viável | 4.8026e-15 | 38.5985 | 2.7986e-05 |
| 3 | 2.0006 | CLARABEL (`optimal`) | viável | 3.7347e-15 | 38.6029 | 1.4234e-04 |
| 4 | 3.0009 | CLARABEL (`optimal`) | viável | 6.5615e-15 | 38.5995 | 5.3883e-05 |
| 5 | 4.0013 | CLARABEL (`optimal`) | viável | 5.8242e-15 | 38.5990 | 4.2578e-05 |
| 6 | 5.0016 | CLARABEL (`optimal`) | viável | 5.6504e-15 | 38.6027 | 1.3719e-04 |
| 7 | 6.0019 | CLARABEL (`optimal`) | viável | 4.4503e-15 | 38.6087 | 2.9308e-04 |
| 8 | 7.0022 | CLARABEL (`optimal`) | viável | 5.1652e-15 | 38.6158 | 4.7719e-04 |
| 9 | 8.0025 | CLARABEL (`optimal`) | viável | 6.4213e-15 | 38.6232 | 6.6992e-04 |
| 10 | 9.0028 | CLARABEL (`optimal`) | viável | 4.5989e-15 | 38.6306 | 8.6054e-04 |
| 11 | 10.0031 | CLARABEL (`optimal`) | viável | 5.8180e-15 | 38.6355 | 9.8813e-04 |
| 12 | 11.0034 | CLARABEL (`optimal`) | viável | 5.0314e-15 | 38.6391 | 1.0795e-03 |

### Teste final com $\Gamma\prec P^\star$

Fixa-se $\Gamma=0{,}9P^\star$ e executa-se o mesmo SDP de viabilidade. Uma margem máxima negativa de $\Gamma-P^\star$ confirma a desigualdade estrita em todas as direções.

| Γ prescrita | λ máx.(Γ − P★) | Status | Viabilidade |
| --- | --- | --- | --- |
| 0.9 P★ | -0.1000 | `infeasible` | inviável |

## Exportação e verificação

O notebook salva os PDFs vetoriais nas células de cada caso. A última célula exporta os resultados e as tabelas de resíduos. [Resultados em JSON](results/experimentos_numericos/resultados.json) · [Tabelas em Markdown](results/experimentos_numericos/residuos.md)

O solver encontrou soluções viáveis em todos os pontos da varredura. Os testes com Γ abaixo de P★ retornaram `infeasible` nos dois casos. Arquivos em `results/experimentos_numericos/`.
