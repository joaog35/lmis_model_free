# Resíduos dos experimentos LQR

λ₁ e λ₂ são os menores autovalores da parte simétrica dos blocos M₁ e M₂ no método original, e dos blocos M (Bellman) e L (cota) nos dois métodos alternativos. λ₊ é a margem de H₂₂ ou Y antes do deslocamento por εI. O resíduo δ(DG − Y) usa a norma de Frobenius de DG − Y dividida por max(1, ‖Y‖_F). Estabilidade exige ρ(A + BK) < 1.

As colunas matriciais da tabela de certificados também apresentam o menor autovalor simetrizado. O resíduo de Bellman original é diag(Q, R) + [A B]ᵀP_H[A B] − H. Nas formulações alternativas, é P̄ − (A + BK)ᵀP̄(A + BK) − (Q + KᵀRK), com P̄ = Y₁₁⁻¹. A folga escalar compara a cota x₀ᵀΓx₀ com o custo realizado por Lyapunov.

Margens negativas indicam violações. O critério de aceitação para os resíduos escalados é 1e-07, com ε = 1e-08 nas condições de positividade estrita. A escala é max(1, ‖M_s‖₂) para um bloco simetrizado e max(1, ‖S‖₂, ‖T‖₂) para diferenças S − T. Um travessão indica condição inaplicável ou valor indisponível para uma solução inconclusiva. As tolerâncias e os status de cada tentativa do solver estão em [`resultados.json`](resultados.json).

## Caso 9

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

### Viabilidade com Γ = αP★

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

### Viabilidade com Γ ≺ P★

| Γ prescrita | λ máx.(Γ − P★) | Status | Viabilidade |
| --- | --- | --- | --- |
| 0.9 P★ | -0.1822 | `infeasible` | inviável |

## Caso 4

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

### Viabilidade com Γ = αP★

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

### Viabilidade com Γ ≺ P★

| Γ prescrita | λ máx.(Γ − P★) | Status | Viabilidade |
| --- | --- | --- | --- |
| 0.9 P★ | -0.1000 | `infeasible` | inviável |
