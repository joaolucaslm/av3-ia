# GA não canônico x Têmpera Simulada (n = 50)

| metodo | rodadas | f_melhor | f_media | f_dp | f_mediana | f_pior | avaliacoes_medias | tempo_medio_s | memoria_kB |
|---|---|---|---|---|---|---|---|---|---|
| GA (N=50) | 30 | 0.06726 | 0.3156 | 0.3245 | 0.2424 | 1.874 | 5.005e+04 | 0.1567 | 39.84 |
| SA (vizinhança por coordenada, σ=1) | 30 | 0.1507 | 0.253 | 0.06081 | 0.2383 | 0.4219 | 5.005e+04 | 0.5133 | 1.172 |
| SA (vizinhança completa, σ=0.1) | 30 | 123.5 | 187.9 | 34.3 | 186.9 | 258.4 | 5.005e+04 | 0.6534 | 1.172 |

Mesmo orçamento de 50050 avaliações de f para todos os métodos. Memória: GA = população de pais e filhos (N x n reais + custos); SA = solução corrente, candidato e melhor solução (3 vetores de n reais). SA com T0 estimada (aceita uma piora típica com prob. 0.8) e resfriamento geométrico até T0·1e-4 no fim do orçamento.
