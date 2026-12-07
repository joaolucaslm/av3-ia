# TSP 3D com GA — análise do elitismo e das gerações até uma solução aceitável

| configuracao | rodadas | melhor | media | dp | mediana | moda_geracao_parada | freq_moda_parada | moda_geracao_do_melhor | freq_moda_melhor | geracao_parada_media | rodadas_aceitaveis_limiar | parada_threshold | parada_convergence | parada_stagnation | parada_max_generations | tempo_medio_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ne=0 | 30 | 3290.46 | 6509.37 | 1224.76 | 7004.24 | [250, 500) | 16 | [0, 250) | 13 | 548.57 | 0 | 0 | 0 | 30 | 0 | 0.67 |
| Ne=2 | 30 | 3066.28 | 3269.39 | 187.38 | 3207.09 | [5000, 5250) | 9 | [4750, 5000) | 9 | 3957.67 | 9 | 9 | 0 | 12 | 9 | 4.09 |
| Ne=5 | 30 | 3033.99 | 3313.99 | 221.18 | 3248.82 | [3500, 3750) | 6 | [3500, 3750) | 5 | 3170.30 | 10 | 10 | 0 | 20 | 0 | 3.78 |
| Ne=2, mutação 1% por indivíduo | 30 | 6568.04 | 8165.50 | 726.09 | 8208.89 | [0, 250) | 30 | [0, 250) | 30 | 47.93 | 0 | 0 | 30 | 0 | 0 | 0.12 |

DECISÃO DE PROJETO — critério de parada 'ótimo aceitável' (slide 31/61): como não foi possível consultar a regra exata do slide, foram implementadas as três interpretações possíveis e o GA encerra quando QUALQUER uma for satisfeita, com o máximo de gerações como garantia: (1) estagnação do melhor (150 gerações sem melhoria); (2) convergência da população (>= 90% dos indivíduos com o mesmo custo); (3) limiar de custo (melhor <= (1 + 0.1) x referência = 3112.98); garantia: 5000 gerações. As colunas parada_* contam quantas rodadas foram encerradas por cada critério (uma rodada pode satisfazer mais de um na mesma geração). A moda das gerações usa faixas de 250 gerações. Npontos por região = [40]; k = 160 genes; N = 100; torneio k = 5; pc = 0.9; mutação por troca com probabilidade 1%.
