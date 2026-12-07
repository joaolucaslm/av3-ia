# GA não canônico — efeito do tamanho da população

| N | rodadas | f_melhor | f_media | f_dp | f_mediana | avaliacoes_medias | tempo_medio_s | memoria_populacao_kB |
|---|---|---|---|---|---|---|---|---|
| 10 | 20 | 10.52 | 18.68 | 6.385 | 18.14 | 1.001e+04 | 0.08247 | 7.969 |
| 20 | 20 | 0.7169 | 3.861 | 2.84 | 4.401 | 2.002e+04 | 0.1444 | 15.94 |
| 50 | 20 | 0.06726 | 0.2359 | 0.1281 | 0.2201 | 5.005e+04 | 0.2604 | 39.84 |
| 100 | 20 | 0.06988 | 0.2212 | 0.116 | 0.2022 | 1.001e+05 | 0.3873 | 79.69 |
| 200 | 20 | 0.1779 | 0.6558 | 0.3669 | 0.6 | 2.002e+05 | 0.6291 | 159.4 |
| 400 | 20 | 0.4568 | 1.643 | 1.31 | 1.022 | 4.004e+05 | 1.133 | 318.8 |

G = 1000 gerações fixas; 20 rodadas por N. N escolhido = 50: menor distância ao ponto ideal no plano (log10 da mediana de f final, tempo médio), ambos normalizados em [0, 1]. Domínio adotado x_i ∈ [-5.12, 5.12] (o enunciado não informa).
