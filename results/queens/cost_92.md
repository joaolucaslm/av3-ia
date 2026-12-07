# Custo computacional para encontrar as 92 soluções

| repeticao | execucoes_SA | execucoes_sem_otimo | execucoes_repetidas | solucoes_distintas | iteracoes_totais | avaliacoes_f | avaliacoes_por_solucao | tempo_s | fracao_de_8^8 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 570 | 13 | 465 | 92 | 569378 | 569948 | 6195 | 2.003 | 0.03397 |
| 2 | 541 | 15 | 434 | 92 | 516475 | 517016 | 5620 | 2.6 | 0.03082 |
| 3 | 459 | 18 | 349 | 92 | 433427 | 433886 | 4716 | 2.253 | 0.02586 |
| 4 | 713 | 26 | 595 | 92 | 729940 | 730653 | 7942 | 3.699 | 0.04355 |
| 5 | 431 | 15 | 324 | 92 | 470915 | 471346 | 5123 | 2.405 | 0.02809 |
| 6 | 424 | 15 | 317 | 92 | 447310 | 447734 | 4867 | 2.312 | 0.02669 |
| 7 | 502 | 9 | 401 | 92 | 480241 | 480743 | 5225 | 2.406 | 0.02865 |
| 8 | 860 | 26 | 742 | 92 | 835584 | 836444 | 9092 | 4.158 | 0.04986 |
| 9 | 500 | 18 | 390 | 92 | 506278 | 506778 | 5508 | 2.547 | 0.03021 |
| 10 | 353 | 9 | 252 | 92 | 369023 | 369376 | 4015 | 1.812 | 0.02202 |
| média ± dp | 535.3 ± 150 | 16.4 ± 5.93 | 426.9 ± 145 | 92 | 5.359e+05 ± 1.43e+05 | 5.364e+05 ± 1.43e+05 | 5830 ± 1.55e+03 | 2.62 ± 0.737 | 0.03197 ± 0.00852 |

T0 = 8.2700, α = 0.99, máx. 5000 iterações por execução. Uma avaliação de f percorre os 28 pares de rainhas. Referência: busca exaustiva com uma rainha por coluna exigiria 16,777,216 avaliações (8^8); sem essa restrição, 4,426,165,368 arranjos. As soluções encontradas foram conferidas contra a enumeração exaustiva das permutações (92 soluções).
