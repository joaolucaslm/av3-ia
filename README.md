# AV3 — Busca/Otimização Meta-heurística (IA, UNIFOR)

Implementação em Python do Trabalho AV3. Os algoritmos foram implementados do zero. Usamos apenas `numpy`
para operações vetoriais e `matplotlib` para os gráficos, sem bibliotecas com os métodos prontos (Obs4).

| Parte | Conteúdo | Código | Script |
|---|---|---|---|
| 1 | Hill Climbing, LRS e GRS em 6 funções contínuas | `av3/continuous_search.py`, `av3/functions.py` | `scripts/run_part1.py` |
| 2.1 | 8 rainhas com Têmpera Simulada (incluindo as 92 soluções) | `av3/queens_sa.py` | `scripts/run_queens.py` |
| 2.2 | Caixeiro-viajante 3D (drone) com GA | `av3/tsp_ga.py` | `scripts/run_tsp.py` |
| 2.3 | GA não canônico (SBX η=1 + mutação gaussiana) x Têmpera Simulada, n = 50 | `av3/real_ga.py`, `av3/continuous_sa.py` | `scripts/run_comparison.py` |

## Instalação
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Execução
Os comandos são rodados a partir da raiz do repositório. Cada script aceita `--quick`, uma execução curta para teste,
`--seed` e `--out`; use `--help` para ver as opções. As tabelas (`.csv` e `.md`) e as figuras (`.png`) vão para
`results/<parte>/`.
```powershell
python -m scripts.run_part1        # ~4 min
python -m scripts.run_queens       # ~30 s
python -m scripts.run_tsp          # ~15 min (inclui a calibração do custo de referência)
python -m scripts.run_comparison   # ~2 min
python -m unittest discover -s tests -t .
```

## Decisões de projeto (para citar no relatório)

### Parte 1
- **Função 2:** o enunciado escreve o segundo expoente como `-(x1-1.7)**2+(x2-1.7)**2`. Implementamos a forma
  coerente com o gráfico, `-((x1-1.7)² + (x2-1.7)²)`.
- **Parada:** no máximo 1000 iterações, com parada antecipada após t = 100 iterações sem melhoria de `x_best`.
  Todo candidato passa pelo teste da restrição de caixa (*clip*).
- **HC:** começa no limite inferior do domínio. Os vizinhos são `y ~ U(x_best − ε, x_best + ε)`, e o HC testa até 10
  vizinhos por iteração, aceitando o primeiro que melhora.
- **LRS:** começa num ponto `x0 ~ U(lb, ub)` e gera candidatos `x_best + N(0, σ²)`, com 0 < σ < 1.
- **GRS:** gera candidatos `U(lb, ub)`. O enunciado pede o "menor σ" também para o GRS, mas ele não tem esse
  hiperparâmetro.
- **Moda:** as variáveis são contínuas, então f(x) e x são arredondados em 2 casas antes da contagem.
- **"Encontrar a solução ótima":** uma rodada acerta quando `max_j |x_j − x*_j| ≤ 0,1`, ou seja, quando termina
  na região do ótimo global. Um valor de ε ou σ "encontra o ótimo" quando esse é o resultado mais frequente
  (≥ 50% das rodadas). Escolhemos esse critério, e não `|moda(f) − f*|`, porque em mínimos "pontudos" como o
  da Ackley a precisão final depende do tamanho do passo, mesmo quando o algoritmo chega ao ótimo global.
- **Referências de f2, f5 e f6:** foram obtidas por uma grade densa e servem apenas para avaliar os algoritmos.

### Parte 2.1 (8 rainhas)
- **Função:** f(x) = 28 − h(x), um problema de **maximização** com ótimo f = 28.
- **T0:** estimada para aceitar uma piora típica com probabilidade 0,8 (T0 ≈ 8).
- **Decaimento:** geométrico, T ← 0,99·T.
- **Perturbação controlada:** move a rainha de uma coluna sorteada para outra linha, o que dá uma vizinhança de 56
  estados.
- **Parada:** 5000 iterações ou f = 28.
- **Busca das 92 soluções:** repetida 10 vezes para estimar o custo computacional. As soluções são conferidas
  contra a enumeração exaustiva.

### Parte 2.2 (TSP / GA)
- **Npontos:** usamos 40 por região, os do `CaixeiroGruposGA.csv`, valor que está dentro de 30 < Npontos < 60.
  A origem (grupo 0) fica fixa no início e no fim da rota.
- **Parâmetros:** N = 100, até 5000 gerações, torneio k = 5 e recombinação com pc = 0,9.
- **Recombinação:** variação do operador de dois pontos. A seção do pai é copiada e o resto do filho é completado
  com os genes do outro pai, na ordem em que aparecem.
- **Mutação:** troca de genes com probabilidade de 1% **por gene**, como no GA canônico. A variante de 1% por
  indivíduo também foi implementada e entra na análise: ela leva à convergência prematura.
- **Critério de parada "ótimo aceitável" (slide 31/61):** como não foi possível consultar a regra exata do slide,
  implementamos as **três interpretações possíveis**. O GA encerra quando qualquer uma é satisfeita, e o máximo
  de gerações fica como garantia:
  1. **estagnação do melhor:** 150 gerações sem melhoria;
  2. **convergência da população:** ≥ 90% dos indivíduos com o mesmo custo;
  3. **limiar de custo:** melhor ≤ 1,1 × custo de referência. A referência é o menor custo de 5 execuções do GA
     com todo o orçamento de gerações e Ne = 5, salvo em `results/tsp/reference_cost.json`.

  O critério que encerrou cada rodada aparece no log e em `results/tsp/runs.csv`. A decisão está comentada em
  `av3/tsp_ga.py` (função `run_ga`).
- **Elitismo:** comparamos Ne ∈ {0, 2, 5}.

### Parte 2.3 (GA x SA, n = 50)
- **Domínio:** o enunciado não informa, então adotamos `x_i ∈ [-5.12, 5.12]`. A função foi implementada como no
  enunciado, com cos(πx_i).
- **GA:**
  - torneio k = 3, SBX com η = 1 e pc = 0,9;
  - mutação gaussiana com p_m = 1/n e σ_m = 1. Os mínimos locais ficam a 2 unidades de distância, e passos
    menores prendem a busca;
  - Ne = 2.
- **SA:** vizinhança por coordenada com σ = 1, como em Corana et al. (1987); T0 estimada e resfriamento geométrico
  até T0·10⁻⁴. A variante com vizinhança completa (σ = 0,1) também é reportada.
- **Comparação:** feita com o mesmo número de avaliações da função.
- **Tamanho da população:** escolhido pelo ponto mais próximo do ideal no plano normalizado (log₁₀ da mediana de f
  final, tempo médio).
