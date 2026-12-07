"""Parte 2.2: problema do caixeiro-viajante 3D (drone) com Algoritmo Genético.

* Indivíduo (cromossomo): uma rota = permutação dos k pontos a visitar. A origem (índice 0)
  NÃO faz parte do cromossomo: ela é fixa no início e no fim da rota (Ori -> ... -> Ori).
* Função custo Ψ(x): soma das distâncias euclidianas 3D ao longo da rota fechada (minimização).
* Seleção: torneio. Recombinação: variação do operador de dois pontos sem repetição de genes.
  Mutação: troca de um gene por outro do mesmo cromossomo, com probabilidade de 1% (por padrão
  aplicada a cada gene, como no GA canônico; opcionalmente 1% por indivíduo). Elitismo opcional (Ne).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

DEFAULT_CSV = "CaixeiroGruposGA.csv"


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
@dataclass
class TSPData:
    coords: np.ndarray   # (k+1, 3); a linha 0 é a origem
    groups: np.ndarray   # (k+1,);   0 = origem, 1..4 = regiões
    dist: np.ndarray     # (k+1, k+1) distâncias euclidianas pré-calculadas

    @property
    def n_points(self) -> int:
        return len(self.coords) - 1

    def points_per_group(self) -> dict[int, int]:
        g, c = np.unique(self.groups[1:], return_counts=True)
        return {int(a): int(b) for a, b in zip(g, c)}


def load_points(path: str = DEFAULT_CSV, n_per_group: int | None = None,
                rng: np.random.Generator | None = None) -> TSPData:
    """Lê o CSV (colunas x, y, z, grupo; sem cabeçalho). O grupo 0 é a origem do drone.

    ``n_per_group`` (30 < Npontos < 60) permite usar só uma amostra de cada região. Como o
    CSV disponibilizado traz 40 pontos por região (valor já dentro da faixa pedida), o padrão
    é usar todos.
    """
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    if raw.shape[1] < 4:
        raise ValueError("O CSV deve ter as colunas x, y, z, grupo.")
    xyz, grp = raw[:, :3], raw[:, 3].astype(int)
    origin_rows = np.flatnonzero(grp == 0)
    if origin_rows.size != 1:
        raise ValueError("O CSV deve conter exatamente uma origem (grupo 0).")
    rng = rng or np.random.default_rng(0)
    selected = []
    for g in sorted(set(grp.tolist()) - {0}):
        idx = np.flatnonzero(grp == g)
        if n_per_group is not None:
            if not 30 < n_per_group < 60:
                raise ValueError("O enunciado exige 30 < Npontos < 60.")
            if n_per_group > idx.size:
                raise ValueError(f"A região {g} tem apenas {idx.size} pontos no CSV.")
            idx = np.sort(rng.choice(idx, size=n_per_group, replace=False))
        selected.append(idx)
    order = np.concatenate([origin_rows] + selected)
    coords, groups = xyz[order], grp[order]
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    return TSPData(coords, groups, dist)


# ---------------------------------------------------------------------------
# Função custo
# ---------------------------------------------------------------------------
def route_cost(route: np.ndarray, dist: np.ndarray) -> float:
    """Ψ(x) = d(Ori, x1) + Σ d(x_i, x_i+1) + d(x_k, Ori)."""
    route = np.asarray(route)
    return float(dist[0, route[0]] + dist[route[:-1], route[1:]].sum() + dist[route[-1], 0])


def population_cost(pop: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Ψ de todos os indivíduos de uma vez (vetorizado). ``pop`` tem forma (N, k)."""
    return dist[0, pop[:, 0]] + dist[pop[:, :-1], pop[:, 1:]].sum(axis=1) + dist[pop[:, -1], 0]


# ---------------------------------------------------------------------------
# Operadores genéticos
# ---------------------------------------------------------------------------
def tournament_selection(costs: np.ndarray, n_select: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Seleção por torneio: sorteia k indivíduos e o de MENOR custo vence. Devolve índices."""
    contenders = rng.integers(0, costs.size, size=(n_select, k))
    winners = np.argmin(costs[contenders], axis=1)
    return contenders[np.arange(n_select), winners]


def _fill_child(seg_parent: np.ndarray, fill_parent: np.ndarray, a: int, b: int) -> np.ndarray:
    child = np.empty_like(seg_parent)
    segment = seg_parent[a:b]
    child[a:b] = segment
    used = np.zeros(seg_parent.max() + 1 if seg_parent.size else 1, dtype=bool)
    used[segment] = True
    rest = fill_parent[~used[fill_parent]]       # genes do outro pai, na ordem em que aparecem
    child[:a] = rest[:a]
    child[b:] = rest[a:]
    return child


def two_point_crossover_no_repeat(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator,
                                  cuts: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Variação do operador de recombinação de DOIS PONTOS para permutações (sem genes repetidos).

    1. Sorteiam-se dois pontos de corte a < b.
    2. A seção [a, b) do pai 1 é propagada para o filho 1 nas mesmas posições
       (e a seção do pai 2 para o filho 2).
    3. As posições restantes do filho são completadas, da esquerda para a direita, com os genes
       do OUTRO pai na ordem em que aparecem, pulando os que já estão na seção (sem repetição).
    """
    k = p1.size
    if cuts is None:
        a, b = np.sort(rng.choice(k + 1, size=2, replace=False))
    else:
        a, b = cuts
    return _fill_child(p1, p2, a, b), _fill_child(p2, p1, a, b)


def swap_mutation(individual: np.ndarray, rng: np.random.Generator) -> None:
    """Mutação por troca: dois genes do mesmo cromossomo trocam de posição (in place)."""
    i, j = rng.choice(individual.size, size=2, replace=False)
    individual[i], individual[j] = individual[j], individual[i]


def mutate_offspring(offspring: np.ndarray, rate: float, mode: str, rng: np.random.Generator) -> int:
    """Aplica a mutação por troca na prole (in place) e devolve o número de trocas feitas.

    * mode="gene" (padrão): cada gene tem probabilidade ``rate`` (1%) de ser trocado com outro gene
      sorteado do mesmo cromossomo, como no GA canônico, em que a probabilidade de mutação vale por gene.
    * mode="individual": cada indivíduo tem probabilidade ``rate`` de sofrer UMA troca.
    """
    n, k = offspring.shape
    if mode == "gene":
        rows, cols = np.nonzero(rng.random((n, k)) < rate)
        partners = rng.integers(0, k - 1, size=rows.size)
        partners += partners >= cols                      # parceiro sempre diferente do gene i
        for r, i, j in zip(rows, cols, partners):
            offspring[r, i], offspring[r, j] = offspring[r, j], offspring[r, i]
        return int(rows.size)
    if mode == "individual":
        idx = np.flatnonzero(rng.random(n) < rate)
        for r in idx:
            swap_mutation(offspring[r], rng)
        return int(idx.size)
    raise ValueError("mode deve ser 'gene' ou 'individual'")


# ---------------------------------------------------------------------------
# Algoritmo Genético
# ---------------------------------------------------------------------------
STOP_LABELS = {
    "threshold": "limiar de custo",
    "convergence": "convergência da população",
    "stagnation": "estagnação do melhor",
    "max_generations": "máximo de gerações (garantia)",
}
DESIGN_NOTE = 'decisão de projeto: 3 interpretações do "ótimo aceitável" do slide 31/61'


@dataclass
class GAConfig:
    pop_size: int = 100
    max_generations: int = 5000
    tournament_k: int = 5
    crossover_rate: float = 0.9
    mutation_rate: float = 0.01          # probabilidade de mutação na prole (1%)
    mutation_mode: str = "gene"          # "gene" (1% por gene) ou "individual" (1% por indivíduo)
    elite_size: int = 0                  # Ne
    # --- critérios de "ótimo aceitável" (ver DECISÃO DE PROJETO em run_ga) ---
    stagnation_gens: int = 150           # (1) gerações sem melhoria do melhor custo
    convergence_frac: float = 0.90       # (2) fração da população com o mesmo custo
    reference_cost: float | None = None  # (3) custo de referência (None desativa o critério)
    threshold_delta: float = 0.10        # (3) aceitável se melhor <= (1 + δ) · referência
    use_stagnation: bool = True
    use_convergence: bool = True


@dataclass
class GAResult:
    best_route: np.ndarray
    best_cost: float
    best_history: np.ndarray        # melhor custo já encontrado, por geração (índice 0 = população inicial)
    pop_best_history: np.ndarray    # melhor custo da população corrente (sem elitismo ele pode piorar)
    mean_history: np.ndarray        # custo médio da população
    stop_code: str
    stop_reason: str
    stop_generation: int
    best_generation: int            # geração em que o melhor custo final foi encontrado
    evaluations: int
    elapsed: float
    config: dict = field(default_factory=dict)


def run_ga(data: TSPData, config: GAConfig, rng: np.random.Generator, verbose: bool = True,
           tag: str = "") -> GAResult:
    start = time.perf_counter()
    N, k = config.pop_size, data.n_points
    genes = np.arange(1, k + 1)
    pop = np.array([rng.permutation(genes) for _ in range(N)])
    costs = population_cost(pop, data.dist)
    evaluations = N

    i_best = int(np.argmin(costs))
    best_route, best_cost, best_gen = pop[i_best].copy(), float(costs[i_best]), 0
    best_hist, pop_best_hist, mean_hist = [best_cost], [best_cost], [float(costs.mean())]
    threshold = (None if config.reference_cost is None
                 else (1.0 + config.threshold_delta) * config.reference_cost)

    stop_codes: list[str] = []
    gen = 0
    while True:
        gen += 1
        # --- elitismo: guarda os Ne melhores da geração atual ---
        elite_idx = np.argsort(costs)[:config.elite_size]
        elites, elite_costs = pop[elite_idx].copy(), costs[elite_idx].copy()

        # --- seleção por torneio ---
        parents = tournament_selection(costs, N, config.tournament_k, rng)

        # --- recombinação ---
        offspring = np.empty_like(pop)
        for i in range(0, N, 2):
            p1 = pop[parents[i]]
            p2 = pop[parents[(i + 1) % N]]
            if rng.random() < config.crossover_rate:
                c1, c2 = two_point_crossover_no_repeat(p1, p2, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()
            offspring[i] = c1
            if i + 1 < N:
                offspring[i + 1] = c2

        # --- mutação por troca (1%) ---
        mutate_offspring(offspring, config.mutation_rate, config.mutation_mode, rng)

        # --- avaliação e substituição geracional (elites substituem os piores filhos) ---
        off_costs = population_cost(offspring, data.dist)
        evaluations += N
        if config.elite_size > 0:
            worst = np.argsort(off_costs)[-config.elite_size:]
            offspring[worst], off_costs[worst] = elites, elite_costs
        pop, costs = offspring, off_costs

        i_best = int(np.argmin(costs))
        if costs[i_best] < best_cost - 1e-9:
            best_route, best_cost, best_gen = pop[i_best].copy(), float(costs[i_best]), gen
        best_hist.append(best_cost)
        pop_best_hist.append(float(costs[i_best]))
        mean_hist.append(float(costs.mean()))

        # ==================================================================================
        # DECISÃO DE PROJETO: critério de parada "ótimo aceitável" (slide 31/61)
        # ----------------------------------------------------------------------------------
        # O enunciado pede que o GA pare ao atingir o máximo de gerações OU quando a função
        # custo atingir seu "valor ótimo aceitável", de acordo com a regra descrita no slide
        # 31/61. Como não foi possível consultar a regra exata desse slide, optou-se por
        # implementar as TRÊS interpretações possíveis de "ótimo aceitável". O GA encerra
        # quando QUALQUER uma delas for satisfeita, e o máximo de gerações é mantido como
        # garantia de término:
        #   (1) Estagnação do melhor: o melhor custo não melhora há `stagnation_gens` gerações;
        #   (2) Convergência da população: pelo menos `convergence_frac` dos indivíduos têm o
        #       mesmo custo (a população perdeu a diversidade);
        #   (3) Limiar de custo: melhor custo <= (1 + δ) · custo de referência.
        # O critério que encerrou cada execução é registrado em `stop_reason` e impresso no log.
        # ==================================================================================
        stop_codes = []
        if threshold is not None and best_cost <= threshold:
            stop_codes.append("threshold")
        if config.use_convergence:
            _, counts = np.unique(np.round(costs, 6), return_counts=True)
            if counts.max() / N >= config.convergence_frac:
                stop_codes.append("convergence")
        if config.use_stagnation and gen - best_gen >= config.stagnation_gens:
            stop_codes.append("stagnation")
        if not stop_codes and gen >= config.max_generations:
            stop_codes.append("max_generations")
        if stop_codes:
            break

    details = {
        "threshold": f"melhor custo {best_cost:.2f} <= (1 + {config.threshold_delta:g}) x referência "
                     f"{config.reference_cost if config.reference_cost is None else round(config.reference_cost, 2)}",
        "convergence": f">= {config.convergence_frac:.0%} dos indivíduos com o mesmo custo",
        "stagnation": f"{config.stagnation_gens} gerações sem melhoria",
        "max_generations": f"{config.max_generations} gerações",
    }
    stop_reason = " + ".join(f"{STOP_LABELS[c]} ({details[c]})" for c in stop_codes)
    elapsed = time.perf_counter() - start
    if verbose:
        print(f"[GA-TSP]{tag} Encerrado na geração {gen} — critério: {stop_reason} | "
              f"melhor custo = {best_cost:.2f} (geração {best_gen}) [{DESIGN_NOTE}]")
    return GAResult(best_route, best_cost, np.array(best_hist), np.array(pop_best_hist), np.array(mean_hist),
                    "+".join(stop_codes), stop_reason, gen, best_gen, evaluations, elapsed, asdict(config))


# ---------------------------------------------------------------------------
# Custo de referência para o critério (3)
# ---------------------------------------------------------------------------
def calibrate_reference_cost(data: TSPData, seed: int, base: GAConfig | None = None, runs: int = 5,
                             elite_size: int = 5, verbose: bool = True) -> dict:
    """Custo de referência para o critério (3).

    Obtido com execuções do próprio GA usando TODO o orçamento de gerações (com elitismo e sem
    os critérios de parada antecipada). Referência = menor custo obtido nessas execuções.
    """
    base = base or GAConfig()
    costs = []
    for r in range(runs):
        cfg = GAConfig(**{**asdict(base), "elite_size": elite_size, "reference_cost": None,
                          "use_stagnation": False, "use_convergence": False})
        res = run_ga(data, cfg, np.random.default_rng(seed + r), verbose=verbose,
                     tag=f" [calibração {r + 1}/{runs}]")
        costs.append(res.best_cost)
    return {"reference_cost": float(min(costs)), "calibration_costs": costs, "runs": runs,
            "elite_size": elite_size, "seed": seed, "config": {k: v for k, v in asdict(base).items()
                                                               if k not in ("reference_cost",)}}


def load_or_calibrate(path: str, data: TSPData, seed: int, base: GAConfig, **kwargs) -> dict:
    """Reaproveita a calibração salva em ``path`` se ela foi feita com os mesmos dados e parâmetros."""
    signature = {"n_points": data.n_points, "max_generations": base.max_generations,
                 "pop_size": base.pop_size, "tournament_k": base.tournament_k,
                 "mutation_mode": base.mutation_mode}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            info = json.load(fh)
        if info.get("signature") == signature:
            return info
    info = calibrate_reference_cost(data, seed, base, **kwargs)
    info["signature"] = signature
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)
    return info
