"""Parte 2.1: problema das 8 rainhas resolvido com Têmpera Simulada (Simulated Annealing).

Representação (como no enunciado): x = [r1, ..., r8], em que o índice p é a coluna
(1..8, da esquerda para a direita) e o valor r_p é a linha da rainha (1..8, de baixo
para cima). Há uma rainha por coluna, o que reduz o espaço de estados a 8^8 arranjos.

Função de aptidão: f(x) = 28 - h(x), em que h(x) é o número de pares de rainhas que
se atacam (mesma linha ou mesma diagonal). Existem C(8,2) = 28 pares possíveis.
=> f deve ser MAXIMIZADA: f = 28 significa nenhum par em ataque (solução válida).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

N_QUEENS = 8
MAX_PAIRS = N_QUEENS * (N_QUEENS - 1) // 2   # 28
F_OPT = float(MAX_PAIRS)


# ---------------------------------------------------------------------------
# 1. Função objetivo
# ---------------------------------------------------------------------------
def attacking_pairs(x) -> int:
    """h(x): número de pares de rainhas que se atacam (mesma linha ou mesma diagonal)."""
    h = 0
    n = len(x)
    for i in range(n - 1):
        xi = x[i]
        for j in range(i + 1, n):
            d = x[j] - xi
            if d == 0 or abs(d) == j - i:
                h += 1
    return h


def fitness(x) -> float:
    """f(x) = 28 - h(x). Recebe o vetor com as 8 componentes e devolve um número real (maximização)."""
    return float(MAX_PAIRS - attacking_pairs(x))


def is_solution(x) -> bool:
    return attacking_pairs(x) == 0


def random_state(rng: np.random.Generator) -> list[int]:
    return [int(v) for v in rng.integers(1, N_QUEENS + 1, size=N_QUEENS)]


# ---------------------------------------------------------------------------
# 4. Perturbação controlada
# ---------------------------------------------------------------------------
def perturb(x, col: int, offset: int) -> list[int]:
    """Vizinho de x: a rainha da coluna ``col`` é movida para OUTRA linha da mesma coluna.

    ``offset`` em 1..7 define a nova linha: ((r - 1 + offset) mod 8) + 1, que sempre difere de r.
    A vizinhança tem 8 x 7 = 56 estados: a perturbação não acessa todo o espaço de estados
    (8^8), apenas uma porção controlada (uma única variável de decisão muda por vez).
    """
    y = list(x)
    y[col] = (y[col] - 1 + offset) % N_QUEENS + 1
    return y


# ---------------------------------------------------------------------------
# 2. Temperatura inicial
# ---------------------------------------------------------------------------
def estimate_initial_temperature(rng: np.random.Generator, samples: int = 2000, p0: float = 0.8) -> float:
    """T0 tal que uma piora "típica" seja aceita com probabilidade p0 no início da busca.

    Amostra estados aleatórios e um vizinho de cada; com Δ̄ = média das pioras |Δf|,
    exp(-Δ̄ / T0) = p0  =>  T0 = -Δ̄ / ln(p0).
    """
    worsening = []
    for _ in range(samples):
        x = random_state(rng)
        y = perturb(x, int(rng.integers(N_QUEENS)), int(rng.integers(1, N_QUEENS)))
        delta = fitness(y) - fitness(x)
        if delta < 0:
            worsening.append(-delta)
    mean_worse = float(np.mean(worsening)) if worsening else 1.0
    return -mean_worse / math.log(p0)


# ---------------------------------------------------------------------------
# Têmpera Simulada
# ---------------------------------------------------------------------------
@dataclass
class SAResult:
    x_best: tuple
    f_best: float
    iterations: int
    evaluations: int
    stop_reason: str
    history: list = field(default_factory=list)


def simulated_annealing(rng: np.random.Generator, T0: float, alpha: float = 0.99, max_it: int = 5000,
                        x0=None, record_history: bool = False) -> SAResult:
    """Têmpera Simulada para as 8 rainhas (maximização de f).

    * 3. Decaimento da temperatura: geométrico, T_{k+1} = α · T_k (0 < α < 1).
    * Aceitação: melhoras e movimentos laterais (Δ >= 0) sempre; pioras com probabilidade exp(Δ / T).
    * 5. Parada: ``max_it`` iterações OU f(x) = 28 (valor ótimo).
    """
    x = list(x0) if x0 is not None else random_state(rng)
    fx = fitness(x)
    x_best, f_best = list(x), fx
    evaluations = 1
    # Números aleatórios sorteados em bloco (mais rápido do que um sorteio por iteração).
    cols = rng.integers(0, N_QUEENS, size=max_it)
    offsets = rng.integers(1, N_QUEENS, size=max_it)
    uniforms = rng.random(max_it)
    history = [fx] if record_history else []
    T = T0
    it = 0
    while it < max_it and f_best < F_OPT:
        y = perturb(x, int(cols[it]), int(offsets[it]))
        fy = fitness(y)
        evaluations += 1
        delta = fy - fx
        if delta >= 0 or uniforms[it] < math.exp(delta / T):
            x, fx = y, fy
            if fx > f_best:
                x_best, f_best = list(x), fx
        T = max(T * alpha, 1e-12)   # piso numérico: evita divisão por zero em execuções muito longas
        it += 1
        if record_history:
            history.append(fx)
    reason = "ótimo atingido (f = 28)" if f_best >= F_OPT else f"máximo de iterações ({max_it})"
    return SAResult(tuple(x_best), f_best, it, evaluations, reason, history)


# ---------------------------------------------------------------------------
# Busca das 92 soluções distintas
# ---------------------------------------------------------------------------
@dataclass
class AllSolutionsReport:
    solutions: list                 # soluções distintas, na ordem em que foram encontradas
    sa_runs: int                    # execuções da Têmpera Simulada
    failed_runs: int                # execuções que pararam sem atingir f = 28
    duplicate_runs: int             # execuções que reencontraram uma solução já conhecida
    total_iterations: int
    total_evaluations: int
    elapsed_seconds: float
    unique_curve: list              # nº de soluções distintas após cada execução
    runs_per_solution: list         # execuções gastas até encontrar cada nova solução


def find_all_solutions(T0: float, alpha: float = 0.99, max_it: int = 5000, seed: int = 0,
                       target: int = 92, max_runs: int = 1_000_000, verbose: bool = True) -> AllSolutionsReport:
    """Executa a Têmpera Simulada repetidamente (nova semente a cada execução) até encontrar
    ``target`` soluções distintas, registrando o custo computacional."""
    found: dict[tuple, int] = {}
    order: list[tuple] = []
    failed = duplicates = total_it = total_eval = 0
    curve: list[int] = []
    runs_per_solution: list[int] = []
    last_new = 0
    start = time.perf_counter()
    runs = 0
    while len(found) < target and runs < max_runs:
        res = simulated_annealing(np.random.default_rng(seed + runs), T0, alpha, max_it)
        runs += 1
        total_it += res.iterations
        total_eval += res.evaluations
        if res.f_best < F_OPT:
            failed += 1
        elif res.x_best in found:
            duplicates += 1
        else:
            found[res.x_best] = runs
            order.append(res.x_best)
            runs_per_solution.append(runs - last_new)
            last_new = runs
            if verbose:
                print(f"  [{len(found):2d}/{target}] execução {runs:5d}: x = {list(res.x_best)}")
        curve.append(len(found))
    elapsed = time.perf_counter() - start
    return AllSolutionsReport(order, runs, failed, duplicates, total_it, total_eval, elapsed, curve,
                              runs_per_solution)


# ---------------------------------------------------------------------------
# Verificação (NÃO faz parte da busca): enumeração exaustiva das permutações
# ---------------------------------------------------------------------------
def enumerate_solutions_bruteforce() -> set[tuple]:
    """Todas as soluções do problema das 8 rainhas, por enumeração (usada só para validar)."""
    return {tuple(r + 1 for r in p) for p in permutations(range(N_QUEENS)) if is_solution(p)}
