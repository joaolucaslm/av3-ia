"""Parte 2.3: Têmpera Simulada contínua (método de busca de baixo custo de memória).

A SA mantém apenas a solução corrente, um candidato e a melhor solução (3 vetores de n reais),
enquanto o GA mantém populações inteiras (N x n). É o método comparado com o GA não canônico.

* Vizinho: y = x + N(0, σ²·I), com teste de restrição de caixa (clip).
* Aceitação (critério de Metropolis): sempre se Δ <= 0; senão com probabilidade exp(-Δ / T).
* T0 estimada para aceitar uma piora típica com probabilidade p0 no início.
* Resfriamento geométrico T <- α·T, com α escolhido para que T termine em T0·``final_ratio``
  ao esgotar o orçamento de avaliações (mesmo orçamento dado ao GA).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .common import clip_to_box


@dataclass
class ContinuousSAResult:
    best_x: np.ndarray
    best_f: float
    history: np.ndarray          # melhor f já encontrado, amostrado a cada ``history_every`` avaliações
    eval_axis: np.ndarray
    evaluations: int
    elapsed: float
    memory_bytes: int
    T0: float
    alpha: float


def estimate_T0(func, x: np.ndarray, sigma: float, lb: np.ndarray, ub: np.ndarray, rng: np.random.Generator,
                samples: int = 100, p0: float = 0.8, neighborhood: str = "full") -> tuple[float, int]:
    """T0 = -Δ̄ / ln(p0), com Δ̄ = média das pioras observadas em vizinhos de x. Devolve (T0, avaliações)."""
    fx = func(x)
    deltas = []
    for _ in range(samples):
        y = clip_to_box(_neighbor(x, sigma, neighborhood, rng), lb, ub)
        d = func(y) - fx
        if d > 0:
            deltas.append(d)
    mean = float(np.mean(deltas)) if deltas else 1.0
    return -mean / math.log(p0), samples + 1


def _neighbor(x: np.ndarray, sigma: float, neighborhood: str, rng: np.random.Generator) -> np.ndarray:
    if neighborhood == "full":
        return x + rng.normal(0.0, sigma, size=x.size)
    if neighborhood == "coordinate":
        y = x.copy()
        j = rng.integers(x.size)
        y[j] += rng.normal(0.0, sigma)
        return y
    raise ValueError("neighborhood deve ser 'full' ou 'coordinate'")


def simulated_annealing_continuous(func, n: int, lb: float, ub: float, max_evals: int,
                                   rng: np.random.Generator, sigma: float = 0.1, T0: float | None = None,
                                   p0: float = 0.8, final_ratio: float = 1e-4, target: float = 1e-6,
                                   neighborhood: str = "full", history_every: int = 100) -> ContinuousSAResult:
    """Minimiza ``func`` (recebe um vetor (n,)) em [lb, ub]^n usando no máximo ``max_evals`` avaliações.

    ``neighborhood``: "full" perturba todas as coordenadas (y = x + N(0, σ²I)); "coordinate" perturba
    uma única coordenada sorteada (vizinhança por coordenada, como na SA contínua de Corana et al., 1987).
    """
    start = time.perf_counter()
    lbv, ubv = np.full(n, lb, float), np.full(n, ub, float)
    x = rng.uniform(lb, ub, size=n)
    evals = 0
    if T0 is None:
        T0, used = estimate_T0(func, x, sigma, lbv, ubv, rng, p0=p0, neighborhood=neighborhood)
        evals += used
    fx = float(func(x))
    evals += 1
    best_x, best_f = x.copy(), fx
    remaining = max(1, max_evals - evals)
    alpha = final_ratio ** (1.0 / remaining)
    T = T0
    history, eval_axis = [best_f], [evals]
    y = x
    while evals < max_evals and best_f > target:
        y = clip_to_box(_neighbor(x, sigma, neighborhood, rng), lbv, ubv)
        fy = float(func(y))
        evals += 1
        d = fy - fx
        if d <= 0 or rng.random() < math.exp(-d / T):
            x, fx = y, fy
            if fx < best_f:
                best_x, best_f = x.copy(), fx
        T *= alpha
        if evals % history_every == 0:
            history.append(best_f)
            eval_axis.append(evals)
    if eval_axis[-1] != evals:
        history.append(best_f)
        eval_axis.append(evals)
    memory = x.nbytes + best_x.nbytes + y.nbytes      # solução corrente, melhor solução e candidato
    return ContinuousSAResult(best_x, best_f, np.array(history), np.array(eval_axis), evals,
                              time.perf_counter() - start, memory, T0, alpha)
