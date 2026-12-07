"""Parte 1: Hill Climbing, Busca Local Aleatória (LRS) e Busca Aleatória Global (GRS).

Os três algoritmos compartilham:
* critério de parada por número máximo de iterações (``max_it``, padrão 1000);
* parada antecipada quando ``x_best`` não melhora por ``patience`` (t) iterações seguidas;
* teste de restrição de caixa em todo candidato gerado (``clip_to_box``);
* suporte a minimização ('min') e maximização ('max') via ``is_better``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import clip_to_box, is_better
from .functions import Problem

MAX_IT = 1000
PATIENCE = 100


@dataclass
class SearchResult:
    x_best: np.ndarray
    f_best: float
    history: np.ndarray        # f(x_best) ao final de cada iteração
    iterations: int
    evaluations: int
    stop_reason: str


def _stop_reason(it: int, max_it: int, patience: int) -> str:
    if it >= max_it:
        return f"máximo de iterações ({max_it})"
    return f"parada antecipada ({patience} iterações sem melhoria)"


def hill_climbing(problem: Problem, epsilon: float = 0.1, rng: np.random.Generator | None = None,
                  max_it: int = MAX_IT, patience: int = PATIENCE, max_neighbors: int = 10,
                  x0: np.ndarray | None = None) -> SearchResult:
    """Subida de Encosta (Hill Climbing).

    * Ponto inicial: limite inferior do domínio de x (``x0 = lb``), como pede o enunciado.
    * Vizinhança: y ~ U(x_best - ε, x_best + ε), o que garante |x_best - y| <= ε em cada componente.
    * Em cada iteração são gerados até ``max_neighbors`` vizinhos; o primeiro que melhora é aceito.
    """
    rng = rng or np.random.default_rng()
    lb, ub = problem.lb, problem.ub
    x_best = lb.copy() if x0 is None else clip_to_box(np.asarray(x0, float), lb, ub)
    f_best = problem(x_best)
    evaluations = 1
    history = np.empty(max_it)
    no_improve = 0
    it = 0
    while it < max_it and no_improve < patience:
        it += 1
        improved = False
        for _ in range(max_neighbors):
            y = clip_to_box(x_best + rng.uniform(-epsilon, epsilon, size=problem.dim), lb, ub)
            fy = problem(y)
            evaluations += 1
            if is_better(fy, f_best, problem.sense):
                x_best, f_best = y, fy
                improved = True
                break
        no_improve = 0 if improved else no_improve + 1
        history[it - 1] = f_best
    return SearchResult(x_best, f_best, history[:it].copy(), it, evaluations,
                        _stop_reason(it, max_it, patience))


def local_random_search(problem: Problem, sigma: float = 0.5, rng: np.random.Generator | None = None,
                        max_it: int = MAX_IT, patience: int = PATIENCE) -> SearchResult:
    """Busca Local Aleatória (LRS).

    * Candidato inicial x_best ~ U(lb, ub).
    * Novo candidato: y = x_best + N(0, σ²), com 0 < σ < 1.
    """
    if not 0 < sigma < 1:
        raise ValueError("O enunciado exige 0 < σ < 1 para a LRS.")
    rng = rng or np.random.default_rng()
    lb, ub = problem.lb, problem.ub
    x_best = rng.uniform(lb, ub)
    f_best = problem(x_best)
    evaluations = 1
    history = np.empty(max_it)
    no_improve = 0
    it = 0
    while it < max_it and no_improve < patience:
        it += 1
        y = clip_to_box(x_best + rng.normal(0.0, sigma, size=problem.dim), lb, ub)
        fy = problem(y)
        evaluations += 1
        if is_better(fy, f_best, problem.sense):
            x_best, f_best = y, fy
            no_improve = 0
        else:
            no_improve += 1
        history[it - 1] = f_best
    return SearchResult(x_best, f_best, history[:it].copy(), it, evaluations,
                        _stop_reason(it, max_it, patience))


def global_random_search(problem: Problem, rng: np.random.Generator | None = None,
                         max_it: int = MAX_IT, patience: int = PATIENCE) -> SearchResult:
    """Busca Aleatória Global (GRS).

    Cada candidato é sorteado de forma independente: y ~ U(lb, ub).

    Observação: o enunciado pede para identificar "o menor σ" também no GRS, mas
    este algoritmo não possui desvio-padrão (o candidato não depende de x_best).
    Os únicos hiperparâmetros são ``max_it`` e ``patience``.
    """
    rng = rng or np.random.default_rng()
    lb, ub = problem.lb, problem.ub
    x_best = rng.uniform(lb, ub)
    f_best = problem(x_best)
    evaluations = 1
    history = np.empty(max_it)
    no_improve = 0
    it = 0
    while it < max_it and no_improve < patience:
        it += 1
        y = clip_to_box(rng.uniform(lb, ub), lb, ub)  # já está na caixa; o teste é mantido por uniformidade
        fy = problem(y)
        evaluations += 1
        if is_better(fy, f_best, problem.sense):
            x_best, f_best = y, fy
            no_improve = 0
        else:
            no_improve += 1
        history[it - 1] = f_best
    return SearchResult(x_best, f_best, history[:it].copy(), it, evaluations,
                        _stop_reason(it, max_it, patience))
