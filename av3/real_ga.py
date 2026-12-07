"""Parte 2.3: Algoritmo Genético NÃO canônico (codificação real).

* Indivíduo: vetor real x ∈ R^n (sem codificação binária).
* Seleção: torneio.
* Recombinação: SBX (Simulated Binary Crossover) com índice de distribuição η = 1.
* Mutação: gaussiana, x_i <- x_i + N(0, σ_m²) com probabilidade p_m por gene.
* Elitismo: os Ne melhores pais substituem os piores filhos.
Tudo vetorizado em numpy (a população inteira é processada de uma vez).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .common import clip_to_box


@dataclass
class RealGAConfig:
    pop_size: int = 100
    max_generations: int = 1000
    tournament_k: int = 3
    crossover_rate: float = 0.9          # probabilidade de um par de pais ser recombinado
    eta: float = 1.0                     # índice de distribuição do SBX (η = 1, pedido no enunciado)
    gene_crossover_prob: float = 0.5     # probabilidade de cada gene participar do SBX
    mutation_rate: float | None = None   # p_m por gene; None -> 1/n
    mutation_sigma: float = 0.1          # desvio-padrão da mutação gaussiana
    elite_size: int = 2
    target: float = 1e-6                 # parada antecipada: f(melhor) <= target


@dataclass
class RealGAResult:
    best_x: np.ndarray
    best_f: float
    history: np.ndarray          # melhor f já encontrado por geração (índice 0 = população inicial)
    eval_axis: np.ndarray        # avaliações acumuladas ao fim de cada geração
    generations: int
    evaluations: int
    elapsed: float
    memory_bytes: int            # memória das estruturas da população (pais + filhos)
    stop_reason: str


def sbx_crossover(p1: np.ndarray, p2: np.ndarray, eta: float, rng: np.random.Generator,
                  gene_prob: float = 0.5, pair_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """SBX (Deb & Agrawal, 1995). Opera em pares de pais com forma (m, n); não aplica limites.

    Para cada gene: u ~ U(0, 1) e
        β = (2u)^(1/(η+1))               se u <= 0.5
        β = (1 / (2(1 - u)))^(1/(η+1))   caso contrário
        c1 = 0.5·[(1 + β)·p1 + (1 - β)·p2]
        c2 = 0.5·[(1 - β)·p1 + (1 + β)·p2]
    Genes que não participam (prob. 1 - gene_prob), e pares fora de ``pair_mask``, recebem β = 1,
    ou seja, são copiados dos pais. Propriedade: c1 + c2 = p1 + p2 (a média dos pais é preservada).
    """
    u = rng.random(p1.shape)
    expo = 1.0 / (eta + 1.0)
    beta = np.where(u <= 0.5, (2.0 * u) ** expo, (1.0 / (2.0 * (1.0 - u))) ** expo)
    active = rng.random(p1.shape) < gene_prob
    if pair_mask is not None:
        active &= pair_mask[:, None]
    beta = np.where(active, beta, 1.0)
    c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
    c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
    return c1, c2


def gaussian_mutation(pop: np.ndarray, rate: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Mutação gaussiana: cada gene, com probabilidade ``rate``, recebe ruído N(0, σ²)."""
    mask = rng.random(pop.shape) < rate
    return pop + mask * rng.normal(0.0, sigma, size=pop.shape)


def tournament(costs: np.ndarray, n_select: int, k: int, rng: np.random.Generator) -> np.ndarray:
    contenders = rng.integers(0, costs.size, size=(n_select, k))
    return contenders[np.arange(n_select), np.argmin(costs[contenders], axis=1)]


def run_real_ga(func, n: int, lb: float, ub: float, config: RealGAConfig,
                rng: np.random.Generator) -> RealGAResult:
    """Minimiza ``func`` (vetorizada: recebe (N, n) e devolve (N,)) em [lb, ub]^n."""
    start = time.perf_counter()
    N = config.pop_size
    pm = config.mutation_rate if config.mutation_rate is not None else 1.0 / n
    lbv, ubv = np.full(n, lb, float), np.full(n, ub, float)

    pop = rng.uniform(lb, ub, size=(N, n))
    costs = func(pop)
    evals = N
    i = int(np.argmin(costs))
    best_x, best_f = pop[i].copy(), float(costs[i])
    history, eval_axis = [best_f], [evals]
    n_pairs = (N + 1) // 2
    memory = 0
    gen = 0
    stop_reason = f"máximo de gerações ({config.max_generations})"
    while gen < config.max_generations:
        if best_f <= config.target:
            stop_reason = f"alvo atingido (f <= {config.target:g})"
            break
        gen += 1
        elite_idx = np.argsort(costs)[:config.elite_size]
        elites, elite_costs = pop[elite_idx].copy(), costs[elite_idx].copy()

        idx = tournament(costs, 2 * n_pairs, config.tournament_k, rng)
        p1, p2 = pop[idx[0::2]], pop[idx[1::2]]
        cross = rng.random(n_pairs) < config.crossover_rate
        c1, c2 = sbx_crossover(p1, p2, config.eta, rng, config.gene_crossover_prob, cross)
        offspring = clip_to_box(np.vstack([c1, c2])[:N], lbv, ubv)
        offspring = clip_to_box(gaussian_mutation(offspring, pm, config.mutation_sigma, rng), lbv, ubv)

        off_costs = func(offspring)
        evals += N
        if config.elite_size > 0:
            worst = np.argsort(off_costs)[-config.elite_size:]
            offspring[worst], off_costs[worst] = elites, elite_costs
        memory = max(memory, pop.nbytes + offspring.nbytes + costs.nbytes + off_costs.nbytes)
        pop, costs = offspring, off_costs

        i = int(np.argmin(costs))
        if costs[i] < best_f:
            best_x, best_f = pop[i].copy(), float(costs[i])
        history.append(best_f)
        eval_axis.append(evals)
    if best_f <= config.target and not stop_reason.startswith("alvo"):
        stop_reason = f"alvo atingido (f <= {config.target:g})"
    return RealGAResult(best_x, best_f, np.array(history), np.array(eval_axis), gen, evals,
                        time.perf_counter() - start, memory, stop_reason)
