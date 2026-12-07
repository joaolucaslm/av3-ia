"""Funções objetivo/custo do trabalho.

Parte 1: seis funções contínuas em 2 variáveis (x1, x2).
Parte 2.3: função tipo Rastrigin com n = 50 variáveis.

As funções da parte 1 aceitam escalares ou arrays (numpy), o que permite usá-las
tanto pelos algoritmos (um candidato por vez) quanto para desenhar superfícies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np

PI = np.pi


# ---------------------------------------------------------------------------
# Funções da parte 1
# ---------------------------------------------------------------------------
def f1_sphere(x1, x2):
    """Problema 1 (mínimo): f(x1, x2) = x1² + x2²."""
    return x1 ** 2 + x2 ** 2


def f2_two_peaks(x1, x2):
    """Problema 2 (máximo): f(x1, x2) = e^-(x1²+x2²) + 2·e^-((x1-1.7)²+(x2-1.7)²).

    O enunciado escreve o segundo expoente como ``-(x1-1.7)**2+(x2-1.7)**2``.
    Lido ao pé da letra, o termo cresceria sem limite em x2 e não teria o pico
    de altura ≈ 2 em (1.7, 1.7) mostrado no gráfico do enunciado. Por isso foi
    implementada a forma do gráfico: -((x1-1.7)² + (x2-1.7)²).
    """
    return np.exp(-(x1 ** 2 + x2 ** 2)) + 2.0 * np.exp(-((x1 - 1.7) ** 2 + (x2 - 1.7) ** 2))


def f3_ackley(x1, x2):
    """Problema 3 (mínimo): função de Ackley."""
    return (-20.0 * np.exp(-0.2 * np.sqrt(0.5 * (x1 ** 2 + x2 ** 2)))
            - np.exp(0.5 * (np.cos(2 * PI * x1) + np.cos(2 * PI * x2)))
            + 20.0 + np.e)


def f4_rastrigin(x1, x2):
    """Problema 4 (mínimo): função de Rastrigin em 2D."""
    return (x1 ** 2 - 10.0 * np.cos(2 * PI * x1) + 10.0) + (x2 ** 2 - 10.0 * np.cos(2 * PI * x2) + 10.0)


def f5_cos_gauss(x1, x2):
    """Problema 5 (máximo): f(x1, x2) = x1·cos(x1)/20 + 2·e^(-x1²-(x2-1)²) + 0.01·x1·x2."""
    return x1 * np.cos(x1) / 20.0 + 2.0 * np.exp(-x1 ** 2 - (x2 - 1.0) ** 2) + 0.01 * x1 * x2


def f6_sin_waves(x1, x2):
    """Problema 6 (máximo): f(x1, x2) = x1·sin(4πx1) - x2·sin(4πx2 + π) + 1."""
    return x1 * np.sin(4 * PI * x1) - x2 * np.sin(4 * PI * x2 + PI) + 1.0


# ---------------------------------------------------------------------------
# Descrição de um problema
# ---------------------------------------------------------------------------
@dataclass
class Problem:
    key: str
    name: str
    func: Callable
    lb: np.ndarray
    ub: np.ndarray
    sense: str                      # "min" ou "max"
    formula: str
    f_ref: float | None = None      # ótimo de referência (analítico ou por grade)
    x_ref: np.ndarray | None = None
    ref_source: str = "analítico"
    dim: int = field(init=False)

    def __post_init__(self):
        self.lb = np.asarray(self.lb, dtype=float)
        self.ub = np.asarray(self.ub, dtype=float)
        self.dim = self.lb.size

    def __call__(self, x: np.ndarray) -> float:
        return float(self.func(x[0], x[1]))

    def reference(self) -> tuple[float, np.ndarray]:
        """Ótimo de referência usado apenas para AVALIAR os algoritmos.

        Quando não há valor analítico, ele é obtido por uma grade densa
        vetorizada (enumeração, não é um algoritmo de otimização).
        """
        if self.f_ref is None:
            f, x = grid_reference(self.key)
            self.f_ref, self.x_ref, self.ref_source = f, x, "grade densa"
        return self.f_ref, self.x_ref


def _build_problems() -> dict[str, Problem]:
    probs = [
        Problem("f1", "Esfera", f1_sphere, [-100, -100], [100, 100], "min",
                "x1^2 + x2^2", 0.0, np.array([0.0, 0.0])),
        Problem("f2", "Dois picos gaussianos", f2_two_peaks, [-2, -2], [4, 5], "max",
                "e^-(x1^2+x2^2) + 2e^-((x1-1.7)^2+(x2-1.7)^2)"),
        Problem("f3", "Ackley", f3_ackley, [-8, -8], [8, 8], "min",
                "-20e^(-0.2 sqrt(0.5(x1^2+x2^2))) - e^(0.5(cos 2πx1 + cos 2πx2)) + 20 + e",
                0.0, np.array([0.0, 0.0])),
        Problem("f4", "Rastrigin", f4_rastrigin, [-5.12, -5.12], [5.12, 5.12], "min",
                "(x1^2 - 10cos 2πx1 + 10) + (x2^2 - 10cos 2πx2 + 10)", 0.0, np.array([0.0, 0.0])),
        Problem("f5", "Cosseno + gaussiana", f5_cos_gauss, [-10, -10], [10, 10], "max",
                "x1 cos(x1)/20 + 2e^(-x1^2-(x2-1)^2) + 0.01 x1 x2"),
        Problem("f6", "Senoides", f6_sin_waves, [-1, -1], [3, 3], "max",
                "x1 sin(4πx1) - x2 sin(4πx2 + π) + 1"),
    ]
    return {p.key: p for p in probs}


PROBLEMS: dict[str, Problem] = _build_problems()


def get_problem(key: str) -> Problem:
    return PROBLEMS[key]


@lru_cache(maxsize=None)
def grid_reference(key: str, n: int = 2001, refinements: int = 3) -> tuple[float, np.ndarray]:
    """Ótimo de referência por grade densa + refinamento local (apenas para avaliação)."""
    p = PROBLEMS[key]
    lo, hi = p.lb.copy(), p.ub.copy()
    best_f, best_x = None, None
    for _ in range(refinements + 1):
        g1 = np.linspace(lo[0], hi[0], n)
        g2 = np.linspace(lo[1], hi[1], n)
        X1, X2 = np.meshgrid(g1, g2, indexing="ij")
        F = p.func(X1, X2)
        idx = np.argmin(F) if p.sense == "min" else np.argmax(F)
        i, j = np.unravel_index(idx, F.shape)
        best_f, best_x = float(F[i, j]), np.array([g1[i], g2[j]])
        step = (hi - lo) / (n - 1)
        lo = np.maximum(best_x - 2 * step, p.lb)
        hi = np.minimum(best_x + 2 * step, p.ub)
        n = 401
    return best_f, best_x


# ---------------------------------------------------------------------------
# Função da parte 2.3
# ---------------------------------------------------------------------------
RASTRIGIN_PI_BOUNDS = (-5.12, 5.12)
"""DECISÃO DE PROJETO: o enunciado da parte 2.3 não informa o domínio de x_i.
Foi adotado o domínio usual da função de Rastrigin, x_i ∈ [-5.12, 5.12]."""


def rastrigin_pi(x: np.ndarray) -> np.ndarray | float:
    """Parte 2.3 (mínimo): f(x) = 10·n + Σ (x_i² - 10·cos(π·x_i)).

    Implementada exatamente como no enunciado (cos(π·x_i), e não cos(2π·x_i)).
    Mínimo global f = 0 em x = 0. Aceita um vetor (n,) ou uma população (N, n).
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    return 10.0 * n + np.sum(x ** 2 - 10.0 * np.cos(PI * x), axis=-1)
