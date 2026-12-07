"""Utilidades compartilhadas: sementes, restrição de caixa, moda, tabelas e cronômetro."""
from __future__ import annotations

import csv
import math
import os
import time
from collections import Counter
from typing import Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Aleatoriedade
# ---------------------------------------------------------------------------
def make_rng(seed: int | None) -> np.random.Generator:
    """Gerador pseudoaleatório. Cada rodada usa ``base_seed + i`` para ser reprodutível."""
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Restrição do tipo caixa
# ---------------------------------------------------------------------------
def clip_to_box(x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Teste de limite: componentes fora de [lb, ub] são trazidas para a borda do domínio."""
    return np.minimum(np.maximum(x, lb), ub)


def in_box(x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> bool:
    return bool(np.all(x >= lb) and np.all(x <= ub))


def is_better(a: float, b: float, sense: str) -> bool:
    """``a`` é estritamente melhor que ``b`` para um problema de minimização ('min') ou maximização ('max')."""
    return a < b if sense == "min" else a > b


# ---------------------------------------------------------------------------
# Estatística (moda calculada manualmente, sem bibliotecas de estatística)
# ---------------------------------------------------------------------------
def _round_key(value, decimals: int | None):
    if decimals is None:
        return value
    r = round(float(value), decimals)
    return 0.0 if r == 0 else r  # evita -0.0 e 0.0 como chaves distintas


def mode(values: Iterable, decimals: int | None = None) -> tuple[object, int]:
    """Moda (valor mais frequente) e sua frequência.

    Para valores contínuos, os valores são arredondados em ``decimals`` casas antes da contagem.
    Em caso de empate, vence o valor que apareceu primeiro.
    """
    keys = [_round_key(v, decimals) for v in values]
    if not keys:
        raise ValueError("lista vazia")
    value, count = Counter(keys).most_common(1)[0]
    return value, count


def mode_of_vectors(vectors: Iterable[Sequence[float]], decimals: int = 3) -> tuple[tuple, int]:
    """Moda de vetores (soluções x), arredondando cada componente."""
    keys = [tuple(_round_key(v, decimals) for v in vec) for vec in vectors]
    value, count = Counter(keys).most_common(1)[0]
    return value, count


def summarize(values: Sequence[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


# ---------------------------------------------------------------------------
# Saída de resultados
# ---------------------------------------------------------------------------
def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _fmt(value, float_fmt: str) -> str:
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return "-"
        return format(float(value), float_fmt)
    if isinstance(value, (tuple, list, np.ndarray)):
        return "(" + ", ".join(_fmt(v, float_fmt) for v in value) + ")"
    return str(value)


def write_csv(path: str, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    fieldnames = fieldnames or list(rows[0].keys())
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k, ""), ".6g") for k in fieldnames})


def markdown_table(rows: list[dict], fieldnames: list[str] | None = None, float_fmt: str = ".4g") -> str:
    if not rows:
        return ""
    fieldnames = fieldnames or list(rows[0].keys())
    lines = ["| " + " | ".join(fieldnames) + " |", "|" + "---|" * len(fieldnames)]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(k, ""), float_fmt) for k in fieldnames) + " |")
    return "\n".join(lines)


def write_markdown(path: str, rows: list[dict], fieldnames: list[str] | None = None,
                   title: str | None = None, notes: str | None = None, float_fmt: str = ".4g") -> None:
    ensure_dir(os.path.dirname(path) or ".")
    parts = []
    if title:
        parts.append(f"# {title}\n")
    parts.append(markdown_table(rows, fieldnames, float_fmt))
    if notes:
        parts.append("\n" + notes)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts) + "\n")


class Timer:
    """Cronômetro simples (``with Timer() as t: ...; t.elapsed``)."""

    def __enter__(self):
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
        return False
