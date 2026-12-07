"""Gráficos (matplotlib, backend sem janela) usados por todos os scripts.

Convenções visuais:
* séries categóricas em ordem fixa de cores (validadas para daltonismo);
* superfícies/contornos com escala sequencial de um único tom (azul claro -> escuro);
* linhas finas, grade discreta, legenda sempre que houver 2 ou mais séries.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .common import ensure_dir  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # ordem fixa para linhas
GROUP_COLORS = ["#257de0", "#f2a600", "#00b894", "#ec4647"]    # 4 categorias (validado em todos os pares)
HIGHLIGHT = "#f47230"
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def _save(fig, path: str) -> str:
    ensure_dir(os.path.dirname(path) or ".")
    fig.savefig(path)
    plt.close(fig)
    return path


def _grid(ax):
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Parte 1
# ---------------------------------------------------------------------------
def _mesh(problem, n: int = 300):
    g1 = np.linspace(problem.lb[0], problem.ub[0], n)
    g2 = np.linspace(problem.lb[1], problem.ub[1], n)
    X1, X2 = np.meshgrid(g1, g2)
    return X1, X2, problem.func(X1, X2)


def plot_surface(problem, path: str) -> str:
    """Superfície 3D da função com curvas de nível projetadas (como no enunciado)."""
    X1, X2, F = _mesh(problem, 200)
    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X1, X2, F, cmap=SEQ_CMAP, linewidth=0, antialiased=True, alpha=0.95)
    offset = F.min() - 0.15 * (F.max() - F.min())
    ax.contour(X1, X2, F, levels=12, zdir="z", offset=offset, colors=INK_2, linewidths=0.5)
    ax.set_zlim(offset, F.max())
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("f(x1, x2)")
    ax.set_title(f"{problem.key}: {problem.name} ({'mínimo' if problem.sense == 'min' else 'máximo'})")
    return _save(fig, path)


def plot_final_solutions(problem, solutions: dict[str, np.ndarray], path: str) -> str:
    """Pequenos múltiplos: contorno da função + soluções finais das R rodadas de cada algoritmo."""
    X1, X2, F = _mesh(problem)
    f_ref, x_ref = problem.reference()
    k = len(solutions)
    fig, axes = plt.subplots(1, k, figsize=(3.4 * k, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, pts) in zip(axes, solutions.items()):
        ax.contourf(X1, X2, F, levels=25, cmap=SEQ_CMAP, alpha=0.85)
        ax.contour(X1, X2, F, levels=12, colors="white", linewidths=0.4, alpha=0.7)
        pts = np.asarray(pts)
        ax.scatter(pts[:, 0], pts[:, 1], s=26, color=HIGHLIGHT, edgecolor="white", linewidth=1.0,
                   zorder=3, label="solução final")
        ax.scatter([x_ref[0]], [x_ref[1]], s=110, marker="*", color=INK, edgecolor="white",
                   linewidth=1.0, zorder=4, label="ótimo de referência")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("x1")
        ax.set_xlim(problem.lb[0], problem.ub[0])
        ax.set_ylim(problem.lb[1], problem.ub[1])
    axes[0].set_ylabel("x2")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle(f"{problem.key}: soluções finais das rodadas", y=1.13, color=INK, fontsize=11)
    return _save(fig, path)


def plot_sweep(sweep_rows: list[dict], param: str, path: str, chosen: dict[str, float] | None = None,
               title: str = "", xlabel: str | None = None) -> str:
    """Taxa de acerto do ótimo em função do hiperparâmetro (um painel por problema)."""
    keys = sorted({r["problema"] for r in sweep_rows})
    cols = 3
    rows_n = int(np.ceil(len(keys) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.6 * cols, 2.8 * rows_n), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, key in zip(axes, keys):
        rows = [r for r in sweep_rows if r["problema"] == key]
        xs = [r[param] for r in rows]
        ys = [100 * r["taxa_acerto"] for r in rows]
        ax.plot(xs, ys, color=SERIES[0], linewidth=1.5, marker="o", markersize=4)
        ax.set_xscale("log")
        ax.set_ylim(-5, 105)
        ax.axhline(50, color=AXIS, linewidth=0.8, linestyle=":")
        ax.set_title(key, fontsize=9)
        ax.set_xlabel(xlabel or param)
        if chosen and chosen.get(key) is not None:
            ax.axvline(chosen[key], color=HIGHLIGHT, linewidth=1.2, linestyle="--")
            ax.annotate(f"escolhido = {chosen[key]:g}", xy=(chosen[key], 100), xytext=(4, -10),
                        textcoords="offset points", fontsize=7, color=INK_2)
        _grid(ax)
    for ax in axes[len(keys):]:
        ax.axis("off")
    for ax in axes[::cols]:
        ax.set_ylabel("rodadas no ótimo global (%)")
    fig.suptitle(title, color=INK, fontsize=11)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Curvas de convergência (genéricas)
# ---------------------------------------------------------------------------
def plot_convergence(curves: dict[str, np.ndarray], path: str, title: str, ylabel: str,
                     xlabel: str = "Iteração", logy: bool = False,
                     bands: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
                     x_values: dict[str, np.ndarray] | None = None,
                     hline: tuple[float, str] | None = None) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (label, y) in enumerate(curves.items()):
        color = SERIES[i % len(SERIES)]
        x = x_values[label] if x_values and label in x_values else np.arange(1, len(y) + 1)
        ax.plot(x, y, color=color, linewidth=1.6, label=label)
        if bands and label in bands:
            lo, hi = bands[label]
            ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
    if hline is not None:
        ax.axhline(hline[0], color=INK_2, linewidth=1, linestyle="--")
        ax.annotate(hline[1], xy=(1, hline[0]), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                    textcoords="offset points", ha="right", fontsize=7, color=INK_2)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if len(curves) > 1:
        ax.legend()
    _grid(ax)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Parte 2.1 - 8 rainhas
# ---------------------------------------------------------------------------
def plot_queens_board(x, path: str, title: str = "") -> str:
    """Tabuleiro: colunas 1..8 da esquerda para a direita, linhas 1..8 de baixo para cima."""
    n = len(x)
    fig, ax = plt.subplots(figsize=(4, 4))
    for c in range(n):
        for r in range(n):
            color = "#9c9c9c" if (c + r) % 2 == 0 else "#ffffff"
            ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=color, edgecolor=AXIS, linewidth=0.5))
    for col, row in enumerate(x):
        ax.text(col + 0.5, row - 0.5, "♛", ha="center", va="center", fontsize=22, color=INK)
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_xticks(np.arange(n) + 0.5, [str(i) for i in range(1, n + 1)])
    ax.set_yticks(np.arange(n) + 0.5, [str(i) for i in range(1, n + 1)])
    ax.set_aspect("equal")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title or "x = [" + " ".join(str(v) for v in x) + "]", fontsize=9)
    return _save(fig, path)


def plot_unique_solutions(unique_counts: list[int], path: str, target: int = 92) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(np.arange(1, len(unique_counts) + 1), unique_counts, color=SERIES[0], linewidth=1.6)
    ax.axhline(target, color=INK_2, linewidth=1, linestyle="--")
    ax.annotate(f"{target} soluções distintas", xy=(0, target), xycoords=("axes fraction", "data"),
                xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK_2)
    ax.set_xlabel("Execuções da Têmpera Simulada")
    ax.set_ylabel("Soluções distintas encontradas")
    ax.set_title("8 rainhas: soluções distintas acumuladas")
    _grid(ax)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Parte 2.2 - TSP 3D
# ---------------------------------------------------------------------------
def plot_route_3d(coords: np.ndarray, groups: np.ndarray, route: np.ndarray, path: str, title: str) -> str:
    """Rota 3D: origem (índice 0) fixa no início e no fim; pontos coloridos por região."""
    full = np.concatenate(([0], route, [0]))
    fig = plt.figure(figsize=(7, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(coords[full, 0], coords[full, 1], coords[full, 2], color=INK_2, linewidth=0.8, alpha=0.8)
    markers = ["o", "s", "^", "D"]
    for i, g in enumerate(sorted(set(groups[1:].tolist()))):
        m = groups == g
        ax.scatter(coords[m, 0], coords[m, 1], coords[m, 2], s=18, color=GROUP_COLORS[i % 4],
                   marker=markers[i % 4], edgecolor="white", linewidth=0.5, label=f"Região {int(g)}",
                   depthshade=False)
        c = coords[m].mean(axis=0)
        ax.text(c[0], c[1], c[2] + 12, f"Região {int(g)}", fontsize=7, color=INK)
    ax.scatter(*coords[0], s=80, color=INK, edgecolor="white", linewidth=1.0, label="Origem", depthshade=False)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(title)
    ax.legend(loc="upper left")
    return _save(fig, path)


def plot_histograms(data: dict[str, list[float]], path: str, title: str, xlabel: str, bins) -> str:
    """Pequenos múltiplos de histogramas (um painel por configuração)."""
    k = len(data)
    fig, axes = plt.subplots(1, k, figsize=(3.4 * k, 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, values) in zip(axes, data.items()):
        ax.hist(values, bins=bins, color=SERIES[0], edgecolor="white", linewidth=1.0)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel(xlabel)
        _grid(ax)
    axes[0].set_ylabel("execuções")
    fig.suptitle(title, color=INK, fontsize=11)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Parte 2.3 - tamanho da população
# ---------------------------------------------------------------------------
def plot_pop_size_tradeoff(sizes, f_mean, f_std, time_mean, chosen: int, path: str) -> str:
    """Dois painéis (sem eixo duplo): qualidade final e custo computacional por tamanho de população."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    ax1.errorbar(sizes, f_mean, yerr=f_std, color=SERIES[0], linewidth=1.6, marker="o", markersize=4,
                 capsize=3)
    ax1.set_xscale("log")
    ax1.set_xlabel("Tamanho da população N")
    ax1.set_ylabel("f final (média ± dp)")
    ax1.set_title("Qualidade da solução")
    ax2.plot(sizes, time_mean, color=SERIES[0], linewidth=1.6, marker="o", markersize=4)
    ax2.set_xscale("log")
    ax2.set_xlabel("Tamanho da população N")
    ax2.set_ylabel("tempo por execução (s)")
    ax2.set_title("Custo computacional")
    for ax in (ax1, ax2):
        ax.axvline(chosen, color=HIGHLIGHT, linewidth=1.2, linestyle="--")
        ax.annotate(f"N escolhido = {chosen}", xy=(chosen, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -12), textcoords="offset points", fontsize=7, color=INK_2)
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.minorticks_off()
        _grid(ax)
    fig.tight_layout()
    return _save(fig, path)
