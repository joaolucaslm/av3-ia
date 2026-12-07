"""Parte 2.3 - GA não canônico (SBX η=1 + mutação gaussiana) x Têmpera Simulada em
f(x) = 10n + Σ(x_i² - 10cos(πx_i)), n = 50.

1. Estudo do tamanho da população: N ∈ {10, 20, 50, 100, 200, 400} com G gerações fixas;
   escolhe o N de melhor equilíbrio entre custo computacional e resultado na convergência.
2. Comparação, com o MESMO número de avaliações da função, entre o GA (N escolhido) e a
   Têmpera Simulada (método de busca de baixo custo de memória).

Uso:  python -m scripts.run_comparison [--quick] [--runs 30]
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from av3 import plots
from av3.common import Timer, make_rng, summarize, write_csv, write_markdown
from av3.continuous_sa import simulated_annealing_continuous
from av3.functions import RASTRIGIN_PI_BOUNDS, rastrigin_pi
from av3.real_ga import RealGAConfig, run_real_ga

N_DIM = 50
LB, UB = RASTRIGIN_PI_BOUNDS


def aligned_stats(curves: list[np.ndarray], axes: list[np.ndarray]):
    """Mediana e faixa interquartil de curvas "melhor f x avaliações" (estendidas com o último valor)."""
    ref_axis = max(axes, key=len)
    M = np.array([np.concatenate([c, np.full(ref_axis.size - c.size, c[-1])]) for c in curves])
    return ref_axis, np.median(M, axis=0), np.percentile(M, 25, axis=0), np.percentile(M, 75, axis=0)


def choose_population(rows: list[dict]) -> int:
    """Equilíbrio custo x resultado: menor distância ao ponto ideal no plano normalizado
    (qualidade = log10 da mediana de f final; custo = tempo médio por execução)."""
    q = np.log10(np.array([r["f_mediana"] for r in rows]) + 1e-6)
    t = np.array([r["tempo_medio_s"] for r in rows])
    qn = (q - q.min()) / (np.ptp(q) or 1.0)
    tn = (t - t.min()) / (np.ptp(t) or 1.0)
    return int(rows[int(np.argmin(qn + tn))]["N"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sizes", type=int, nargs="*", default=[10, 20, 50, 100, 200, 400])
    ap.add_argument("--generations", type=int, default=1000)
    ap.add_argument("--size-runs", type=int, default=20, help="rodadas por N no estudo da população")
    ap.add_argument("--runs", type=int, default=30, help="rodadas na comparação GA x SA")
    ap.add_argument("--mutation-sigma", type=float, default=1.0)
    ap.add_argument("--sa-sigma", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join("results", "comparison"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    if args.quick:
        args.generations, args.size_runs, args.runs = 200, 3, 3

    ga_base = dict(max_generations=args.generations, tournament_k=3, crossover_rate=0.9, eta=1.0,
                   gene_crossover_prob=0.5, mutation_rate=1.0 / N_DIM, mutation_sigma=args.mutation_sigma,
                   elite_size=2, target=1e-6)
    print(f"f(x) = 10n + Σ(x_i² - 10cos(πx_i)), n = {N_DIM}, x_i ∈ [{LB}, {UB}] (domínio adotado), mínimo f = 0")
    print(f"GA: torneio k=3, SBX η=1 (pc=0.9), mutação gaussiana p_m=1/n, σ_m={args.mutation_sigma}, Ne=2, "
          f"{args.generations} gerações")

    # 1) Tamanho da população -------------------------------------------------------------------
    size_rows = []
    with Timer() as total:
        for N in args.sizes:
            res = [run_real_ga(rastrigin_pi, N_DIM, LB, UB, RealGAConfig(pop_size=N, **ga_base),
                               make_rng(args.seed + r)) for r in range(args.size_runs)]
            fs = summarize([r.best_f for r in res])
            row = {"N": N, "rodadas": len(res), "f_melhor": fs["min"], "f_media": fs["mean"], "f_dp": fs["std"],
                   "f_mediana": fs["median"], "avaliacoes_medias": float(np.mean([r.evaluations for r in res])),
                   "tempo_medio_s": float(np.mean([r.elapsed for r in res])),
                   "memoria_populacao_kB": max(r.memory_bytes for r in res) / 1024}
            size_rows.append(row)
            print(f"  N={N:4d}: f final = {fs['mean']:.4g} ± {fs['std']:.3g} (mediana {fs['median']:.4g}) | "
                  f"{row['avaliacoes_medias']:.0f} avaliações | {row['tempo_medio_s']:.3f}s por execução")
        N_star = choose_population(size_rows)
        print(f"N escolhido (equilíbrio custo x resultado) = {N_star}")

        # 2) GA x SA com o mesmo orçamento de avaliações -------------------------------------------
        budget = N_star * (args.generations + 1)
        print(f"\nComparação com orçamento de {budget} avaliações ({args.runs} rodadas cada)")
        methods = {
            f"GA (N={N_star})": lambda r: run_real_ga(rastrigin_pi, N_DIM, LB, UB,
                                                      RealGAConfig(pop_size=N_star, **ga_base), make_rng(args.seed + r)),
            f"SA (vizinhança por coordenada, σ={args.sa_sigma:g})": lambda r: simulated_annealing_continuous(
                rastrigin_pi, N_DIM, LB, UB, budget, make_rng(args.seed + r), sigma=args.sa_sigma,
                neighborhood="coordinate"),
            "SA (vizinhança completa, σ=0.1)": lambda r: simulated_annealing_continuous(
                rastrigin_pi, N_DIM, LB, UB, budget, make_rng(args.seed + r), sigma=0.1, neighborhood="full"),
        }
        cmp_rows, curves, bands, xs = [], {}, {}, {}
        for label, fn in methods.items():
            res = [fn(r) for r in range(args.runs)]
            fs = summarize([r.best_f for r in res])
            cmp_rows.append({"metodo": label, "rodadas": len(res), "f_melhor": fs["min"], "f_media": fs["mean"],
                             "f_dp": fs["std"], "f_mediana": fs["median"], "f_pior": fs["max"],
                             "avaliacoes_medias": float(np.mean([r.evaluations for r in res])),
                             "tempo_medio_s": float(np.mean([r.elapsed for r in res])),
                             "memoria_kB": max(r.memory_bytes for r in res) / 1024})
            axis, med, lo, hi = aligned_stats([r.history for r in res], [r.eval_axis for r in res])
            curves[label], bands[label], xs[label] = med, (lo, hi), axis
            print(f"  {label:<40} f = {fs['mean']:.4g} ± {fs['std']:.3g} (melhor {fs['min']:.4g}) | "
                  f"{cmp_rows[-1]['tempo_medio_s']:.2f}s | memória {cmp_rows[-1]['memoria_kB']:.1f} kB")

    os.makedirs(args.out, exist_ok=True)
    notes_size = (f"G = {args.generations} gerações fixas; {args.size_runs} rodadas por N. N escolhido = {N_star}: "
                  "menor distância ao ponto ideal no plano (log10 da mediana de f final, tempo médio), ambos "
                  "normalizados em [0, 1]. Domínio adotado x_i ∈ [-5.12, 5.12] (o enunciado não informa).")
    write_csv(os.path.join(args.out, "population_size.csv"), size_rows)
    write_markdown(os.path.join(args.out, "population_size.md"), size_rows,
                   title="GA não canônico — efeito do tamanho da população", notes=notes_size)
    notes_cmp = (f"Mesmo orçamento de {budget} avaliações de f para todos os métodos. Memória: GA = população de "
                 f"pais e filhos (N x n reais + custos); SA = solução corrente, candidato e melhor solução "
                 f"(3 vetores de n reais). SA com T0 estimada (aceita uma piora típica com prob. 0.8) e resfriamento "
                 f"geométrico até T0·1e-4 no fim do orçamento.")
    write_csv(os.path.join(args.out, "ga_vs_sa.csv"), cmp_rows)
    write_markdown(os.path.join(args.out, "ga_vs_sa.md"), cmp_rows, title="GA não canônico x Têmpera Simulada (n = 50)",
                   notes=notes_cmp)

    plots.plot_pop_size_tradeoff([r["N"] for r in size_rows], [r["f_media"] for r in size_rows],
                                 [r["f_dp"] for r in size_rows], [r["tempo_medio_s"] for r in size_rows], N_star,
                                 os.path.join(args.out, "population_size_tradeoff.png"))
    floor = 1e-6
    plots.plot_convergence({k: np.maximum(v, floor) for k, v in curves.items()},
                           os.path.join(args.out, "ga_vs_sa_convergence.png"),
                           title="Melhor f(x) já encontrado (mediana e faixa interquartil)",
                           ylabel="f(x) (escala log)", xlabel="Avaliações da função", logy=True,
                           bands={k: (np.maximum(lo, floor), np.maximum(hi, floor)) for k, (lo, hi) in bands.items()},
                           x_values=xs)
    print(f"\nResultados em {os.path.abspath(args.out)} (tempo total {total.elapsed:.1f}s)")


if __name__ == "__main__":
    main()
