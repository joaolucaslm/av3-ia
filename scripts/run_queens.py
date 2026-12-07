"""Parte 2.1 - 8 rainhas com Têmpera Simulada.

1. Uma execução da Têmpera Simulada (primeiro resultado), com o histórico de f(x).
2. Execuções repetidas até encontrar as 92 soluções distintas, medindo o custo computacional.
   A busca completa é repetida ``--repeats`` vezes (sementes diferentes) para dar média e desvio.

Uso:  python -m scripts.run_queens [--quick] [--alpha 0.99] [--max-it 5000]
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from av3 import plots
from av3.common import make_rng, summarize, write_csv, write_markdown
from av3.queens_sa import (F_OPT, N_QUEENS, attacking_pairs, enumerate_solutions_bruteforce,
                           estimate_initial_temperature, find_all_solutions, simulated_annealing)

SEARCH_SPACE_ONE_PER_COLUMN = N_QUEENS ** N_QUEENS   # 16.777.216
SEARCH_SPACE_ANY = 4_426_165_368                     # C(64, 8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--T0", type=float, default=None, help="temperatura inicial (padrão: estimada)")
    ap.add_argument("--p0", type=float, default=0.8, help="prob. inicial de aceitar uma piora típica")
    ap.add_argument("--alpha", type=float, default=0.99, help="decaimento geométrico T <- α·T")
    ap.add_argument("--max-it", type=int, default=5000)
    ap.add_argument("--target", type=int, default=92)
    ap.add_argument("--repeats", type=int, default=10, help="repetições da busca pelas 92 soluções")
    ap.add_argument("--out", default=os.path.join("results", "queens"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    if args.quick:
        args.repeats = 2

    T0 = args.T0 if args.T0 is not None else estimate_initial_temperature(make_rng(args.seed), p0=args.p0)
    print("Problema das 8 rainhas: f(x) = 28 - h(x) -> MAXIMIZAÇÃO (ótimo f = 28, nenhum par em ataque)")
    print(f"Temperatura inicial T0 = {T0:.4f} (p0 = {args.p0}); decaimento geométrico α = {args.alpha}; "
          f"máx. {args.max_it} iterações")

    # 1) Primeiro resultado ------------------------------------------------------------------
    first = simulated_annealing(make_rng(args.seed), T0, args.alpha, args.max_it, record_history=True)
    print(f"\nPrimeira execução: x = {list(first.x_best)}  f = {first.f_best:.0f}  "
          f"h = {attacking_pairs(first.x_best)}  iterações = {first.iterations}  ({first.stop_reason})")
    plots.plot_queens_board(first.x_best, os.path.join(args.out, "board_first_solution.png"),
                            title=f"Primeira solução: x = [{' '.join(map(str, first.x_best))}], f = {first.f_best:.0f}")
    plots.plot_convergence({"f(x) corrente": np.array(first.history)},
                           os.path.join(args.out, "sa_first_run.png"),
                           title="Têmpera Simulada: f(x) ao longo das iterações (1ª execução)",
                           ylabel="f(x) = 28 - h(x)", hline=(F_OPT, "ótimo f = 28"))

    # 2) Busca das 92 soluções ------------------------------------------------------------------
    reference = enumerate_solutions_bruteforce()
    reports = []
    for rep in range(args.repeats):
        print(f"\nBusca pelas {args.target} soluções — repetição {rep + 1}/{args.repeats}")
        rep_seed = args.seed + 1_000_000 * (rep + 1)
        report = find_all_solutions(T0, args.alpha, args.max_it, seed=rep_seed, target=args.target,
                                    verbose=(rep == 0))
        valid = all(s in reference for s in report.solutions)
        print(f"  {len(report.solutions)} soluções distintas em {report.sa_runs} execuções da SA "
              f"({report.failed_runs} sem atingir f=28, {report.duplicate_runs} repetidas) | "
              f"{report.total_evaluations:,} avaliações de f | {report.elapsed_seconds:.2f}s | "
              f"todas válidas: {'sim' if valid else 'NÃO'}")
        reports.append(report)

    first_report = reports[0]
    write_csv(os.path.join(args.out, "solutions_92.csv"),
              [{"ordem": i + 1, "x": " ".join(map(str, s)), "h": attacking_pairs(s)}
               for i, s in enumerate(first_report.solutions)])
    plots.plot_unique_solutions(first_report.unique_curve, os.path.join(args.out, "unique_solutions_curve.png"),
                                target=args.target)

    rows = []
    for i, r in enumerate(reports):
        rows.append({
            "repeticao": i + 1, "execucoes_SA": r.sa_runs, "execucoes_sem_otimo": r.failed_runs,
            "execucoes_repetidas": r.duplicate_runs, "solucoes_distintas": len(r.solutions),
            "iteracoes_totais": r.total_iterations, "avaliacoes_f": r.total_evaluations,
            "avaliacoes_por_solucao": r.total_evaluations / max(1, len(r.solutions)),
            "tempo_s": r.elapsed_seconds,
            "fracao_de_8^8": r.total_evaluations / SEARCH_SPACE_ONE_PER_COLUMN,
        })
    summary = {"repeticao": "média ± dp"}
    for key in ["execucoes_SA", "execucoes_sem_otimo", "execucoes_repetidas", "iteracoes_totais",
                "avaliacoes_f", "avaliacoes_por_solucao", "tempo_s", "fracao_de_8^8"]:
        st = summarize([row[key] for row in rows])
        summary[key] = f"{st['mean']:.4g} ± {st['std']:.3g}"
    summary["solucoes_distintas"] = rows[0]["solucoes_distintas"]
    notes = (f"T0 = {T0:.4f}, α = {args.alpha}, máx. {args.max_it} iterações por execução. "
             f"Uma avaliação de f percorre os 28 pares de rainhas. Referência: busca exaustiva com uma rainha "
             f"por coluna exigiria {SEARCH_SPACE_ONE_PER_COLUMN:,} avaliações (8^8); sem essa restrição, "
             f"{SEARCH_SPACE_ANY:,} arranjos. As soluções encontradas foram conferidas contra a enumeração "
             f"exaustiva das permutações ({len(reference)} soluções).")
    write_csv(os.path.join(args.out, "cost_92.csv"), rows + [summary])
    write_markdown(os.path.join(args.out, "cost_92.md"), rows + [summary],
                   title="Custo computacional para encontrar as 92 soluções", notes=notes)
    print(f"\nResumo ({args.repeats} repetições): execuções da SA = {summary['execucoes_SA']}, "
          f"avaliações de f = {summary['avaliacoes_f']}, tempo = {summary['tempo_s']} s")
    print(f"Resultados em {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
