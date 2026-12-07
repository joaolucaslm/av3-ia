"""Parte 2.2 - Caixeiro-viajante 3D (drone) com Algoritmo Genético.

1. Lê os pontos de CaixeiroGruposGA.csv (origem + 4 regiões).
2. Define o custo de referência do critério "limiar de custo" (calibração salva em JSON).
3. Executa R rodadas do GA para cada número de elites Ne (análise do elitismo) e uma variante
   com mutação de 1% por indivíduo.
4. Tabela com a moda das gerações de parada, o critério que encerrou cada rodada e os custos;
   gráficos de convergência e da melhor rota em 3D.

Uso:  python -m scripts.run_tsp [--quick] [--runs 30] [--elites 0 2 5]
"""
from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from collections import Counter

import numpy as np

from av3 import plots
from av3.common import Timer, make_rng, mode, summarize, write_csv, write_markdown
from av3.tsp_ga import (DEFAULT_CSV, DESIGN_NOTE, STOP_LABELS, GAConfig, load_or_calibrate, load_points,
                        route_cost, run_ga)

GEN_BIN = 250   # largura padrão da faixa de gerações (moda e histograma usam a mesma faixa)


def padded_mean(histories: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Média e faixa interquartil de curvas de tamanhos diferentes (cada uma estendida com seu último valor)."""
    L = max(h.size for h in histories)
    M = np.array([np.concatenate([h, np.full(L - h.size, h[-1])]) for h in histories])
    return M.mean(axis=0), np.percentile(M, 25, axis=0), np.percentile(M, 75, axis=0)


def gen_bin(g: int, width: int = GEN_BIN) -> str:
    a = (g // width) * width
    return f"[{a}, {a + width})"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--n-per-group", type=int, default=None,
                    help="Npontos por região (30 < N < 60; padrão: todos os 40 do CSV)")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pop-size", type=int, default=100)
    ap.add_argument("--max-gens", type=int, default=5000)
    ap.add_argument("--tournament-k", type=int, default=5)
    ap.add_argument("--crossover-rate", type=float, default=0.9)
    ap.add_argument("--mutation-rate", type=float, default=0.01)
    ap.add_argument("--mutation-mode", choices=["gene", "individual"], default="gene")
    ap.add_argument("--stagnation", type=int, default=150, help="critério (1): gerações sem melhoria")
    ap.add_argument("--conv-frac", type=float, default=0.90, help="critério (2): fração com o mesmo custo")
    ap.add_argument("--delta", type=float, default=0.10, help="critério (3): aceitável se <= (1+δ)·referência")
    ap.add_argument("--ref-cost", type=float, default=None, help="custo de referência (pula a calibração)")
    ap.add_argument("--calib-runs", type=int, default=5)
    ap.add_argument("--elites", type=int, nargs="*", default=[0, 2, 5], help="valores de Ne a comparar")
    ap.add_argument("--gen-bin", type=int, default=GEN_BIN, help="largura da faixa de gerações (moda/histograma)")
    ap.add_argument("--no-individual-variant", action="store_true",
                    help="não roda a variante com mutação de 1%% por indivíduo")
    ap.add_argument("--out", default=os.path.join("results", "tsp"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    if args.quick:
        args.runs, args.max_gens, args.calib_runs = 3, 500, 2

    data = load_points(args.csv, args.n_per_group, make_rng(args.seed))
    per_group = data.points_per_group()
    print(f"Pontos por região: {per_group} (30 < Npontos < 60) + origem {data.coords[0]} -> k = {data.n_points} genes")

    base = GAConfig(pop_size=args.pop_size, max_generations=args.max_gens, tournament_k=args.tournament_k,
                    crossover_rate=args.crossover_rate, mutation_rate=args.mutation_rate,
                    mutation_mode=args.mutation_mode, stagnation_gens=args.stagnation,
                    convergence_frac=args.conv_frac, threshold_delta=args.delta)

    # Custo de referência do critério (3) -----------------------------------------------------
    if args.ref_cost is not None:
        ref_cost, ref_info = args.ref_cost, {"reference_cost": args.ref_cost, "origem": "--ref-cost"}
    else:
        print(f"\nCalibrando o custo de referência ({args.calib_runs} execuções com todo o orçamento de "
              f"gerações, Ne = 5)...")
        ref_info = load_or_calibrate(os.path.join(args.out, "reference_cost.json"), data, args.seed + 999,
                                     base, runs=args.calib_runs)
        ref_cost = ref_info["reference_cost"]
    print(f"Custo de referência = {ref_cost:.2f} -> limiar aceitável = (1 + {args.delta:g}) x ref = "
          f"{(1 + args.delta) * ref_cost:.2f}")
    print(f"Critérios de parada ativos [{DESIGN_NOTE}]:\n"
          f"  (1) estagnação do melhor: {args.stagnation} gerações sem melhoria\n"
          f"  (2) convergência da população: >= {args.conv_frac:.0%} dos indivíduos com o mesmo custo\n"
          f"  (3) limiar de custo: melhor <= {(1 + args.delta) * ref_cost:.2f}\n"
          f"  garantia: máximo de {args.max_gens} gerações")

    # Configurações a comparar ----------------------------------------------------------------
    configs = [(f"Ne={ne}", GAConfig(**{**asdict(base), "elite_size": ne, "reference_cost": ref_cost}))
               for ne in args.elites]
    if not args.no_individual_variant:
        other = "individual" if args.mutation_mode == "gene" else "gene"
        ne_var = 2 if 2 in args.elites else (args.elites[0] if args.elites else 0)
        configs.append((f"Ne={ne_var}, mutação 1% por {'indivíduo' if other == 'individual' else 'gene'}",
                        GAConfig(**{**asdict(base), "elite_size": ne_var, "reference_cost": ref_cost,
                                    "mutation_mode": other})))

    run_rows, table_rows, results_by_cfg = [], [], {}
    best_overall = None
    with Timer() as total:
        for label, cfg in configs:
            print(f"\n=== {label}: {args.runs} rodadas (N = {cfg.pop_size}, torneio k = {cfg.tournament_k}, "
                  f"pc = {cfg.crossover_rate}, mutação {cfg.mutation_rate:.0%} por "
                  f"{'gene' if cfg.mutation_mode == 'gene' else 'indivíduo'})")
            results = []
            for r in range(args.runs):
                res = run_ga(data, cfg, make_rng(args.seed + r), verbose=True, tag=f" [{label} | rodada {r + 1}]")
                results.append(res)
                run_rows.append({"configuracao": label, "rodada": r + 1, "melhor_custo": res.best_cost,
                                 "geracao_parada": res.stop_generation, "geracao_melhor": res.best_generation,
                                 "criterio": res.stop_code, "motivo": res.stop_reason, "tempo_s": res.elapsed})
                if best_overall is None or res.best_cost < best_overall[1].best_cost:
                    best_overall = (label, res)
            results_by_cfg[label] = results

            costs = [r.best_cost for r in results]
            st = summarize(costs)
            stop_mode, stop_mode_n = mode([gen_bin(r.stop_generation, args.gen_bin) for r in results])
            best_mode, best_mode_n = mode([gen_bin(r.best_generation, args.gen_bin) for r in results])
            crit = Counter(c for r in results for c in r.stop_code.split("+"))
            row = {
                "configuracao": label, "rodadas": len(results),
                "melhor": st["min"], "media": st["mean"], "dp": st["std"], "mediana": st["median"],
                "moda_geracao_parada": stop_mode, "freq_moda_parada": stop_mode_n,
                "moda_geracao_do_melhor": best_mode, "freq_moda_melhor": best_mode_n,
                "geracao_parada_media": float(np.mean([r.stop_generation for r in results])),
                "rodadas_aceitaveis_limiar": sum(r.best_cost <= (1 + args.delta) * ref_cost for r in results),
            }
            for code, name in STOP_LABELS.items():
                row[f"parada_{code}"] = crit.get(code, 0)
            row["tempo_medio_s"] = float(np.mean([r.elapsed for r in results]))
            table_rows.append(row)
            print(f"  -> custo médio {st['mean']:.1f} ± {st['std']:.1f} (melhor {st['min']:.1f}); moda da geração "
                  f"de parada {stop_mode} ({stop_mode_n}/{len(results)}); critérios: "
                  + ", ".join(f"{STOP_LABELS[c]}={n}" for c, n in crit.items()))

    # Saídas ------------------------------------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "runs.csv"), run_rows)
    notes = (
        "DECISÃO DE PROJETO — critério de parada 'ótimo aceitável' (slide 31/61): como não foi possível consultar "
        "a regra exata do slide, foram implementadas as três interpretações possíveis e o GA encerra quando "
        "QUALQUER uma for satisfeita, com o máximo de gerações como garantia: (1) estagnação do melhor "
        f"({args.stagnation} gerações sem melhoria); (2) convergência da população (>= {args.conv_frac:.0%} dos "
        f"indivíduos com o mesmo custo); (3) limiar de custo (melhor <= (1 + {args.delta:g}) x referência = "
        f"{(1 + args.delta) * ref_cost:.2f}); garantia: {args.max_gens} gerações. As colunas parada_* contam "
        f"quantas rodadas foram encerradas por cada critério (uma rodada pode satisfazer mais de um na mesma "
        f"geração). A moda das gerações usa faixas de {args.gen_bin} gerações. Npontos por região = "
        f"{sorted(set(per_group.values()))}; k = {data.n_points} genes; N = {args.pop_size}; torneio k = "
        f"{args.tournament_k}; pc = {args.crossover_rate}; mutação por troca com probabilidade "
        f"{args.mutation_rate:.0%}.")
    cols = list(table_rows[0].keys())
    write_csv(os.path.join(args.out, "summary.csv"), table_rows, cols)
    write_markdown(os.path.join(args.out, "summary.md"), table_rows, cols,
                   title="TSP 3D com GA — análise do elitismo e das gerações até uma solução aceitável",
                   notes=notes, float_fmt=".2f")

    ne_labels = [lbl for lbl, _ in configs if lbl.startswith("Ne=") and "," not in lbl]
    thr = ((1 + args.delta) * ref_cost, "limiar aceitável")
    curves, bands, pop_curves = {}, {}, {}
    for lbl in ne_labels:
        mean, lo, hi = padded_mean([r.best_history for r in results_by_cfg[lbl]])
        curves[lbl], bands[lbl] = mean, (lo, hi)
        pop_curves[lbl] = padded_mean([r.pop_best_history for r in results_by_cfg[lbl]])[0]
    plots.plot_convergence(curves, os.path.join(args.out, "convergence_elitism.png"),
                           title="Melhor custo já encontrado (média e faixa interquartil das rodadas)",
                           ylabel="Ψ(x) — distância total", xlabel="Geração", bands=bands, hline=thr)
    plots.plot_convergence(pop_curves, os.path.join(args.out, "convergence_population_best.png"),
                           title="Melhor custo da população corrente (média das rodadas)",
                           ylabel="Ψ(x) — distância total", xlabel="Geração", hline=thr)
    variant = [lbl for lbl, _ in configs if "," in lbl]
    if variant and ne_labels:
        ref_lbl = f"Ne={configs[-1][1].elite_size}"
        if ref_lbl in results_by_cfg:
            mut_curves = {f"{ref_lbl}, mutação 1% por {'gene' if base.mutation_mode == 'gene' else 'indivíduo'}":
                          padded_mean([r.best_history for r in results_by_cfg[ref_lbl]])[0],
                          variant[0]: padded_mean([r.best_history for r in results_by_cfg[variant[0]]])[0]}
            plots.plot_convergence(mut_curves, os.path.join(args.out, "convergence_mutation_mode.png"),
                                   title="Efeito da interpretação da mutação de 1%",
                                   ylabel="Ψ(x) — distância total", xlabel="Geração", hline=thr)
    max_g = max(r.stop_generation for res in results_by_cfg.values() for r in res)
    bins = np.arange(0, max_g + 2 * args.gen_bin, args.gen_bin)
    plots.plot_histograms({lbl: [r.stop_generation for r in res] for lbl, res in results_by_cfg.items()},
                          os.path.join(args.out, "stop_generations_hist.png"),
                          title="Geração em que cada rodada atingiu um critério de parada",
                          xlabel="geração de parada", bins=bins)

    label, best = best_overall
    assert abs(route_cost(best.best_route, data.dist) - best.best_cost) < 1e-6
    plots.plot_route_3d(data.coords, data.groups, best.best_route, os.path.join(args.out, "best_route_3d.png"),
                        title=f"Melhor rota encontrada ({label}): Ψ = {best.best_cost:.1f}")
    full_route = np.concatenate(([0], best.best_route, [0]))
    write_csv(os.path.join(args.out, "best_route.csv"),
              [{"ordem": i, "x": data.coords[j, 0], "y": data.coords[j, 1], "z": data.coords[j, 2],
                "regiao": int(data.groups[j])} for i, j in enumerate(full_route)])
    print(f"\nMelhor rota: {best.best_cost:.2f} ({label}). Resultados em {os.path.abspath(args.out)} "
          f"(tempo total {total.elapsed:.1f}s)")


if __name__ == "__main__":
    main()
