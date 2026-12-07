"""Parte 1 - Hill Climbing, LRS e GRS nas seis funções contínuas.

Para cada problema:
1. varredura do hiperparâmetro (ε do HC e σ da LRS) para achar o MENOR valor
   cuja moda da função de avaliação coincide com o ótimo;
2. R = 100 rodadas de cada algoritmo, guardando a solução de cada rodada;
3. tabela com a moda das soluções e figuras.

Uso:  python -m scripts.run_part1 [--quick] [--runs 100] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from av3 import plots
from av3.common import (Timer, make_rng, mode, mode_of_vectors, summarize, write_csv, write_markdown)
from av3.continuous_search import (MAX_IT, PATIENCE, global_random_search, hill_climbing,
                                   local_random_search)
from av3.functions import PROBLEMS

EPSILONS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0]
SIGMAS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99]
DEFAULT_EPSILON = 0.1
DECIMALS = 2      # casas decimais usadas no cálculo da moda (variáveis contínuas precisam ser discretizadas)
RHO = 0.1         # uma rodada "acerta" se max_j |x_j - x*_j| <= RHO (terminou na região do ótimo global)
MAJORITY = 0.5    # o valor "encontra o ótimo" se o resultado mais frequente (>= 50% das rodadas) é o ótimo global
# Observação: um critério baseado só em |moda(f) - f*| seria injusto em funções com mínimo "pontudo"
# (ex.: Ackley, em que f < 0.01 exige |x| < 0.0035): o algoritmo chega ao ótimo global, mas a precisão
# final é limitada pelo tamanho do passo (ε/σ). Por isso a decisão é feita pela distância a x*.


def run_many(algo, problem, runs: int, seed: int, **kwargs):
    return [algo(problem, rng=make_rng(seed + i), **kwargs) for i in range(runs)]


def evaluate(results, problem) -> dict:
    f_ref, x_ref = problem.reference()
    fs = [r.f_best for r in results]
    f_mode, f_mode_count = mode(fs, DECIMALS)
    x_mode, x_mode_count = mode_of_vectors([r.x_best for r in results], DECIMALS)
    stats = summarize(fs)
    best = stats["min"] if problem.sense == "min" else stats["max"]
    hit_rate = float(np.mean([np.max(np.abs(r.x_best - x_ref)) <= RHO for r in results]))
    return {
        "moda_f": f_mode,
        "freq_moda_f": f_mode_count,
        "moda_x": x_mode,
        "freq_moda_x": x_mode_count,
        "f_ref": round(f_ref, 5),
        "x_ref": tuple(np.round(x_ref, 4)),
        "otimo_global_mais_frequente": "sim" if hit_rate >= MAJORITY else "não",
        "taxa_acerto": hit_rate,
        "media_f": stats["mean"],
        "dp_f": stats["std"],
        "melhor_f": best,
        "iteracoes_medias": float(np.mean([r.iterations for r in results])),
        "avaliacoes_medias": float(np.mean([r.evaluations for r in results])),
    }


def sweep(problem, algo, param: str, values, runs: int, seed: int, common_kw: dict):
    """Varre o hiperparâmetro em ordem crescente e escolhe o menor valor que encontra o ótimo."""
    rows, chosen = [], None
    for v in values:
        res = run_many(algo, problem, runs, seed, **{param: v}, **common_kw)
        ev = evaluate(res, problem)
        rows.append({"problema": problem.key, param: v, **ev})
        if chosen is None and ev["otimo_global_mais_frequente"] == "sim":
            chosen = v
    note = f"menor valor em que o ótimo global é o resultado mais frequente (>= {MAJORITY:.0%} das rodadas)"
    if chosen is None:
        # Nenhum valor da grade atingiu o critério: usa o de maior taxa de acerto
        # (desempate: melhor f médio e, depois, menor valor do hiperparâmetro).
        sign = 1 if problem.sense == "max" else -1
        best = max(rows, key=lambda r: (r["taxa_acerto"], sign * r["media_f"], -r[param]))
        chosen = best[param]
        note = ("nenhum valor da grade fez do ótimo global o resultado mais frequente; "
                "escolhido o de maior taxa de acerto")
    return rows, chosen, note


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=100, help="rodadas R por algoritmo (padrão 100)")
    ap.add_argument("--sweep-runs", type=int, default=100, help="rodadas por valor na varredura")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-it", type=int, default=MAX_IT)
    ap.add_argument("--patience", type=int, default=PATIENCE, help="t: iterações sem melhoria para parar")
    ap.add_argument("--max-neighbors", type=int, default=10, help="vizinhos testados por iteração no HC")
    ap.add_argument("--problems", nargs="*", default=list(PROBLEMS))
    ap.add_argument("--out", default=os.path.join("results", "part1"))
    ap.add_argument("--quick", action="store_true", help="execução rápida (poucas rodadas) para teste")
    args = ap.parse_args(argv)
    if args.quick:
        args.runs, args.sweep_runs = 10, 10

    common_kw = {"max_it": args.max_it, "patience": args.patience}
    hc_kw = {**common_kw, "max_neighbors": args.max_neighbors}
    sweep_hc_rows, sweep_lrs_rows, table_rows = [], [], []
    chosen_all = {}

    with Timer() as total:
        for key in args.problems:
            p = PROBLEMS[key]
            f_ref, x_ref = p.reference()
            print(f"\n=== {key}: {p.name} ({'min' if p.sense == 'min' else 'max'}) — "
                  f"referência f={f_ref:.5f} em x={np.round(x_ref, 4)} [{p.ref_source}]")

            hc_rows, eps_star, eps_note = sweep(p, hill_climbing, "epsilon", EPSILONS, args.sweep_runs,
                                                args.seed, hc_kw)
            lrs_rows, sig_star, sig_note = sweep(p, local_random_search, "sigma", SIGMAS, args.sweep_runs,
                                                 args.seed, common_kw)
            sweep_hc_rows += hc_rows
            sweep_lrs_rows += lrs_rows
            chosen_all[key] = {"epsilon_hc": eps_star, "criterio_hc": eps_note,
                               "sigma_lrs": sig_star, "criterio_lrs": sig_note}
            print(f"  HC : ε* = {eps_star:g} ({eps_note})")
            print(f"  LRS: σ* = {sig_star:g} ({sig_note})")

            configs = [(f"HC (ε={DEFAULT_EPSILON:g})", hill_climbing, {"epsilon": DEFAULT_EPSILON, **hc_kw},
                        f"ε={DEFAULT_EPSILON:g}")]
            if eps_star != DEFAULT_EPSILON:
                configs.append((f"HC (ε*={eps_star:g})", hill_climbing, {"epsilon": eps_star, **hc_kw},
                                f"ε={eps_star:g}"))
            configs += [
                (f"LRS (σ*={sig_star:g})", local_random_search, {"sigma": sig_star, **common_kw},
                 f"σ={sig_star:g}"),
                ("GRS", global_random_search, common_kw, "sem σ (não se aplica)"),
            ]

            solutions, histories, run_rows = {}, {}, []
            for label, algo, kw, hp in configs:
                res = run_many(algo, p, args.runs, args.seed + 10_000, **kw)
                ev = evaluate(res, p)
                table_rows.append({"problema": key, "sentido": p.sense, "algoritmo": label,
                                   "hiperparametro": hp, **ev})
                solutions[label] = np.array([r.x_best for r in res])
                histories[label] = res[0].history
                for i, r in enumerate(res):
                    run_rows.append({"algoritmo": label, "rodada": i + 1, "x1": r.x_best[0], "x2": r.x_best[1],
                                     "f": r.f_best, "iteracoes": r.iterations, "avaliacoes": r.evaluations,
                                     "parada": r.stop_reason})
                print(f"  {label:<18} moda f = {ev['moda_f']:<10g} (freq {ev['freq_moda_f']:>3}/{args.runs})"
                      f"  moda x = {ev['moda_x']}  acerto = {100 * ev['taxa_acerto']:.0f}%")

            write_csv(os.path.join(args.out, f"runs_{key}.csv"), run_rows)
            plots.plot_surface(p, os.path.join(args.out, f"surface_{key}.png"))
            plots.plot_final_solutions(p, solutions, os.path.join(args.out, f"solutions_{key}.png"))
            plots.plot_convergence(histories, os.path.join(args.out, f"convergence_{key}.png"),
                                   title=f"{key}: convergência (rodada 1)",
                                   ylabel="f(x_best)", xlabel="Iteração")

    cols_table = ["problema", "sentido", "algoritmo", "hiperparametro", "moda_f", "freq_moda_f", "moda_x",
                  "freq_moda_x", "f_ref", "x_ref", "otimo_global_mais_frequente", "taxa_acerto", "media_f",
                  "dp_f", "melhor_f", "iteracoes_medias", "avaliacoes_medias"]
    notes = (f"Moda calculada com f(x) e x arredondados em {DECIMALS} casas. 'Acerto' de uma rodada: "
             f"max_j |x_j - x*_j| <= {RHO} (terminou na região do ótimo global). 'otimo_global_mais_frequente' "
             f"= sim quando >= {MAJORITY:.0%} das rodadas acertam. R = {args.runs} rodadas, máx. {args.max_it} "
             f"iterações, parada antecipada após t = {args.patience} iterações sem melhoria; HC com até "
             f"{args.max_neighbors} vizinhos por iteração. O GRS não possui σ (o candidato é sorteado "
             f"uniformemente em todo o domínio).")
    write_csv(os.path.join(args.out, "mode_table.csv"), table_rows, cols_table)
    write_markdown(os.path.join(args.out, "mode_table.md"), table_rows, cols_table,
                   title="Parte 1 — moda das soluções por algoritmo", notes=notes)

    cols_sweep = ["problema", "{p}", "moda_f", "freq_moda_f", "moda_x", "f_ref", "otimo_global_mais_frequente",
                  "taxa_acerto", "media_f", "dp_f", "iteracoes_medias", "avaliacoes_medias"]
    for name, rows, param, sym in [("sweep_hc", sweep_hc_rows, "epsilon", "ε"),
                                   ("sweep_lrs", sweep_lrs_rows, "sigma", "σ")]:
        cols = [c.replace("{p}", param) for c in cols_sweep]
        write_csv(os.path.join(args.out, f"{name}.csv"), rows, cols)
        write_markdown(os.path.join(args.out, f"{name}.md"), rows, cols,
                       title=f"Varredura de {sym} ({'HC' if param == 'epsilon' else 'LRS'})", notes=notes)
        chosen = {k: v["epsilon_hc" if param == "epsilon" else "sigma_lrs"] for k, v in chosen_all.items()}
        plots.plot_sweep(rows, param, os.path.join(args.out, f"{name}.png"), chosen,
                         title=f"{'HC' if param == 'epsilon' else 'LRS'}: rodadas no ótimo global por valor de {sym}",
                         xlabel=sym)
    with open(os.path.join(args.out, "chosen_hyperparameters.json"), "w", encoding="utf-8") as fh:
        json.dump(chosen_all, fh, ensure_ascii=False, indent=2)

    print(f"\nResultados em {os.path.abspath(args.out)}  (tempo total {total.elapsed:.1f}s)")


if __name__ == "__main__":
    main()
