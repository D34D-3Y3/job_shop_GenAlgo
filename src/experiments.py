from pathlib import Path
import time
import statistics
from src.parser import parse_jssp
from src.ga_engine import GeneticAlgorithmJSSP
from src.visualizer import run_random_search

KNOWN_OPTIMA = {
    "ft06.txt": 55,
    "ft10.txt": 930,
    "la01.txt": 666,
}


def compute_gap_pct(found_value: float, optimum_value: float) -> float:
    return ((found_value - optimum_value) / optimum_value) * 100.0


def run_multi_seed_benchmark(
    data_path: Path,
    seeds: list[int],
    pop_size: int = 100,
    generations: int = 200,
    crossover_rate: float = 0.85,
    mutation_rate: float = 0.15,
    include_random_search: bool = True,
) -> dict:
    n_jobs, n_machines, jobs = parse_jssp(data_path)
    optimum = KNOWN_OPTIMA.get(data_path.name)

    ga_makespans: list[int] = []
    rs_makespans: list[int] = []
    elapsed_times: list[float] = []

    for s in seeds:
        t0 = time.perf_counter()
        ga = GeneticAlgorithmJSSP(
            jobs=jobs,
            num_machines=n_machines,
            pop_size=pop_size,
            generations=generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            seed=int(s),
        )
        res = ga.run()
        elapsed_times.append(time.perf_counter() - t0)
        ga_makespans.append(res["best_makespan"])

        if include_random_search:
            rs_best = run_random_search(
                jobs, n_machines, samples=pop_size * generations, seed=int(s)
            )
            rs_makespans.append(rs_best)

    summary = {
        "dataset": data_path.name,
        "shape": f"{n_jobs}x{n_machines}",
        "optimum": optimum,
        "runs": len(seeds),
        "ga_best": min(ga_makespans),
        "ga_mean": statistics.mean(ga_makespans),
        "ga_std": statistics.stdev(ga_makespans) if len(ga_makespans) > 1 else 0.0,
        "ga_worst": max(ga_makespans),
        "avg_time_sec": statistics.mean(elapsed_times),
    }

    if optimum is not None:
        summary["best_gap_pct"] = compute_gap_pct(summary["ga_best"], optimum)
        summary["mean_gap_pct"] = compute_gap_pct(summary["ga_mean"], optimum)

    if include_random_search and rs_makespans:
        summary["rs_best"] = min(rs_makespans)
        summary["rs_mean"] = statistics.mean(rs_makespans)

    return summary


def run_parameter_sensitivity(
    data_path: Path,
    configs: list[dict],
    seeds: list[int] = (42, 100, 2026),
) -> list[dict]:
    rows = []
    for cfg in configs:
        s = run_multi_seed_benchmark(
            data_path=data_path,
            seeds=list(seeds),
            pop_size=cfg.get("pop_size", 100),
            generations=cfg.get("generations", 200),
            crossover_rate=cfg.get("crossover_rate", 0.85),
            mutation_rate=cfg.get("mutation_rate", 0.15),
            include_random_search=False,
        )
        rows.append(
            {
                "Label": cfg.get("label", f"pop={cfg.get('pop_size')}, mut={cfg.get('mutation_rate')}"),
                "Pop": cfg.get("pop_size", 100),
                "Gen": cfg.get("generations", 200),
                "CX": cfg.get("crossover_rate", 0.85),
                "MUT": cfg.get("mutation_rate", 0.15),
                "Best": s["ga_best"],
                "Mean": round(s["ga_mean"], 2),
                "Std": round(s["ga_std"], 2),
                "Gap_Best_%": round(s["best_gap_pct"], 2) if "best_gap_pct" in s else None,
                "Avg_Sec": round(s["avg_time_sec"], 3),
            }
        )
    return rows
