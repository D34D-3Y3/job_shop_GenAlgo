from pathlib import Path
import random
import time
import matplotlib.pyplot as plt
from src.ga_engine import GeneticAlgorithmJSSP
from src.simulator import evaluate_chromosome


def plot_convergence(history_best: list[float | int], history_avg: list[float], save_path: str | Path = "results/convergence.png"):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    generations = list(range(1, len(history_best) + 1))

    plt.figure(figsize=(8, 4.5))
    plt.plot(generations, history_best, label="En İyi Makespan", linewidth=2)
    plt.plot(generations, history_avg, label="Popülasyon Ortalaması", linestyle="--", alpha=0.8)
    plt.title("Genetik Algoritma Yakınsama Grafiği")
    plt.xlabel("Nesil (Generation)")
    plt.ylabel("Makespan (Toplam Süre)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_gantt(schedule: list[dict], num_machines: int, makespan: int, save_path: str | Path = "results/gantt_chart.png"):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    cmap = plt.get_cmap("tab20")

    for item in schedule:
        m_id = item["machine_id"]
        j_id = item["job_id"]
        start = item["start"]
        dur = item["duration"]
        color = cmap(j_id % 20)

        ax.barh(
            y=m_id,
            width=dur,
            left=start,
            height=0.6,
            color=color,
            edgecolor="black",
            linewidth=0.7,
        )
        ax.text(
            x=start + dur / 2,
            y=m_id,
            s=f"J{j_id}",
            va="center",
            ha="center",
            color="white",
            fontsize=8,
            fontweight="bold",
        )

    ax.set_yticks(range(num_machines))
    ax.set_yticklabels([f"Makine {m}" for m in range(num_machines)])
    ax.set_xlabel("Zaman")
    ax.set_ylabel("Makineler")
    ax.set_title(f"İş Akışı Zamanlama Gantt Şeması (Makespan = {makespan})")
    ax.set_xlim(0, makespan + 2)
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def run_random_search(jobs: list[list[tuple[int, int]]], num_machines: int, samples: int, seed: int = 42):
    rng = random.Random(seed)
    base = [j for j in range(len(jobs)) for _ in range(num_machines)]
    best_ms = float("inf")
    for _ in range(samples):
        chrom = base[:]
        rng.shuffle(chrom)
        ms, _ = evaluate_chromosome(chrom, jobs, num_machines)
        if ms < best_ms:
            best_ms = ms
    return best_ms


if __name__ == "__main__":
    from src.parser import parse_jssp

    n_jobs, n_machines, job_list = parse_jssp("data/ft06.txt")
    pop_size = 100
    generations = 200

    t0 = time.perf_counter()
    ga = GeneticAlgorithmJSSP(
        job_list,
        n_machines,
        pop_size=pop_size,
        generations=generations,
        crossover_rate=0.85,
        mutation_rate=0.15,
        seed=42,
    )
    res = ga.run()
    ga_time = time.perf_counter() - t0

    rs_best = run_random_search(job_list, n_machines, samples=pop_size * generations, seed=42)

    plot_convergence(res["history_best"], res["history_avg"])
    plot_gantt(res["best_schedule"], n_machines, res["best_makespan"])

    print(f"GA En İyi Makespan: {res['best_makespan']} (Süre: {ga_time:.3f} sn)")
    print(f"Random Search ({pop_size * generations} aday) En İyi Makespan: {rs_best}")
    print("Grafikler 'results/convergence.png' ve 'results/gantt_chart.png' olarak kaydedildi.")