import random
from src.simulator import evaluate_chromosome


class GeneticAlgorithmJSSP:
    def __init__(
        self,
        jobs: list[list[tuple[int, int]]],
        num_machines: int,
        pop_size: int = 80,
        generations: int = 150,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.15,
        tournament_size: int = 3,
        elitism_count: int = 2,
        seed: int | None = 42,
    ):
        self.jobs = jobs
        self.num_jobs = len(jobs)
        self.num_machines = num_machines
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elitism_count = min(elitism_count, pop_size)
        self.rng = random.Random(seed)

    def _create_chromosome(self) -> list[int]:
        chrom = [j for j in range(self.num_jobs) for _ in range(self.num_machines)]
        self.rng.shuffle(chrom)
        return chrom

    def _tournament_selection(self, evaluated_pop: list[tuple[int, list[int], list[dict]]]) -> list[int]:
        candidates = self.rng.sample(evaluated_pop, k=min(self.tournament_size, len(evaluated_pop)))
        best = min(candidates, key=lambda item: item[0])
        return best[1][:]

    def _pox_crossover(self, parent1: list[int], parent2: list[int]) -> tuple[list[int], list[int]]:
        """Precedence Operation Crossover: seçili işlerin konumlarını korur, diğerlerini sırayla aktarır."""
        if self.rng.random() > self.crossover_rate or self.num_jobs < 2:
            return parent1[:], parent2[:]

        k = self.rng.randint(1, self.num_jobs - 1)
        job_set1 = set(self.rng.sample(range(self.num_jobs), k=k))
        job_set2 = set(range(self.num_jobs)) - job_set1

        def build_child(primary: list[int], secondary: list[int], keep_set: set[int]) -> list[int]:
            child = [gene if gene in keep_set else None for gene in primary]
            sec_iter = (gene for gene in secondary if gene not in keep_set)
            for idx in range(len(child)):
                if child[idx] is None:
                    child[idx] = next(sec_iter)
            return child

        child1 = build_child(parent1, parent2, job_set1)
        child2 = build_child(parent2, parent1, job_set2)
        return child1, child2

    def _swap_mutation(self, chrom: list[int]) -> list[int]:
        mutated = chrom[:]
        if len(mutated) >= 2 and self.rng.random() < self.mutation_rate:
            i, j = self.rng.sample(range(len(mutated)), 2)
            mutated[i], mutated[j] = mutated[j], mutated[i]
        return mutated

    def run(self):
        population = [self._create_chromosome() for _ in range(self.pop_size)]
        history_best = []
        history_avg = []

        best_makespan = float("inf")
        best_chromosome = None
        best_schedule = None

        for _ in range(self.generations):
            evaluated = []
            for chrom in population:
                ms, sched = evaluate_chromosome(chrom, self.jobs, self.num_machines)
                evaluated.append((ms, chrom, sched))

            evaluated.sort(key=lambda item: item[0])
            gen_best_ms, gen_best_chrom, gen_best_sched = evaluated[0]

            if gen_best_ms < best_makespan:
                best_makespan = gen_best_ms
                best_chromosome = gen_best_chrom[:]
                best_schedule = gen_best_sched

            avg_ms = sum(item[0] for item in evaluated) / len(evaluated)
            history_best.append(best_makespan)
            history_avg.append(avg_ms)

            next_population = [item[1][:] for item in evaluated[: self.elitism_count]]

            while len(next_population) < self.pop_size:
                p1 = self._tournament_selection(evaluated)
                p2 = self._tournament_selection(evaluated)
                c1, c2 = self._pox_crossover(p1, p2)
                next_population.append(self._swap_mutation(c1))
                if len(next_population) < self.pop_size:
                    next_population.append(self._swap_mutation(c2))

            population = next_population

        return {
            "best_makespan": best_makespan,
            "best_chromosome": best_chromosome,
            "best_schedule": best_schedule,
            "history_best": history_best,
            "history_avg": history_avg,
        }


if __name__ == "__main__":
    from src.parser import parse_jssp

    n_jobs, n_machines, job_list = parse_jssp("data/ft06.txt")
    ga = GeneticAlgorithmJSSP(job_list, n_machines, pop_size=100, generations=200, seed=42)
    result = ga.run()
    print("En iyi makespan:", result["best_makespan"])
    print("İlk nesil ortalaması -> Son nesil ortalaması:",
          round(result["history_avg"][0], 2), "->", round(result["history_avg"][-1], 2))