from src.parser import parse_jssp


def evaluate_chromosome(chromosome: list[int], jobs: list[list[tuple[int, int]]], num_machines: int):
    num_jobs = len(jobs)
    op_counter = [0] * num_jobs          # Her iş için sıradaki operasyon indeksi
    job_ready = [0] * num_jobs           # İşin önceki operasyonunun bittiği an
    machine_ready = [0] * num_machines   # Makinenin son boşaldığı an
    schedule = []                        # Gantt şeması için kayıt listesi

    for job_id in chromosome:
        op_idx = op_counter[job_id]
        machine_id, duration = jobs[job_id][op_idx]

        start_time = max(job_ready[job_id], machine_ready[machine_id])
        end_time = start_time + duration

        op_counter[job_id] += 1
        job_ready[job_id] = end_time
        machine_ready[machine_id] = end_time

        schedule.append({
            "job_id": job_id,
            "op_idx": op_idx,
            "machine_id": machine_id,
            "start": start_time,
            "end": end_time,
            "duration": duration,
        })

    makespan = max(machine_ready) if machine_ready else 0
    return makespan, schedule


if __name__ == "__main__":
    import random

    n_jobs, n_machines, job_list = parse_jssp("data/ft06.txt")

    # Geçerli bir kromozom: her iş numarası (0..n_jobs-1) tam n_machines kez geçer
    sample_chrom = [j for j in range(n_jobs) for _ in range(n_machines)]
    random.Random(42).shuffle(sample_chrom)

    ms, _ = evaluate_chromosome(sample_chrom, job_list, n_machines)
    print("Rastgele kromozom makespan değeri:", ms)