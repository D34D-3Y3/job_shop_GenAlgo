from pathlib import Path


def parse_jssp(file_path: str | Path):
    path = Path(file_path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    num_jobs, num_machines = map(int, lines[0].split())
    jobs = []

    for line in lines[1 : 1 + num_jobs]:
        values = list(map(int, line.split()))
        operations = []
        for i in range(0, len(values), 2):
            machine_id = values[i]
            duration = values[i + 1]
            operations.append((machine_id, duration))
        jobs.append(operations)

    return num_jobs, num_machines, jobs


if __name__ == "__main__":
    n_jobs, n_machines, job_list = parse_jssp("data/ft06.txt")
    print(f"İş sayısı: {n_jobs}, Makine sayısı: {n_machines}")
    print("0. işin adımları (makine, süre):", job_list[0])