from pathlib import Path
import time
import streamlit as st
from src.parser import parse_jssp
from src.ga_engine import GeneticAlgorithmJSSP
from src.visualizer import plot_convergence, plot_gantt, run_random_search
from src.experiments import (
    KNOWN_OPTIMA,
    compute_gap_pct,
    run_multi_seed_benchmark,
    run_parameter_sensitivity,
)

st.set_page_config(page_title="JSSP - Genetik Algoritma", layout="wide")

st.title("İş Akışı Zamanlama Optimizasyonu (Job Shop Scheduling)")
st.caption("Genetik algoritma operatörleri (POX Crossover, Swap Mutation, Tournament Selection) sıfırdan kodlanmıştır.")

data_dir = Path("data")
txt_files = sorted(p.name for p in data_dir.glob("*.txt"))

with st.sidebar:
    st.header("Parametreler")
    if not txt_files:
        st.error("`data/` klasöründe `.txt` veri seti bulunamadı.")
        st.stop()

    selected_file = st.selectbox("Veri Seti", txt_files)
    pop_size = st.slider("Popülasyon Boyutu", min_value=20, max_value=300, value=100, step=10)
    generations = st.slider("Nesil Sayısı (Generations)", min_value=20, max_value=500, value=200, step=10)
    crossover_rate = st.slider("Çaprazlama Oranı", min_value=0.0, max_value=1.0, value=0.85, step=0.05)
    mutation_rate = st.slider("Mutasyon Oranı", min_value=0.0, max_value=1.0, value=0.15, step=0.05)
    seed = st.number_input("Rastgelelik Tohumu (Seed)", min_value=0, max_value=9999, value=42, step=1)
    compare_rs = st.checkbox("Random Search ile Kıyasla", value=True)
    run_btn = st.button("Algoritmayı Çalıştır", type="primary", width="stretch")

n_jobs, n_machines, jobs = parse_jssp(data_dir / selected_file)
st.info(f"**Seçili Veri Seti:** `{selected_file}` | **İş Sayısı:** {n_jobs} | **Makine Sayısı:** {n_machines}")

if run_btn:
    t0 = time.perf_counter()
    ga = GeneticAlgorithmJSSP(
        jobs=jobs,
        num_machines=n_machines,
        pop_size=pop_size,
        generations=generations,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        seed=int(seed),
    )
    res = ga.run()
    elapsed = time.perf_counter() - t0

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    conv_path = results_dir / "app_convergence.png"
    gantt_path = results_dir / "app_gantt.png"
    plot_convergence(res["history_best"], res["history_avg"], conv_path)
    plot_gantt(res["best_schedule"], n_machines, res["best_makespan"], gantt_path)

    col1, col2, col3 = st.columns(3)
    col1.metric("En İyi Makespan", res["best_makespan"])
    col2.metric("Çalışma Süresi", f"{elapsed:.3f} sn")
    col3.metric("Son Nesil Ortalaması", f"{res['history_avg'][-1]:.2f}")

    opt = KNOWN_OPTIMA.get(selected_file)
    if opt is not None:
        gap_val = compute_gap_pct(res["best_makespan"], opt)
        st.caption(f"Bilinen Optimum: **{opt}** | Elde Edilen Gap: **%{gap_val:.2f}**")

    if compare_rs:
        rs_best = run_random_search(jobs, n_machines, samples=pop_size * generations, seed=int(seed))
        st.write(
            f"**Random Search ({pop_size * generations} aday) En İyi Makespan:** `{rs_best}`"
        )

    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.subheader("Yakınsama Grafiği")
        st.image(str(conv_path), width="stretch")
    with g_col2:
        st.subheader("Gantt Şeması")
        st.image(str(gantt_path), width="stretch")

st.divider()
st.subheader("Sunum İçin Deneysel Analiz (Çoklu Seed & Parametre Hassasiyeti)")
exp_col1, exp_col2 = st.columns(2)
with exp_col1:
    seeds_text = st.text_input("Seed Listesi (virgülle ayırın)", value="42, 100, 2026, 7, 99")
with exp_col2:
    run_exp_btn = st.button("Çoklu Seed ve Parametre Analizi Çalıştır")

if run_exp_btn:
    parsed_seeds = [int(x.strip()) for x in seeds_text.split(",") if x.strip().isdigit()] or [42]
    summary = run_multi_seed_benchmark(
        data_path=data_dir / selected_file,
        seeds=parsed_seeds,
        pop_size=pop_size,
        generations=generations,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
    )
    st.dataframe([summary], width="stretch")

    configs = [
        {"label": "Dengeli (CX 0.85, MUT 0.15)", "pop_size": pop_size, "generations": generations, "crossover_rate": 0.85, "mutation_rate": 0.15},
        {"label": "Yüksek Mutasyon (CX 0.75, MUT 0.30)", "pop_size": pop_size, "generations": generations, "crossover_rate": 0.75, "mutation_rate": 0.30},
        {"label": "Geniş Popülasyon (Pop 200, MUT 0.15)", "pop_size": 200, "generations": generations, "crossover_rate": 0.85, "mutation_rate": 0.15},
    ]
    sens_rows = run_parameter_sensitivity(data_dir / selected_file, configs, seeds=parsed_seeds)
    st.dataframe(sens_rows, width="stretch")
