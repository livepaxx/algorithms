import os
import time
from typing import Dict, List
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from algorithms import (
    celf_seeds,
    greedy_seeds,
    pagerank_seeds,
    voterank_1_seeds,
    voterank_seeds,
)
from diffusion import independent_cascade, linear_threshold
from graph_loader import (
    metrics,
    generate_graph,
    load_graph,
)

def run(  
    snap_path: str = "facebook_combined.txt",  
    k: int = 15,  #кількість початкових вершин, які мають вибирати алгоритми
    p_ic: float = 0.05,  #  ймовірність активації сусіда в моделі ІС
    runs: int = 100,  # к-ть повторних запусків моделювання
    output_dir: str = "results",
): 
    os.makedirs(output_dir, exist_ok=True)  # директорія результатів
    datasets = {}

    for size in [500, 1000]: 
        for model in ["ER", "WS", "BA"]: 
            datasets[f"{model}_{size}"] = generate_graph(  # генеруємо граф 
                model=model, n=size, avg_degree=8, seed=42
            )

    datasets["SNAP_Facebook"] = load_graph(snap_path, as_largest_cc=True)  # граф Facebook, залишаємо лише найбільшу зв’язну компоненту

    records: List[Dict] = []  # збереження результатів

    for ds_name, graph in datasets.items(): 
        graph_metrics = metrics(graph)  # характеристики графа
        #оцінювання поширення впливу із моделлю IC
        ic_eval = lambda s: independent_cascade(graph, s, p=p_ic, runs=25, seed=42)  

        alg_runners = {  # словник алгоритмів - назва, формула запуску 
            "Greedy": lambda: greedy_seeds(graph, k, ic_eval),
            "PageRank": lambda: pagerank_seeds(graph, k),
            "VoteRank": lambda: voterank_seeds(graph, k),  
            "VoteRank-1": lambda: voterank_1_seeds(graph, k),
            "CELF": lambda: celf_seeds(graph, k, ic_eval), 
        }

        for alg_name, runner in alg_runners.items(): 
            # час виконання алгоритму
            t0 = time.perf_counter()  
            seeds = runner()  
            exec_time = time.perf_counter() - t0  

            # відсоток охоплення мережі за моделлями  IC та LT
            coverage_ic = independent_cascade(graph, seeds, p=p_ic, runs=runs, seed=101) 
            coverage_lt = linear_threshold(graph, seeds, runs=runs, seed=101)  

            records.append(  #  результати
                {
                    "dataset": ds_name,  
                    "algorithm": alg_name,  
                    "nodes": graph_metrics["nodes"],  
                    "edges": graph_metrics["edges"],
                    "density": graph_metrics["density"],
                    "diameter": graph_metrics["diameter"], 
                    "clustering": graph_metrics["clustering"], 
                    "average_degree": graph_metrics["avg_degree"],  # середній ступінь вершин графа
                    "time": exec_time,  # час виконання алгоритму (сек)
                    "ic_coverage": coverage_ic,  # відсоток охоплення мережі за моделлю Independent Cascade
                    "lt_coverage": coverage_lt,  # відсоток охоплення мережі за моделлю Linear Threshold
                }
            )
    # таблиця результатів 
    df = pd.DataFrame(records) 
    csv_path = os.path.join(output_dir, "experiment_results.csv")  
    df.to_csv(csv_path, index=False, sep=";", encoding="utf-8-sig")  

    struct_df = df.drop_duplicates(subset=["dataset"]).set_index("dataset")


    # залежність охоплення IC та LT від кластеризації (C)
    fig, (ax_ic_c, ax_lt_c) = plt.subplots(1, 2, figsize=(13, 5))
    for alg_name, grp in df.groupby("algorithm"):
        grp_sorted = grp.sort_values("clustering")
        ax_ic_c.plot(grp_sorted["clustering"], grp_sorted["ic_coverage"], marker="o", label=alg_name)
        ax_lt_c.plot(grp_sorted["clustering"], grp_sorted["lt_coverage"], marker="o", label=alg_name)
    ax_ic_c.set_title("Залежність охоплення IC від кластеризації C")
    ax_ic_c.set_xlabel("Кластеризація C")
    ax_ic_c.set_ylabel("Охоплення IC, %")
    ax_ic_c.legend()
    ax_lt_c.set_title("Залежність охоплення LT від кластеризації C")
    ax_lt_c.set_xlabel("Кластеризація С")
    ax_lt_c.set_ylabel("Охоплення LT, %")
    ax_lt_c.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "clustering.png"), dpi=200)
    plt.close()

    # залежність охоплення від діаметра D
    fig, (ax_ic_d, ax_lt_d) = plt.subplots(1, 2, figsize=(13, 5))
    for alg_name, grp in df.groupby("algorithm"):
        grp_sorted = grp.sort_values("diameter")
        ax_ic_d.plot(grp_sorted["diameter"], grp_sorted["ic_coverage"], marker="o", label=alg_name)
        ax_lt_d.plot(grp_sorted["diameter"], grp_sorted["lt_coverage"], marker="o", label=alg_name)
    ax_ic_d.set_title("Залежність охоплення IC від діаметра D")
    ax_ic_d.set_xlabel("Діаметр D")
    ax_ic_d.set_ylabel("Охоплення IC, %")
    ax_ic_d.legend()
    ax_lt_d.set_title("Залежність охоплення LT від діаметра D")
    ax_lt_d.set_xlabel("Діаметр D")
    ax_lt_d.set_ylabel("Охоплення LT, %")
    ax_lt_d.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "diameter.png"), dpi=200)
    plt.close()

    # залежність охоплення IC та LT від щільності
    fig, (ax_ic_rho, ax_lt_rho) = plt.subplots(1, 2, figsize=(13, 5))
    for alg_name, grp in df.groupby("algorithm"):
        grp_sorted = grp.sort_values("density")
        ax_ic_rho.plot(grp_sorted["density"], grp_sorted["ic_coverage"], marker="o", label=alg_name)
        ax_lt_rho.plot(grp_sorted["density"], grp_sorted["lt_coverage"], marker="o", label=alg_name)
    ax_ic_rho.set_title("Залежність охоплення IC від щільності")
    ax_ic_rho.set_xlabel("Щільність ")
    ax_ic_rho.set_ylabel("Охоплення IC, %")
    ax_ic_rho.legend()
    ax_lt_rho.set_title("Залежність охоплення LT від щільності")
    ax_lt_rho.set_xlabel("Щільність")
    ax_lt_rho.set_ylabel("Охоплення LT, %")
    ax_lt_rho.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "density.png"), dpi=200)
    plt.close()

    # залежність охоплення IC та LT від середнього ступеня ⟨k⟩
    fig, (ax_ic_k, ax_lt_k) = plt.subplots(1, 2, figsize=(13, 5))
    for alg_name, grp in df.groupby("algorithm"):
        grp_sorted = grp.sort_values("average_degree")
        ax_ic_k.plot(grp_sorted["average_degree"], grp_sorted["ic_coverage"], marker="o", label=alg_name)
        ax_lt_k.plot(grp_sorted["average_degree"], grp_sorted["lt_coverage"], marker="o", label=alg_name)
    ax_ic_k.set_title("Залежність охоплення IC від середнього ступеня ⟨k⟩")
    ax_ic_k.set_xlabel("Середній ступінь ⟨k⟩")
    ax_ic_k.set_ylabel("Охоплення IC, %")
    ax_ic_k.legend()
    ax_lt_k.set_title("Залежність охоплення LT від середнього ступеня ⟨k⟩")
    ax_lt_k.set_xlabel("Середній ступінь ⟨k⟩")
    ax_lt_k.set_ylabel("Охоплення LT, %")
    ax_lt_k.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "avg_degree.png"), dpi=200)
    plt.close() 

    # графік часу виконання алгоритмів 
    pivot_time = df.pivot(index="dataset", columns="algorithm", values="time")
    ax2 = pivot_time.plot(kind="bar", figsize=(11, 5), logy=True)  
    ax2.set_title("Час виконання алгоритмів (сек., лог. шкала)")  
    ax2.set_ylabel("Час, сек.")  
    ax2.set_xlabel("Набір даних") 
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "execution_time.png"), dpi=200)  
    plt.close()  

    return df


if __name__ == "__main__": 
    results_df = run(snap_path="facebook_combined.txt")
    print(results_df.to_string(index=False)) 