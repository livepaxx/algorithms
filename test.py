import sys  
from pathlib import Path 
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent 
if str(ROOT_DIR) not in sys.path: 
    sys.path.insert(0, str(ROOT_DIR)) 

import networkx as nx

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
    largest_connected_component,
)


class TestDiffusionAlgorithms(unittest.TestCase):  # створюємо тестовий клас для перевірки модулів

    def setUp(self):
        self.star_graph = nx.star_graph(5)  # граф зірка з 5 листками
        self.bridge_graph = nx.Graph()  # створюємо граф з вузлом-містком
        self.bridge_graph.add_edges_from([  # додаємо ребра двох щільних трикутників і зв'язки через вузол 6
            (0, 1), (0, 2), (1, 2),  # перший кластер вершин 0, 1, 2
            (3, 4), (3, 5), (4, 5),  # другий кластер вершин 3, 4, 5
            (2, 6), (3, 6), (6, 7),  # вузол 6 з'єднує обидва кластери з вершиною 7
        ])

    def test_metrics(self):  # перевіряємо на графі-зірці
        graph_metrics = metrics(self.star_graph) 
        self.assertEqual(graph_metrics["nodes"], 6)  # кількість вершин
        self.assertEqual(graph_metrics["edges"], 5)  #  кількість ребер
        self.assertEqual(graph_metrics["diameter"], 2)  # діаметр зірки завжди 2
        self.assertAlmostEqual(graph_metrics["clustering"], 0.0, places=4)  # кластеризація 0 бо нема трикутників

    def test_seed_invariants_and_uniqueness(self):  # перевіряємо розмір та унікальність обраних вершин
        graph = generate_graph("BA", n=80, avg_degree=4, seed=42)  # генеруємо BA граф
        k = 5  #бюджет
        #оцінювання поширення впливу із моделлю IC
        eval_fn = lambda s: independent_cascade(graph, s, p=0.05, runs=10, seed=42)
        for name, seeds in [
            ("greedy", greedy_seeds(graph, k, eval_fn)), 
            ("PageRank", pagerank_seeds(graph, k)), 
            ("VoteRank", voterank_seeds(graph, k)), 
            ("VoteRank-1", voterank_1_seeds(graph, k)),
        ]:
                self.assertEqual(len(seeds), k)  # перевіряємо що обрано рівно k вершин
                self.assertEqual(len(set(seeds)), k)  # перевіряємо відсутність дублікатів

    def test_voterank(self):  # перевіряємо VOTERANK при gamma=0
        graph = generate_graph("WS", n=60, avg_degree=4, seed=12)  # ws граф
        k = 6  # к-ть стартових вузлів
        vr = voterank_seeds(graph, k, penalty=0.5) 
        vrc_zero = voterank_1_seeds(graph, k, penalty=0.5, gamma=0.0)  #voterank-1 з нульовим штрафом кластеризації
        self.assertEqual(vr, vrc_zero)  # результати мають бути однакові

    def test_celf(self):
        graph = generate_graph("ER", n=25, avg_degree=4, seed=42)  # ER граф
        eval = lambda s: independent_cascade(graph, s, p=0.1, runs=10, seed=42)  # оцінка охоплення
        seeds = celf_seeds(graph, k=3, spread=eval)  # запускаємо celf для вибору 3 вершин
        self.assertEqual(len(seeds), 3)  # перевіряємо що повернуто 3 вершини
        self.assertEqual(len(set(seeds)), 3)  # перевіряємо унікальність обраних вершин

    def test_ic(self):  # перевіряємо модель ІС
        k = 2  # два початкові вузли
        seeds = voterank_1_seeds(self.bridge_graph, k=k)
        # охоплення лише від стартових вузлів
        min_cov = round((k / self.bridge_graph.number_of_nodes()) * 100.0, 2)  
        # запуск при p=0.0
        coverage_p0 = independent_cascade(self.bridge_graph, seeds, p=0.0, runs=20, seed=42)  
        # при p=0 поширення має не відбутися
        self.assertEqual(coverage_p0, min_cov)  
        coverage_p1 = independent_cascade(self.bridge_graph, [0], p=1.0, runs=10, seed=42)  # запуск при p=1.0
        # при p=1 мають активуватися всі вершини графа
        self.assertEqual(coverage_p1, 100.0)  

    def test_reproducibility_with_fixed_seed(self):  # перевіряємо запуски при однакових параметрах 
        graph = generate_graph("ER", n=50, avg_degree=4, seed=7)
        seeds = voterank_1_seeds(graph, k=4)
        ic_1 = independent_cascade(graph, seeds, p=0.08, runs=50, seed=42)  # перший запуск ic
        ic_2 = independent_cascade(graph, seeds, p=0.08, runs=50, seed=42)  # повторний запуск ic
        self.assertEqual(ic_1, ic_2)  # результати мають бути ідентичними при однакових параметрах
        lt_1 = linear_threshold(graph, seeds, runs=50, seed=42)  # перший запуск lt
        lt_2 = linear_threshold(graph, seeds, runs=50, seed=42)  # повторний запуск lt з тим самим seed
        self.assertEqual(lt_1, lt_2)  # результати мають бути ідентичними при однакових параметрах

    # перевірка виділення найбільшої компоненти зв’язності
    def test_largest_connected_component_handling(self):  
        disconnected = nx.Graph()  # незв’язний граф
        disconnected.add_edges_from([(1, 2), (2, 3), (3, 1)])  #  компонента з 3 вершин
        disconnected.add_edge(10, 11)  # друга компонента з 2 вершин
        largest = largest_connected_component(disconnected)  # виділяємо найбільшу компоненту
        self.assertEqual(largest.number_of_nodes(), 3)  # має = 3


if __name__ == "__main__":
    unittest.main(verbosity=2)