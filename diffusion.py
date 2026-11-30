import random
from typing import Dict, List, Set
import networkx as nx


def independent_cascade(
    graph: nx.Graph,
    seeds: List[int],  # список початкових активних вершин
    p: float = 0.05,  # ймовірність активації сусідньої вершини
    runs: int = 100,  # кількість повторних запусків моделювання
    seed: int = 42,  #  значення генератора випадкових чисел
): 
    n = graph.number_of_nodes()  # кількість вершин 
    if n == 0 or not seeds:  # перевіряємо, чи моделювання можливе
        return 0.0

    rng = random.Random(seed)  # генератор випадкових чисел 
    # словник суміжності зі списками сусідів кожної вершини
    slovnyk_sum: Dict[int, List[int]] = {u: list(graph.neighbors(u)) for u in graph.nodes()}  
    total_activated = 0  # лічильник кількості активацій у всіх запусках

    for _ in range(runs):
        active: Set[int] = set(seeds)  # множина активних вершин
        frontier: List[int] = list(seeds)  # список вершин, які мають поширювати вплив на цьому кроці

        while frontier: 
            next_frontier: List[int] = []  # список для збереження вершин, активованих на наступному кроці
            for u in frontier:  # активні вершини зараз
                for v in slovnyk_sum[u]:  #  всі сусіди поточної вершини
                    # перевіряємо, чи сусід ще не активний і чи відбулася активація з імовірністю p
                    if v not in active and rng.random() <= p:  
                        active.add(v)  # додаємо активовану вершину до множини
                        next_frontier.append(v)  #  для поширення впливу на наступному кроці
            frontier = next_frontier  # замінюємо  новими активованими вершинами

        total_activated += len(active)  # додаємо кількість активних вершин 

    return (total_activated / runs /n) * 100.0  #частка активованих вершин


def linear_threshold(
    graph: nx.Graph,
    seeds: List[int],  # список початкових активних вершин
    runs: int = 100,  # кількість запусків 
    seed: int = 42,  #  початкове значення генератора випадкових чисел
):
    n = graph.number_of_nodes() 
    if n==0 or not seeds:  # перевіряємо, чи моделювання можливе
        return 0.0

    rng = random.Random(seed)  # генератор випадкових чисел
    # словник суміжності зі списками сусідів кожної вершини
    slovnyk_sum: Dict[int, List[int]] = {u: list(graph.neighbors(u)) for u in graph.nodes()}  
    total_activated = 0  #  загальна к-ть активацій

    for _ in range(runs):
        # генеруємо для вершини рандом поріг активації
        thresholds: Dict[int, float] = {u: rng.random() for u in slovnyk_sum}  
        active: Set[int] = set(seeds)  # активні вершини
        changed = True  # факт, що підтверджує зміну стана активності

        while changed:
            changed = False  # скидаємо прапорець перед початком 
            newly_active: List[int] = []  #  список вершин, які можуть активуватися на цій ітерації
            for node in slovnyk_sum:  # перебираємо вершини графа
                deg = len(slovnyk_sum[node])  # кількість  сусідів вергини
                if node not in active and deg>0:  # перевіряємо, чи вершина ще не активна та чи має  сусідів
                    active_neigh = sum(1 for n in slovnyk_sum[node] if n in active)  # кількість активних сусідів  вершини
                    if (active_neigh / deg) >= thresholds[node]:  #чи частка активних сусідів перевищила поріг активації вершини
                        newly_active.append(node)  # додаємо вершину до списку активниз
                        changed = True  # позначаємо, що  відбулася зміна стану графа
            active.update(newly_active)  # активуємо всі вершини, що пройшли поріг

        total_activated += len(active)  # додаємо к-ть активних вершин  до лічильника

    return (total_activated / runs / n) * 100.0  #  частка активованих вершин 