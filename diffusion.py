import random
from typing import Dict, List, Set
import networkx as nx


def independent_cascade(
    graph: nx.Graph,
    seeds: List[int],  # список початкових активних вершин
    p: float = 0.05,  # ймовірність активації сусідньої вершини
    runs: int = 100,  # кількість повторних запусків моделювання
    seed: int = 42,  # початкове значення генератора випадкових чисел для відтворюваності результатів
): 
    n = graph.number_of_nodes()  # кількість вершин у графі
    if n == 0 or not seeds:  # перевіряємо, чи моделювання можливе
        return 0.0

    rng = random.Random(seed)  # створюємо окремий генератор випадкових чисел із заданим початковим значенням
    slovnyk_sum: Dict[int, List[int]] = {u: list(graph.neighbors(u)) for u in graph.nodes()}  # словник суміжності зі списками сусідів кожної вершини
    total_activated = 0  # лічильник кількості активацій у всіх запусках

    for _ in range(runs):  # повторюємо моделювання задану кількість разів
        active: Set[int] = set(seeds)  # множину активних вершин, починаючи з початкових вершин
        frontier: List[int] = list(seeds)  # створюємо список вершин, які мають поширювати вплив на поточному кроці

        while frontier:  # продовжуємо поширення, поки залишаються вершини для спроб активації сусідів
            next_frontier: List[int] = []  # створюємо список для збереження вершин, активованих на наступному кроці
            for u in frontier:  # перебираємо всі вершини, які стали активними на попередньому кроці
                for v in slovnyk_sum[u]:  # перебираємо всіх сусідів поточної активної вершини
                    if v not in active and rng.random() <= p:  # перевіряємо, чи сусід ще не активний і чи відбулася активація з імовірністю p
                        active.add(v)  # додаємо успішно активовану вершину до множини активних
                        next_frontier.append(v)  # додаємо нову активну вершину до списку для поширення впливу на наступному кроці
            frontier = next_frontier  # замінюємо поточний список активних для поширення вершин новими активованими вершинами

        total_activated += len(active)  # додаємо кількість активних вершин у поточному запуску до загального лічильника

    return (total_activated / runs /n) * 100.0  #частка активованих вершин від усіх


def linear_threshold(
    graph: nx.Graph,
    seeds: List[int],  # список початкових активних вершин
    runs: int = 100,  # кількість повторних запусків моделювання
    seed: int = 42,  # задаємо початкове значення генератора випадкових чисел для відтворюваності результатів
):
    n = graph.number_of_nodes()  # кількість вершин у графі
    if n==0 or not seeds:  # перевіряємо, чи моделювання можливе
        return 0.0

    rng = random.Random(seed)  # створюємо окремий генератор випадкових чисел із заданим початковим значенням
    slovnyk_sum: Dict[int, List[int]] = {u: list(graph.neighbors(u)) for u in graph.nodes()}  # словник суміжності зі списками сусідів кожної вершини
    total_activated = 0  # лічильник загальної кількості активацій у запусках

    for _ in range(runs):
        thresholds: Dict[int, float] = {u: rng.random() for u in slovnyk_sum}  # генеруємо для вершини рандом поріг активації з рівномірного розподілу на [0, 1)
        active: Set[int] = set(seeds)  # формуємо множину активних вершин, починаючи з початкових вершин
        changed = True  # факт, що підтверджує зміну стана активності

        while changed:
            changed = False  # скидаємо прапорець перед початком 
            newly_active: List[int] = []  #  список вершин, які можуть активуватися на цій ітерації
            for node in slovnyk_sum:  # перебираємо вершини графа
                deg = len(slovnyk_sum[node])  # кількість  сусідів вергини
                if node not in active and deg>0:  # перевіряємо, чи вершина ще не активна та чи має  сусідів
                    active_neigh = sum(1 for n in slovnyk_sum[node] if n in active)  # підраховуємо кількість активних сусідів поточної вершини
                    if (active_neigh / deg) >= thresholds[node]:  #чи частка активних сусідів перевищила поріг активації вершини
                        newly_active.append(node)  # додаємо вершину до списку активниз
                        changed = True  # позначаємо, що  відбулася зміна стану графа
            active.update(newly_active)  # активуємо всі вершини, що пройшли поріг

        total_activated += len(active)  # додаємо к-ть активних вершин  до лічильника

    return (total_activated / runs / n) * 100.0  #  частка активованих вершин 