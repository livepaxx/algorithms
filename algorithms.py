import heapq  # імпортуємо модуль для роботи з купою (пріоритетною чергою)
from typing import Callable, Dict, List, Set, Tuple 
import networkx as nx  # для роботи з графами


def greedy_seeds( graph: nx.Graph, k: int, spread: Callable[[List[int]], float],):
    seeds: List[int] = []  # обрані початкових вершини
    selected: Set[int] = set()  # обрані вершини для швидкої перевірки

    while len(seeds) < k and len(selected) < graph.number_of_nodes():  # повторюємо поки не наберемо k вершин
        best_node = None  # з найкращим охопленням на поточному кроці
        best_spread = -1.0  # найкраще значення охоплення серед перевірених кандидатів

        for n in graph.nodes():
            if n not in selected:  # перевіряємо лише ще не обрані вершини
                val = spread(seeds + [n])  # оцінюємо охоплення при додаванні вершини
                if val > best_spread:  # оновлюємо кращого кандидата, охоплення
                    best_spread = val
                    best_node = n

        if best_node is None:  # зупиняємо цикл якщо вільних кандидатів більше немає
            break

        seeds.append(best_node)  # додаємо найкращу вершину кроку до списку seeds
        selected.add(best_node)  # позначаємо вершину як обрану

    return seeds  # повертаємо підібрану множину з k вершин


def pagerank_seeds(graph: nx.Graph, k: int, alpha: float = 0.85):  
    scores = nx.pagerank(graph, alpha=alpha)  # обчислюємо значення PageRank для кожної вершини графа
    ranked = sorted(scores.keys(), key=lambda u: scores[u], reverse=True)  # сортуємо вершини за спаданням їхніх значень PageRank
    return ranked[:k]  # повертаємо перші k вершин із найвищими значеннями PageRank



def celf_seeds(graph: nx.Graph, k: int, spread: Callable[[List[int]], float],):
    pq: List[Tuple[float, int, int]] = []  #пріоритетна черга для від’ємного приросту, номера вершини та номера останнього оновлення

    for n in graph.nodes():
        gain = spread([n])  # початкове поширення впливу для кожної вершини
        heapq.heappush(pq, (-gain, n, 0))  # додаємо вершину до черги з від’ємним значенням приросту для сортування за спаданням

    seeds: List[int] = []  # список для збереження вибраних початкових вершин
    current_spread = 0.0  # початкове значення сумарного поширення впливу

    while len(seeds) < k and pq:  #поки не буде знайдено k вершин або черга не стане порожньою
        negative_gain, u, last_iter = heapq.heappop(pq)  # дістаємо вершину з найбільшим збереженим приростом із пріоритетної черги
        if last_iter == len(seeds):  # перевіряємо, чи обчислювався приріст на поточній ітерації
            seeds.append(u)  # додаємо вершину до множини початкових вершин, якщо її приріст актуальний
            current_spread += -negative_gain  # оновлюємо сумарне поширення впливу, додаючи актуальний маргінальний приріст
        else:  # виконуємо перерахунок, якщо збережене значення приросту застаріло
            new_spread = spread(seeds + [u])  # обчислюємо поширення впливу для множини вже вибраних вершин разом із поточним кандидатом
            marginal_gain = max(0.0, new_spread - current_spread)  # визначаємо новий маргінальний приріст як різницю між новим і поточним поширенням
            heapq.heappush(pq, (-marginal_gain, u, len(seeds)))  # повертаємо вершину до черги з оновленим приростом і номером поточної ітерації

    return seeds



def voterank_seeds(graph: nx.Graph, k: int, penalty: float = 0.5):  
    slovnyk_sum: Dict[int, Set[int]] = {u: set(graph.neighbors(u)) for u in graph.nodes()}  # словник суміжності, де кожній вершині відповідає множина її сусідів
    vote_power: Dict[int, float] = {u: 1.0 for u in slovnyk_sum}  # початковa голосувальнa здатність кожної вершини =1
    selected: Set[int] = set()  #  множинa вже вибраних початкових вершин
    seeds: List[int] = []  # список для збереження вибраних початкових вершин

    while len(seeds) < k and len(selected) < len(slovnyk_sum):
        scores: Dict[int, float] = {u: 0.0 for u in slovnyk_sum}  # обнуляємо сумарні голоси всіх вершин
        for node in slovnyk_sum: 
            if node not in selected:  #  чи не була вибрана
                for neighbour in slovnyk_sum[node]:  # перебір сусідів 
                    if neighbour not in selected:  # чи не належить сусід до множини вибраних вершин
                        scores[neighbour] += vote_power[node]  # додаємо голосувальну здатність вершини до сумарного балу її сусіда

        candidates = [n for n in slovnyk_sum if n not in selected]  # список вершин, які ще можуть бути вибрані
        if not candidates:  #чи залишилися невибрані вершини
            break

        best_node = max(candidates, key=lambda u: scores[u])  # знаходимо вершину з найбільшою сумою отриманих голосів
        seeds.append(best_node)  # додаємо знайдену вершину до списку початкових вершин
        selected.add(best_node)  # позначаємо вершину як вибрану

        for neigh in slovnyk_sum[best_node]:  # перебираємо сусідів щойно вибраної вершини
            if neigh not in selected:  # перевіряємо, чи сусід ще не був вибраний
                vote_power[neigh] *= penalty  # зменшуємо голосувальну здатність сусіда відповідно до коефіцієнта штрафу

    return seeds

#  модифікований алгоритм VoteRank-1 з урахуванням локальної кластеризації
def voterank_1_seeds(graph: nx.Graph, k: int, penalty: float = 0.5, gamma: float = 0.4):
    slovnyk_sum_1: Dict[int, Set[int]] = {u: set(graph.neighbors(u)) for u in graph.nodes()}  # словник суміжності для швидкого доступу до сусідів кожної вершини
    #ВІДМІННИЙ РЯДОК ВІД КЛАСИЧНОГО АЛГОРИТМУ
    clustering = nx.clustering(graph)  # коефіцієнт локальної кластеризації для кожної вершини
    vote_power: Dict[int, float] = {  # створюємо словник початкової голосувальної здатності вершин
        u: max(0.05, 1.0 - gamma * clustering.get(u, 0.0)) for u in slovnyk_sum_1  # зменшуємо початкову голосувальну здатність залежно від кластеризації, але не нижче 0.05
    }
    selected: Set[int] = set()  # множина для вже вибраних вершин
    seeds: List[int] = []  #  список для початкових вершин

    while len(seeds) < k and len(selected) < len(slovnyk_sum_1): 
        scores: Dict[int, float] = {u: 0.0 for u in slovnyk_sum_1}  # обнуляємо сумарні голоси всіх вершин перед новим циклом
        for n in slovnyk_sum_1:
            if n not in selected:
                for neigh in slovnyk_sum_1[n]:  # перебираємо сусідів вершини
                    if neigh not in selected:  # виключаємо сусідів, які вже були вибрані
                        #ВІДМІННИЙ РЯДОК ВІД КЛАСИЧНОГО АЛГОРИТМУ
                        c_factor = 1.0 - 0.5 * gamma * clustering.get(neigh, 0.0)  # додатковий коефіцієнт, що зменшить внесок вершин із високою кластеризацією
                        #ВІДМІННИЙ РЯДОК ВІД КЛАСИЧНОГО АЛГОРИТМУ
                        scores[neigh] += vote_power[n] * c_factor  # додаємо голосувальну здатність вершини до сумарного бала її сусіда

        candidates = [u for u in slovnyk_sum_1 if u not in selected]  # формуємо список усіх ще не вибраних вершин-кандидатів
        if not candidates:  # перевіряємо наявність доступних кандидатів
            break 

        best_node = max(candidates, key=lambda u: scores[u])  # визначаємо вершину з найбільшим сумарним балом
        seeds.append(best_node)  # додаємо вибрану вершину до списку початкових вершин
        selected.add(best_node)  # позначаємо її як вибрану

        for neighbour in slovnyk_sum_1[best_node]:  # перебираємо сусідів вибраної вершини
            if neighbour not in selected:  # перевіряємо, чи сусід ще не був вибраний
                vote_power[neighbour] *= penalty  # зменшуємо голосувальну здатність сусіда відповідно до коефіцієнта штрафу

    return seeds

