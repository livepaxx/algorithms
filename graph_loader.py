import networkx as nx


def largest_connected_component(graph: nx.Graph):  #Повертає копію найбільшої зв’язної компоненти  графа
    if graph.number_of_nodes() == 0:  # чи граф не  порожній
        return graph.copy()  
    
    if graph.is_directed():  # чи є граф орієнтованим
        undirected = graph.to_undirected()  # перетворюємо орієнтований граф на неорієнтований
        components = nx.connected_components(undirected)  # знаходимо всі зв’язні компоненти графа
    else:
        components = nx.connected_components(graph)   # знаходимо всі зв’язні компоненти графа
    largest_nodes = max(components, key=len)  # найбільшу компоненту за кількістю вершин
    return graph.subgraph(largest_nodes).copy()  # формуємо та повертаємо незалежну копію підграфа, що містить вершини найбільшої компоненти


def load_graph(filepath: str, as_largest_cc: bool = True):  #завантаження графа з датасету
    graph = nx.read_edgelist(filepath, nodetype=int, comments="#")  # зчитуємо ребра з текстового файлу
    if as_largest_cc:  # перевіряємо, чи потрібно залишити лише найбільшу зв’язну компоненту графа
        graph = largest_connected_component(graph)  # виділяємо найбільшу зв’язну компоненту та замінюємо нею початковий граф
    return graph


def generate_graph(  # для генерації синтетичних графів
    model: str, n: int, avg_degree: int = 8, seed: int = 42 
    # назва моделі, к-ть вершин, середній ступінь і значення генератора випадкових чисел
):
    if model == "ER":  # модель Ердеша-Реньї
        probab_edge = min(1.0, avg_degree / max(1, n - 1))  # ймовірність створення ребра на основі бажаного середнього ступеня та обмежуємо її максимальним значенням 1
        graph = nx.erdos_renyi_graph(n=n, p=probab_edge, seed=seed)  # генеруємо граф із заданою к-тю вершин та ймовірністю появи ребра
    elif model == "WS":  #  модель Воттса-Строгаца
        k_neighbors = max(2, avg_degree if avg_degree % 2 == 0 else avg_degree + 1)  # визначаємо парну кількість найближчих сусідів кожної вершини, але не менше двох
        k_neighbors = min(k_neighbors, n - 1 if (n - 1) % 2 == 0 else n - 2)  # обмежуємо кількість сусідів так, щоб вона не перевищувала допустиме значення для заданої кількості вершин і залишалася парною
        graph = nx.watts_strogatz_graph(n=n, k=k_neighbors, p=0.1, seed=seed)  # генеруємо граф з початковою регулярною структурою та ймовірністю перенаправлення ребер 0.1
    elif model == "BA":  # модель Барабаші-Альберта
        m_attach = max(1, min(avg_degree // 2, n - 1))  # кількість ребер, які кожна вершина додає під час приєднання
        graph = nx.barabasi_albert_graph(n=n, m=m_attach, seed=seed)  # генеруємо граф
    return graph


def metrics(graph: nx.Graph): 
    #щільність, діаметр, середню кластеризацію та середній ступінь вершин
    n = graph.number_of_nodes()  #  к-ть вершин 
    m = graph.number_of_edges()  # к-ть ребер 

    density = nx.density(graph)  #  щільність графа 
    avg_clustering = nx.average_clustering(graph)  #  середній коефіцієнт кластеризації 
    avg_degree = (2.0 * m) / n if not graph.is_directed() else m / n 
     # середній ступінь вершин

    lcc = largest_connected_component(graph)  # найбільша звяязна компонента
    diameter = nx.diameter(lcc) if lcc.number_of_nodes() > 1 else 0  # діаметр найбільшої компоненти

    return {  
        "nodes": n,  
        "edges": m,  
        "density": round(density, 6),  
        "diameter": diameter, 
        "clustering": round(avg_clustering, 4), 
        "avg_degree": round(avg_degree, 2),
    } 