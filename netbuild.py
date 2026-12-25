# -*- coding: utf-8 -*-
"""
模块 2/7：netbuild —— 共现网络构建与整体属性。

方法口径对应论文 2.3-2.4 节：以主题词为节点、同篇文献共现为边的无向加权网络；
节点频次阈值与共现阈值默认均为 2；属性报告含规模、密度、巨片占比、
平均度、传递性、小世界系数（ER 参照）、度分布拟合（幂律 vs 指数似然比）、
社区规模基尼系数。
"""
from __future__ import annotations
import networkx as nx


def build_cooccurrence(corpus: list, min_freq: int = 2, min_co: int = 2) -> nx.Graph:
    """从语料构建共现网络。

    corpus: [{pmid, terms: [...]}, ...]（由 io_medline.build_corpus 产出）
    节点：文献频次 >= min_freq 的主题词；边：共现文献数 >= min_co 的词对，权重=共现数。
    同篇文献内同一主题词只计一次。
    """
    freq = {}
    pair = {}
    for d in corpus:
        terms = sorted(set(d["terms"]))          # 去重，防止同篇内重复计权
        for t in terms:
            freq[t] = freq.get(t, 0) + 1
        for i in range(len(terms)):
            for j in range(i + 1, len(terms)):
                a, b = terms[i], terms[j]
                pair[(a, b)] = pair.get((a, b), 0) + 1

    G = nx.Graph()
    for t, f in freq.items():
        if f >= min_freq:
            G.add_node(t, freq=f)
    kept = [(p, c) for p, c in pair.items() if c >= min_co]
    for (a, b), c in kept:
        if a in G and b in G:
            G.add_edge(a, b, weight=c)
    return G


def _gini(values) -> float:
    v = sorted(values)
    n = len(v)
    if n == 0 or sum(v) == 0:
        return 0.0
    s = sum((2 * i - n + 1) * x for i, x in enumerate(v, start=1))
    return s / (n * sum(v))


def network_attributes(G: nx.Graph, n_random: int = 10, seed: int = 42) -> dict:
    """网络整体属性报告。小世界系数以同规模 ER 随机图为参照（n_random 个取均值）。"""
    n, m = G.number_of_nodes(), G.number_of_edges()
    if n == 0:
        return {"n_nodes": 0, "n_edges": 0}
    giant = max(len(c) for c in nx.connected_components(G)) if nx.number_connected_components(G) else 0
    comps = nx.number_connected_components(G)
    C = nx.transitivity(G)
    degs = dict(G.degree())
    avg_deg = sum(degs.values()) / n

    # 小世界系数：ER 参照
    import random
    rng = random.Random(seed)
    Cs, Ls = [], []
    for _ in range(n_random):
        Ger = nx.gnm_random_graph(n, m, seed=rng.randint(0, 10**9))
        Cs.append(nx.transitivity(Ger))
        try:
            Ls.append(nx.average_shortest_path_length(max(nx.connected_components(Ger),
                                                          key=len) and Ger.subgraph(max(nx.connected_components(Ger), key=len))))
        except Exception:
            Ls.append(float("inf"))
    C_rand = sum(Cs) / len(Cs) if Cs else 0
    sub = G.subgraph(max(nx.connected_components(G), key=len)) if comps else G
    try:
        L = nx.average_shortest_path_length(sub)
        L_rand = sum(x for x in Ls if x != float("inf")) / len([x for x in Ls if x != float("inf")]) \
            if any(x != float("inf") for x in Ls) else float("inf")
        sigma = ((C / C_rand) / (L / L_rand)) if C_rand > 0 and L_rand > 0 else float("nan")
    except Exception:
        L, L_rand, sigma = float("nan"), float("nan"), float("nan")

    return {
        "n_nodes": n, "n_edges": m, "density": nx.density(G),
        "n_components": comps, "giant_ratio": round(giant / n, 3),
        "avg_degree": avg_deg, "transitivity": C,
        "C_rand": C_rand, "L_giant": L, "L_rand_giant": L_rand,
        "small_world_sigma": sigma,
        "n_nodes_giant": sub.number_of_nodes(),
    }


def degree_distribution_fit(G: nx.Graph):
    """度分布幂律拟合与指数分布似然比检验（Clauset 建议：报告幂律优于指数，
    但不排除对数正态的可能性）。"""
    try:
        import powerlaw
        data = [d for _, d in G.degree() if d > 0]
        if len(data) < 20:
            return None
        fit = powerlaw.Fit(data, discrete=True, verbose=False)
        R_exp, p_exp = fit.distribution_compare("power_law", "exponential")
        R_logn, p_logn = fit.distribution_compare("power_law", "lognormal")
        return {"alpha": fit.alpha, "xmin": fit.xmin,
                "R_vs_exponential": R_exp, "p_vs_exponential": p_exp,
                "R_vs_lognormal": R_logn, "p_vs_lognormal": p_logn}
    except Exception as e:
        return {"error": str(e)}


def gini_of_sizes(sizes) -> float:
    return _gini(list(sizes))
