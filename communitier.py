# -*- coding: utf-8 -*-
"""
模块 3/7：communitier —— Louvain 社区检测、多种子稳定性与排列检验。

方法口径对应论文 2.5 节：Louvain（固定随机种子保证单次可复现），
另以多种子做稳定性检验（ARI/NMI）；度保持加权边交换零模型 N 次
做排列检验，报告 Z 分数与蒙特卡洛 p 值。
"""
from __future__ import annotations
import random
import networkx as nx
import community as community_louvain
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def detect_communities(G: nx.Graph, seed: int = 42) -> dict:
    """Louvain 划分。返回 {node: community_id}，Q 值一并返回。"""
    part = community_louvain.best_partition(G, weight="weight", random_state=seed)
    q = community_louvain.modularity(part, G, weight="weight")
    return {"partition": part, "Q": q}


def community_sizes(partition: dict) -> list:
    sizes = {}
    for node, cid in partition.items():
        sizes[cid] = sizes.get(cid, 0) + 1
    return sorted(sizes.values(), reverse=True)


def stability_check(G: nx.Graph, seeds=range(10)) -> dict:
    """多种子稳定性：两两 ARI/NMI 均值。"""
    parts = []
    for s in seeds:
        parts.append(community_louvain.best_partition(G, weight="weight", random_state=s))
    nodes = sorted(G.nodes())
    labels = [[p[n] for n in nodes] for p in parts]
    aris, nmis = [], []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            aris.append(adjusted_rand_score(labels[i], labels[j]))
            nmis.append(normalized_mutual_info_score(labels[i], labels[j]))
    return {"n_seeds": len(labels), "ari_mean": sum(aris) / len(aris),
            "nmi_mean": sum(nmis) / len(nmis)}


def _weighted_degree_preserving_randomize(G: nx.Graph, seed: int) -> nx.Graph:
    """度保持 + 权重序列保持的随机化：
    先做无权双边交换保持度序列，再整体置换边权（保持权重序列）。
    """
    rng = random.Random(seed)
    H = G.copy()
    m = H.number_of_edges()
    # 度保持重连
    nx.double_edge_swap(H, nswap=max(m, 10), max_tries=20 * max(m, 10), seed=rng.randint(0, 10**9))
    # 权重序列置换
    weights = [d["weight"] for _, _, d in G.edges(data=True)]
    rng.shuffle(weights)
    for (u, v), w in zip(H.edges(), weights):
        H[u][v]["weight"] = w
    return H


def permutation_test(G: nx.Graph, Q_obs: float, n_models: int = 100,
                     seed: int = 42, progress=None) -> dict:
    """排列检验：零模型下模块度分布 vs 观测 Q。返回 Z 分数与蒙特卡洛 p 值。"""
    rng = random.Random(seed)
    qs = []
    for i in range(n_models):
        H = _weighted_degree_preserving_randomize(G, rng.randint(0, 10**9))
        part = community_louvain.best_partition(H, weight="weight",
                                                random_state=rng.randint(0, 10**9))
        qs.append(community_louvain.modularity(part, H, weight="weight"))
        if progress:
            progress(i + 1, n_models)
    mu = sum(qs) / len(qs)
    var = sum((x - mu) ** 2 for x in qs) / max(len(qs) - 1, 1)
    sd = var ** 0.5
    z = (Q_obs - mu) / sd if sd > 0 else float("inf")
    p = sum(1 for x in qs if x >= Q_obs) / len(qs)
    return {"n_models": n_models, "Q_null_mean": mu, "Q_null_sd": sd,
            "z": z, "p_monte_carlo": p}


def permutation_test_unweighted(G: nx.Graph, partition: dict, n_models: int = 100,
                                seed: int = 42, progress=None) -> dict:
    """排列检验（无权口径）：度保持边交换零模型下的模块度分布。

    说明：M1 校准实验发现，加权权重重排零模型在重尾权重网络中会
    高估零模型模块度（重权边随机落在低度节点对上被 Louvain 获利聚合，
    机制见 M1 校准报告），故无权口径为本引擎默认检验；
    加权变体保留于 permutation_test 供对照。
    """
    rng = random.Random(seed)
    buckets = {}
    for node, cid in partition.items():
        buckets.setdefault(cid, []).append(node)
    from networkx.algorithms.community.quality import modularity as nx_mod
    q_obs = nx_mod(G, list(buckets.values()))
    qs = []
    m = G.number_of_edges()
    for i in range(n_models):
        H = G.copy()
        nx.double_edge_swap(H, nswap=m, max_tries=20 * m, seed=rng.randint(0, 10**9))
        p = community_louvain.best_partition(H, random_state=rng.randint(0, 10**9))
        b2 = {}
        for node, cid in p.items():
            b2.setdefault(cid, []).append(node)
        qs.append(nx_mod(H, list(b2.values())))
        if progress:
            progress(i + 1, n_models)
    mu = sum(qs) / len(qs)
    var = sum((x - mu) ** 2 for x in qs) / max(len(qs) - 1, 1)
    sd = var ** 0.5
    z = (q_obs - mu) / sd if sd > 0 else float("inf")
    p_monte = sum(1 for x in qs if x >= q_obs) / len(qs)
    return {"n_models": n_models, "Q_obs_unweighted": q_obs,
            "Q_null_mean": mu, "Q_null_sd": sd, "z": z, "p_monte_carlo": p_monte}
