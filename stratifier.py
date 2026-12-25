# -*- coding: utf-8 -*-
"""
模块 4/7：stratifier —— K核结构分层、Top社区筛选与敏感性扫描。

判据对应论文 2.6 节（命中即停）：
  step1  节点数<=2                    -> 微型 tiny
  step2  max_k>=3 且 核心节点比例>=0.3 -> 紧密型 tight
  step3  max_k=2，或 max_k>=3 但比例<0.3 -> 中等型 medium
  step4  max_k<2                      -> 松散型 loose
核心节点 = 社区子图 max_k 核阶数下仍保留的节点；核心节点比例 = 核心节点数/社区节点数。
Top社区 = (紧密型 | 中等型) 且 节点数 >= min_size（默认20）。
敏感性扫描：比例阈值 0.15-0.45 七档 x max_k 阈值 2/3/4 三档（单变量视角，另一参数固定基准）；
节点数门槛 10-50 七档。
标签输入词：Top社区 K核核心层（核阶数=max_k）节点按社区内无权度降序取前5位（同度按全局词频、字典序）。
"""
from __future__ import annotations
import networkx as nx

TIER_TINY, TIER_TIGHT, TIER_MEDIUM, TIER_LOOSE = "微型", "紧密型", "中等型", "松散型"


def community_subgraphs(G: nx.Graph, partition: dict) -> dict:
    """按划分拆出社区子图：{cid: subgraph}。"""
    buckets = {}
    for node, cid in partition.items():
        buckets.setdefault(cid, []).append(node)
    return {cid: G.subgraph(nodes).copy() for cid, nodes in buckets.items()}


def stratify_one(subG: nx.Graph, ratio_thr: float = 0.3, maxk_thr: int = 3,
                 size_thr: int = 2) -> dict:
    """对单个社区按论文判据分层（命中即停）。"""
    n = subG.number_of_nodes()
    if n <= size_thr:
        return {"tier": TIER_TINY, "n": n, "max_k": None, "core_ratio": None}
    kcore = nx.core_number(subG)
    max_k = max(kcore.values()) if kcore else 0
    core_nodes = [v for v, k in kcore.items() if k >= max_k] if max_k >= 1 else []
    ratio = len(core_nodes) / n if n else 0.0

    if max_k >= maxk_thr and ratio >= ratio_thr:
        tier = TIER_TIGHT
    elif max_k == 2 or (max_k >= maxk_thr and ratio < ratio_thr):
        tier = TIER_MEDIUM
    else:
        tier = TIER_LOOSE
    return {"tier": tier, "n": n, "max_k": max_k, "core_ratio": ratio,
            "core_nodes": core_nodes}


def stratify_all(G: nx.Graph, partition: dict, ratio_thr: float = 0.3,
                 maxk_thr: int = 3) -> dict:
    """全部社区分层。返回 {cid: 分层结果}。"""
    subs = community_subgraphs(G, partition)
    return {cid: stratify_one(sub, ratio_thr, maxk_thr) for cid, sub in subs.items()}


def top_communities(strata: dict, min_size: int = 20) -> list:
    """Top社区：紧密型或中等型且节点数 >= min_size，按节点数降序。"""
    top = []
    for cid, s in strata.items():
        if s["tier"] in (TIER_TIGHT, TIER_MEDIUM) and s["n"] >= min_size:
            top.append((cid, s))
    top.sort(key=lambda x: -x[1]["n"])
    return top


def label_input_terms(G: nx.Graph, partition: dict, cid: int, strata: dict,
                      global_freq: dict, top_n: int = 5) -> list:
    """标签输入词：max_k 核心层节点按社区内无权度降序前 top_n 位
    （同度按全局词频降序、再按字典序）。"""
    s = strata[cid]
    core = s.get("core_nodes", [])
    if not core:
        return []
    sub = G.subgraph([n for n, c in partition.items() if c == cid])
    deg = {v: sub.degree(v) for v in core}
    core_sorted = sorted(core, key=lambda v: (-deg[v], -global_freq.get(v, 0), v))
    return core_sorted[:top_n]


def sensitivity_scan(G: nx.Graph, partition: dict, min_size_base: int = 20,
                     ratio_base: float = 0.3, maxk_base: int = 3) -> dict:
    """论文 2.6 节敏感性扫描：21 组单变量组合 + 节点数门槛扫描。
    返回各组合下 Top 社区集合相对基准的变化（Jaccard 与被剔除社区）。"""
    base_strata = stratify_all(G, partition, ratio_base, maxk_base)
    base_top = {cid for cid, _ in top_communities(base_strata, min_size_base)}

    result = {"ratio_scan": [], "maxk_scan": [], "size_scan": []}
    for r in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
        st = stratify_all(G, partition, r, maxk_base)
        top = {cid for cid, _ in top_communities(st, min_size_base)}
        result["ratio_scan"].append({"ratio": r, "n_top": len(top),
                                     "jaccard_vs_base": _jac(top, base_top)})
    for mk in [2, 3, 4]:
        st = stratify_all(G, partition, ratio_base, mk)
        top = {cid for cid, _ in top_communities(st, min_size_base)}
        result["maxk_scan"].append({"maxk": mk, "n_top": len(top),
                                    "jaccard_vs_base": _jac(top, base_top)})
    for sz in [10, 15, 20, 25, 30, 40, 50]:
        top = {cid for cid, _ in top_communities(base_strata, sz)}
        result["size_scan"].append({"min_size": sz, "n_top": len(top),
                                    "jaccard_vs_base": _jac(top, base_top)})
    return result


def _jac(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b) if a | b else 1.0


def top_communities_relative(G: nx.Graph, partition: dict, strata: dict,
                             coverage: float = 0.95) -> list:
    """相对门槛 Top社区：紧密/中等型按规模降序，累计覆盖达 coverage 即止。
    解决绝对门槛（>=20节点）不随语料规模缩放的问题（用户校准意见，M1 采纳）。"""
    cand = top_communities(strata, min_size=1)
    cand.sort(key=lambda x: -x[1]["n"])
    total = G.number_of_nodes()
    acc, sel = 0, []
    for cid, s in cand:
        sel.append((cid, s))
        acc += s["n"]
        if total and acc >= coverage * total:
            break
    return sel
