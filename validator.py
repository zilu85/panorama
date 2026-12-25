# -*- coding: utf-8 -*-
"""
模块 6/7：validator —— 效度检验（结构层 + 内容层）。

结构层：排列检验（communitier.permutation_test）与多种子稳定性，随流水线输出。
内容层（论文 2.8 节口径）：对每个 Top 社区，用度序前 10 位关键词反查文献库，
每社区随机抽取 50 篇（随机种子 = 42 + 社区编号），GLM 阅读标题与摘要前 300 字
归纳主题，与社区标签按 1-5 点 Likert 量表比对
（5=完全相同，4=高度相似，3=有重叠但侧重不同，2=仅有关联，1=完全不相关）。
人工双评分复核通道：同源抽样每社区 10 篇，评分者间二次加权 Kappa 与
人工-模型 Spearman 相关在人工评分数据导入后计算（pandas/scipy）。
"""
from __future__ import annotations
import random

LIKERT_ANCHORS = {
    5: "完全相同", 4: "高度相似", 3: "有重叠但侧重不同",
    2: "仅有关联", 1: "完全不相关",
}


def sample_docs_for_community(corpus: list, community_nodes: list, top_degree_terms: list,
                              n_docs: int = 50, seed_base: int = 42, cid: int = 0) -> list:
    """反查抽样：社区度序前10位关键词命中文献 → 随机抽取 n_docs 篇。"""
    term_set = set(top_degree_terms)
    hits = [d for d in corpus if term_set & set(d["terms"])]
    rng = random.Random(seed_base + cid)
    rng.shuffle(hits)
    return hits[:n_docs]


def build_rating_prompt(label_zh: str, label_en: str, papers: list) -> str:
    """构建 GLM 社区级一致性评价提示词。"""
    items = []
    for i, d in enumerate(papers, 1):
        title = (d.get("title") or "").strip()
        abstract = (d.get("abstract") or "").strip()[:300]
        items.append(f"[{i}] 标题：{title}\n摘要（前300字）：{abstract}")
    return (
        f"某文献共现网络社区的标签为：\n英文：{label_en}\n中文：{label_zh}\n\n"
        f"以下是从该社区抽取的 {len(papers)} 篇文献的标题与摘要：\n"
        + "\n\n".join(items)
        + "\n\n请你先归纳这批文献的共同主题，再与社区标签比对，"
        "按 1-5 点 Likert 量表评定标签与文献主题的一致性"
        "（5=完全相同，4=高度相似，3=有重叠但侧重不同，2=仅有关联，1=完全不相关）。\n"
        '只输出 JSON：{"summary": "文献主题归纳", "score": 1-5, "reason": "评分理由"}'
    )


def rate_label(label_zh: str, label_en: str, papers: list, cid: int = 0) -> dict:
    """调用 GLM 完成单社区标签一致性评价（模型自评层）。"""
    from . import labeler
    prompt = build_rating_prompt(label_zh, label_en, papers)
    result = labeler.call_glm(prompt)
    result["cid"] = cid
    return result


def extract_top_degree_terms(G, partition: dict, cid: int, top_n: int = 10) -> list:
    """社区内按无权度降序取前 top_n 位关键词（反查用，区别于标签输入的前5位）。"""
    nodes = [n for n, c in partition.items() if c == cid]
    sub = G.subgraph(nodes)
    deg = dict(sub.degree())
    ordered = sorted(deg.items(), key=lambda x: (-x[1], x[0]))
    return [v for v, _ in ordered[:top_n]]
