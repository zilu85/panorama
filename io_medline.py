# -*- coding: utf-8 -*-
"""
BICOMB-Panorama（领域全景图）核心引擎 —— 模块 1/7：medmesh-io
PubMed MEDLINE 记录加载与 MeSH 主题词抽取（四种统计口径）。

口径定义（对应开发方案 2.2 节）：
  T1  主要主题词·不带副主题词   仅星号标记的描述词，剥离副主题词
  T2  主要主题词·带副主题词     星号描述词及其副主题词构成的复合概念单元
  T3  全部主题词·不带副主题词   全部描述词（主要+次要），剥离副主题词
  T4  全部主题词·带副主题词     全部描述词/副主题词复合概念单元

MEDLINE MH 字段约定：星号（*）标记主要主题词（可出现在描述词或副主题词上），
斜杠（/）连接描述词与副主题词。解析规则：先按星号识别主要/次要属性，
再按斜杠拆分描述词与副主题词。
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field

APERTURES = ("T1", "T2", "T3", "T4")

# NLM 特征词（check tags）：人口学/物种标引词，非研究概念。默认过滤（可配置关闭）。
# 依据：M1 校准实验实测——这些词在 SSII 语料中连接几乎所有节点
# （Humans 度数 828/899），压制模块度（Q 0.2074→过滤后 0.3525）。
CHECK_TAGS = {
    "Humans", "Animals", "Male", "Female", "Adult", "Young Adult", "Middle Aged",
    "Aged", "Aged, 80 and over", "Adolescent", "Child", "Child, Preschool",
    "Infant", "Pregnancy",
}

APERTURE_NAMES = {
    "T1": "主要主题词·不带副主题词",
    "T2": "主要主题词·带副主题词",
    "T3": "全部主题词·不带副主题词",
    "T4": "全部主题词·带副主题词",
}


@dataclass
class Doc:
    """一篇文献的主题词抽取结果。"""
    pmid: str
    title: str = ""
    abstract: str = ""
    journal: str = ""
    pub_date: str = ""
    major_terms: list = field(default_factory=list)      # 主要描述词（剥离副主题词）
    minor_terms: list = field(default_factory=list)      # 次要描述词（剥离副主题词）
    major_pairs: list = field(default_factory=list)      # 主要口径复合单元（Desc 或 Desc/Qual）
    all_pairs: list = field(default_factory=list)        # 全部口径复合单元（Desc 或 Desc/Qual）
    n_mesh_total: int = 0                                # 原始 MH 条目数


def _parse_mh_entry(entry: str):
    """解析单条 MH 字段，返回 (descriptor, qualifier|None, is_major_descriptor, is_major_qualifier)。"""
    entry = entry.strip()
    desc_major = entry.startswith("*")
    if desc_major:
        entry = entry[1:]
    if "/" in entry:
        desc, qual = entry.split("/", 1)
        qual_major = qual.startswith("*")
        if qual_major:
            qual = qual[1:]
        return desc.strip(), qual.strip() or None, desc_major, qual_major
    return entry.strip(), None, desc_major, False


def extract_terms(mh_list) -> dict:
    """从 MH 字段列表抽取四口径词集。

    返回 {"T1": set, "T2": set, "T3": set, "T4": set}，
    T1/T3 为描述词集合，T2/T4 为复合概念单元集合（无副主题词时退化为描述词）。
    """
    t1, t3, t2, t4 = set(), set(), set(), set()
    for entry in mh_list or []:
        desc, qual, desc_major, _ = _parse_mh_entry(entry)
        if not desc:
            continue
        t3.add(desc)
        t4.add(f"{desc}/{qual}" if qual else desc)
        if desc_major:
            t1.add(desc)
            t2.add(f"{desc}/{qual}" if qual else desc)
    return {"T1": t1, "T2": t2, "T3": t3, "T4": t4}


def doc_from_record(rec: dict) -> Doc:
    """从结构化 MEDLINE 记录构建 Doc。"""
    mh = rec.get("MH", [])
    if isinstance(mh, str):
        mh = [mh] if mh else []
    terms = extract_terms(mh)
    return Doc(
        pmid=str(rec.get("PMID", "")),
        title=rec.get("TI", ""),
        abstract=rec.get("AB", ""),
        journal=rec.get("JT", "") or rec.get("TA", ""),
        pub_date=rec.get("DP", ""),
        major_terms=sorted(terms["T1"]),
        minor_terms=sorted(terms["T3"] - terms["T1"]),
        major_pairs=sorted(terms["T2"]),
        all_pairs=sorted(terms["T4"]),
        n_mesh_total=len(mh),
    )


def load_records_json(path: str) -> list:
    """加载已结构化的 MEDLINE 记录 JSON（PMID/TI/AB/JT/DP/MH 等字段）。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_corpus(records: list, aperture: str = "T3",
                 drop_check_tags: bool = True, check_tags=None) -> list:
    """构建指定口径的语料：每篇文献一个主题词列表。

    口径 → 词集映射：T1->major_terms，T2->major_pairs，T3->全部描述词，T4->all_pairs
    """
    if aperture not in APERTURES:
        raise ValueError(f"口径必须是 {APERTURES} 之一")
    tags = CHECK_TAGS if check_tags is None else set(check_tags)
    docs = [doc_from_record(r) for r in records]
    out = []
    for d in docs:
        if aperture == "T3":
            terms = d.major_terms + d.minor_terms          # 全部描述词
        elif aperture == "T1":
            terms = d.major_terms
        elif aperture == "T2":
            terms = d.major_pairs
        else:
            terms = d.all_pairs
        if drop_check_tags:
            # 复合单元（Desc/Qual）按描述词部分匹配，防止 "Female/psychology" 之类漏滤
            terms = [t for t in terms if t.split("/")[0].strip() not in tags]
        out.append({"pmid": d.pmid, "title": d.title, "abstract": d.abstract,
                    "terms": terms, "n_mesh": d.n_mesh_total})
    return out


def aperture_stats(corpus: list) -> dict:
    """语料级统计：词表规模、每篇词数分布、空记录计数。"""
    freq = {}
    per_doc = []
    empty = 0
    for d in corpus:
        terms = set(d["terms"])
        per_doc.append(len(terms))
        if not terms:
            empty += 1
        for t in terms:
            freq[t] = freq.get(t, 0) + 1
    per_doc.sort()
    n = len(per_doc) or 1
    return {
        "n_docs": len(corpus),
        "vocab_size": len(freq),
        "empty_docs": empty,
        "mean_terms_per_doc": sum(per_doc) / n,
        "median_terms_per_doc": per_doc[n // 2],
        "term_freq": freq,
    }
