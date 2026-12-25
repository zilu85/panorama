# -*- coding: utf-8 -*-
"""
模块 7/7：reportgen —— 全景图报告与兼容格式导出。

输出对应开发方案 3.3 节：
  1) 全景图报告（自包含 HTML：网络属性、社区气泡图、层级树、标签、效度证据、参数档案）
  2) VOSviewer 网络（Pajek .net + .clu 社区划分）
  3) 共现矩阵 CSV（供 SPSS/UCINET）
  4) 主题词频次表 CSV

层级归类（一级/二级主题）为 LLM 建议层，报告中标注建议来源，用户确认后生效
（对应方案 2.6 节：LLM 建议 + 人工确认）。
"""
from __future__ import annotations
import html
import json
import math
import os
from collections import Counter

import networkx as nx


# ────────────────────── 导出：矩阵 / 频次 / VOSviewer ──────────────────────

def export_matrix_csv(G: nx.Graph, path: str):
    """共现对称矩阵 CSV（对角线为词频）。供 SPSS/UCINET。"""
    nodes = sorted(G.nodes())
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("," + ",".join(f'"{n}"' for n in nodes) + "\n")
        for a in nodes:
            row = [f'"{a}"']
            for b in nodes:
                if a == b:
                    row.append(str(G.nodes[a].get("freq", 0)))
                elif G.has_edge(a, b):
                    row.append(str(G[a][b]["weight"]))
                else:
                    row.append("0")
            f.write(",".join(row) + "\n")


def export_freq_csv(freq: dict, path: str):
    """主题词频次表 CSV（降序）。"""
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("主题词,频次\n")
        for t, c in sorted(freq.items(), key=lambda x: -x[1]):
            f.write(f'"{t}",{c}\n')


def export_vosviewer(G: nx.Graph, partition: dict, path_base: str):
    """VOSviewer 导入格式：Pajek .net（网络）+ .clu（社区划分）。
    节点坐标用社区质心+扰动布局，导入即可见聚类色块。"""
    comms = {}
    for n, cid in partition.items():
        comms.setdefault(cid, []).append(n)
    # 简单确定性布局：社区圆环排布，社区内节点小圆环
    import random
    rng = random.Random(42)
    comm_ids = sorted(comms, key=lambda c: -len(comms[c]))
    pos = {}
    n_comms = len(comm_ids)
    big_R = 10 * max(1, n_comms)
    for ring, cid in enumerate(comm_ids):
        members = sorted(comms[cid])
        theta = 2 * math.pi * ring / max(n_comms, 1)
        cx, cy = big_R * math.cos(theta), big_R * math.sin(theta)
        r_in = 4 * math.sqrt(len(members)) + 2
        for i, n in enumerate(members):
            th2 = 2 * math.pi * i / len(members)
            rr = r_in * math.sqrt(rng.random())
            pos[n] = (cx + rr * math.cos(th2), cy + rr * math.sin(th2))
    with open(path_base + ".net", "w", encoding="utf-8") as f:
        f.write(f"*Vertices {G.number_of_nodes()}\n")
        idx = {}
        for i, n in enumerate(sorted(G.nodes()), 1):
            idx[n] = i
            x, y = pos.get(n, (0, 0))
            f.write(f'{i} "{n}" {x:.3f} {y:.3f}\n')
        f.write(f"*Edges {G.number_of_edges()}\n")
        for a, b, d in G.edges(data=True):
            f.write(f"{idx[a]} {idx[b]} {d['weight']}\n")
    with open(path_base + ".clu", "w", encoding="utf-8") as f:
        f.write(f"*Vertices {G.number_of_nodes()}\n")
        for n in sorted(G.nodes()):
            f.write(f"{partition[n]}\n")




def export_gephi(G: nx.Graph, partition: dict, path: str):
    """Gephi 原生格式（GEXF）：节点带 community 属性与词频，导入即按社区着色。
    连通分量置为 0-1 间布局坐标（Gephi ForceAtlas2 可再优化）。"""
    import math, random
    rng = random.Random(42)
    comms = {}
    for n, cid in partition.items():
        comms.setdefault(cid, []).append(n)
    # 确定性布局：社区环+内部环
    comm_ids = sorted(comms, key=lambda c: -len(comms[c]))
    pos = {}
    R = 10 * max(1, len(comm_ids))
    for ring, cid in enumerate(comm_ids):
        members = sorted(comms[cid])
        th = 2 * math.pi * ring / max(1, len(comm_ids))
        cx, cy = R * math.cos(th), R * math.sin(th)
        r_in = 4 * math.sqrt(len(members)) + 2
        for i, n in enumerate(members):
            t2 = 2 * math.pi * i / len(members)
            rr = r_in * math.sqrt(rng.random())
            pos[n] = (cx + rr * math.cos(t2), cy + rr * math.sin(t2))
    H = nx.Graph()
    for n in G.nodes():
        H.add_node(n, freq=G.nodes[n].get("freq", 0), community=partition[n],
                   x=pos[n][0], y=pos[n][1])
    for a, b, d in G.edges(data=True):
        H.add_edge(a, b, weight=d["weight"])
    nx.write_gexf(H, path)


# ────────────────────── 社区气泡布局（确定性圆填充） ──────────────────────

def _worst_ratio(row: list, w: float) -> float:
    """行的最差纵横比（Bruls et al. 2000 squarified treemap）。"""
    s = sum(row)
    mx, mn = max(row), min(row)
    return max((w * w * mx) / (s * s), (s * s) / (w * w * mn))


def squarify(vals: list, x0: float, y0: float, w: float, h: float) -> list:
    """矩形树图布局（squarified treemap, Bruls et al. 2000）。
    vals: 面积值列表（自动归一化到 w*h）；返回 [(原始索引, x, y, w, h), ...]。"""
    order = sorted(range(len(vals)), key=lambda i: -vals[i])
    total = sum(vals)
    # 归一化到画布面积（纵横比优化要求面积口径一致）
    a = [vals[i] / total * (w * h) for i in order]
    rects = []
    rx, ry, rw, rh = x0, y0, w, h
    i = 0
    while i < len(a):
        short = min(rw, rh)
        vertical = rw >= rh
        row = [a[i]]
        j = i + 1
        while j < len(a):
            if _worst_ratio(row + [a[j]], short) <= _worst_ratio(row, short):
                row.append(a[j])
                j += 1
            else:
                break
        s = sum(row)
        thick = s / short
        if vertical:
            xx = rx + rw - thick
            yy = ry
            for k, val in enumerate(row):
                hh = val / s * rh
                rects.append((order[i + k], xx, yy, thick, hh))
                yy += hh
            rw -= thick
        else:
            yy = ry + rh - thick
            xx = rx
            for k, val in enumerate(row):
                ww = val / s * rw
                rects.append((order[i + k], xx, yy, ww, thick))
                xx += ww
            rh -= thick
        i = j
    return rects


# ────────────────────── HTML 全景图报告 ──────────────────────

_TIER_COLOR = {"紧密型": "#2E86C1", "中等型": "#58A6D6", "松散型": "#A9CCE3", "微型": "#D6EAF8"}


def pick_representative_papers(recs: list, corpus: list, G, partition: dict,
                               top: list, k: int = 5) -> dict:
    """为每个 Top 社区选取代表性文献（确定性算法，不依赖 LLM）。

    打分口径：score = Σ deg(t)，t ∈ 文献主题词集 ∩ 社区内度数前 10 的主题词。
    含义：一篇文献覆盖的社区核心词越多、核心词在网络中越中心，越能代表该社区的研究重点。
    同分按 PMID 递减排序（较新文献优先）。返回 {cid: [{pmid,title,journal,year,score,n_hit}]}。
    """
    deg = dict(G.degree())
    comm_terms = {}
    for t, c in partition.items():
        comm_terms.setdefault(c, []).append((deg.get(t, 0), t))
    for c in list(comm_terms):
        comm_terms[c] = [t for d0, t in sorted(comm_terms[c], reverse=True)[:10]]
    rec_by_pmid = {str(r.get("PMID", "")): r for r in recs}
    doc_terms = {d["pmid"]: set(d["terms"]) for d in corpus}
    out = {}
    for cid, _s in top:
        cterms = set(comm_terms.get(cid, []))
        if not cterms:
            continue
        scored = []
        for pmid, tset in doc_terms.items():
            hit = tset & cterms
            if not hit:
                continue
            rec = rec_by_pmid.get(pmid, {})
            scored.append({
                "pmid": pmid,
                "title": rec.get("TI", ""),
                "journal": rec.get("JT", "") or rec.get("TA", ""),
                "year": str(rec.get("DP", ""))[:4],
                "score": sum(deg.get(t, 0) for t in hit),
                "n_hit": len(hit),
            })
        scored.sort(key=lambda x: (-x["score"],
                                   -int(x["pmid"]) if str(x["pmid"]).isdigit() else 0))
        out[cid] = scored[:k]
    return out


def export_papers_csv(papers: dict, path: str):
    """代表性文献表 CSV（utf-8-sig，Excel 直开）。"""
    import csv
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["社区", "篇序", "代表度得分", "命中社区核心词数",
                    "标题", "期刊", "年份", "PMID", "PubMed 链接"])
        for cid in sorted(papers, key=lambda c: -len(papers[c])):
            for i, p in enumerate(papers[cid], 1):
                w.writerow([f"社区{cid}", i, p["score"], p["n_hit"],
                            p["title"], p["journal"], p["year"], p["pmid"],
                            f"https://pubmed.ncbi.nlm.nih.gov/{p['pmid']}/"])


def render_html_report(out_path: str, title: str, archive: dict, health: dict,
                       net: dict, det: dict, strata: dict, top: list,
                       labels: list, validity: list = None,
                       hierarchy: dict = None, params: dict = None,
                       footnotes: list = None, papers: dict = None,
                       viz_href: str = None):
    """生成自包含 HTML 全景图报告。

    top: [(cid, strata[cid]), ...]；labels: labeler 产出列表（含 parsed）；
    hierarchy: {"一级主题": {"二级主题": [cid, ...]}}（LLM 建议，用户可改）。
    """
    def esc(s):
        return html.escape(str(s)) if s is not None else ""

    cid_label = {l["cid"]: l for l in labels}
    sizes = {cid: s["n"] for cid, s in top}
    cids_sorted = sorted(sizes, key=lambda c: -sizes[c])
    total_n = sum(sizes.values())

    # 社区树图（面积∝社区词数，squarify）
    W, H = 960, 560
    rects = squarify([sizes[c] for c in cids_sorted], 4, 4, W - 8, H - 8)
    cells = []
    for pos, x, y, w, h in rects:
        cid = cids_sorted[pos]
        s = strata[cid]
        lab = cid_label.get(cid, {})
        zh = (lab.get("parsed", {}) or {}).get("best_chain_zh", "")
        color = _TIER_COLOR.get(s["tier"], "#CCC")
        cells.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                     f'fill="{color}" stroke="#1A5276" stroke-width="1.5"/>')
        if w > 46 and h > 30:
            zl = zh if len(zh) <= max(10, int(w / 13)) else zh[:max(10, int(w / 13))] + "…"
            nlines = 2 if (h > 52 and w > 120) else 1
            t1 = f'<text x="{x + 6:.1f}" y="{y + 16:.1f}" class="bt">{cid}·{s["n"]}词·{esc(s["tier"])}</text>'
            cells.append(t1)
            if nlines == 2 and zl:
                cells.append(f'<text x="{x + 6:.1f}" y="{y + 32:.1f}" class="bl">{esc(zl)}</text>')
            elif zh and w > 120 and h > 30:
                cells.append(f'<text x="{x + 6:.1f}" y="{y + 30:.1f}" class="bl">{esc(zl)}</text>')
    svg = (f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">'
           + "".join(cells) + "</svg>")

    # 层级树（LLM 建议或平铺）
    tree_rows = []
    if hierarchy:
        for lv1, subs in hierarchy.items():
            tree_rows.append(f'<div class="lv1">▣ {esc(lv1)}</div>')
            for lv2, cids in subs.items():
                tree_rows.append(f'<div class="lv2">├ {esc(lv2)}</div>')
                for cid in cids:
                    lab = cid_label.get(cid, {})
                    zh = (lab.get("parsed", {}) or {}).get("best_chain_zh", "")
                    tree_rows.append(f'<div class="lv3">│ &nbsp;<b>社区{cid}</b>（{sizes.get(cid,0)}词）— {esc(zh)}</div>')
        tree_rows.append('<div class="note">层级归类为 LLM 建议（提示词与模型版本见参数档案），用户确认后生效。</div>')
    else:
        for cid in cids_sorted:
            lab = cid_label.get(cid, {})
            zh = (lab.get("parsed", {}) or {}).get("best_chain_zh", "")
            tree_rows.append(f'<div class="lv3"><b>社区{cid}</b>（{sizes[cid]}词，{strata[cid]["tier"]}）— {esc(zh)}</div>')

    # 社区明细卡
    cards = []
    for cid in cids_sorted:
        s = strata[cid]
        lab = cid_label.get(cid, {})
        p = lab.get("parsed", {}) or {}
        terms = lab.get("input_terms", [])
        pl = (papers or {}).get(cid, [])
        if pl:
            pl_html = "<ol class='papers'>" + "".join(
                f'<li>{esc(p2["title"])}<span class="pj"> — {esc(p2["journal"])}, '
                f'{esc(p2["year"])} · <a href="https://pubmed.ncbi.nlm.nih.gov/{esc(p2["pmid"])}/" '
                f'target="_blank">PMID:{esc(p2["pmid"])}</a></span></li>'
                for p2 in pl) + "</ol>"
            pl_html = (f'<p class="note">代表性文献（按主题词与社区核心词的重合度+中心度加权选取，'
                       f'共 {len(pl)} 篇）：</p>{pl_html}')
        else:
            pl_html = ""
        cards.append(f'''<div class="card">
<h4>社区{cid} <span class="pill" style="background:{_TIER_COLOR.get(s['tier'],'#CCC')}">{esc(s["tier"])}</span></h4>
<p><b>规模</b> {s["n"]} 词 · <b>max_k</b> {s["max_k"]} · <b>核心比例</b> {s["core_ratio"]}</p>
<p><b>标签输入词</b> {esc("、".join(terms))}</p>
<p><b>语义链</b> EN: {esc(p.get("best_chain_en",""))}<br>ZH: {esc(p.get("best_chain_zh",""))}
&nbsp;<span class="rel">[{esc(p.get("relation",""))}]</span></p>{pl_html}</div>''')

    # 效度证据
    val_rows = ""
    if validity:
        for v in validity:
            val_rows += (f'<tr><td>社区{esc(v.get("cid"))}</td><td>{esc(v.get("score"))}/5</td>'
                         f'<td>{esc(str(v.get("summary"))[:120])}</td></tr>')
        val_html = f'''<h3>内容层效度证据（GLM 社区级评价，1-5 点 Likert）</h3>
<table><tr><th>社区</th><th>评分</th><th>文献主题归纳（节选）</th></tr>{val_rows}</table>'''
    else:
        val_html = '<p class="note">内容层效度评价未运行（可选步骤）。</p>'

    foot = "".join(f'<p class="note">{esc(f)}</p>' for f in (footnotes or []))
    pr = params or {}

    doc = f'''<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>{esc(title)}</title><style>
body{{font-family:"Microsoft YaHei","PingFang SC",sans-serif;margin:0;background:#F5F8FC;color:#1a1a1a}}
.wrap{{max-width:1020px;margin:0 auto;padding:28px 20px 60px}}
h1{{color:#1A5276;border-bottom:3px solid #2E86C1;padding-bottom:10px;font-size:24px}}
h2{{color:#1A5276;margin-top:36px;font-size:19px;border-left:5px solid #2E86C1;padding-left:10px}}
h3{{color:#1A5276;font-size:16px}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:14px}}
th{{background:#2E86C1;color:#fff;padding:7px 9px;text-align:left}}
td{{border-bottom:1px solid #D0DDE8;padding:7px 9px}}
svg{{background:#fff;border:1px solid #D0DDE8;width:100%}}
.bt{{font-size:12px;font-weight:bold;fill:#154360}}
.bl{{font-size:10.5px;fill:#154360}}
.card{{background:#fff;border:1px solid #D0DDE8;border-left:4px solid #2E86C1;padding:10px 14px;margin:10px 0}}
.card h4{{margin:4px 0;color:#1A5276}}
.pill{{color:#fff;font-size:12px;padding:2px 8px;border-radius:10px;margin-left:6px}}
.rel{{color:#707070;font-size:12px}}
.lv1{{font-size:16px;font-weight:bold;color:#1A5276;margin-top:10px}}
.lv2{{font-size:14.5px;margin-left:18px;color:#21618C}}
.lv3{{font-size:14px;margin-left:36px}}
.meta{{background:#EDF3F8;padding:10px 14px;font-size:13px;border-radius:4px}}
.note{{color:#555;font-size:12.5px;margin-top:6px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px}}
.papers{{margin:4px 0 0 18px;padding:0;font-size:13.5px}}
.papers li{{margin:5px 0}}
.pj{{color:#21618C;font-size:12.5px}}
.vizbtn{{display:inline-block;background:#27AE60;color:#fff;padding:8px 18px;border-radius:4px;
text-decoration:none;margin-top:8px;font-size:14px}}
</style></head><body><div class="wrap">
<h1>{esc(title)}</h1>
<div class="meta"><b>检索式</b> {esc(archive.get("query"))}<br>
<b>执行时间</b> {esc(archive.get("executed_at"))} · <b>命中/入库</b> {archive.get("esearch_count")}/{archive.get("n_records_parsed")} 篇 ·
<b>口径</b> {esc(pr.get("aperture"))} · <b>阈值</b> min_freq={pr.get("min_freq")}, min_co={pr.get("min_co")} · <b>种子</b> {pr.get("seed")} · 引擎 {esc(pr.get("version"))}<br>
{'<a class="vizbtn" href="' + esc(viz_href) + '" target="_blank">🌐 打开交互式网络可视化（VOSviewer 风格）</a>' if viz_href else ''}</div>

<h2>一、语料体检</h2>
<table><tr><th>指标</th><th>数值</th></tr>
<tr><td>记录总数</td><td>{health.get("n_records")}</td></tr>
<tr><td>无 MeSH 记录</td><td>{health.get("no_mesh_records")}（{health.get("no_mesh_ratio"):.1%}）</td></tr>
<tr><td>平均主题词数 / 主要主题词数（每篇）</td><td>{health.get("mean_mesh_per_doc"):.1f} / {health.get("mean_major_per_doc"):.1f}</td></tr>
<tr><td>特征词出现 TOP</td><td>{esc("、".join(f"{k}({v})" for k,v in list(health.get("check_tag_freq_top",{}).items())[:6]))}</td></tr></table>

<h2>二、网络属性与社区检验</h2>
<table><tr><th>指标</th><th>数值</th></tr>
<tr><td>节点 / 边</td><td>{net.get("n_nodes")} / {net.get("n_edges")}</td></tr>
<tr><td>巨片占比 / 模块度 Q</td><td>{net.get("giant_ratio")} / {det.get("Q"):.4f}</td></tr>
<tr><td>社区数 / 规模 Gini</td><td>{len(set(det.get("partition",{}).values()))} / {esc(pr.get("gini"))}</td></tr>
<tr><td>排列检验</td><td>{esc(pr.get("perm_text","未运行"))}</td></tr>
<tr><td>多种子稳定性</td><td>{esc(pr.get("stab_text","未运行"))}</td></tr></table>

<h2>三、社区全景图（矩形面积∝社区词数，Top {len(top)} 社区覆盖 {esc(pr.get("coverage_text","95%"))}）</h2>
{svg}<p class="note">颜色：■紧密型 ■中等型 ■松散型 ■微型（按结构分层着色）</p>

<h2>四、主题层级树</h2>
{''.join(tree_rows)}

<h2>五、Top 社区明细与语义链标签</h2>
<div class="grid">{''.join(cards)}</div>

<h2>六、效度证据</h2>
{val_html}

<h2>七、档案与可复现性</h2>
<p class="note">特征词过滤已启用（{esc(pr.get("check_tags_n",""))} 词）；主划分 seed={pr.get("seed")}；
本报告由 BICOMB-Panorama 引擎自动生成，标签与层级树为 GLM 输出（模型与提示词随档案存档），
效度证据随附；引用本报告请附检索式档案。</p>
{foot}
</div></body></html>'''
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
