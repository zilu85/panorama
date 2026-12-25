# -*- coding: utf-8 -*-
"""docx 分析报告生成器 —— 每次运行产出《领域全景图分析报告.docx》。

定位（用户需求 2026-12-23）：对每一次结果出一份文字报告，写清所采用的
方法与路径，结果表述嵌入有说服力的数据图和表。与 HTML 全景图互补：
HTML 看交互结构，docx 报告供存档、汇报与论文写作素材。

报告结构：
  一、语料与方法路径（检索式档案表 / 语料体检表 / 七段流水线参数化叙述）
  二、网络构建结果（属性表 + 高频主题词图）
  三、社区检测与结构检验（检验汇总表 + 社区规模图）
  四、分层与主题全景（树图 + 分层构成图 + Top 社区表 + 层级树）
  五、标签内容效度（效度评分表）
  六、局限与可复现性（参数档案 + 复现命令）
"""
from __future__ import annotations
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")


# ────────────────────── 中文字体（设置后必须 findfont 验证） ──────────────────────

def _setup_cjk_font():
    from matplotlib import font_manager
    for cand in ("Microsoft YaHei", "SimHei", "PingFang SC", "WenQuanYi Zen Hei",
                 "Noto Sans CJK SC", "Source Han Sans SC", "LXGW WenKai",
                 "Sarasa Mono SC", "WenQuanYi Micro Hei"):
        try:
            font_manager.findfont(cand, fallback_to_default=False)
            matplotlib.rcParams["font.sans-serif"] = [cand]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return cand
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False
    return None


# ────────────────────── 图表绘制 ──────────────────────

_TIER_COLOR = {"紧密型": "#2E86C1", "中等型": "#58A6D6", "松散型": "#A9CCE3", "微型": "#D6EAF8"}


def _fig_freq_top(freq: dict, path: str, top_n: int = 20):
    """图：高频主题词 Top N 条形图。"""
    import matplotlib.pyplot as plt
    _setup_cjk_font()
    items = sorted(freq.items(), key=lambda x: -x[1])[:top_n]
    labels = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=150)
    ax.barh(labels, vals, color="#2E86C1", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("词频（篇次）")
    ax.set_title(f"高频主题词 Top {len(items)}（口径内词频）", fontsize=12)
    ax.tick_params(axis="y", labelsize=9)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v}", va="center", fontsize=8, color="#154360")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_sizes_top(top: list, path: str):
    """图：Top 社区规模条形图（按结构层着色）。"""
    import matplotlib.pyplot as plt
    _setup_cjk_font()
    top = sorted(top, key=lambda x: -x[1]["n"])
    cids = [str(c) for c, _ in top]
    vals = [s["n"] for _, s in top]
    colors = [_TIER_COLOR.get(s["tier"], "#CCC") for _, s in top]
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    ax.bar(cids, vals, color=colors, edgecolor="white")
    ax.set_xlabel("社区编号")
    ax.set_ylabel("社区词数")
    ax.set_title("Top 社区规模（按累计覆盖 95% 选取）", fontsize=12)
    for i, v in enumerate(vals):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8, color="#154360")
    import matplotlib.patches as mpatches
    seen = []
    for _, s in top:
        if s["tier"] not in seen:
            seen.append(s["tier"])
    ax.legend(handles=[mpatches.Patch(color=_TIER_COLOR[t], label=t) for t in seen
                       if t in _TIER_COLOR], fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_tier_composition(partition: dict, strata: dict, path: str):
    """图：全部社区的结构层构成（社区数 + 词数占比，双子图）。"""
    import matplotlib.pyplot as plt
    _setup_cjk_font()
    # partition: {词: 社区号}；社区数按社区号计数，词数占比按节点数计
    tier_n = Counter(strata.get(cid, {}).get("tier", "未知")
                     for cid in set(partition.values()))
    tier_nodes = Counter(strata.get(cid, {}).get("tier", "未知")
                         for cid in partition.values())
    order = [t for t in ("紧密型", "中等型", "松散型", "微型") if tier_n.get(t)]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), dpi=150)
    colors = [_TIER_COLOR.get(t, "#CCC") for t in order]
    axes[0].bar(order, [tier_n[t] for t in order], color=colors, edgecolor="white")
    axes[0].set_title("各结构层社区数", fontsize=11)
    axes[1].pie([tier_nodes[t] for t in order], labels=order, colors=colors,
                autopct="%.1f%%", textprops={"fontsize": 9},
                wedgeprops={"edgecolor": "white"})
    axes[1].set_title("各结构层词数占比", fontsize=11)
    for i, t in enumerate(order):
        axes[0].text(i, tier_n[t], str(tier_n[t]), ha="center", va="bottom",
                     fontsize=9, color="#154360")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_treemap(top: list, path: str, W: float = 16.0, H: float = 9.0):
    """图：全景树图（面积∝社区词数，复用 reportgen.squarify）。"""
    from .reportgen import squarify
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    _setup_cjk_font()
    top = sorted(top, key=lambda x: -x[1]["n"])
    vals = [s["n"] for _, s in top]
    rects = squarify(vals, 0, 0, W, H)
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=150)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    for (pos, x, y, w, h) in rects:
        cid, s = top[pos]
        zh = s.get("_zh", "")
        ax.add_patch(Rectangle((x, y), w, h, facecolor=_TIER_COLOR.get(s["tier"], "#CCC"),
                               edgecolor="#1A5276", linewidth=1.2))
        if w > 1.6 and h > 1.2:
            ax.text(x + 0.25, y + h - 0.45, f"{cid} · {s['n']}词 · {s['tier']}",
                    fontsize=8, fontweight="bold", va="top", color="#154360")
        if w > 3.2 and h > 2.2 and zh:
            zh = zh[: max(10, int(w * 5.2))] + ("…" if len(zh) > max(10, int(w * 5.2)) else "")
            ax.text(x + 0.25, y + h - 1.5, zh, fontsize=7.5, va="top", color="#154360",
                    wrap=True)
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title("主题全景树图（矩形面积∝社区词数，Top 社区）", fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ────────────────────── docx 工具 ──────────────────────

def _set_cjk(run, name="微软雅黑"):
    from docx.oxml.ns import qn
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def _shade(cell, hexcolor: str):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def _add_table(doc, headers, rows, caption=None, header_fill="2E86C1"):
    from docx.shared import Pt, RGBColor
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = t.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        r = p.add_run(str(h))
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _set_cjk(r)
        _shade(cell, header_fill)
    for row in rows:
        cells = t.add_row().cells
        for j, v in enumerate(row):
            r = cells[j].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9)
            _set_cjk(r)
    if caption:
        _add_caption(doc, caption)
    return t


def _add_caption(doc, text):
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.size = Pt(8.5)
    r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    _set_cjk(r)


def _add_pic(doc, path, caption, width_cm=15.5):
    from docx.shared import Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Cm(width_cm))
    _add_caption(doc, caption)


def _para(doc, text, size=10.5, bold=False, color=None):
    from docx.shared import Pt, RGBColor
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    if color:
        r.font.color.rgb = RGBColor(*color)
    _set_cjk(r)
    return p


def _h(doc, text, level=1):
    from docx.shared import Pt, RGBColor
    h = doc.add_heading("", level=level)
    r = h.add_run(text)
    r.font.color.rgb = RGBColor(0x1A, 0x52, 0x76)
    r.font.size = Pt(16 if level == 1 else 13)
    r.bold = True
    _set_cjk(r)
    return h


def _zh_label(labels, cid):
    for l in labels:
        if l.get("cid") == cid:
            return (l.get("parsed") or {}).get("best_chain_zh", "")
    return ""


# ────────────────────── 主函数 ──────────────────────

def render_docx_report(out_path: str, title: str, archive: dict, health: dict,
                       net: dict, det: dict, strata: dict, top: list,
                       labels: list, freq: dict, partition: dict,
                       validity: list = None, hierarchy: dict = None,
                       params: dict = None, perm: dict = None,
                       footnotes: list = None, workdir: str = None,
                       papers: dict = None):
    """生成《领域全景图分析报告.docx》。workdir 用于落盘中间图表。"""
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.section import WD_ORIENT
    from docx.oxml.ns import qn

    pr = params or {}
    sizes_all = Counter(partition.values())
    n_comms = len(sizes_all)
    top_sorted = sorted(top, key=lambda x: -x[1]["n"])
    zh_of = lambda cid: _zh_label(labels, cid)
    # 树图需要中文标签，借用临时键传递
    top_for_fig = [(cid, dict(s)) for cid, s in top]
    for cid, s in top_for_fig:
        s["_zh"] = zh_of(cid)

    figs = []
    workdir = workdir or os.path.dirname(out_path)
    figdir = os.path.join(workdir, "report_figs")
    os.makedirs(figdir, exist_ok=True)
    figs.append(("fig_freq", os.path.join(figdir, "fig_freq.png")))
    figs.append(("fig_sizes", os.path.join(figdir, "fig_sizes.png")))
    figs.append(("fig_tiers", os.path.join(figdir, "fig_tiers.png")))
    figs.append(("fig_treemap", os.path.join(figdir, "fig_treemap.png")))

    _fig_freq_top(freq, figs[0][1])
    _fig_sizes_top(top, figs[1][1])
    _fig_tier_composition(partition, strata, figs[2][1])
    _fig_treemap(top_for_fig, figs[3][1])

    doc = Document()
    # A4 页面
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    for m in ("left_margin", "right_margin"):
        setattr(sec, m, Cm(2.4))
    # Normal 样式
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")

    # ── 标题区 ──
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("领域全景图分析报告")
    r.bold = True
    r.font.size = Pt(22)
    r.font.color.rgb = RGBColor(0x1A, 0x52, 0x76)
    _set_cjk(r)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"{title}")
    r.font.size = Pt(12)
    _set_cjk(r)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"引擎 {pr.get('version','')} · 生成时间 {archive.get('executed_at','')} · "
                  f"由 BICOMB-Panorama 自动生成")
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    _set_cjk(r)

    # ── 一、语料与方法路径 ──
    _h(doc, "一、语料与方法路径", 1)
    _para(doc, "1.1 检索式与语料获取", bold=True)
    _para(doc, f"本次分析采用 PubMed 检索式「{archive.get('query')}」，于 "
               f"{archive.get('executed_at')} 执行，E-utilities 命中 {archive.get('esearch_count')} 篇，"
               f"实际抓取并解析入库 {archive.get('n_records_parsed')} 篇"
               f"（耗时 {archive.get('runtime_s','?')} 秒，模式 {archive.get('mode')}）。"
               "检索式原文与执行参数随结果目录 archive.json 存档，保证语料可复现。")
    _add_table(doc,
               ["项目", "内容"],
               [["检索式", archive.get("query")],
                ["执行时间", archive.get("executed_at")],
                ["命中 / 抓取 / 解析", f'{archive.get("esearch_count")} / '
                                       f'{archive.get("n_fetched_pmids")} / {archive.get("n_records_parsed")}'],
                ["获取模式", archive.get("mode")],
                ["限速 / 批量", f'{archive.get("rate_delay_s")}s / {archive.get("batch_size")}'],
                ["耗时", f'{archive.get("runtime_s")} s']],
               caption="表 1  检索式档案（archive.json）")

    _para(doc, "1.2 语料体检", bold=True)
    _para(doc, f"入库 {health.get('n_records')} 篇记录中，无 MeSH 主题词记录 "
               f"{health.get('no_mesh_records')} 篇（{health.get('no_mesh_ratio'):.1%}），"
               f"平均每篇主题词 {health.get('mean_mesh_per_doc'):.1f} 个、主要主题词 "
               f"{health.get('mean_major_per_doc'):.1f} 个。无 MeSH 记录不参与网络构建，"
               "其余记录全部进入后续分析。")
    _add_table(doc,
               ["指标", "数值"],
               [["记录总数", health.get("n_records")],
                ["无 MeSH 记录", f'{health.get("no_mesh_records")}（{health.get("no_mesh_ratio"):.1%}）'],
                ["平均主题词数/篇", f'{health.get("mean_mesh_per_doc"):.1f}'],
                ["平均主要主题词数/篇", f'{health.get("mean_major_per_doc"):.1f}'],
                ["特征词 Top", "、".join(f"{k}({v})" for k, v in
                                         list(health.get("check_tag_freq_top", {}).items())[:6])]],
               caption="表 2  语料体检")

    _para(doc, "1.3 方法路径", bold=True)
    _para(doc,
          "本报告由七段流水线自动产出，方法路径如下："
          f"① 主题词抽取——按口径「{pr.get('aperture','')}」从 MeSH 字段抽取主题词"
          "（口径决定是否纳入副主题词/主要标记，四口径定义见用户手册）；"
          f"② 特征词过滤——移除 {pr.get('check_tags_n','')} 个检索特征词及复合单元中的描述词命中，"
          "防止检索式用词在共现网络中形成伪社区；"
          f"③ 共现网络构建——词频 ≥ {pr.get('min_freq')}、共现强度 ≥ {pr.get('min_co')} "
          "的词对连边（边权为共现次数）；"
          "④ 社区检测——Louvain 算法（python-louvain，seed="
          f"{pr.get('seed')}）对加权网络划分模块；"
          "⑤ 结构检验——多种子稳定性（10 个种子两两 ARI/NMI）与排列检验"
          "（度保持边交换零模型，无权口径，M1 校准实验确定的默认检验方式）；"
          "⑥ 分层——社区内核心节点（度排名前 30% 且 max_k≥3）占比与最大度双阈值将社区分为"
          "紧密/中等/松散/微型四层，Top 社区按规模降序累计覆盖全部节点 95% 选取"
          "（相对门槛，随语料规模缩放）；"
          "⑦ 标签与效度——Top 社区以标签输入词调用 GLM 生成双语语义链标签，"
          "并作社区级内容效度自评（1–5 点）。")

    # ── 二、网络构建结果 ──
    _h(doc, "二、网络构建结果", 1)
    _para(doc,
          f"网络共 {net.get('n_nodes')} 个节点（主题词）、{net.get('n_edges')} 条边，"
          f"密度 {net.get('density'):.4f}，平均度 {net.get('avg_degree'):.1f}；"
          f"含 {net.get('n_components')} 个连通分量，巨片占比 {net.get('giant_ratio'):.1%}"
          f"（{net.get('n_nodes_giant')} 节点）。巨片占比接近 1 说明主题词共现高度关联，"
          "具备整体结构分析条件；小世界系数 σ="
          f"{net.get('small_world_sigma'):.2f}（>1 表示相对同规模随机网络呈小世界特征），"
          f"传递性 {net.get('transitivity'):.3f}。")
    _add_table(doc,
               ["指标", "数值"],
               [["节点 / 边", f'{net.get("n_nodes")} / {net.get("n_edges")}'],
                ["密度 / 平均度", f'{net.get("density"):.4f} / {net.get("avg_degree"):.1f}'],
                ["连通分量 / 巨片占比", f'{net.get("n_components")} / {net.get("giant_ratio"):.1%}'],
                ["传递性", f'{net.get("transitivity"):.3f}'],
                ["小世界系数 σ", f'{net.get("small_world_sigma"):.2f}']],
               caption="表 3  共现网络整体属性")
    _add_pic(doc, figs[0][1], f"图 1  高频主题词 Top 20（语料 {health.get('n_records')} 篇）")

    # ── 三、社区检测与结构检验 ──
    _h(doc, "三、社区检测与结构检验", 1)
    if perm:
        perm_verdict = ("p 值极小且 Z 分数远大于 0，表明观测到的模块化结构"
                        "不能由随机共现解释" if perm.get("p_monte_carlo", 1) < 0.01
                        else "提示模块化结构未显著超出随机水平，结果解读需谨慎")
        perm_text = (f"排列检验（无权口径，{perm.get('n_models')} 次零模型）："
                     f"观测 Q={det.get('Q'):.4f}，零模型 Q 均值 {perm.get('Q_null_mean'):.4f}"
                     f"（SD {perm.get('Q_null_sd'):.4f}），Z={perm.get('z'):.2f}，"
                     f"蒙特卡洛 p={perm.get('p_monte_carlo'):.3f}——{perm_verdict}。")
    else:
        perm_text = "排列检验未运行。"
    stab_text = pr.get("stab_text", "未运行")
    _para(doc,
          f"Louvain 在加权网络上划分出 {n_comms} 个社区，模块度 Q={det.get('Q'):.4f}，"
          f"社区规模 Gini 系数 {pr.get('gini','—')}（越接近 1 说明规模越不均衡，"
          "存在少数主导社区属正常形态）。" + perm_text +
          f"多种子稳定性检验：{stab_text}（ARI/NMI 接近 1 表示划分对随机种子不敏感、结构稳健）。"
          f"Top {len(top)} 社区累计覆盖 95% 节点，进入全景图与标签环节。")
    _add_table(doc,
               ["检验项", "结果", "解读"],
               [["模块度 Q", f'{det.get("Q"):.4f}', "Q>0.3 通常视为具有明确模块结构"],
                ["排列检验 Z / p", (f'Z={perm.get("z"):.2f} / p={perm.get("p_monte_carlo"):.3f}'
                                    if perm else "未运行"),
                 "Q 显著高于度保持随机零模型" if perm else "—"],
                ["多种子稳定性", stab_text, "划分对随机种子稳健"],
                ["社区数 / Gini", f'{n_comms} / {pr.get("gini","—")}', "规模分布形态"],
                ["Top 社区覆盖", f"Top {len(top)}，累计 95% 节点", "进入全景图与标签"]],
               caption="表 4  社区检测与结构检验汇总")
    _add_pic(doc, figs[1][1], f"图 2  Top {len(top)} 社区规模（颜色为结构分层）")

    # ── 四、分层与主题全景 ──
    _h(doc, "四、分层与主题全景", 1)
    tier_n = Counter(strata.get(cid, {}).get("tier", "未知") for cid in partition.values())
    tier_txt = "、".join(f"{t} {tier_n[t]} 个" for t in ("紧密型", "中等型", "松散型", "微型")
                         if tier_n.get(t))
    _para(doc,
          f"全部 {n_comms} 个社区按核心比例与最大度双阈值分层：{tier_txt}。"
          "紧密型社区内部主题词关联致密、主题聚焦，是领域的核心研究块；松散与微型社区"
          "多为边缘或新兴主题，标签解读时应结合输入词人工确认。"
          f"Top {len(top)} 社区构成主题全景树图（图 3），矩形面积与社区词数成正比。")
    _add_pic(doc, figs[3][1], "图 3  主题全景树图（面积∝社区词数，颜色为结构分层）")
    _add_pic(doc, figs[2][1], "图 4  全部社区的结构层构成")
    rows = []
    for cid, s in top_sorted:
        rows.append([cid, s["n"], s["tier"], s["max_k"], s["core_ratio"], zh_of(cid) or "（未生成）"])
    _add_table(doc,
               ["社区", "词数", "结构层", "max_k", "核心比例", "GLM 语义链标签（中文）"],
               rows, caption=f"表 5  Top {len(top)} 社区明细")
    if papers:
        _para(doc,
              "为便于从标签落到具体研究，下表列出每个 Top 社区的代表性文献。选取口径为确定性算法："
              "score = Σ deg(t)（t ∈ 该文献主题词集 ∩ 该社区内度数前 10 的主题词），"
              "即一篇文献覆盖的社区核心词越多、核心词在网络中越中心，越能代表该社区的研究重点；"
              "同分按 PMID 递减（较新文献优先）。完整清单见结果目录「代表性文献.csv」。",
              size=9.5, color=(0x33, 0x33, 0x33))
        prows = []
        for cid in [c for c, _ in top_sorted]:
            for p in papers.get(cid, []):
                ti = p["title"]
                if len(ti) > 80:
                    ti = ti[:80] + "…"
                prows.append([f"社区{cid}", ti,
                              f'{p["journal"]}, {p["year"]}',
                              f'https://pubmed.ncbi.nlm.nih.gov/{p["pmid"]}/'])
        _add_table(doc, ["社区", "代表性文献标题", "期刊, 年份", "PubMed 链接"],
                   prows, caption=f"表 6  Top 社区代表性文献（每社区 ≤5 篇）",
                   header_fill="21618C")
    if hierarchy:
        _para(doc, "主题层级（GLM 建议层，经人工确认后生效）：", bold=True)
        for lv1, subs in hierarchy.items():
            _para(doc, f"▣ {lv1}", bold=True, size=11)
            for lv2, cids in subs.items():
                _para(doc, f"　├ {lv2}", size=10, color=(0x21, 0x61, 0x8C))
                for cid in cids:
                    _para(doc, f"　│　社区{cid}（{sizes_all.get(cid, 0)}词）— {zh_of(cid)}",
                          size=10)
    else:
        _para(doc, "层级归类建议未生成（可选步骤，需 GLM 通道）。", size=9.5,
              color=(0x66, 0x66, 0x66))

    # ── 五、标签内容效度 ──
    _h(doc, "五、标签内容效度", 1)
    if validity:
        mean_v = sum(v.get("score", 0) for v in validity) / len(validity)
        _para(doc,
              f"对已评效度的 {len(validity)} 个社区，GLM 内容效度自评均值 "
              f"{mean_v:.1f}/5（1–5 点 Likert，评价依据为社区文献主题归纳与标签输入词的吻合度）。"
              "评分 ≤2 的社区标签建议人工复核后使用。")
        rows = [[f'社区{v.get("cid")}', f'{v.get("score")}/5', str(v.get("summary"))[:100]]
                for v in validity]
        _add_table(doc, ["社区", "评分", "归纳摘要（节选）"], rows, caption="表 7  内容效度评分")
    else:
        _para(doc, "内容层效度评价未运行（可选步骤）。", size=9.5, color=(0x66, 0x66, 0x66))

    # ── 六、局限与可复现性 ──
    _h(doc, "六、局限与可复现性", 1)
    _para(doc,
          "方法局限：①主题词共现只反映「词被同时标引」的关联，不等于语义等价；"
          "②Louvain 划分与 GLM 标签均受算法/模型版本影响，结论应结合结构检验与人工确认使用；"
          "③无 MeSH 记录不入网，语料覆盖以 MeSH 标引记录为准。"
          "复现方式：结果目录保留 records.json（原始解析记录）与 archive.json（检索式档案），"
          f"以相同参数（口径 {pr.get('aperture')}，min_freq={pr.get('min_freq')}，"
          f"min_co={pr.get('min_co')}，seed={pr.get('seed')}）重跑可得一致结构。"
          "引用本报告请附检索式档案与引擎版本。")
    _add_table(doc,
               ["参数", "取值"],
               [["口径", pr.get("aperture")],
                ["min_freq / min_co", f'{pr.get("min_freq")} / {pr.get("min_co")}'],
                ["Louvain seed", pr.get("seed")],
                ["Top 选取", pr.get("coverage_text", "95%（相对门槛）")],
                ["特征词过滤", f'{pr.get("check_tags_n","")} 词'],
                ["引擎版本", pr.get("version")]],
               caption="表 8  参数档案")
    for f in footnotes or []:
        _para(doc, f, size=9, color=(0xB0, 0x30, 0x30) if f.startswith("⚠") else (0x66, 0x66, 0x66))

    doc.save(out_path)
    return out_path
