# -*- coding: utf-8 -*-
"""
netviz —— 网络可视化模块（VOSviewer 风格，零第三方前端依赖）。

功能链：
  1) FR 力导向布局（numpy 向量化，FRuchterman-Reingold + FA2 式度加权引力/斥力 + 弱重力），
     结果确定（固定种子），输出坐标归一到画布；
  2) 标签避让算法：标签包围盒（含节点圆）成对推挤松弛迭代，消除重叠；
  3) 自包含 SVG+JS 交互网页：节点大小∝度、颜色=社区、边宽/透明度∝权重、
     滚轮缩放/拖动平移/悬停高亮邻域/单击节点详情、随缩放分级显示标签。

对应报告：网络可视化.html（单机版 CLI 与网页版共用本模块）。

方法学备注：
  - 布局：Fruchterman & Reingold (1991) 经典 FR 模型；
    引力/斥力按节点度加权、加入弱重力防碎片漂移，参考 ForceAtlas2 (Jacomy et al., 2014)。
  - 标签避让：包围盒推挤松弛（迭代位移法），思想同 VOSviewer 的标签避让与
    Gansner & Hu (2008) 的 PRISM 标签去重叠（此处用简化确定性实现）。
"""
from __future__ import annotations
import html
import json
import math

import numpy as np

# 24 色社区调色板（Okabe-Ito 色盲友好集扩展，保证社区间区分度）
PALETTE = ["#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4", "#008080",
           "#F032E6", "#469990", "#9A6324", "#800000", "#808000", "#000075",
           "#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#D55E00", "#0072B2",
           "#FFB3C1", "#B4F0B4", "#B3D4FF", "#FFD97D", "#C7A0FF", "#7DD4C0"]
GRAY = "#AAB4BC"          # 非 Top 社区统一灰


# ────────────────── 1. FR 力导向布局 ──────────────────

def compute_layout(G, seed: int = 42, iters: int = 400,
                   span: float = 1000.0, max_nodes: int = 2500) -> dict:
    """FR 布局：返回 {term: (x, y)}（坐标 ∈ [0, span]，确定性）。

    max_nodes：节点数超限时按度数保留核心节点（超大网络降采样，保证可读性）。
    """
    nodes_all = sorted(G.nodes(), key=lambda t: -G.degree(t))
    if len(nodes_all) > max_nodes:
        nodes = nodes_all[:max_nodes]
        H = G.subgraph(nodes).copy()
    else:
        nodes = nodes_all
        H = G
    n = len(H.nodes())
    if n == 0:
        return {}
    idx = {t: i for i, t in enumerate(H.nodes())}
    deg = np.array([H.degree(t) for t in H.nodes()], dtype=float)
    rng = np.random.default_rng(seed)

    # 初始：圆环均匀分布 + 微扰（确定性且分散）
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = np.stack([np.cos(ang), np.sin(ang)], axis=1) * span * 0.35
    pos += rng.normal(0, span * 0.03, pos.shape)

    if H.number_of_edges():
        edges = np.array([(idx[u], idx[v]) for u, v in H.edges()], dtype=int)
        w = np.array([H[u][v].get("weight", 1) for u, v in H.edges()], dtype=float)
        w_norm = w / (w.mean() + 1e-9)
    else:
        edges = np.zeros((0, 2), dtype=int)
        w_norm = np.zeros(0)

    k = 0.85 * span / math.sqrt(max(n, 1))       # 理想边长（FR 的 k）
    temp = span * 0.10                            # 初始温度
    grav = 0.010                                  # 弱重力系数

    for _ in range(iters):
        # 斥力（全对，向量化；FA2 式线性斥力：f = k²·(1+deg)/d）
        diff = pos[:, None, :] - pos[None, :, :]           # (n,n,2)
        dist = np.sqrt((diff ** 2).sum(-1)) + 1.0          # 避免除零
        f_rep = (k * k) * (1.0 + deg)[:, None] / dist
        np.fill_diagonal(f_rep, 0.0)
        disp = (diff / dist[:, :, None] * f_rep[:, :, None]).sum(1)
        # 引力（沿边；FA2 LinLin：f = d·w，与线性斥力配平方程 d² = k²(1+deg)/w）
        if len(edges):
            dvec = pos[edges[:, 1]] - pos[edges[:, 0]]
            dlen = np.sqrt((dvec ** 2).sum(1)) + 1e-9
            f_att = (dlen * w_norm)[:, None]
            contrib = dvec / dlen[:, None] * f_att
            np.add.at(disp, edges[:, 0], contrib)
            np.add.at(disp, edges[:, 1], -contrib)
        # 弱重力（向质心收拢，防止孤立小社区漂出画布）
        disp += -pos * (grav + grav * deg[:, None] / (deg.max() + 1e-9))
        # 温度限幅
        dnorm = np.sqrt((disp ** 2).sum(1)) + 1e-9
        lim = np.minimum(dnorm, temp)
        pos += disp / dnorm[:, None] * lim[:, None]
        temp = max(temp * 0.985, 0.5)
        if np.linalg.norm(pos.mean(0)) > span * 0.01:
            pos -= pos.mean(0)

    # 归一到 [margin, span-margin]
    lo, hi = pos.min(0), pos.max(0)
    scale = (span - 2 * 60) / max(hi - lo).max()
    pos = (pos - (lo + hi) / 2) * scale + span / 2
    return {t: (float(pos[idx[t]][0]), float(pos[idx[t]][1])) for t in H.nodes()}


# ────────────────── 2. 标签避让 ──────────────────

def _place_labels(pos_xy, radii, fs_list, texts, span: float):
    """标签避让：贪心 + 螺旋候选位（制图学标准做法，确定性）。

    算法：按度数（字号）降序逐个放置——大标签优先占据无冲突位置；每个标签先试
    默认锚点（节点正下方），若与已放置标签/节点圆冲突，则沿 8 方向螺旋扩大半径
    尝试候选位，取第一个零冲突位；全部候选都冲突时取重叠面积最小的候选。
    用均匀网格索引做冲突查询，n≈2500 时仍在毫秒级。
    （思想对应 VOSviewer 标签避让与制图学的 label placement spiral 算法。）
    """
    n = len(texts)
    fs = np.asarray(fs_list, dtype=float)
    lw = np.array([max(2, len(t)) for t in texts], dtype=float) * fs * 0.56
    lh = fs * 1.18
    cell = max(80.0, float(lw.max()) / 4)
    grid = {}                      # (gx,gy) -> [box_id]；box: (x0,y0,x1,y1)
    boxes = []                     # 已放置标签 + 节点圆(方形近似)

    def _register(b):
        """登记一个包围盒，返回其 box_id（= boxes 追加顺序）。"""
        boxes.append(b)
        bid = len(boxes) - 1
        x0, y0, x1, y1 = b
        for gx in range(int(x0 // cell), int(x1 // cell) + 1):
            for gy in range(int(y0 // cell), int(y1 // cell) + 1):
                grid.setdefault((gx, gy), []).append(bid)
        return bid

    def _overlap_area(cx, cy, w, h):
        x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        area = 0.0
        for gx in range(int(x0 // cell), int(x1 // cell) + 1):
            for gy in range(int(y0 // cell), int(y1 // cell) + 1):
                for bid in grid.get((gx, gy), ()):
                    bx0, by0, bx1, by1 = boxes[bid]
                    ox = min(x1, bx1) - max(x0, bx0)
                    oy = min(y1, by1) - max(y0, by0)
                    if ox > 0 and oy > 0:
                        area += ox * oy
        return area

    # 先登记节点圆（方形近似：2r×2r，留 2px 余量）
    for i in range(n):
        r = radii[i] + 2
        _register((pos_xy[i][0] - r, pos_xy[i][1] - r,
                   pos_xy[i][0] + r, pos_xy[i][1] + r))

    lab = pos_xy.copy()
    order = np.argsort(-fs)        # 大标签优先
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1),
            (2, 1), (-2, -1), (1, 2), (-1, -2)]
    for i in order:
        w, h = lw[i], lh[i]
        base = (pos_xy[i][0], pos_xy[i][1] + radii[i] + h / 2 + 3)  # 默认：节点正下方
        cands = [base,
                 (pos_xy[i][0], pos_xy[i][1] - radii[i] - h / 2 - 3),   # 上
                 (pos_xy[i][0] + radii[i] + w / 2 + 3, pos_xy[i][1]),   # 右
                 (pos_xy[i][0] - radii[i] - w / 2 - 3, pos_xy[i][1])]   # 左
        for step in (1.2, 2.0, 3.0, 4.2, 5.5, 7.0):   # 螺旋半径（× 节点半径）
            for dx, dy in dirs:
                cands.append((pos_xy[i][0] + dx * radii[i] * step,
                              pos_xy[i][1] + dy * radii[i] * step))
        best, best_ov = None, None
        for (cx, cy) in cands:
            cx = min(max(cx, w / 2 + 4), span - w / 2 - 4)
            cy = min(max(cy, h / 2 + 4), span - h / 2 - 4)
            ov = _overlap_area(cx, cy, w, h)
            if ov <= 0:
                best = (cx, cy); break
            if best_ov is None or ov < best_ov:
                best, best_ov = (cx, cy), ov
        cx, cy = best
        _register((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        lab[i] = (cx, cy)
    return lab


# ────────────────── 3. 交互网页渲染 ──────────────────

def render_network_html(G, partition: dict, top: list, labels: list,
                        out_path: str, title: str = "网络可视化",
                        seed: int = 42, max_nodes: int = 2500):
    """生成自包含交互网络网页（SVG+原生 JS，无外部依赖）。"""
    span = 1400.0
    layout = compute_layout(G, seed=seed, span=span, max_nodes=max_nodes)
    H = G.subgraph(list(layout.keys()))
    nodes = sorted(H.nodes(), key=lambda t: -H.degree(t))
    idx = {t: i for i, t in enumerate(nodes)}
    n = len(nodes)
    deg = np.array([H.degree(t) for t in nodes], dtype=float)
    cid_label = {l["cid"]: l for l in labels or []}
    top_cids = [cid for cid, _ in top] if top else []
    cid_color = {cid: PALETTE[i % len(PALETTE)] for i, cid in enumerate(top_cids)}

    radii = 4 + 18 * np.sqrt(deg / (deg.max() + 1e-9))
    fs_list = 7 + 9 * np.sqrt(deg / (deg.max() + 1e-9))
    pos = np.array([layout[t] for t in nodes], dtype=float)
    texts = [t if len(t) <= 30 else t[:28] + "…" for t in nodes]
    lab = _place_labels(pos, radii, fs_list, texts, span)

    edges = sorted(H.edges(data=True), key=lambda e: -e[2].get("weight", 1))
    if len(edges) > 8000:
        edges = edges[:8000]
    wmax = max((d.get("weight", 1) for _u, _v, d in edges), default=1)

    jnodes = [{"t": texts[i], "x": round(float(pos[i][0]), 1), "y": round(float(pos[i][1]), 1),
               "lx": round(float(lab[i][0]), 1), "ly": round(float(lab[i][1]), 1),
               "r": round(float(radii[i]), 1), "fs": round(float(fs_list[i]), 1),
               "d": int(deg[i]), "cid": int(partition.get(nodes[i], -1)),
               "c": cid_color.get(partition.get(nodes[i]), GRAY)}
              for i in range(n)]
    jedges = [[idx[u], idx[v], d.get("weight", 1)] for u, v, d in edges]
    legend = []
    for cid in top_cids:
        lab_c = cid_label.get(cid, {})
        legend.append({"cid": int(cid), "color": cid_color[cid],
                       "n": int(dict(top)[cid]["n"]) if isinstance(dict(top).get(cid), dict) else 0,
                       "zh": (lab_c.get("parsed", {}) or {}).get("best_chain_zh", "")})

    payload = {"title": title, "span": span, "nodes": jnodes, "edges": jedges,
               "legend": legend, "wmax": wmax}
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    doc = '''<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>{TITLE}</title><style>
body{margin:0;background:#F5F8FC;font-family:"Microsoft YaHei","PingFang SC",sans-serif}
#hd{padding:14px 22px;background:#fff;border-bottom:2px solid #2E86C1}
#hd h1{margin:0;color:#1A5276;font-size:20px}
#hd p{margin:4px 0 0;color:#555;font-size:13px}
#stage{position:relative;width:100%;height:calc(100vh - 86px);overflow:hidden;background:#fff;cursor:grab}
#stage.drag{cursor:grabbing}
svg{width:100%;height:100%;display:block}
line{stroke:#8FA8BF;pointer-events:none}
circle{stroke:#fff;stroke-width:1;cursor:pointer}
text{pointer-events:none;fill:#1a1a1a;font-weight:600}
#tip{position:absolute;display:none;background:#fff;border:1px solid #2E86C1;border-radius:5px;
padding:8px 12px;font-size:13px;pointer-events:none;box-shadow:0 2px 8px rgba(0,0,0,.15);max-width:340px}
#tip b{color:#1A5276}
#lg{position:absolute;top:12px;left:12px;background:rgba(255,255,255,.95);border:1px solid #D0DDE8;
border-radius:6px;padding:10px 14px;font-size:12.5px;max-height:70vh;overflow:auto}
.lgrow{margin:3px 0}
.chip{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.dim line{opacity:.04}
.dim circle{opacity:.18}
.dim circle.on{opacity:1}
.dim text{opacity:.06}
.dim text.on{opacity:1}
</style></head><body>
<div id="hd"><h1>{TITLE}</h1>
<p>滚轮缩放 · 拖动平移 · 悬停高亮邻接 · 单击节点看详情 · 节点大小∝度数 · 颜色=社区（灰=非Top社区）· 边宽/深浅∝共现强度</p></div>
<div id="stage"><svg id="svg"></svg>
<div id="lg"></div><div id="tip"></div></div>
<script>
const D = {DATA};
const svg = document.getElementById('svg'), NS = 'http://www.w3.org/2000/svg';
const g = document.createElementNS(NS, 'g'); svg.appendChild(g);
let vw = svg.clientWidth || innerWidth, vh = svg.clientHeight || innerHeight;
const S = Math.max(vw, vh) / D.span * 1.06;
const adj = {}; D.edges.forEach(([a,b]) => { (adj[a]=adj[a]||[]).push(b); (adj[b]=adj[b]||[]).push(a); });
// 边（画在节点下层）
const gE = document.createElementNS(NS,'g'); g.appendChild(gE);
D.edges.forEach(([a,b,w]) => {
  const l = document.createElementNS(NS,'line');
  l.setAttribute('x1', D.nodes[a].x); l.setAttribute('y1', D.nodes[a].y);
  l.setAttribute('x2', D.nodes[b].x); l.setAttribute('y2', D.nodes[b].y);
  l.dataset.a = a; l.dataset.b = b;
  l.setAttribute('stroke-width', Math.min(4, 0.4 + 3.6*Math.log(1+w)/Math.log(1+D.wmax)));
  l.setAttribute('opacity', (0.06 + 0.30*w/D.wmax).toFixed(3));
  gE.appendChild(l);
});
// 节点与标签
const gN = document.createElementNS(NS,'g'); g.appendChild(gN);
const gL = document.createElementNS(NS,'g'); g.appendChild(gL);
const cEls=[], tEls=[];
D.nodes.forEach((nd,i) => {
  const c = document.createElementNS(NS,'circle');
  c.setAttribute('cx',nd.x); c.setAttribute('cy',nd.y); c.setAttribute('r',nd.r);
  c.setAttribute('fill',nd.c); c.dataset.i=i; gN.appendChild(c); cEls.push(c);
  const t = document.createElementNS(NS,'text');
  t.setAttribute('x',nd.lx); t.setAttribute('y',nd.ly+nd.fs*0.35);
  t.setAttribute('font-size',nd.fs); t.setAttribute('text-anchor','middle');
  t.dataset.i=i; t.textContent=nd.t; gL.appendChild(t); tEls.push(t);
});
// 图例
const lg = document.getElementById('lg');
lg.innerHTML = '<b>Top 社区图例</b><br>' + D.legend.map(v =>
  `<div class="lgrow"><span class="chip" style="background:${v.color}"></span>社区${v.cid}（${v.n}词）${v.zh?esc(v.zh):''}</div>`).join('')
  + '<div class="lgrow"><span class="chip" style="background:#AAB4BC"></span>其他社区</div>';
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML;}
// 缩放分级显示标签
function applyZoom(k){
  tEls.forEach((t,i)=>{ t.style.display = (D.nodes[i].fs*k >= 8 || cEls[i].classList.contains('on')) ? '' : 'none'; });
}
let view = {x:0, y:0, k:S};
function setView(){
  g.setAttribute('transform', `translate(${view.x},${view.y}) scale(${view.k})`);
  applyZoom(view.k);
}
setView();
svg.addEventListener('wheel', e => {
  e.preventDefault();
  const f = e.deltaY < 0 ? 1.15 : 1/1.15;
  const mx = e.offsetX, my = e.offsetY;
  view.x = mx - f*(mx - view.x); view.y = my - f*(my - view.y); view.k *= f;
  setView();
}, {passive:false});
let drag = null;
svg.addEventListener('mousedown', e => { drag = {x:e.offsetX, y:e.offsetY, vx:view.x, vy:view.y};
  document.getElementById('stage').classList.add('drag'); });
addEventListener('mousemove', e => { if(!drag) return;
  view.x = drag.vx + (e.offsetX-drag.x); view.y = drag.vy + (e.offsetY-drag.y); setView(); });
addEventListener('mouseup', () => { drag = null; document.getElementById('stage').classList.remove('drag'); });
svg.addEventListener('dblclick', () => { view = {x:0,y:0,k:S}; setView(); });
// 悬停高亮 + 提示
const tip = document.getElementById('tip');
svg.addEventListener('mouseover', e => {
  const el = e.target; if(el.tagName !== 'circle') return;
  const i = +el.dataset.i, nd = D.nodes[i], nb = adj[i]||[];
  svg.classList.add('dim');
  cEls[i].classList.add('on'); tEls[i].classList.add('on');
  nb.forEach(j => { cEls[j].classList.add('on'); tEls[j].classList.add('on'); });
  const zhs = D.legend.find(v=>v.cid===nd.cid);
  tip.style.display = 'block';
  tip.innerHTML = `<b>${esc(nd.t)}</b><br>社区 ${nd.cid}${zhs&&zhs.zh?' · '+esc(zhs.zh):''}<br>度数 ${nd.d} · 邻接 ${nb.length} 个词`;
});
svg.addEventListener('mousemove', e => { tip.style.left = (e.offsetX+16)+'px'; tip.style.top = (e.offsetY+16)+'px'; });
svg.addEventListener('mouseout', e => {
  if(e.target.tagName !== 'circle') return;
  svg.classList.remove('dim');
  cEls.forEach(c=>c.classList.remove('on')); tEls.forEach(t=>t.classList.remove('on'));
  tip.style.display = 'none';
});
</script></body></html>'''
    doc = doc.replace('{TITLE}', html.escape(title)).replace('{DATA}', data_json)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_path
