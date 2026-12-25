# -*- coding: utf-8 -*-
"""
模块 1b/7：pubmed_client —— PubMed E-utilities 检索与抓取客户端。

设计对应开发方案"检索式通道"五步流程：解析检索式 → esearch 命中数确认 →
分页取 PMID → efetch 分批抓全记录（断点续抓/限速/指数退避重试）→ 解析入库
→ 检索式档案自动落盘（实际执行版本+日期+命中数，复现性约定）。

通道实测（2026-12-22）：esearch 0.4s 返回命中数与 PMID；efetch rettype=medline
带 MH 字段。限速默认 2.5 req/s（NCBI 无 key 上限 3/s，有 key 10/s）。
"""
from __future__ import annotations
import json
import os
import re
import time
import datetime
import urllib.parse
import urllib.request

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DEFAULT_DELAY = 0.4          # 秒/请求（约 2.5 req/s，低于 NCBI 3/s 上限）
BATCH_SIZE = 200             # efetch 单批 PMID 数（稳妥值）
ES_PAGE = 10000              # esearch 单页 retmax


# ────────────────────── MEDLINE 文本解析 ──────────────────────

_FIELD_RE = re.compile(r"^([A-Z][A-Z0-9]{1,3})\s*-\s?(.*)$")
_CONT_RE = re.compile(r"^\s{6}(.*)$")


def parse_medline(text: str) -> list:
    """解析 MEDLINE 纯文本题录（PubMed efetch rettype=medline 格式）。

    记录以 PMID- 行开始；字段行形如 'TI  - 内容'，续行为 6 空格缩进。
    返回结构化记录列表：PMID/TI/AB/JT/DP/PT/MH（MH 保留原始星号与斜杠）。
    """
    records, cur, cur_field = [], {}, None
    for line in text.split("\n"):
        if line.startswith("PMID-"):
            if cur:
                records.append(cur)
            cur, cur_field = {}, None
        m = _FIELD_RE.match(line)
        if m:
            cur_field = m.group(1)
            val = m.group(2).strip()
            if val:
                cur.setdefault(cur_field, []).append(val)
            continue
        m2 = _CONT_RE.match(line)
        if m2 and cur_field:
            if cur[cur_field]:
                cur[cur_field][-1] += " " + m2.group(1).strip()
    if cur:
        records.append(cur)

    out = []
    for r in records:
        if "PMID" not in r:
            continue
        out.append({
            "PMID": r["PMID"][0].strip(),
            "TI": " ".join(r.get("TI", [])),
            "AB": " ".join(r.get("AB", [])),
            "JT": r.get("JT", [r.get("TA", [""])[0]])[0],
            "TA": r.get("TA", [""])[0],
            "DP": r.get("DP", [""])[0],
            "PT": r.get("PT", []),
            "MH": r.get("MH", []),
            "OT": r.get("OT", []),
        })
    # PMID 去重（跨批重复或 union 文件中同篇多次出现时保留一条）
    seen, uniq = set(), []
    for r in out:
        if r["PMID"] not in seen:
            seen.add(r["PMID"])
            uniq.append(r)
    return uniq


def parse_medline_file(path: str) -> list:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return parse_medline(f.read())


# ────────────────────── E-utilities 请求 ──────────────────────

def _http_get(url: str, retries: int = 4, delay: float = DEFAULT_DELAY) -> bytes:
    """带指数退避重试的 GET。"""
    last_err = None
    for attempt in range(retries):
        try:
            time.sleep(delay if attempt > 0 else 0)
            req = urllib.request.Request(url, headers={"User-Agent": "BICOMB-Panorama/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as e:                       # 网络错误指数退避
            last_err = e
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"E-utilities 请求失败（重试 {retries} 次）: {last_err}")


def _with_key(params: dict, api_key: str | None) -> str:
    if api_key:
        params["api_key"] = api_key
    return urllib.parse.urlencode(params)


def esearch_pmids(query: str, api_key: str | None = None, retmax: int = ES_PAGE) -> dict:
    """提交检索式：返回 {"count": int, "pmids": [...]}（自动分页取全量 PMID）。"""
    # 首次调用取命中数与第一页
    url = f"{EUTILS}/esearch.fcgi?{_with_key({'db': 'pubmed', 'retmode': 'json', 'retmax': retmax, 'term': query}, api_key)}"
    # strict=False：NCBI esearch 的 querytranslation 字段可能含原始控制字符（\r/\n），
    # 严格模式会报 "Invalid control character"（实测于短语检索式如 "ovarian cancer"）
    d = json.loads(_http_get(url).decode(), strict=False)["esearchresult"]
    count = int(d["count"])
    pmids = list(d.get("idlist", []))
    # 翻页
    while len(pmids) < min(count, 300000):           # 安全上限 30 万
        time.sleep(DEFAULT_DELAY)
        url = f"{EUTILS}/esearch.fcgi?{_with_key({'db': 'pubmed', 'retmode': 'json', 'retmax': retmax, 'retstart': len(pmids), 'term': query}, api_key)}"
        d = json.loads(_http_get(url).decode(), strict=False)["esearchresult"]
        page = list(d.get("idlist", []))
        if not page:
            break
        pmids.extend(page)
    return {"count": count, "pmids": pmids}


def efetch_batch(pmids: list, api_key: str | None = None,
                 batch_size: int = BATCH_SIZE, progress=None) -> str:
    """分批抓取 MEDLINE 全记录文本。"""
    chunks = []
    for i in range(0, len(pmids), batch_size):
        batch = pmids[i:i + batch_size]
        url = f"{EUTILS}/efetch.fcgi?{_with_key({'db': 'pubmed', 'rettype': 'medline', 'retmode': 'text', 'id': ','.join(batch)}, api_key)}"
        chunks.append(_http_get(url).decode("utf-8", errors="replace"))
        if progress:
            progress(min(i + batch_size, len(pmids)), len(pmids))
    return "\n\n".join(chunks)


# ────────────────────── 检索式抓取编排 ──────────────────────

def check_query_syntax(query: str) -> list:
    """检索式预检：返回提示列表（不修改检索式，只提示）。"""
    hints = []
    if re.search(r"\[MeSH Terms\]", query) and ":noexp" not in query:
        hints.append("检索式含 [MeSH Terms]：PubMed 默认自动扩展整个 MeSH 子树；"
                     "如需精确匹配请改用 [MeSH:noexp]。工具不修改检索式，仅提示。")
    if re.search(r"\[\w+\]", query) is None and ":" in query:
        hints.append("检索式未含字段限定符，且疑似其他平台语法（如 FIRST_PDATE:[YYYY TO YYYY] 为"
                     "Europe PMC/PubMed 网页版写法，E-utilities 不识别会静默命中 0 篇）。"
                     "PubMed 等价写法：2025/12:2026/12[DP] 或 [PDAT]。")
    elif re.search(r"\[\w+\]", query) is None:
        hints.append("检索式未含字段限定符（如 [MeSH Terms]/[PDAT]/[TIAB]），PubMed 将按全字段检索。")
    return hints


def fetch_by_query(query: str, out_dir: str, api_key: str | None = None,
                   confirm_fn=None, progress=None) -> dict:
    """检索式通道主入口：抓取 → 解析 → 检索式档案落盘。

    confirm_fn(count, hints) -> bool：命中数确认钩子（网页/单机界面接入点）；
    返回 None 取消。progress(stage, done, total) 进度钩子。
    out_dir 内产出：raw_medline.txt / records.json / archive.json（检索式档案）。
    支持断点续抓：state.json 记录已抓 PMID，重复调用自动续。
    """
    os.makedirs(out_dir, exist_ok=True)
    state_path = os.path.join(out_dir, "state.json")
    raw_path = os.path.join(out_dir, "raw_medline.txt")
    recs_path = os.path.join(out_dir, "records.json")
    arch_path = os.path.join(out_dir, "archive.json")
    state = {"fetched_pmids": []}
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as f:
            state = json.load(f)

    t0 = time.time()
    hints = check_query_syntax(query)

    # 1-2. esearch + 确认
    if progress:
        progress("esearch", 0, 1)
    es = esearch_pmids(query, api_key)
    if confirm_fn is not None:
        if not confirm_fn(es["count"], hints):
            return {"cancelled": True, "count": es["count"], "hints": hints}

    # 3. 断点续抓：过滤已抓 PMID
    done = set(state["fetched_pmids"])
    todo = [p for p in es["pmids"] if p not in done]
    mode = "resume" if done else "fresh"

    # 4. 分批抓取（追加写原始文本）
    def _prog(done_n, total_n):
        if progress:
            progress("efetch", len(done) + done_n, es["count"] or total_n)

    raw = efetch_batch(todo, api_key, progress=_prog) if todo else ""
    if todo:
        with open(raw_path, "a", encoding="utf-8") as f:
            f.write("\n\n" + raw)
    state["fetched_pmids"] = sorted(done | set(todo))
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)

    # 5. 解析全量原始文本 + 档案
    records = parse_medline_file(raw_path) if os.path.exists(raw_path) else []
    with open(recs_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    archive = {
        "query": query,                       # 实际执行的检索式原文（复现性约定）
        "hints": hints,
        "executed_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "esearch_count": es["count"],
        "n_fetched_pmids": len(state["fetched_pmids"]),
        "n_records_parsed": len(records),
        "mode": mode, "api_key_used": bool(api_key),
        "rate_delay_s": DEFAULT_DELAY, "batch_size": BATCH_SIZE,
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(arch_path, "w", encoding="utf-8") as f:
        json.dump(archive, f, ensure_ascii=False, indent=1)
    return archive


# ────────────────────── 语料体检 ──────────────────────

def corpus_health(records: list) -> dict:
    """语料体检报告：无 MeSH 记录占比、特征词覆盖、每篇主题词数分布。"""
    from .io_medline import CHECK_TAGS, doc_from_record
    n = len(records)
    docs = [doc_from_record(r) for r in records]
    no_mesh = sum(1 for d in docs if d.n_mesh_total == 0)
    no_major = sum(1 for d in docs if d.n_mesh_total > 0 and not d.major_terms)
    mesh_counts = [d.n_mesh_total for d in docs if d.n_mesh_total > 0]
    major_counts = [len(d.major_terms) for d in docs]
    # 特征词出现频率（T3 口径）
    check_freq = {}
    for d in docs:
        for t in d.major_terms + d.minor_terms:
            if t in CHECK_TAGS:
                check_freq[t] = check_freq.get(t, 0) + 1
    return {
        "n_records": n,
        "no_mesh_records": no_mesh,
        "no_mesh_ratio": round(no_mesh / n, 3) if n else 0,
        "no_major_records": no_major,
        "mean_mesh_per_doc": sum(mesh_counts) / len(mesh_counts) if mesh_counts else 0,
        "mean_major_per_doc": sum(major_counts) / n if n else 0,
        "check_tag_freq_top": dict(sorted(check_freq.items(), key=lambda x: -x[1])[:8]),
    }
