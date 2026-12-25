# -*- coding: utf-8 -*-
"""
模块 5/7：labeler —— GLM 语义链标签生成。

方法口径对应论文 2.7 节：GLM-4-Plus（经 z-ai 命令行接口程序化调用），
系统提示"你是一位文献计量学专家，擅长从关键词共现组合中提炼语义关联和研究论断"，
从因果、时序、手段-目的、并列四种关系类型中将关键词串联为一句主题描述，
输出 JSON（best_chain / chain_nodes），生成温度 0.1。
GLM 通道双模式：z-ai 命令行接口（Windows/团队环境）或智谱开放平台 HTTP API
（GLM_API_KEY 环境变量，Mac/Linux 推荐），自动选择。
PubMed 版适配：输入词为英文 MeSH 概念，按用户决策输出中英双语标签。
"""
from __future__ import annotations
import json
import subprocess
import tempfile
import os

SYSTEM_PROMPT = "你是一位文献计量学专家，擅长从关键词共现组合中提炼语义关联和研究论断"
EXAMPLE_CHAIN = "通过健康教育提高自我效能……改善患者的生活质量"

PROMPT_TEMPLATE_ZH = """以下是关键词共现网络中第 {cid} 号社区的标签输入词（MeSH 主题词，英文）：
{terms}

请从因果、时序、手段-目的、并列四种关系类型中，选取最贴合这组概念内在联系的一类，将它们串联为一句主题描述。参考示例句式（仅参考句式，不要模仿内容）："{example}"。

要求：
1. 英文标签（best_chain_en）：将全部输入词按语义顺序串联为一句英文描述，不得引入输入词之外的新概念；
2. 中文标签（best_chain_zh）：给出与英文标签对应的中文描述；
3. chain_nodes：按语义顺序排列的输入词（保留英文原词）；
4. relation：所用关系类型（因果/时序/手段-目的/并列）。

只输出 JSON，格式：{{"best_chain_en": "...", "best_chain_zh": "...", "chain_nodes": ["...", ...], "relation": "..."}}"""


def build_prompt(cid, terms: list) -> str:
    return PROMPT_TEMPLATE_ZH.format(cid=cid, terms="、".join(terms), example=EXAMPLE_CHAIN)


def _call_glm_http(prompt: str, system: str, temperature: float, timeout: int) -> str:
    """经智谱开放平台 HTTP API 调用 GLM（Mac/Linux 通用，需 GLM_API_KEY）。"""
    import urllib.request
    api_key = os.environ.get("GLM_API_KEY")
    if not api_key:
        raise RuntimeError("未设置 GLM_API_KEY 环境变量，且 z-ai CLI 不可用——"
                           "请设置 GLM_API_KEY（open.bigmodel.cn 获取）或安装 z-ai CLI")
    model = os.environ.get("GLM_MODEL", "glm-4-plus")   # 论文口径 GLM-4-Plus
    body = json.dumps({
        "model": model, "temperature": temperature,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://open.bigmodel.cn/api/paas/v4/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload["choices"][0]["message"]["content"]


def call_glm(prompt: str, system: str = SYSTEM_PROMPT, temperature: float = 0.1,
             timeout: int = 120) -> dict:
    """GLM 调用入口（双通道自动选择）：
    优先 z-ai 命令行接口（沙箱/团队环境）；设置 GLM_API_KEY 环境变量时走 HTTP API
    （Mac/Linux 单机部署推荐）。返回解析后的 JSON 结果与原始文本。"""
    use_http = bool(os.environ.get("GLM_API_KEY")) or not _has_zai()
    if use_http:
        content = _call_glm_http(prompt, system, temperature, timeout)
        payload = {"choices": [{"message": {"content": content}}]}
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            out_path = f.name
        try:
            cmd = ["z-ai", "chat", "-p", prompt, "-s", system, "-o", out_path]
            subprocess.run(cmd, capture_output=True, timeout=timeout, check=True)
            with open(out_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        finally:
            if os.path.exists(out_path):
                os.remove(out_path)
    content = None
    if isinstance(payload, dict):
        if "choices" in payload:
            content = payload["choices"][0]["message"]["content"]
        elif "content" in payload:
            content = payload["content"]
    if content is None:
        raise ValueError(f"无法解析 GLM 输出: {str(payload)[:200]}")
    start_, end_ = content.find("{"), content.rfind("}")
    if start_ < 0 or end_ <= start_:
        raise ValueError(f"输出不含 JSON: {content[:200]}")
    parsed = json.loads(content[start_:end_ + 1])
    return {"parsed": parsed, "raw": content, "channel": "http" if use_http else "z-ai-cli"}


def _has_zai() -> bool:
    try:
        r = subprocess.run(["z-ai", "--help"], capture_output=True, timeout=10)
        return r.returncode == 0
    except Exception:
        return False


def label_community(cid, terms: list, temperature: float = 0.1) -> dict:
    """单社区标签生成入口。"""
    result = call_glm(build_prompt(cid, terms), temperature=temperature)
    result["cid"] = cid
    result["input_terms"] = terms
    result["temperature"] = temperature
    return result
