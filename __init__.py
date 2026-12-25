# -*- coding: utf-8 -*-
"""BICOMB-Panorama（领域全景图）核心引擎 v1。

模块：io_medline（MEDLINE/MeSH 四口径）→ netbuild（共现网络）→
communitier（Louvain+检验）→ stratifier（K核分层）→ labeler（GLM语义链标签）→
validator（效度检验）→ reportgen（全景图报告）。
方法链出处：周磊等《基于关键词共现网络社区检测和大语言模型语义链标签的
学科研究结构发现方法构建与验证》（2026，定稿）。
"""
__version__ = "1.0.0-m1"
