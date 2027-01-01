# -*- coding: utf-8 -*-
"""
脑图（知识图谱）模块
====================
用"句子 -> 词语 -> 概念"三层结构组织知识。
每个节点携带：是否已理解(understood)、定义(definition)、来源(source)、置信度(confidence)。

节点状态机：
    UNKNOWN   —— 从未见过
    QUESTION  —— 句中遇到，待 A* 搜索去"理解"它
    LOOKUP    —— 正在联网查找
    KNOWN     —— 已理解（本地词典命中 或 联网查到）
"""

from __future__ import annotations

import json
import os
import threading
import time


class Node:
    """脑图节点：一个词 / 概念 / 句子"""

    def __init__(self, key: str, kind: str = "word", **attrs):
        self.key = key                    # 唯一标识（词本身）
        self.kind = kind                  # sentence / word / concept
        self.understood = False           # 是否已理解
        self.definition = ""              # 释义
        self.source = ""                  # local-dict / web / user
        self.confidence = 0.0             # 置信度 0~1
        self.visits = 0                   # 在句子中出现的次数
        self.neighbors = {}               # {node_key: weight} 邻接关系（联想边）
        self.created_at = time.time()
        for k, v in attrs.items():
            setattr(self, k, v)

    def add_neighbor(self, key: str, w: float = 1.0):
        if key != self.key:
            self.neighbors[key] = max(self.neighbors.get(key, 0), w)

    def to_dict(self):
        return {
            "key": self.key, "kind": self.kind, "understood": self.understood,
            "definition": self.definition, "source": self.source,
            "confidence": round(self.confidence, 3), "visits": self.visits,
            "neighbors": self.neighbors,
        }


class BrainMap:
    """可持久化的脑图（无向加权图 + 节点属性）"""

    def __init__(self, path: str | None = None):
        self.nodes: dict[str, Node] = {}
        self.path = path
        self._lock = threading.Lock()
        if path and os.path.exists(path):
            self.load(path)

    # ---------- 节点操作 ----------
    def get_or_create(self, key: str, kind: str = "word") -> Node:
        with self._lock:
            if key not in self.nodes:
                self.nodes[key] = Node(key, kind)
            return self.nodes[key]

    def know(self, key: str, definition: str, source: str,
             confidence: float = 0.9, kind: str = "word"):
        """把一个词标记为'已理解'并写入释义"""
        n = self.get_or_create(key, kind)
        n.understood = True
        n.definition = definition
        n.source = source
        n.confidence = confidence

    def is_understood(self, key: str) -> bool:
        n = self.nodes.get(key)
        return bool(n and n.understood)

    def link(self, a: str, b: str, w: float = 1.0):
        na, nb = self.get_or_create(a), self.get_or_create(b)
        na.add_neighbor(b, w)
        nb.add_neighbor(a, w)

    # ---------- 导出给前端画脑图 ----------
    def export(self) -> dict:
        nodes, edges = [], []
        seen_edges = set()
        for n in self.nodes.values():
            nodes.append({
                "id": n.key, "kind": n.kind, "understood": n.understood,
                "definition": n.definition, "source": n.source,
                "visits": n.visits, "confidence": round(n.confidence, 3),
            })
            for nb, w in n.neighbors.items():
                eid = tuple(sorted((n.key, nb)))
                if eid not in seen_edges and nb in self.nodes:
                    seen_edges.add(eid)
                    edges.append({"source": n.key, "target": nb, "weight": w})
        return {"nodes": nodes, "edges": edges}

    # ---------- 持久化 ----------
    def save(self, path: str | None = None):
        path = path or self.path
        if not path:
            return
        data = {k: n.to_dict() for k, n in self.nodes.items()}
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)

    def load(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k, d in data.items():
                n = Node(k, d.get("kind", "word"))
                n.__dict__.update({
                    "understood": d.get("understood", False),
                    "definition": d.get("definition", ""),
                    "source": d.get("source", ""),
                    "confidence": d.get("confidence", 0.0),
                    "visits": d.get("visits", 0),
                    "neighbors": d.get("neighbors", {}),
                })
                self.nodes[k] = n
        except Exception:
            pass
