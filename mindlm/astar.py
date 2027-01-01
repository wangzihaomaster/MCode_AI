# -*- coding: utf-8 -*-
"""
A* 理解搜索引擎
================
把"理解一个词"建模成图上的最短路径搜索：

  状态空间 = 脑图中的概念节点（词、释义中出现的关联词）
  起点     = 待理解的词 w
  目标     = "锚点集合"：所有已理解(understood)且置信度高的概念
             —— 当新词能被'已知概念'解释时，即视为理解完成
  g(n)     = 累积解释成本（层级越深、来源越不可靠，成本越高）
  h(n)     = 启发式：到最近锚点的估计代价（用与已知词的字符/语义重叠度估计）
  扩展动作 = 查词典得释义 -> 把释义切词后得到的关联词作为后继节点

这样 A* 会优先沿"最便宜的解释链"走到已知概念，
解释链本身就是答案（例如：熵 -> 混乱程度 -> 已知）。
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

ANCHOR_THRESHOLD = 0.55   # confidence 高于此值的已理解节点视为"锚点"


@dataclass(order=True)
class State:
    f: float
    g: float = field(compare=False)
    key: str = field(compare=False)          # 概念名
    came_from: tuple = field(compare=False, default=())  # 解释链
    depth: int = field(compare=False, default=0)


class AStarUnderstander:
    """在脑图上运行 A*，为一个陌生词找到通往已知概念的解释链"""

    def __init__(self, brain_map, local_dict, web_lookup_fn):
        self.bm = brain_map
        self.dict = local_dict
        self.web = web_lookup_fn      # 联网查词回调（可为 None 表示离线模式）
        self.trace: list[dict] = []   # 搜索轨迹，供前端展示

    # ---------- 启发函数 h ----------
    def _h(self, key: str) -> float:
        """估计从 key 到任一锚点的剩余代价。

        用字符重叠 + 是否能在本地词典找到近似词来估计：
        与原词共享字越多、越常见，越可能便宜地连到已知概念。
        """
        if self.bm.is_understood(key) and \
           self.bm.nodes[key].confidence >= ANCHOR_THRESHOLD:
            return 0.0                      # 已是锚点：启发值为 0（可终止）
        # 与所有已知词的最大字符重叠率
        best = 0.0
        for k, n in self.bm.nodes.items():
            if n.understood and n.confidence >= ANCHOR_THRESHOLD:
                ov = len(set(key) & set(k)) / max(1, len(set(key)))
                best = max(best, ov)
        return max(0.15, 1.0 - best)        # 重叠越少，估计代价越大

    # ---------- 展开节点：得到释义中的关联概念 ----------
    def _expand(self, key: str, depth: int):
        """查找 key 的释义（先本地词典，后联网），返回 (definition, successors, source)

        即使词典里没有该词，也会用它的构成字（均为已知概念）生成
        一条组合式假设后继 —— 这是离线状态下 A* 仍能推理构词义的方式。
        """
        entry = self.dict.lookup(key)
        source = "local-dict"
        definition = None
        if entry:
            definition = entry["definition"]
        else:
            node = self.bm.nodes.get(key)   # 脑图里已记住的（如上次联网查到的）
            if node and node.definition:
                definition = node.definition
                source = node.source or "brain"
        if definition is None and self.web is not None and depth < 3:
            r = self.web(key)               # 联网查找！
            if r:
                definition = r["definition"]
                source = "web:" + r.get("url", "")[:60]
        if definition is None:
            # 组合式假设：单字拆解（每个汉字本身是脑图概念）
            chars = [c for c in key
                     if len(c.strip()) and self.bm.is_understood(c)]
            if chars and len(chars) == len(key.strip()) and len(key.strip()) > 1:
                hypo = "、".join(self.bm.nodes[c].definition.split("；")[0].split("，")[0]
                                for c in chars)
                return f"（构词假设）{key} ≈ {hypo}", chars, "compose"
            return None, [], "none"
        succ = [w for w in self.dict.tokenize_def(definition) if w != key]
        # 若词典/网络只给出外文释义，用构成汉字补充后继，保证能连回中文锚点
        if not succ:
            succ = [c for c in key if self.bm.is_understood(c)]
        return definition, succ[:6], source

    # ---------- 主搜索 ----------
    def understand(self, word: str, allow_web: bool = True) -> dict:
        t0 = time.time()
        self.trace = []
        start = State(f=self._h(word), g=0.0, key=word, came_from=(word,))
        open_heap = [start]
        closed: dict[str, float] = {}       # key -> best g
        result = {
            "word": word, "found": False, "definition": "",
            "source": "", "chain": [], "expanded": 0,
            "used_web": False, "elapsed_ms": 0,
        }
        web = self.web if allow_web else None
        saved_web, self.web = self.web, web

        while open_heap:
            cur = heapq.heappop(open_heap)
            self.trace.append({
                "step": len(self.trace) + 1, "key": cur.key,
                "g": round(cur.g, 3), "h": round(self._h(cur.key), 3),
                "f": round(cur.f, 3), "depth": cur.depth,
            })
            if closed.get(cur.key, math.inf) < cur.g:
                continue
            closed[cur.key] = cur.g
            result["expanded"] += 1

            # ---- 目标测试：到达锚点（且不是起点自身）----
            if cur.depth > 0 and self.bm.is_understood(cur.key) and \
               self.bm.nodes[cur.key].confidence >= ANCHOR_THRESHOLD:
                result["found"] = True
                result["chain"] = list(cur.came_from)
                break

            definition, succs, source = self._expand(cur.key, cur.depth)
            if definition is None:
                continue
            if source.startswith("web"):
                result["used_web"] = True

            # 记录该节点的中间知识（尚未确认理解，先存低置信度）
            node = self.bm.get_or_create(cur.key)
            if not node.definition:
                node.definition = definition
                node.source = source

            step_cost = 1.0 + 0.5 * cur.depth + (0.8 if source.startswith("web") else 0.0)
            for s in succs:
                if s in closed:
                    continue
                g2 = cur.g + step_cost
                n2 = State(f=g2 + self._h(s), g=g2, key=s,
                           came_from=cur.came_from + (s,), depth=cur.depth + 1)
                heapq.heappush(open_heap, n2)

        # ---- 收尾：若找到解释链，把整条链写入脑图 ----
        if result["found"]:
            chain = result["chain"]
            # 反向传播定义：word 的定义 = 第一跳节点的释义 + 链条
            first_def = self.bm.nodes[chain[0]].definition or ""
            result["definition"] = first_def
            result["source"] = self.bm.nodes[chain[0]].source
            for i, k in enumerate(chain):
                nd = self.bm.get_or_create(k)
                if i == 0:
                    nd.know_chain = chain
                if not nd.understood:
                    nd.understood = True
                    nd.confidence = max(0.45, 0.9 - 0.15 * i)
                    if not nd.definition:
                        d, _, src = self._expand(k, i)
                        if d:
                            nd.definition, nd.source = d, src
                if i + 1 < len(chain):
                    self.bm.link(k, chain[i + 1], 2.0 - 0.3 * i)
        result["elapsed_ms"] = int((time.time() - t0) * 1000)
        self.web = saved_web
        return result
