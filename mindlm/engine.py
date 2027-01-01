# -*- coding: utf-8 -*-
"""
MindLM —— A* + 脑图 驱动的 AI 语言理解模型（核心引擎）

处理流程：
  1. 分析句子   -> jieba 分词 + 句法角色标注
  2. 查找词语是否理解 -> 本地词典 / 脑图记忆
  3. 若不理解 -> 运行 A* 搜索：沿"释义链"寻找通往已知概念的最近路径，
                途中查不到就联网查找；找到后把整条链写回脑图（学会）
  4. 生成回答 -> 基于逐词理解的组合式语义合成
"""

from __future__ import annotations

import os
import threading

from .brain_map import BrainMap
from .dictionary import LocalDictionary, PUNCT_RE
from .astar import AStarUnderstander

try:
    from . import web_lookup
except Exception:
    web_lookup = None

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


class MindLM:
    def __init__(self, online: bool = True):
        os.makedirs(DATA_DIR, exist_ok=True)
        self.lock = threading.RLock()
        self.dict = LocalDictionary()
        self.brain = BrainMap(os.path.join(DATA_DIR, "brain.json"))
        # ---- 用本地词典初始化脑图（先天知识） ----
        for w, d in self.dict.words.items():
            n = self.brain.get_or_create(w)
            if not n.understood:
                n.understood, n.definition = True, d
                n.source, n.confidence = "seed", 0.95
        self.online = online
        self.searcher = AStarUnderstander(
            self.brain, self.dict,
            web_lookup.lookup_online if (online and web_lookup) else None,
        )
        self.log: list[dict] = []          # 对话/思考日志

    # ================= 主入口 =================
    def process(self, text: str) -> dict:
        """完整走一遍 1->2->3->4，返回结构化结果供前端渲染"""
        with self.lock:
            steps: list[dict] = []

            # ---------- 步骤 1：分析句子 ----------
            ana = self.dict.analyze(text)
            steps.append({
                "step": 1, "title": "① 分析句子（分词 + 句法角色）",
                "tokens": ana["tokens"],
            })

            # ---------- 步骤 2：逐词检查是否理解 ----------
            checks = []
            to_learn = []
            for t in ana["tokens"]:
                w = t["word"]
                if PUNCT_RE.fullmatch(w.strip() or " "):
                    continue
                node = self.brain.nodes.get(w)
                understood = bool(node and node.understood)
                checks.append({"word": w, "understood": understood,
                               "definition": node.definition if understood else "",
                               "source": node.source if understood else ""})
                if not understood:
                    to_learn.append(w)
            steps.append({"step": 2, "title": "② 检查词语是否已理解",
                          "checks": checks, "unknown": to_learn})

            # ---------- 步骤 3：不理解 -> A* 搜索 (+联网查找) ----------
            learn_results = []
            for w in to_learn:
                r = self.searcher.understand(w, allow_web=self.online)
                r["trace"] = list(self.searcher.trace)
                # 若词本身已查到释义但解释链未闭合到锚点，也记入脑图（低置信度）
                if not r["found"]:
                    node = self.brain.nodes.get(w)
                    if node and node.definition:
                        r["partial"] = node.definition   # 部分理解（存疑）
                        node.confidence = max(node.confidence, 0.3)
                learn_results.append(r)
                if r["found"]:
                    # 学会它：写入词典 + 脑图
                    self.dict.teach(w, r["definition"])
                    self.brain.know(w, r["definition"],
                                    r["source"] or "astar", 0.9)
                    # 与句中相邻已知词建立联想边（语境记忆）
                    words = [c["word"] for c in checks]
                    if w in words:
                        i = words.index(w)
                        for nb in words[max(0, i - 1): i + 2]:
                            if nb != w:
                                self.brain.link(w, nb, 1.0)
            steps.append({"step": 3, "title": "③ 对未理解词运行 A* 理解搜索"
                                         "（本地词典→联网查找）",
                          "results": learn_results,
                          "skipped": not to_learn})

            # ---------- 步骤 4：组合式语义合成回答 ----------
            answer = self._compose(text, ana, checks, learn_results)
            steps.append({"step": 4, "title": "④ 基于逐词理解生成回答",
                          "answer": answer})

            self.brain.save()
            record = {"input": text, "steps": steps, "answer": answer,
                      "learned": [r for r in learn_results if r["found"]],
                      "failed": [r["word"] for r in learn_results if not r["found"]]}
            self.log.append(record)
            return record

    # ================= 回答合成 =================
    def _compose(self, text, ana, checks, learn_results) -> str:
        by_word = {r["word"]: r for r in learn_results}
        parts, learned_note = [], []
        for c in checks:
            w, d = c["word"], c["definition"]
            if not c["understood"]:
                r = by_word.get(w)
                if r and r["found"]:
                    d = r["definition"]
                    src = "联网" if r["used_web"] else "本地推理"
                    learned_note.append(
                        f"“{w}”：{d}（通过{src}的A*解释链："
                        + " → ".join(r["chain"]) + "）")
                elif r and r.get("partial"):
                    learned_note.append(
                        f"“{w}”：网上查到了释义「{r['partial'][:60]}」，"
                        f"但解释链未能闭合到已知概念，先存疑记入脑图。")
                else:
                    learned_note.append(f"“{w}”：暂未查到，建议换个说法或检查网络。")
            parts.append(f"{w}[{d}]") if d else parts.append(w)
        # 意图判断
        low = text
        if any(k in low for k in ("你好", "您好", "hi", "hello", "哈喽")):
            intent = "你好！我是 MindLM——用 A* 搜索 + 脑图来理解语言的模型。" \
                     "说点什么给我听，我会分词、检查每个词是否理解，遇到不懂的词就启动 A* 搜索（必要时联网查），然后把它画进我的脑图。"
        elif any(k in low for k in ("你是谁", "你是什么", "介绍")):
            intent = "我是一个实验性语言理解模型：不用神经网络，而是" \
                     "「jieba 分词分析句子 → 对照脑图检查词汇理解 → 不懂的词用 A* 在概念图上搜索解释链（可联网查词典）→ 学会后写回脑图」。"
        else:
            intent = f"我读完了这句话。逐词理解如下：{'；'.join(parts[:12])}。"
        out = [intent]
        if learned_note:
            out.append("本轮新学会 / 待解决：\n" + "\n".join(learned_note))
        elif not any(not c["understood"] for c in checks):
            out.append("句中所有词语我都已经理解，无需联网查找。")
        return "\n\n".join(out)

    # ================= 辅助 API =================
    def teach(self, word: str, definition: str):
        with self.lock:
            self.dict.teach(word, definition)
            self.brain.know(word, definition, "user", 1.0)
            self.brain.save()

    def stats(self) -> dict:
        known = sum(1 for n in self.brain.nodes.values() if n.understood)
        return {"total_nodes": len(self.brain.nodes), "known": known,
                "unknown": len(self.brain.nodes) - known,
                "dict_size": len(self.dict.words),
                "conversations": len(self.log)}
