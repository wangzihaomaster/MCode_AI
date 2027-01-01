# -*- coding: utf-8 -*-
"""
本地词典 + 句子分析器（步骤1、2）
==================================
- analyze():     jieba 分词 + 简易句法角色标注（主/谓/宾/定状补）
- lookup():      本地 mini 词典查询（内置常用词 + 种子知识）
- tokenize_def(): 对释义再切词，供 A* 生成后继节点
"""

from __future__ import annotations

import re
import warnings

warnings.filterwarnings("ignore")
import jieba  # noqa: E402

jieba.setLogLevel(60)

# ---------------- 本地 mini 词典（"先天知识"） ----------------
# 这些是模型出生时就"理解"的概念 —— A* 搜索的锚点来源
SEED_DICT: dict[str, str] = {
    "我": "第一人称代词，指说话的人自己",
    "你": "第二人称代词，指听话的人",
    "他": "第三人称代词，指男性或泛指他人",
    "她": "第三人称代词，指女性",
    "它": "第三人称代词，指事物或动物",
    "是": "表示判断或肯定的系动词",
    "不": "表示否定的副词",
    "的": "结构助词，用于修饰关系",
    "了": "助词，表示动作完成",
    "学习": "通过阅读、听讲、实践等获得知识或技能的过程",
    "语言": "人类用来交流思想的符号系统，如汉语、英语",
    "模型": "对现实事物的简化表示；在AI中指从数据中学到的计算系统",
    "机器": "能完成特定工作的装置",
    "人工智能": "让计算机模拟人类智能的技术学科，英文 AI",
    "算法": "解决特定问题的一组明确步骤",
    "搜索": "在大量候选中按规则寻找目标的过程",
    "图": "由节点和边组成的数据结构，用来表示关系网络",
    "启发式": "用经验规则近似最优解的策略，牺牲精确换速度",
    "知识": "经过加工、可指导行动的信息与理解的总和",
    "理解": "懂得事物的含义并能与其他已知概念建立联系",
    "定义": "对一个概念内涵的准确说明",
    "词语": "语言中最小的能够独立运用的单位",
    "句子": "能表达完整意思的语言单位",
    "词典": "按一定次序收录词语并加以解释的工具书",
    "网络": "互相连接形成的网状结构；也指互联网",
    "互联网": "全球互联的计算机网络系统，可在其上查找信息",
    "查询": "按条件查找并获取信息",
    "信息": "可以传递、处理的数据与内容的总称",
    "数据": "对客观事物的记录，数字、文字、图像等",
    "训练": "用样本反复优化模型参数的过程",
    "神经": "传导兴奋的组织；神经网络是仿神经细胞的计算结构",
    "大脑": "中枢神经主体，负责思维、记忆与感知；比喻思考核心",
    "脑图": "又叫思维导图，把概念按层级和关联画成的树状/网状图",
    "混乱": "没有秩序、杂乱无章的状态",
    "程度": "状况达到的水平或等级",
    "熵": "热力学与信息论概念：系统混乱程度的度量；熵越大越混乱",
    "能量": "做功的本领；物理量，单位焦耳",
    "物理": "研究物质运动一般规律的基础自然科学",
    "数学": "研究数量、结构、变化与空间的学科",
    "概率": "事件发生可能性大小的数值",
    "系统": "由相互作用的部分组成的统一整体",
    "状态": "事物在某一时刻的状况",
    "成本": "为达成某事所付出的代价",
    "路径": "从一处到另一处经过的路线；图中节点间的序列",
    "目标": "想要达到的目的或标准",
    "起点": "开始的地方；图中的初始节点",
    "世界": "全部事物的总和；人类生存的地球",
    "自然": "天然生成的、非人为的；大自然",
    "科学": "系统化整理过的知识体系及探究方法",
    "技术": "根据知识发明的方法与技能",
    "工具": "用来做事的器具；比喻借助的手段",
    "交流": "彼此之间沟通信息、思想",
    "思想": "思维活动产生的观念与想法",
    "意义": "语言或事物所包含的内容与价值",
    "上下文": "词语前后相关的语言环境",
    "语境": "语言使用的具体环境和场合",
    "语义": "语言单位所包含的意义",
    "语法": "组词造句的结构规则",
    "分词": "把连续的字序列切分成有意义的词",
    "名词": "表示人、事物、地点或概念名称的词",
    "动词": "表示动作、行为或变化的词",
    "形容词": "描述事物性质或状态的词",
    "苹果": "一种常见的圆形水果，脆甜多汁",
    "吃": "把食物放进嘴里咬碎咽下",
    "水": "无色无味的液体，生命之源",
    "书": "装订成册供阅读的纸张出版物",
    "看": "使视线接触人或物；阅读",
    "天": "天空；也指一昼夜的时间",
    "气": "气体；空气；气息",
    "天气": "某一地区短时间内的大气状况，如晴、雨、冷、暖",
    "下雨": "空中水汽凝结成水滴落下的天气现象",
    "今天": "说话时的这一天",
    "明天下雨": "明天的降水天气预报说法",
}

PUNCT_RE = re.compile(r"[\s，。！？、；：“”‘’（）《》,.!?;:\"'()\[\]<>~—…·]+")


class LocalDictionary:
    def __init__(self, extra: dict[str, str] | None = None):
        self.words: dict[str, str] = dict(SEED_DICT)
        if extra:
            self.words.update(extra)
        # 预加载 jieba 并把词典词加入用户词典，保证切词质量
        for w in self.words:
            jieba.add_word(w, freq=90000)

    # ---------- 步骤2：是否理解一个词 ----------
    def knows(self, word: str) -> bool:
        return word in self.words

    def lookup(self, word: str) -> dict | None:
        if word in self.words:
            return {"definition": self.words[word], "source": "local-dict"}
        return None

    def teach(self, word: str, definition: str):
        """学会新词：写入本地词典 + jieba 用户词典"""
        self.words[word] = definition
        jieba.add_word(word, freq=100000)

    # ---------- 释义再切词（给 A* 当后继） ----------
    def tokenize_def(self, text: str) -> list[str]:
        toks = [t for t in jieba.lcut(text) if not PUNCT_RE.fullmatch(t)]
        # 优先保留词典内词，其次保留长度>=2的新词
        known = [t for t in toks if t in self.words]
        novel = [t for t in toks if t not in self.words and len(t) >= 2]
        out, seen = [], set()
        for t in known + novel:
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out

    # ---------- 步骤1：句子分析 ----------
    def analyze(self, sentence: str) -> dict:
        """分词 + 去停用词 + 简易句法角色标注"""
        raw = [t for t in jieba.lcut(sentence) if not PUNCT_RE.fullmatch(t.strip())]
        stop = {"的", "了", "吗", "呢", "吧", "啊", "很", "就", "都", "也",
                "还", "把", "被", "让", "在", "和", "与", "及", "而", "但"}
        tokens = []
        # 找谓语（第一个动词性位置）——基于规则的轻量句法
        verb_idx = None
        verbs = {"学习", "是", "吃", "看", "下雨", "做", "有", "喜欢", "理解",
                 "查找", "知道", "说", "写", "跑", "跳", "想", "需要", "使用"}
        for i, t in enumerate(raw):
            if t in verbs:
                verb_idx = i
                break
        for i, t in enumerate(raw):
            if t in stop and len(t) == 1 and i != verb_idx:
                role = "虚词"
            elif verb_idx is None:
                role = "短语"
            elif i < verb_idx:
                role = "主语" if (i == 0 or raw[i - 1] not in stop) else "状语"
            elif i == verb_idx:
                role = "谓语"
            else:
                role = "宾语" if t not in stop else "补语"
            tokens.append({"word": t, "role": role,
                           "known": t in self.words})
        return {"sentence": sentence, "tokens": tokens,
                "unknown": [x["word"] for x in tokens if not x["known"]]}
