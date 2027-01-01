# -*- coding: utf-8 -*-
"""
联网查词模块（步骤3：若不理解则上网查找）
==========================================
按优先级尝试多个免费来源（无需 API key），全部失败时优雅降级：
  1. Wiktionary / 中文维基词典 API
  2. DuckDuckGo Instant Answer API
  3. 维基百科 REST 摘要 API（zh -> en，跟随跨语言链接）
  4. Free Dictionary API（英文词兜底）
中文陌生词还会先做"中->英"翻译再查，弥补中英文词条不对齐。
返回 {'definition':..., 'url':...}；失败返回 None。
"""

from __future__ import annotations

import re
import json
import urllib.parse
import urllib.request

try:                                   # 优先用 requests（连接池/代理更友好）
    import requests as _rq
except Exception:                      # pragma: no cover
    _rq = None

UA = {
    "User-Agent": ("MindLMBot/1.0 (language understanding research agent; "
                   "contact: local-user@example.com)"),
}
TIMEOUT = 6


def _get(url: str) -> str | None:
    try:
        if _rq:
            r = _rq.get(url, headers=UA, timeout=TIMEOUT)
            return r.text if r.status_code == 200 else None
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return r.read().decode("utf-8", "ignore")
    except Exception:
        return None


def _clean(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s)          # 去 HTML
    s = re.sub(r"\[\d+\]", "", s)          # 去引用编号
    return s.strip()


def has_cjk(s: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)


# ---------- 来源 1：Wiktionary（zh / en 双语区） ----------
def from_wiktionary(word: str):
    for lg in ("zh", "en"):
        url = (f"https://{lg}.wiktionary.org/w/api.php?action=query&prop=extracts"
               "&explaintext=1&format=json&redirects=1&titles=" + urllib.parse.quote(word))
        raw = _get(url)
        if not raw:
            continue
        try:
            data = json.loads(raw)
            for p in data["query"]["pages"].values():
                text = p.get("extract", "")
                # 跳过音标/部首笔画等元信息行，找真正的定义（#序号行优先）
                noise = ("國際音標", "国际音标", "倉頡", "四角號碼", "部件組合",
                         "拼音", "注音", "康熙字典", "說文", "韻書")
                cands = [c.strip() for c in re.findall(r"(?:^|\n)\s*#\s*([^\n]+)", text)]
                if not cands:   # 没有序号定义行时退而取普通叙述行
                    cands = [l.strip() for l in text.splitlines()
                             if l.strip() and not l.startswith(("==", "[", "{", "#"))]
                for line in cands:
                    if len(line) < 4 or "/" in line[:3]:
                        continue
                    if any(nz in line for nz in noise):
                        continue
                    return _clean(line)[:200], url
        except Exception:
            continue
    return None


# ---------- 来源 2：DuckDuckGo Instant Answer ----------
def from_ddg(word: str):
    url = ("https://api.duckduckgo.com/?q=" + urllib.parse.quote(word)
           + "&format=json&no_html=1&skip_disambig=1")
    raw = _get(url)
    if not raw:
        return None
    try:
        data = json.loads(raw)
        if data.get("AbstractText"):
            return _clean(data["AbstractText"]), data.get("AbstractURL", url)
        for a in data.get("RelatedTopics", []):
            t = a.get("Text") if isinstance(a, dict) else None
            if t:
                return _clean(t), url
        if data.get("Heading"):
            return f"{data['Heading']}：{data.get('Answer','')}".strip("："), url
    except Exception:
        pass
    return None


# ---------- 来源 3：维基百科 REST 摘要（含跨语言映射） ----------
def _wiki_summary(lg: str, title: str):
    u = f"https://{lg}.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title)
    raw = _get(u)
    if not raw:
        return None
    try:
        data = json.loads(raw)
        if data.get("extract") and data.get("type") != "disambiguation":
            return _clean(data["extract"])[:220], \
                data.get("content_urls", {}).get("desktop", {}).get("page", u)
        for l in (data.get("langlinks") or []):
            if l.get("lang") == "en":
                return _wiki_summary("en", l["title"])
    except Exception:
        pass
    return None


def from_wikipedia(word: str):
    for lg in ("zh", "en"):
        r = _wiki_summary(lg, word)
        if r:
            return r
    return None


# ---------- 来源 4：Free Dictionary（英文词兜底） ----------
def from_freedict(word: str):
    if has_cjk(word):
        return None
    raw = _get("https://api.dictionaryapi.dev/api/v2/entries/en/"
               + urllib.parse.quote(word.lower()))
    if not raw:
        return None
    try:
        data = json.loads(raw)
        for me in data[0].get("meanings", []):
            for d in me.get("definitions", []):
                if d.get("definition"):
                    return d["definition"], f"https://dictionaryapi.dev (en:{word})"
    except Exception:
        pass
    return None


# ---------- 辅助：中->英 关键词翻译（尽力而为） ----------
def translate_to_en(word: str):
    raw = _get("https://api.mymemory.translated.net/get?q="
               + urllib.parse.quote(word) + "&langpair=zh|en")
    try:
        data = json.loads(raw)
        t = data["responseData"]["translated"].strip()
        if t and t.lower() != word.lower() and "MYMEMORY WARNING" not in t.upper():
            return t
    except Exception:
        pass
    return None


def lookup_online(word: str) -> dict | None:
    """综合联网查词，返回 {'definition':..., 'url':...} 或 None"""
    queries = [word]
    if has_cjk(word):                       # 中文词：追加英文查询
        en = translate_to_en(word)
        if en:
            queries.append(en)
    for q in queries:
        for fn in (from_wiktionary, from_ddg, from_wikipedia, from_freedict):
            r = fn(q)
            if r:
                note = "" if q == word else f"[经英译“{q}”查到] "
                return {"definition": note + r[0], "url": r[1]}
    return None


if __name__ == "__main__":
    for w in ("entropy", "量子纠缠", "区块链"):
        print(w, "->", lookup_online(w))
