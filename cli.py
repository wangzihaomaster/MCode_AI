#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLI 交互模式：python cli.py  （加 --offline 禁用联网查词）"""

import argparse
from mindlm import MindLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    m = MindLM(online=not args.offline)
    print("=" * 56)
    print("  MindLM — A* + 脑图 语言理解模型（输入 quit 退出）")
    print(f"  联网查词: {'开' if m.online else '关(--offline)'}")
    print("=" * 56)
    while True:
        try:
            text = input("\n你说> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("quit", "exit", "q"):
            break
        if not text:
            continue
        rec = m.process(text)
        s1, s2, s3 = rec["steps"][:3]
        print("  [1] 分词:", " / ".join(
            f"{t['word']}({t['role']})" for t in s1["tokens"]))
        print("  [2] 理解检查:", " ".join(
            ("√" if c["understood"] else "×") + c["word"] for c in s2["checks"]))
        for r in s3["results"]:
            if r["found"]:
                print(f"  [3] A* 学会 “{r['word']}”  链: "
                      + " → ".join(r["chain"])
                      + f"  (扩展{r['expanded']}节点"
                      + (", 联网" if r["used_web"] else "") + ")")
            else:
                print(f"  [3] A* 未能理解 “{r['word']}”"
                      f"（扩展 {r['expanded']} 节点）")
        print("MindLM>", rec["answer"].split("\n\n")[0])
        st = m.stats()
        print(f"      <脑图: {st['total_nodes']} 节点 / 已理解 {st['known']}>")


if __name__ == "__main__":
    main()
