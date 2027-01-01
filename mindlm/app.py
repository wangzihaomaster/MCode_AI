# -*- coding: utf-8 -*-
"""MindLM Web 服务：Flask 后端 + 脑图可视化前端"""

from __future__ import annotations

import argparse
from flask import Flask, jsonify, request, send_from_directory

from mindlm import MindLM

app = Flask(__name__, static_folder="static")
model: MindLM | None = None


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    text = (request.json or {}).get("text", "").strip()
    if not text:
        return jsonify({"error": "empty input"}), 400
    record = model.process(text)
    return jsonify(record)


@app.route("/api/brain")
def brain():
    return jsonify(model.brain.export())


@app.route("/api/stats")
def stats():
    return jsonify(model.stats())


@app.route("/api/teach", methods=["POST"])
def teach():
    j = request.json or {}
    w, d = j.get("word", "").strip(), j.get("definition", "").strip()
    if w and d:
        model.teach(w, d)
        return jsonify({"ok": True})
    return jsonify({"ok": False, "error": "word/definition required"}), 400


@app.route("/api/reset", methods=["POST"])
def reset():
    global model
    online = model.online if model else True
    model = MindLM(online=online)
    return jsonify({"ok": True})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--offline", action="store_true", help="禁用联网查词")
    args = ap.parse_args()
    model = MindLM(online=not args.offline)
    print(f"[MindLM] ready. online={model.online}  http://127.0.0.1:{args.port}")
    app.run(host="0.0.0.0", port=args.port, debug=False)
