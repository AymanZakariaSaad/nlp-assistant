"""واجهة الويب لمساعد الكلية الذكي.

التشغيل:
    pip install -r requirements-ui.txt
    python app.py
ثم افتح http://127.0.0.1:5000
"""
import os
from flask import Flask, request, jsonify, render_template

from rag import answer

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/ask")
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify({"error": "اكتب سؤالك الأول."}), 400
    if len(question) > 500:
        return jsonify({"error": "السؤال طويل أوي، اختصره شوية."}), 400

    try:
        text, hits = answer(question)
    except Exception as exc:                     # noqa: BLE001
        msg = str(exc)
        if "GEMINI_API_KEY" in msg or "api_key" in msg.lower():
            msg = "مفتاح Gemini مش متظبط. ظبط GEMINI_API_KEY وجرب تاني."
        return jsonify({"error": f"حصلت مشكلة: {msg}"}), 500

    sources = [
        {
            "label": h.get("label", ""),
            "date":  h.get("date", ""),
            "url":   h.get("url", ""),
            "kind":  h.get("kind", ""),
        }
        for h in (hits or [])
    ]
    return jsonify({"answer": text, "sources": sources})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=True)
