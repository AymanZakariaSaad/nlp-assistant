"""RAG للائحة وأخبار الجامعة.
تشغيل:
  pip install -r requirements-light.txt
  python rag.py build            # يبني قاعدة المتجهات (مرة واحدة)
  python rag.py ask "ما شروط القبول؟"
"""
import json, os, re, sys
import chromadb
import embeddings

DATA_DIR = os.environ.get("DATA_DIR", ".")
DB_DIR = "chroma_db"
LLM_MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-5-5")
CHUNK_CHARS, OVERLAP = 900, 150
TOP_K = 8

def normalize_ar(t):
    t = re.sub(r"[\u064B-\u0652\u0640]", "", t)          # تشكيل وتطويل
    t = re.sub("[إأآ]", "ا", t)
    return re.sub(r"\s+", " ", t).strip()

def split(text):
    text, out, i = text.strip(), [], 0
    while i < len(text):
        out.append(text[i:i + CHUNK_CHARS])
        i += CHUNK_CHARS - OVERLAP
    return out

def load_items():
    reg = json.load(open(f"{DATA_DIR}/regulations.json", encoding="utf-8"))
    news = json.load(open(f"{DATA_DIR}/news.json", encoding="utf-8"))
    items = []
    for r in reg:
        art = r["article_number"]
        label = f"مادة {art.split()[-1]}" if art else f"صفحة {r['page_number']}"
        for k, p in enumerate(split(r["content"])):
            items.append(dict(
                id=f"{r['chunk_id']}_{k}", parent=r["chunk_id"], text=p,
                meta=dict(kind="regulation", label=label, page=r["page_number"],
                          section=r["section"], date=r["source_retrieved_at"][:10],
                          url=r["source_url"], proxy=bool(r.get("proxy")))))
    for n_i, n in enumerate(news):
        # العنوان يتحط في كل جزء عشان الاسترجاع يعرف الخبر بتاع إيه
        for k, p in enumerate(split(n["text"])):
            items.append(dict(
                id=f"news_{n_i:03d}_{k}", parent=f"news_{n_i:03d}", text=f"{n['title']}\n{p}",
                meta=dict(kind="news", label=n["title"], page=0, section=n["source"],
                          date=n["date"], url=n["url"], proxy=False)))
    return items

def collection():
    return chromadb.PersistentClient(DB_DIR).get_or_create_collection(
        "college", metadata={"hnsw:space": "cosine"}, embedding_function=None)

def build():
    items = load_items()
    client = chromadb.PersistentClient(DB_DIR)
    try: client.delete_collection("college")
    except Exception: pass
    col = collection()
    docs = [normalize_ar(i["text"]) for i in items]
    embs = embeddings.embed_documents(docs)
    col.add(ids=[i["id"] for i in items], embeddings=embs,
            documents=[i["text"] for i in items],
            metadatas=[{**i["meta"], "parent": i["parent"]} for i in items])
    print(f"تم تخزين {len(items)} قطعة")

def retrieve(q, k=TOP_K):
    e = embeddings.embed_query(normalize_ar(q))
    r = collection().query(query_embeddings=[e], n_results=k)
    return [dict(text=d, **m) for d, m in zip(r["documents"][0], r["metadatas"][0])]

SYSTEM = """أنت مساعد لطلاب الكلية. جاوب بالعربية وبشكل مختصر ومحدد، وبالاعتماد فقط على المقاطع المرفقة.
- اذكر المصدر بعد كل معلومة: (مادة X) للائحة، أو (خبر: العنوان - التاريخ) للأخبار.
- لو الإجابة مش موجودة في المقاطع قل: "مش لاقي الإجابة دي في اللائحة أو الأخبار المتاحة" ولا تخمّن.
- لو المقاطع من لائحة PROXY نبّه إن دي لائحة بديلة مؤقتة."""

def build_context(hits):
    parts = []
    for i, h in enumerate(hits, 1):
        src = h["label"] if h["kind"] == "regulation" else f"خبر: {h['label']}"
        extra = " [لائحة PROXY مؤقتة]" if h["proxy"] else ""
        parts.append(f"[{i}] المصدر: {src} | التاريخ: {h['date']} | الرابط: {h['url']}{extra}\n{h['text']}")
    return "\n\n".join(parts)

def answer(q, hits=None):
    hits = hits or retrieve(q)
    prompt = f"المقاطع:\n{build_context(hits)}\n\nالسؤال: {q}"
    if os.environ.get("GEMINI_API_KEY"):
        import time
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        for attempt in range(4):
            try:
                r = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(system_instruction=SYSTEM, max_output_tokens=1000))
                return r.text, hits
            except Exception as e:
                if attempt == 3 or not any(c in str(e) for c in ("429", "503")):
                    raise
                time.sleep(20)
    import anthropic
    msg = anthropic.Anthropic().messages.create(
        model=LLM_MODEL, max_tokens=700, system=SYSTEM,
        messages=[{"role": "user", "content": prompt}])
    return msg.content[0].text, hits
if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        a, hits = answer(" ".join(sys.argv[2:]))
        print(a, "\n\nالمصادر المسترجعة:")
        for h in hits: print("-", h["label"], h["date"], h["url"])
