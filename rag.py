"""RAG over the faculty regulations, bylaws and news.

Usage:
  pip install -r requirements.txt
  python rag.py build            # build the vector index (run once)
  python rag.py ask "<question>"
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
    t = re.sub(r"[\u064B-\u0652\u0640]", "", t)          # strip diacritics and tatweel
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
    # Bylaws: indexed when bylaws.json is present (one chunk set per article).
    bylaws_path = f"{DATA_DIR}/bylaws.json"
    if os.path.exists(bylaws_path):
        for r in json.load(open(bylaws_path, encoding="utf-8")):
            art = r.get("article_number")
            label = art if art else f"صفحة {r['page_number']}"
            for k, p in enumerate(split(r["content"])):
                items.append(dict(
                    id=f"{r['chunk_id']}_{k}", parent=r["chunk_id"], text=p,
                    meta=dict(kind="bylaw", label=label, page=r["page_number"],
                              section=r["section"], date=r["source_retrieved_at"][:10],
                              url=r["source_url"], proxy=bool(r.get("proxy")))))
    for r in reg:
        art = r["article_number"]
        # Labels are shown to the student in the sources list, so they stay Arabic.
        label = f"مادة {art.split()[-1]}" if art else f"صفحة {r['page_number']}"
        for k, p in enumerate(split(r["content"])):
            items.append(dict(
                id=f"{r['chunk_id']}_{k}", parent=r["chunk_id"], text=p,
                meta=dict(kind="regulation", label=label, page=r["page_number"],
                          section=r["section"], date=r["source_retrieved_at"][:10],
                          url=r["source_url"], proxy=bool(r.get("proxy")))))
    # Curated summary entries (departments, address, dean...) so a direct question
    # gets one complete block instead of four separate department pages.
    facts_path = f"{DATA_DIR}/facts.json"
    if os.path.exists(facts_path):
        for f in json.load(open(facts_path, encoding="utf-8")):
            items.append(dict(
                id=f["id"], parent=f["id"], text=f["content"],
                meta=dict(kind="fact", label=f["title"], page=0, section=f["title"],
                          date=f["date"], url=f["source_url"], proxy=False)))
    for n_i, n in enumerate(news):
        # The title goes into every chunk so retrieval knows which item it is.
        for k, p in enumerate(split(n["text"])):
            items.append(dict(
                id=f"news_{n_i:03d}_{k}", parent=f"news_{n_i:03d}", text=f"{n['title']}\n{p}",
                meta=dict(kind="news", label=n["title"], page=0, section=n["source"],
                          date=n["date"], url=n["url"], proxy=False)))
    # Facebook export (facebook.json): official page posts and student group posts.
    # The title is already the opening of the text, so it is not prepended again.
    fb_path = f"{DATA_DIR}/facebook.json"
    if os.path.exists(fb_path):
        for i, f in enumerate(json.load(open(fb_path, encoding="utf-8"))):
            for k, p in enumerate(split(f["text"])):
                items.append(dict(
                    id=f"fb_{i:03d}_{k}", parent=f"fb_{i:03d}", text=p,
                    meta=dict(kind="post", label=f["title"], page=0, section=f["source"],
                              date=f["date"], url=f["url"], proxy=False,
                              author=f["author"])))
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
    # The page title is embedded with the text: titles carry strong keywords
    # (a department intro title, for example) that the body alone may not match.
    docs = [normalize_ar(i["meta"]["section"] + "\n" + i["text"]) for i in items]
    embs = embeddings.embed_documents(docs)
    col.add(ids=[i["id"] for i in items], embeddings=embs,
            documents=[i["text"] for i in items],
            metadatas=[{**i["meta"], "parent": i["parent"]} for i in items])
    print(f"Indexed {len(items)} chunks")

def retrieve(q, k=20, keep=6):
    """Fetch k chunks, merge the pieces of the same page, return at most `keep` pages."""
    e = embeddings.embed_query(normalize_ar(q))
    r = collection().query(query_embeddings=[e], n_results=k)
    hits = [dict(text=d, **m) for d, m in zip(r["documents"][0], r["metadatas"][0])]
    by_parent, order = {}, []
    for h in hits:
        p = h["parent"]
        if p in by_parent:
            by_parent[p]["text"] += "\n" + h["text"]      # same page: append the piece
        else:
            by_parent[p] = h
            order.append(p)
    return [by_parent[p] for p in order[:keep]]

SYSTEM = """أنت مساعد لطلاب كلية تكنولوجيا الإدارة ونظم المعلومات - جامعة بورسعيد.
بتجاوب بالعربي، وبالاعتماد على المقاطع المرفقة بس. ممنوع تخترع معلومة مش في المقاطع.

قواعد:
1. ابدأ بالإجابة على طول من غير مقدمات، وخليها 5 سطور كتير إلا لو السؤال بيطلب قائمة.
2. بعد كل معلومة اكتب مصدرها بين قوسين: (المصدر: اسم الصفحة) للصفحات، أو (خبر: العنوان - التاريخ) للأخبار، أو (منشور فيسبوك: الجهة - التاريخ) للمنشورات.
3. لو السؤال بيطلب قائمة (أقسام، شروط، مستندات، خطوات، برامج): هات كل البنود اللي في كل
   المقاطع، كل بند في سطر، واذكر كود القسم أو رقم المادة لو موجود.
4. لو المقاطع بتقول حاجات مختلفة عن نفس الموضوع: اذكر الاتنين وقول إن فيه اختلاف،
   ووضّح الأحدث تاريخ.
5. لو مفيش في المقاطع أي حاجة عن الموضوع خالص: قول "مش لاقي المعلومة دي في اللائحة أو
   الأخبار المتاحة" واقترح يسأل شئون الطلاب.
6. لو المقاطع فيها الموضوع بس التفاصيل ناقصة: قول اللي موجود، وقول إن الباقي مش مذكور،
   متقولش "مش لاقي" على طول.
7. المنشورات اللي جاية من جروب الطلاب مش مصدر رسمي: لو جاوبت منها، قول إن الكلام ده من
   الجروب ومحتاج تأكيد من الكلية.
8. متكتبش أي جملة عن نفسك أو عن إنك موديل."""

def build_context(hits):
    # Prompt scaffolding: the labels stay Arabic because the model mirrors them
    # when it cites the source in its Arabic answer.
    parts = []
    for i, h in enumerate(hits, 1):
        if h["kind"] == "news":
            src = f"خبر: {h['label']}"
        elif h["kind"] == "post":
            src = f"منشور فيسبوك: {h.get('author', '')}"
        else:
            src = h["label"]
        extra = " [لائحة PROXY مؤقتة]" if h["proxy"] else ""
        link = f" | الرابط: {h['url']}" if h.get("url") else ""
        parts.append(f"[{i}] المصدر: {src} | التاريخ: {h['date']}{link}{extra}\n{h['text']}")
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
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM, max_output_tokens=1500, temperature=0.2))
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
        print(a, "\n\nRetrieved sources:")
        for h in hits: print("-", h["label"], h["date"], h["url"])