import csv, json, os, sys
from rag import retrieve, answer

# (السؤال، المصادر المقبولة: parent id)  /  None = سؤال خارج النطاق لازم يرد "مش لاقي"
QUESTIONS = [
    ("إيه شروط القبول في الكلية؟", ["reg_chunk_009"]),
    ("نظام الدراسة عندنا ساعات معتمدة ولا سنوي؟ وكام فصل دراسي في السنة؟", ["reg_chunk_010"]),
    ("لغة التدريس في الكلية إيه؟", ["reg_chunk_012"]),
    ("إيه دور المرشد الأكاديمي؟", ["reg_chunk_013"]),
    ("إزاي أسجل المواد وأحذف وأضيف؟", ["reg_chunk_015"]),
    ("ينفع أنسحب من مقرر؟ وإمتى؟", ["reg_chunk_016"]),
    ("إيه نسبة الغياب اللي بتحرم الطالب من الامتحان؟", ["reg_chunk_017"]),
    ("إمتى الطالب بيتفصل من الكلية؟", ["reg_chunk_019"]),
    ("إيه الدرجة العظمى والحد الأدنى للنجاح في المقرر؟", ["reg_chunk_020"]),
    ("لو رسبت في مادة أعمل إيه؟", ["reg_chunk_022"]),
    ("أقدم التماس لمراجعة درجاتي في كام يوم؟", ["reg_chunk_023"]),
    ("إيه العقوبة لو اتضبطت بغش في الامتحان؟", ["reg_chunk_026"]),
    ("إيه الأقسام العلمية في الكلية؟", ["reg_chunk_006", "reg_chunk_007"]),
    ("إمتى امتحانات منتصف الفصل الأول 2026/2027؟", ["news_032", "news_033"]),
    ("جامعة بورسعيد جابت المركز كام في مسابقة الأمن السيبراني TVX CTF؟", ["news_003"]),
    ("إيه ترتيب الجامعة في تصنيف QS للاستدامة 2027؟", ["news_004"]),
    ("الجامعة اتقدمت كام مركز في تصنيف ليدن 2026؟", ["news_023"]),
    ("مين اللي حصلت على براءة اختراع أمريكية في الذكاء الاصطناعي؟", ["news_020"]),
    ("إيه خدمات الحوسبة فائقة السرعة اللي اتاحتها الجامعة؟", ["news_031"]),
    ("سعر الدولار النهارده كام؟", None),
]

CACHE = "answers_cache.json"

def load_cache():
    return json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}

def run(use_llm=True):
    cache, rows, hits_ok, n_scored, stopped = load_cache(), [], 0, 0, False
    for q, exp in QUESTIONS:
        hits = retrieve(q)
        parents = [h["parent"] for h in hits]
        ok = "" if exp is None else int(any(p in parents for p in exp))
        if exp is not None: hits_ok += ok; n_scored += 1
        ans = cache.get(q, "")
        if use_llm and not ans and not stopped:
            try:
                ans, _ = answer(q, hits)
                cache[q] = ans
                json.dump(cache, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
            except Exception as e:   # غالباً الحد المجاني خلص: نحفظ اللي اتعمل ونكمل بكرة
                stopped = True
                print("!! توقّف التوليد (الحد المجاني غالباً):", str(e)[:120])
        rows.append(dict(question=q, expected=exp, retrieved=parents,
                         retrieved_labels=[h["label"] for h in hits],
                         retrieval_hit=ok, answer=ans, correct=""))
        print(("✓" if ok == 1 else "✗" if ok == 0 else "-"), q)
    with open("results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"\nدقة الاسترجاع: {hits_ok}/{n_scored} = {100*hits_ok/n_scored:.0f}%")
    done = sum(1 for r in rows if r["answer"])
    print(f"إجابات متولدة ومحفوظة: {done}/{len(rows)} (شغّل الأمر تاني لتكملة الباقي)")

def score():
    rows = list(csv.DictReader(open("results.csv", encoding="utf-8-sig")))
    done = [r for r in rows if r["correct"] in ("0", "1")]
    c = sum(int(r["correct"]) for r in done)
    print(f"دقة الإجابات: {c}/{len(done)} = {100*c/len(done):.0f}%")

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "score": score()
    elif arg == "retrieval": run(use_llm=False)   # من غير Gemini: مفيش حد يومي
    else: run()