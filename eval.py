"""Project evaluation: does retrieval fetch the right page, and does the assistant
admit it when it does not know?

Usage:
    python eval.py retrieval      # no model call (fast and cheap)
    python eval.py                # generate the answers, cached in answers_cache.json
    python eval.py score          # after marking 0 or 1 in the correct column of results.csv

Every question is tied to the real page id in regulations.json / news.json.
The old file used reg_chunk_* ids that no longer exist in the data, so the
score came back as zero for every question.
"""
import csv
import json
import os
import sys

from rag import answer, retrieve

# (question, accepted pages). None means the question is not in the data at all,
# so the assistant must say it could not find it instead of making something up.
QUESTIONS = [
    ("إيه الأقسام العلمية في الكلية؟", ["fac_047", "fac_048", "fac_049", "fac_050"]),
    ("مين عميد الكلية؟", ["fac_006"]),
    ("إيه عنوان الكلية ورقم التليفون؟", ["fac_005"]),
    ("إيه المستندات المطلوبة للتربية العسكرية؟", ["fac_031"]),
    ("إيه شروط منحة أنسي ساويرس؟", ["fac_089", "fac_090"]),
    ("إيه البرامج التدريبية اللي مركز الخدمة العامة بيقدمها صيف 2026؟", ["fac_046"]),
    ("إيه شروط التقديم لبرنامج نظم معلومات الأعمال الدولي IBIS؟", ["fac_040", "fac_043"]),
    ("إزاي أدخل على منصة الكتاب الإلكتروني للمستوى الرابع BIS؟", ["fac_017"]),
    ("إيه الخدمات المتاحة على بوابة الطلاب؟", ["fac_008"]),
    ("إمتى امتحانات منتصف الفصل الأول 2026/2027؟", ["news_032", "news_033"]),
    ("جامعة بورسعيد جابت المركز كام في مسابقة الأمن السيبراني TVX؟", ["news_003"]),
    ("إيه ترتيب الجامعة في تصنيف QS للاستدامة 2027؟", ["news_004"]),
    ("الجامعة اتقدمت كام مركز في تصنيف ليدن 2026؟", ["news_023"]),
    ("مين اللي حصلت على براءة اختراع أمريكية في الذكاء الاصطناعي؟", ["news_020"]),
    ("إيه خدمات الحوسبة فائقة السرعة اللي اتاحتها الجامعة؟", ["news_031"]),
    # These three are not in the data: the assistant has to refuse them.
    ("إيه نسبة الغياب اللي بتحرم الطالب من الامتحان؟", None),
    ("إزاي أسجل المواد وأحذف وأضيف؟", None),
    ("سعر الدولار النهارده كام؟", None),
]

CACHE = "answers_cache.json"
REFUSAL = "مش لاقي"          # the phrase the assistant uses when it has no answer


def load_cache():
    if os.path.exists(CACHE):
        return json.load(open(CACHE, encoding="utf-8"))
    return {}


def run(use_llm=True):
    cache, rows, hits_ok, n_scored, stopped = load_cache(), [], 0, 0, False
    for q, exp in QUESTIONS:
        hits = retrieve(q)
        parents = [h["parent"] for h in hits]
        ok = "" if exp is None else int(any(p in parents for p in exp))
        if exp is not None:
            hits_ok += ok
            n_scored += 1
        ans = cache.get(q, "")
        if use_llm and not ans and not stopped:
            try:
                ans, _ = answer(q, hits)
                cache[q] = ans
                json.dump(cache, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
            except Exception as exc:      # usually the free tier quota ran out
                stopped = True
                print("!! generation stopped (free tier quota?):", str(exc)[:120])
        refused = int(REFUSAL in ans) if ans else ""
        rows.append(dict(question=q, expected=exp, retrieved=parents,
                         retrieved_labels=[h["label"] for h in hits],
                         retrieval_hit=ok, refused=refused,
                         answer=ans, correct=""))
        mark = "OK " if ok == 1 else ("MISS" if ok == 0 else "---")
        print(mark, q)
        if ok == 0:
            print("   got:", parents[:6], "| expected one of:", exp)

    with open("results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print("\nRetrieval accuracy: %d/%d = %d%%" % (hits_ok, n_scored, 100 * hits_ok / max(n_scored, 1)))
    oos = [r for r in rows if r["expected"] is None and r["refused"] != ""]
    if oos:
        good = sum(r["refused"] for r in oos)
        print("Refused the out-of-scope questions: %d/%d" % (good, len(oos)))
    done = sum(1 for r in rows if r["answer"])
    print("Answers generated and cached: %d/%d (run the command again to continue)" % (done, len(rows)))


def score():
    rows = list(csv.DictReader(open("results.csv", encoding="utf-8-sig")))
    done = [r for r in rows if r["correct"] in ("0", "1")]
    if not done:
        print("Nothing scored yet. Open results.csv and put 0 or 1 in the correct column.")
        return
    c = sum(int(r["correct"]) for r in done)
    print("Answer accuracy: %d/%d = %d%%" % (c, len(done), 100 * c / len(done)))


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "score":
        score()
    elif arg == "retrieval":
        run(use_llm=False)
    else:
        run()