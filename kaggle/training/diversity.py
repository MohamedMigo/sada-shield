"""Original branch inventory and offline, corpus-relative duplicate diagnostics."""
from collections import Counter
from .scenario_templates import CATALOG
from .drafts import drafts
from sada.modules.fraud_nlp.preprocessing import normalize_arabic

CATEGORIES = {"f":"scam", "b":"banking_legitimate", "o":"ordinary", "u":"ambiguous"}


def expanded():
    for block in CATALOG.strip().split("\n\n"):
        family, openings, endings = block.splitlines()
        for event, opening in enumerate(openings.split("|"), 1):
            for outcome, ending in enumerate(endings.split("|"), 1):
                code, reply = ending.split(" ", 1)
                core = f"{family}/{event}/{outcome}"
                yield dict(id=f"sim-{family}-{event}-{outcome}", family=family, core_id=core,
                           text=(opening+"~"+reply).replace("~","\n"), event=opening, outcome=reply,
                           source="sada-sim-v2", origin="synthetic_template", dialect="arz",
                           category=CATEGORIES[code], proposed_label={"f":"scam","u":"uncertain"}.get(code,"not_scam"),
                           split="train", review_first=True)


def generated():
    yield from drafts()
    yield from expanded()


def audit(rows, cutoff=.90):
    """All unordered pairs, streamed in blocks. LSA is a corpus-relative proxy."""
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    from threadpoolctl import threadpool_limits

    texts = [normalize_arabic(row["text"]) for row in rows]
    cores = Counter(row["core_id"] for row in rows)
    structures = Counter(" ".join("Q" if "؟" in turn or "?" in turn else "S"
                                 for turn in row["text"].splitlines()) for row in rows)
    lexical = TfidfVectorizer(analyzer="char",ngram_range=(3,4),dtype=np.float32).fit_transform(texts)
    words = TfidfVectorizer(ngram_range=(1,2),dtype=np.float32).fit_transform(texts)
    with threadpool_limits(limits=1):
        rank = min(64, words.shape[1]-1, len(rows)-1)
        semantic = normalize(TruncatedSVD(n_components=rank,random_state=42).fit_transform(words))
    families = np.array([r["family"] for r in rows])
    core_ids = np.array([r["core_id"] for r in rows])
    warnings = {}
    summary = dict(rows=len(rows), families=len(set(families)), designed_pairs=len(cores),
                   normalized_unique=len(set(texts)), same_core_pairs=sum(n*(n-1)//2 for n in cores.values()),
                   all_pairs=len(rows)*(len(rows)-1)//2, turn_patterns=dict(structures),
                   proposed_categories=dict(Counter(r["category"] for r in rows)))
    with threadpool_limits(limits=1):
        for name, matrix in (("char_tfidf",lexical),("lsa",semantic)):
            pairs = cross_family = cross_core = 0
            for start in range(0,len(rows),48):
                sims = matrix[start:start+48] @ matrix.T
                if hasattr(sims,"toarray"):
                    sims = sims.toarray()
                for i, scores in enumerate(sims,start):
                    hits = np.flatnonzero(scores[i+1:] >= cutoff) + i+1
                    pairs += len(hits)
                    cross_family += int((families[hits] != families[i]).sum())
                    cross_core += int((core_ids[hits] != core_ids[i]).sum())
                    scores[i] = -1
                    j = int(scores.argmax())
                    if scores[j] >= cutoff:
                        warnings.setdefault(rows[i]["id"], {})[name] = dict(id=rows[j]["id"],cosine=round(float(scores[j]),4))
            summary[name] = dict(cutoff=cutoff, pairs=pairs, across_core=cross_core, across_family=cross_family)
    return summary, warnings
