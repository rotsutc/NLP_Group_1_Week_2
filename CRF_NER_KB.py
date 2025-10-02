import os, random, datetime, requests, nltk, time, io, contextlib, json
import pycrfsuite
from sklearn_crfsuite import metrics
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed

# # =====================================================
# # 0. NLTK resources
# # =====================================================
# nltk.download("punkt")
# nltk.download("punkt_tab")
# nltk.download("averaged_perceptron_tagger")
# nltk.download("averaged_perceptron_tagger_eng")

random.seed(42)

# =====================================================
# 1. Wikipedia/Wikidata API + Cache
# =====================================================
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"

CACHE_FILE = "wiki_cache.json"
WIKI_CACHE, WIKIDATA_CACHE = {}, {}

# Load cache từ file (nếu có)
if os.path.exists(CACHE_FILE):
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            WIKI_CACHE = data.get("wiki", {})
            WIKIDATA_CACHE = data.get("wikidata", {})
            print(f"🔄 Loaded cache: {len(WIKI_CACHE)} wiki, {len(WIKIDATA_CACHE)} wikidata")
    except Exception as e:
        print("⚠️ Không load được cache:", e)

def save_cache():
    data = {"wiki": WIKI_CACHE, "wikidata": WIKIDATA_CACHE}
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"💾 Cache saved ({len(WIKI_CACHE)} wiki, {len(WIKIDATA_CACHE)} wikidata)")

def wiki_info(title):
    try:
        params = {"action":"query","titles":title,"prop":"revisions","rvprop":"timestamp",
                  "rvlimit":50,"format":"json"}
        r = requests.get(WIKI_API, params=params, timeout=10).json()
        pages = r.get("query", {}).get("pages", {})
        revs = []
        for _, page in pages.items():
            for rev in page.get("revisions", []):
                ts = rev["timestamp"]
                revs.append(datetime.datetime.fromisoformat(ts.replace("Z","+00:00")))
        if revs:
            return {"creation_date": min(revs), "revisions_count": len(revs)}
    except:
        return None
    return None

def wikidata_exists(title):
    try:
        params = {"action":"wbsearchentities","search":title,"language":"en","format":"json"}
        r = requests.get(WIKIDATA_API, params=params, timeout=10).json()
        return len(r.get("search", [])) > 0
    except:
        return False

def wiki_info_cached(title):
    if title in WIKI_CACHE:
        return WIKI_CACHE[title]
    info = wiki_info(title)
    WIKI_CACHE[title] = info
    return info

def wikidata_exists_cached(title):
    if title in WIKIDATA_CACHE:
        return WIKIDATA_CACHE[title]
    exists = wikidata_exists(title)
    WIKIDATA_CACHE[title] = exists
    return exists

# =====================================================
# 2. Đặc trưng cho CRF
# =====================================================
def word2features(sent, i, use_new=False, use_pop=False, use_wiki=False):
    word, postag, _ = sent[i]
    feats = {
        "bias": 1.0,
        "word.lower()": word.lower(),
        "word[-3:]": word[-3:],
        "word.istitle()": word.istitle(),
        "word.isupper()": word.isupper(),
        "postag": postag,
    }
    if i > 0:
        feats["-1:word.lower()"] = sent[i-1][0].lower()
    else:
        feats["BOS"] = True
    if i < len(sent)-1:
        feats["+1:word.lower()"] = sent[i+1][0].lower()
    else:
        feats["EOS"] = True

    # KB features
    if (use_new or use_pop or use_wiki) and word[0].isupper():
        info = wiki_info_cached(word)
        if info:
            if use_new:
                feats["kb_is_new_article"] = (datetime.datetime.now(datetime.UTC) - info["creation_date"]).days <= 730
            if use_pop:
                feats["kb_is_popular"] = info["revisions_count"] > 50
        if use_wiki:
            feats["kb_in_wikidata"] = wikidata_exists_cached(word)
    return feats

def sent2features(sent, **kwargs):
    return [word2features(sent, i, **kwargs) for i in range(len(sent))]

def sent2labels(sent):
    return [label for _, _, label in sent]

def prepare_features_with_progress(dataset, n_jobs=4, **flags):
    return Parallel(n_jobs=n_jobs)(
        delayed(sent2features)(sent, **flags) for sent in tqdm(dataset, total=len(dataset), desc="Building features")
    )

# =====================================================
# 3. CRF helper
# =====================================================
def eval_crf(model_path, X_test, y_test, labels):
    tagger = pycrfsuite.Tagger()
    tagger.open(model_path)
    y_pred = [tagger.tag(xseq) for xseq in X_test]
    p = metrics.flat_precision_score(y_test, y_pred, average="weighted", labels=labels, zero_division=0)
    r = metrics.flat_recall_score(y_test, y_pred, average="weighted", labels=labels, zero_division=0)
    f = metrics.flat_f1_score(y_test, y_pred, average="weighted", labels=labels, zero_division=0)
    return round(p*100,2), round(r*100,2), round(f*100,2)

def train_crf_verbose(X_train, y_train, model_path, max_iter=30):
    print(f"\n>>> Bắt đầu huấn luyện: {model_path}")
    t0 = time.time()
    trainer = pycrfsuite.Trainer(verbose=True)
    for xseq, yseq in tqdm(zip(X_train, y_train), total=len(X_train), desc="Appending sequences"):
        trainer.append(xseq, yseq)

    trainer.set_params({
        "c1": 0.1,
        "c2": 0.1,
        "max_iterations": max_iter,
        "feature.possible_transitions": True
    })

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        trainer.train(model_path)
    log_text = buf.getvalue()

    lines = log_text.splitlines()
    tail = "\n".join(lines[-30:]) if lines else ""
    print("\n--- CRFsuite training log (cuối) ---")
    print(tail)
    print("--- Kết thúc log ---\n")

    elapsed = time.time() - t0
    print(f"Finished training {model_path} in {elapsed:.1f}s")
    return log_text

# =====================================================
# 4. Dữ liệu CoNLL-2003
# =====================================================
def load_conll(path):
    data, tokens, tags, poss = [], [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                if tokens:
                    data.append(list(zip(tokens, poss, tags)))
                    tokens, tags, poss = [], [], []
            else:
                parts = line.split()
                tokens.append(parts[0]); poss.append(parts[1]); tags.append(parts[-1])
    return data

base_dir = os.path.dirname(__file__)
train_data = load_conll(os.path.join(base_dir, "eng.testa"))
test_conll = load_conll(os.path.join(base_dir, "eng.testb"))
print("Train:", len(train_data), "Test:", len(test_conll))

# =====================================================
# 5. Emerging-Test (Wikipedia)
# =====================================================
def get_emerging_entities(limit=10, days=7):
    url = WIKI_API
    params = {
        "action": "query",
        "list": "recentchanges",
        "rcprop": "title|timestamp",
        "rclimit": limit*3,
        "rcnamespace": 0,
        "rcshow": "!bot",
        "rctype": "new",
        "rcstart": (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "format": "json"
    }
    try:
        HEADERS = {"User-Agent": "MyCRFApp/1.0 (https://example.com)"}
        r = requests.get(url, params=params, headers=HEADERS, timeout=15)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print("⚠️ Lỗi khi gọi Wikipedia API:", e)
        return []

    entities = []
    for rc in data.get("query", {}).get("recentchanges", []):
        title = rc.get("title")
        if title and title[0].isupper() and 2 <= len(title.split()) <= 4:
            entities.append(title)
    return list(set(entities))[:limit]

templates = [
    "Yesterday, {ent} announced a new breakthrough in AI .",
    "{ent} released their latest model in San Francisco .",
    "Many researchers are impressed by {ent} work .",
    "The startup {ent} has gained massive funding recently ."
]

def build_emerging_dataset(entities):
    dataset = []
    for ent in entities:
        tmpl = random.choice(templates)
        sent = tmpl.format(ent=ent)
        tokens = nltk.word_tokenize(sent)
        pos_tags = nltk.pos_tag(tokens)
        labels, ent_tokens, i = [], ent.split(), 0
        while i < len(tokens):
            if tokens[i:i+len(ent_tokens)] == ent_tokens:
                labels.append("B-ENT")
                for j in range(1, len(ent_tokens)): labels.append("I-ENT")
                i += len(ent_tokens)
            else:
                labels.append("O"); i += 1
        dataset.append(list(zip(tokens, [pos for _,pos in pos_tags], labels)))
    return dataset

print("🔎 Đang lấy entity mới nổi từ Wikipedia...")
entities = get_emerging_entities(limit=10, days=7)
print("Entities:", entities)
test_emerging = build_emerging_dataset(entities)
print("Emerging-Test:", len(test_emerging))

# =====================================================
# 6. Chạy mô hình
# =====================================================
models = {
    "Baseline-CRF": {},
    "CRF+NewArticle": {"use_new": True},
    "CRF+Popularity": {"use_pop": True},
    "CRF+Wikidata": {"use_wiki": True},
    "CRF+KB": {"use_new": True, "use_pop": True, "use_wiki": True}
}

results_conll, results_emerg, results_ablation = [], [], []
all_labels = sorted({tag for s in train_data for _, _, tag in s if tag != "O"})

# Build features chỉ 1 lần cho baseline
print("\n⚡ Building baseline features...")
X_train_base = prepare_features_with_progress(train_data, n_jobs=4)
y_train = [sent2labels(s) for s in train_data]
X_test_base = prepare_features_with_progress(test_conll, n_jobs=4)
y_test = [sent2labels(s) for s in test_conll]
X_em_base = prepare_features_with_progress(test_emerging, n_jobs=4)
y_em = [sent2labels(s) for s in test_emerging]

#for name, flags in models.items():
for index, (name, flags) in enumerate(models.items()):
    print("\n" + "=" * 70)
    print(f"Chuẩn bị và huấn luyện/tải mô hình thứ {index + 1}/{len(models)}: {name}")
    print("=" * 70)

    model_path = os.path.join(base_dir, name.replace("+", "_") + ".crfsuite")

    # Train hoặc load mô hình
    if not os.path.exists(model_path):
        print(f"⚡ Không tìm thấy {model_path}, tiến hành huấn luyện mới...")
        X_train = X_train_base if not flags else prepare_features_with_progress(train_data, n_jobs=4, **flags)
        log = train_crf_verbose(X_train, y_train, model_path, max_iter=30)
    else:
        print(f"✅ Đã có sẵn mô hình {model_path}, bỏ qua huấn luyện.")

    # Evaluate CoNLL
    X_test = X_test_base if not flags else prepare_features_with_progress(test_conll, n_jobs=4, **flags)
    p, r, f = eval_crf(model_path, X_test, y_test, all_labels)
    results_conll.append([name, p, r, f])

    table1 = pd.DataFrame(results_conll, columns=["Mô hình", "Precision", "Recall", "F1-score"])
    table1.to_csv(os.path.join(base_dir, "Bang1_CoNLL.csv"), index=False)
    print("\n📊 Bảng 1. Kết quả trên tập CoNLL-2003")
    print(table1)

    # Evaluate Emerging
    X_em = X_em_base if not flags else prepare_features_with_progress(test_emerging, n_jobs=4, **flags)
    p2, r2, f2 = eval_crf(model_path, X_em, y_em, ["B-ENT", "I-ENT"])
    results_emerg.append([name, p2, r2, f2])
    results_ablation.append([name, f2])

    table2 = pd.DataFrame(results_emerg, columns=["Mô hình", "Precision", "Recall", "F1-score"])
    table2.to_csv(os.path.join(base_dir,"Bang2_Emerging.csv"), index=False)
    print("\n📊 Bảng 2. Kết quả trên tập Emerging-Test (Wikipedia)")
    print(table2)

    table3 = pd.DataFrame(results_ablation, columns=["Mô hình", "F1-score"])
    table3.to_csv(os.path.join(base_dir, "Bang3_Ablation.csv"), index=False)
    print("\n📊 Bảng 3. Ablation Study (Emerging-Test)")
    print(table3)

# Lưu cache cuối cùng
save_cache()

print("\n✅ Đã lưu Bang1_CoNLL.csv, Bang2_Emerging.csv, Bang3_Ablation.csv và cache")
