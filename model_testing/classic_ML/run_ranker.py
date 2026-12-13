"""
Кандидаты (регулярки) + LightGBM-ранкер.
Запуск из любой папки:  python model_testing/run_ranker.py
Результат: model_testing/output/answer.csv  (+ метрики на val в консоли)
"""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from common import OUTPUT_DIR, VERTICALS, load, metric
from features import build

warnings.filterwarnings("ignore")

THRESHOLD = 0.5      # порог вероятности для ответа цену/NONE (общий для всех вертикалей)
N_TREES_FINAL = 450  # число деревьев при финальном обучении на train+val

train, val, test = load()

print("Строю признаки...")
F = {"tr": build(train), "va": build(val), "te": build(test)}
for k, v in F.items():
    print(f"  {k}: {len(v[0])} кандидатов")


def labels(df, feats):
    gold = df["target"].values
    return np.array([int(t == gold[d]) for t, d in zip(feats.t, feats.di)])


ytr = labels(train, F["tr"][0])
yva = labels(val, F["va"][0])

num_cols = [c for c in F["tr"][0].columns if c not in ("di", "k", "t")]
vec_left = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=3000).fit(F["tr"][1])
vec_right = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=2000).fit(F["tr"][2])
vec_prev = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=5, max_features=1000).fit(F["tr"][4])


def make_X(key):
    f, left, right, _, prev = F[key]
    return sp.hstack([
        sp.csr_matrix(f[num_cols].fillna(-1).values.astype(float)),
        vec_left.transform(left),
        vec_right.transform(right),
        vec_prev.transform(prev),
    ]).tocsr()


Xtr, Xva, Xte = make_X("tr"), make_X("va"), make_X("te")
print("Доля положительных кандидатов в train:", round(ytr.mean(), 4))

params = dict(learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.5, min_child_samples=10, verbose=-1)

model = lgb.LGBMClassifier(n_estimators=600, **params)
model.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
print("Лучшая итерация:", model.best_iteration_)
p_val = model.predict_proba(Xva)[:, 1]


def decode(df, feats, probs, thresholds, mode="prob"):
    """Для каждого диалога берём кандидата с максимальной вероятностью (mode='prob')
    или с максимальным значением цены (mode='maxval'), если вероятность выше порога вертикали."""
    best = {}
    for d, t, v, p in zip(feats.di, feats.t, feats.v, probs):
        if p < thresholds[df["vertical"].iloc[d]]:
            continue
        key = p if mode == "prob" else (v if v == v else -1, p)
        if d not in best or key > best[d][0]:
            best[d] = (key, t)
    return [best[i][1] if i in best else "NONE" for i in range(len(df))]


f_val = F["va"][0]
print("\nМетрики на val:")
for mode in ("prob", "maxval"):
    for th in (0.3, 0.4, 0.5):
        pred = decode(val, f_val, p_val, {v: th for v in VERTICALS}, mode)
        print(f"  {mode:7s} thr={th}: {metric(val, pred)}")

# ---- разбор ошибок на val ----
th_map = {v: THRESHOLD for v in VERTICALS}
pred = decode(val, f_val, p_val, th_map, "prob")
cand_sets = f_val.groupby("di").t.apply(set).to_dict()
cats = dict(ok_price=0, ok_none=0, false_price=0, missed_price=0, wrong_price=0, gold_not_in_candidates=0)
for i, (p, g) in enumerate(zip(pred, val["target"])):
    if p == g:
        cats["ok_none" if g == "NONE" else "ok_price"] += 1
    elif g == "NONE":
        cats["false_price"] += 1
    elif p == "NONE":
        cats["missed_price"] += 1
    else:
        cats["wrong_price"] += 1
    if g != "NONE" and g not in cand_sets.get(i, set()):
        cats["gold_not_in_candidates"] += 1
print("\nРазбор ошибок на val:", cats)

# ---- финальная модель на train+val и предсказание test ----
final = lgb.LGBMClassifier(n_estimators=N_TREES_FINAL, **params)
final.fit(sp.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
p_test = final.predict_proba(Xte)[:, 1]
pred_test = decode(test, F["te"][0], p_test, th_map, "prob")

OUTPUT_DIR.mkdir(exist_ok=True)
out = pd.DataFrame({"chat_id": test["chat_id"], "target_price": pred_test})
out.to_csv(OUTPUT_DIR / "answer.csv", index=False, encoding="utf-8")
check = pd.read_csv(OUTPUT_DIR / "answer.csv", dtype=str)
print("\nanswer.csv:", check.shape, "| уникальных chat_id:", check.chat_id.nunique(),
      "| пустых:", int(check.target_price.isna().sum()),
      "| доля с ценой:", round((check.target_price != "NONE").mean(), 3))
