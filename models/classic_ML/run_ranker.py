"""
Кандидаты (регулярки) + LightGBM-ранкер с подбором гиперпараметров через Optuna.
Финал: на train+val по N_FOLDS фолдам сравниваются 4 варианта (LightGBM; смесь с логистической регрессией;
вторая модель поверх первой; смесь второй модели с первыми двумя). Для test берётся лучший по out-of-fold.
Запуск из любой папки:  python model_testing/run_ranker.py [--mode fresh|resume|best] [--trials 60] [--timeout 1800]
  fresh  - подбор Optuna с нуля (старое исследование удаляется)
  resume - продолжить сохранённое исследование до --trials попыток всего
  best   - не подбирать, взять output/best_config.json
Результат:
  model_testing/output/best_config.json    - лучшая конфигурация Optuna
  model_testing/output/optuna_study.db     - история всех попыток (SQLite)
  model_testing/output/answer.csv          - ответ для test
  model_testing/output/errors/<категория>.csv - примеры ошибок на val (перезаписываются при каждом запуске)
Зависимости: pip install optuna
"""
import argparse
import json
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MaxAbsScaler
from tqdm import tqdm

from common import OUTPUT_DIR, VERTICALS, load, metric
from features import build

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=("fresh", "resume", "best"), default="fresh",
                    help="fresh - подбор с нуля (старое исследование удаляется); "
                         "resume - продолжить подбор с сохранённого исследования до --trials попыток всего; "
                         "best - без подбора, взять сохранённый best_config.json")
parser.add_argument("--trials", type=int, default=100, help="сколько попыток Optuna должно быть всего (включая отсечённые)")
parser.add_argument("--timeout", type=int, default=1800, help="секунд на этот запуск подбора (0 - без ограничения)")
args = parser.parse_args()

N_TRIALS = args.trials
OPTUNA_TIMEOUT = args.timeout or None
N_FOLDS = 5
FINAL_TREES_MULT = 1.1  # в фолде данных чуть больше, чем в train, деревьев берём чуть больше
# быстрый поиск: высокий learning_rate и мало деревьев
FAST_LR, FAST_MAX_TREES, FAST_PATIENCE = 0.1, 500, 30
# доводка лучших параметров: низкий learning_rate и много деревьев
FINAL_LR, FINAL_MAX_TREES, FINAL_PATIENCE = 0.03, 3000, 100

train, val, test = load()

print("Строю признаки...")
F = {"tr": build(train), "va": build(val), "te": build(test)}
for k, v in F.items():
    print(f"  {k}: {len(v['f'])} вариантов кандидатов")


def labels(df, feats):
    gold = df["target"].values
    return np.array([int(t == gold[d]) for t, d in zip(feats.t, feats.di)])


ytr = labels(train, F["tr"]["f"])
yva = labels(val, F["va"]["f"])

num_cols = [c for c in F["tr"]["f"].columns if c not in ("di", "k", "t", "gid")]
VECTORIZERS = {
    "left": TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=3000),
    "right": TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=2000),
    "cand": TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=5, max_features=500),
    "msg": TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=5, max_features=2000),
    "prev": TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=5, max_features=1000),
    "next": TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=5, max_features=1000),
}
for name, vec in VECTORIZERS.items():
    vec.fit(F["tr"][name])


def make_X(key):
    return sp.hstack(
        [sp.csr_matrix(F[key]["f"][num_cols].fillna(-1).values.astype(float))]
        + [vec.transform(F[key][name]) for name, vec in VECTORIZERS.items()]
    ).tocsr()


Xtr, Xva, Xte = make_X("tr"), make_X("va"), make_X("te")
print("Доля положительных кандидатов в train:", round(ytr.mean(), 4))


def decode(df, feats, probs, thresholds):
    """Вероятности вариантов одного упоминания суммируются (это одна цена в разных написаниях).
    Берём лучшее упоминание, если сумма выше порога вертикали, и самое вероятное его написание."""
    groups = {}  # (диалог, упоминание) -> [сумма, лучшая вероятность, лучший текст]
    for d, g, t, p in zip(feats.di, feats.gid, feats.t, probs):
        s = groups.setdefault((d, g), [0.0, -1.0, "NONE"])
        s[0] += p
        if p > s[1]:
            s[1], s[2] = p, t
    best = {}
    for (d, _), (total, _, t) in groups.items():
        score = min(total, 1.0)
        if d not in best or score >= best[d][0]:  # при равенстве - более позднее предложение
            best[d] = (score, t)
    vert = df["vertical"].values
    return [best[i][1] if i in best and best[i][0] >= thresholds[vert[i]] else "NONE" for i in range(len(df))]


f_val = F["va"]["f"]


# ---------- подбор гиперпараметров (Optuna) ----------
def fit_model(params, n_estimators, patience=50, extra_callbacks=()):
    model = lgb.LGBMClassifier(n_estimators=n_estimators, random_state=SEED, n_jobs=-1,
                               subsample_freq=1, verbose=-1, **params)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(patience, verbose=False), *extra_callbacks])
    return model


def prune_callback(trial, every=20):
    """Отсекает безнадёжные попытки по logloss на val. Берём -logloss, т.к. исследование maximize."""
    def cb(env):
        step = env.iteration + 1
        if step % every == 0:
            trial.report(-env.evaluation_result_list[0][2], step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return cb


def objective(trial):
    params = dict(
        learning_rate=FAST_LR,
        num_leaves=trial.suggest_int("num_leaves", 8, 128, log=True),
        max_depth=trial.suggest_int("max_depth", -1, 12),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 60),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.2, 0.9),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        scale_pos_weight=trial.suggest_float("scale_pos_weight", 1.0, 5.0),
    )
    thr = trial.suggest_float("threshold", 0.15, 0.7)
    model = fit_model(params, FAST_MAX_TREES, FAST_PATIENCE, [prune_callback(trial)])
    p = model.predict_proba(Xva)[:, 1]
    pred = decode(val, f_val, p, {v: thr for v in VERTICALS})
    trial.set_user_attr("best_iter", int(model.best_iteration_ or FAST_MAX_TREES))
    return metric(val, pred)["macro"]


CONFIG_PATH = OUTPUT_DIR / "best_config.json"
STUDY_DB = OUTPUT_DIR / "optuna_study.db"
STUDY_NAME = "price_ranker_v2"  # новые признаки - старые попытки несравнимы
OUTPUT_DIR.mkdir(exist_ok=True)
storage = f"sqlite:///{STUDY_DB.as_posix()}"


def save_config(study):
    """Сохраняет лучшую конфигурацию Optuna в output/best_config.json (перезаписывает)."""
    bt = study.best_trial
    params = dict(bt.params)
    cfg = dict(macro_f1_val=bt.value, threshold=params.pop("threshold"),
               best_iter=bt.user_attrs["best_iter"], trial=bt.number,
               n_trials_done=len(study.trials), params=params)
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg


if args.mode == "best":
    if not CONFIG_PATH.exists():
        raise SystemExit(f"Нет файла {CONFIG_PATH}: сначала запустите с --mode fresh или --mode resume")
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    print(f"\nРежим best: беру конфиг из {CONFIG_PATH} (без подбора)")
else:
    if args.mode == "fresh":
        try:
            optuna.delete_study(study_name=STUDY_NAME, storage=storage)
            print("\nСтарое исследование удалено, начинаю с нуля")
        except KeyError:
            pass
    done = 0
    study = optuna.create_study(study_name=STUDY_NAME, storage=storage, direction="maximize",
                                load_if_exists=True,
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=60))
    done = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
               for t in study.trials)
    # seed зависит от числа уже сделанных попыток, чтобы после resume не повторять те же случайные точки
    study.sampler = optuna.samplers.TPESampler(seed=SEED + done)
    remaining = N_TRIALS - done
    print(f"\nOptuna ({args.mode}): уже сделано {done}, осталось {max(remaining, 0)} из {N_TRIALS} "
          f"(таймаут {OPTUNA_TIMEOUT} с)...")
    if remaining > 0:
        pbar = tqdm(total=N_TRIALS, initial=done, desc="Optuna", unit="попытка")

        def _progress(s, t):
            pbar.update(1)
            if t.value is not None:
                pbar.set_postfix(последняя=f"{t.value:.4f}", лучшая=f"{s.best_value:.4f}")
            if any(x.state == optuna.trial.TrialState.COMPLETE for x in s.trials):
                save_config(s)  # конфиг обновляется после каждой попытки, Ctrl+C его не потеряет

        try:
            study.optimize(objective, n_trials=remaining, timeout=OPTUNA_TIMEOUT, callbacks=[_progress])
        except KeyboardInterrupt:
            print("\nПодбор прерван, продолжаю с лучшим из найденного")
        pbar.close()
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise SystemExit("Нет ни одной завершённой попытки Optuna")
    cfg = save_config(study)

best = dict(cfg["params"])
THRESHOLD = cfg["threshold"]
BEST_ITER = cfg["best_iter"]
print("\nЛучший macro-F1 на val:", round(cfg["macro_f1_val"], 4))
print("Лучшие параметры:", best, "| порог:", round(THRESHOLD, 3), "| деревьев:", BEST_ITER)

# ---- доводка: те же параметры, но низкий learning_rate и много деревьев, порог подбираем заново ----
print(f"\nДоводка: learning_rate {FAST_LR} -> {FINAL_LR}, до {FINAL_MAX_TREES} деревьев...")
refined_params = dict(best, learning_rate=FINAL_LR)
refined = fit_model(refined_params, FINAL_MAX_TREES, FINAL_PATIENCE)
p_ref = refined.predict_proba(Xva)[:, 1]
th_scores = {round(float(th), 3): metric(val, decode(val, f_val, p_ref, {v: th for v in VERTICALS}))["macro"]
             for th in np.arange(0.15, 0.7001, 0.025)}
th_ref = max(th_scores, key=th_scores.get)
print(f"  быстрая модель: macro-F1 {cfg['macro_f1_val']:.4f} | доведённая: {th_scores[th_ref]:.4f} "
      f"(порог {th_ref}, деревьев {refined.best_iteration_})")

if th_scores[th_ref] >= cfg["macro_f1_val"]:
    final_params, model, p_val = refined_params, refined, p_ref
    THRESHOLD, BEST_ITER = th_ref, int(refined.best_iteration_ or FINAL_MAX_TREES)
else:
    print("  доводка не помогла, остаюсь на быстрой модели")
    final_params = dict(best, learning_rate=FAST_LR)
    model = fit_model(final_params, FAST_MAX_TREES, FAST_PATIENCE)
    p_val = model.predict_proba(Xva)[:, 1]
    BEST_ITER = cfg["best_iter"]  # THRESHOLD остаётся из конфига
print("Лучшая итерация:", model.best_iteration_, "| порог:", round(THRESHOLD, 3))

print("\nМетрики на val:")
for th in (0.3, 0.4, 0.5, round(THRESHOLD, 3)):
    pred = decode(val, f_val, p_val, {v: th for v in VERTICALS})
    print(f"  thr={th}: {metric(val, pred)}")
gold = val["target"].values
found = {(d, t) for d, t in zip(f_val.di, f_val.t)}
with_price = [i for i in range(len(val)) if gold[i] != "NONE"]
print("Полнота кандидатов на val:", round(np.mean([(i, gold[i]) in found for i in with_price]), 4))

# ---- разбор ошибок на val ----
th_map = {v: THRESHOLD for v in VERTICALS}
pred = decode(val, f_val, p_val, th_map)
cand_sets = f_val.groupby("di").t.apply(set).to_dict()
cat_ids = {c: [] for c in ("false_price", "missed_price", "wrong_price",
                           "gold_not_in_candidates")}
for i, (p, g) in enumerate(zip(pred, val["target"])):
    if p != g:
        if g == "NONE":
            cat_ids["false_price"].append(i)
        elif p == "NONE":
            cat_ids["missed_price"].append(i)
        else:
            cat_ids["wrong_price"].append(i)
    if g != "NONE" and g not in cand_sets.get(i, set()):
        cat_ids["gold_not_in_candidates"].append(i)
cats = {c: len(ids) for c, ids in cat_ids.items()}
print("\nРазбор ошибок на val:", cats)

# ---- файлы с примерами по каждой категории (перезаписываются) ----
ERR_DIR = OUTPUT_DIR / "errors"
ERR_DIR.mkdir(parents=True, exist_ok=True)


cand_df = f_val.copy()
cand_df["prob"] = p_val
cand_df["left_ctx"] = F["va"]["left"]
cand_df["right_ctx"] = F["va"]["right"]
cand_df["prev_seller"] = F["va"]["prev"]
cand_df["is_pred"] = [int(t == pred[d]) for t, d in zip(cand_df.t, cand_df.di)]
cand_df["is_gold"] = [int(t == val["target"].iloc[d]) for t, d in zip(cand_df.t, cand_df.di)]
cand_df = cand_df.rename(columns={"t": "cand_text", "v": "cand_value"})
by_dialog = {d: g for d, g in cand_df.groupby("di")}
top_prob = cand_df.groupby("di").prob.max().to_dict()


def dialog_text(i):
    return " | ".join(f"{'ПРОДАВЕЦ' if m['side'] else 'ПОКУПАТЕЛЬ'}: {m['text']}" for m in val["msgs"].iloc[i])


def dump_category(name, ids):
    """Одна строка на каждого кандидата диалога + строка-заглушка, если кандидатов нет."""
    parts = []
    for i in ids:
        head = dict(
            val_row=i,
            chat_id=val["chat_id"].iloc[i] if "chat_id" in val.columns else i,
            vertical=val["vertical"].iloc[i],
            target=val["target"].iloc[i],
            prediction=pred[i],
            top_prob=round(float(top_prob[i]), 4) if i in top_prob else np.nan,
            gold_in_candidates=int(val["target"].iloc[i] in cand_sets.get(i, set())),
        )
        g = by_dialog.get(i)
        if g is None:
            row = pd.DataFrame([{**head, "dialog": dialog_text(i)}])
        else:
            row = g.drop(columns=["di"]).copy()
            for k, v in head.items():
                row.insert(0, k, v)
            row["dialog"] = ""
            row.iloc[0, row.columns.get_loc("dialog")] = dialog_text(i)
            row = row.sort_values("prob", ascending=False)
        parts.append(row)
    out_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["val_row", "chat_id", "vertical", "target", "prediction"])
    out_df.to_csv(ERR_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")  # перезаписывает файл


for name, ids in cat_ids.items():
    dump_category(name, ids)
print(f"Файлы с примерами ошибок записаны в: {ERR_DIR}")

# ---- финал: сравниваем варианты по out-of-fold на train+val, для test берём лучший ----
X_all = sp.vstack([Xtr, Xva]).tocsr()
y_all = np.concatenate([ytr, yva])
df_all = pd.concat([train, val], ignore_index=True)
f_all = pd.concat([F["tr"]["f"], f_val.assign(di=f_val.di + len(train))], ignore_index=True)
f_test = F["te"]["f"]
folds = list(GroupKFold(N_FOLDS).split(X_all, y_all, groups=f_all.di))


def cross_fit(make_model, X, X_test):
    """Возвращает out-of-fold вероятности для train+val и среднее N_FOLDS моделей для test."""
    oof, p_te = np.zeros(X.shape[0]), np.zeros(X_test.shape[0])
    for fit_idx, hold_idx in folds:
        m = make_model().fit(X[fit_idx], y_all[fit_idx])
        oof[hold_idx] = m.predict_proba(X[hold_idx])[:, 1]
        p_te += m.predict_proba(X_test)[:, 1] / N_FOLDS
    return oof, p_te


n_final = max(int(BEST_ITER * FINAL_TREES_MULT), 1)
print(f"\n[1/3] LightGBM по фолдам (деревьев: {n_final})...")
lgb_oof, lgb_te = cross_fit(
    lambda: lgb.LGBMClassifier(n_estimators=n_final, random_state=SEED, n_jobs=-1,
                               subsample_freq=1, verbose=-1, **final_params),
    X_all, Xte)

print("[2/3] Логистическая регрессия по фолдам...")
scaler = MaxAbsScaler().fit(X_all)
lr_oof, lr_te = cross_fit(lambda: LogisticRegression(C=4, max_iter=1000, solver="liblinear"),
                          scaler.transform(X_all).tocsr(), scaler.transform(Xte).tocsr())


def stage2_features(feats, p, p_lr):
    """Признаки второй модели: уверенность первых двух и положение кандидата среди остальных в диалоге."""
    s = pd.DataFrame(dict(di=feats.di.values, gid=feats.gid.values, p=p, lr=p_lr))
    s["group_sum"] = s.groupby(["di", "gid"]).p.transform("sum")
    d = s.groupby("di")
    stacked = np.c_[
        p, p_lr, s.group_sum,
        d.p.transform("max"), d.p.transform("sum"), p / (d.p.transform("max") + 1e-9),
        s.group_sum - d.group_sum.transform("max"), d.group_sum.rank(ascending=False, method="dense"),
        d.lr.transform("max"),
    ]
    return np.hstack([stacked, feats[num_cols].fillna(-1).values.astype(float)])


print("[3/3] Вторая модель поверх первых двух...")
st_oof, st_te = cross_fit(
    lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=80,
                               colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_lambda=2.0,
                               random_state=SEED, n_jobs=-1, verbose=-1),
    stage2_features(f_all, lgb_oof, lr_oof), stage2_features(f_test, lgb_te, lr_te))

blend_oof, blend_te = 0.65 * lgb_oof + 0.35 * lr_oof, 0.65 * lgb_te + 0.35 * lr_te
VARIANTS = {
    "lgbm": (lgb_oof, lgb_te),
    "lgbm+logreg": (blend_oof, blend_te),
    "stage2": (st_oof, st_te),
    "stage2+blend": ((st_oof + blend_oof) / 2, (st_te + blend_te) / 2),
}

grid = [round(float(x), 3) for x in np.arange(0.15, 0.7001, 0.025)]


def tune_thresholds(p):
    scores = {th: metric(df_all, decode(df_all, f_all, p, {v: th for v in VERTICALS})) for th in grid}
    common_th = max(grid, key=lambda th: scores[th]["macro"])
    # F1 каждой вертикали зависит только от её порога; тянем к общему, чтобы не переобучиться
    return {v: round((max(grid, key=lambda th: scores[th][v]) + common_th) / 2, 3) for v in VERTICALS}


print("\nСравнение вариантов, OOF (train+val):")
results = {}
for name, (p_oof, p_te) in VARIANTS.items():
    th = tune_thresholds(p_oof)
    m = metric(df_all, decode(df_all, f_all, p_oof, th))
    results[name] = (m["macro"], th, p_te)
    print(f"  {name:13s} {m}")

best_name = max(results, key=lambda n: results[n][0])
_, best_th, p_test = results[best_name]
print(f"Для test выбран вариант: {best_name} | пороги: {best_th}")

pred_test = decode(test, f_test, p_test, best_th)

OUTPUT_DIR.mkdir(exist_ok=True)
out = pd.DataFrame({"chat_id": test["chat_id"], "target_price": pred_test})
out.to_csv(OUTPUT_DIR / "answer.csv", index=False, encoding="utf-8")
check = pd.read_csv(OUTPUT_DIR / "answer.csv", dtype=str, keep_default_na=False)
print("\nanswer.csv:", check.shape, "| уникальных chat_id:", check.chat_id.nunique(),
      "| пустых:", int((check.target_price == "").sum()),
      "| доля с ценой:", round((check.target_price != "NONE").mean(), 3))
