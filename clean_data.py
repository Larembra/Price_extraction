import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "cleaned_data"

TRAIN_REMOVALS = {
    "14217036246": (
        "Services",
        "NONE",
        [
            {"side": False, "text": "Салам алейкум"},
            {"side": True, "text": "Уалейкум Салам"},
            {"side": False, "text": "<IMAGE>"},
            {"side": False, "text": "Такой автомобиль интересует?"},
            {"side": True, "text": "Цена?"},
            {"side": False, "text": "200"},
            {"side": False, "text": "Окончательно"},
            {"side": True, "text": "Думаю нет"},
        ],
    ),
    "28268150693": (
        "Transport",
        "NONE",
        [
            {"side": False, "text": "200"},
            {"side": True, "text": "Нет."},
        ],
    ),
    "37997838323": (
        "Transport",
        "90",
        [
            {"side": False, "text": "Исправьте, стоит 90 но за 100 не отдам)))))"},
            {"side": True, "text": "Цена для внимания \nЦенник 185 окончательный"},
            {"side": False, "text": "Ясно"},
        ],
    ),
}

TRAIN_TARGET_UPDATES = {
    "40556834923": "два",
    "35213569553": "две",
    "87398056810": "семь",
    "19229867313": "тысячу",
    "43950901596": "пятьдесят",
    "50823096846": "200 т",
    "56673328742": "250",
    "58079440989": "3р",
    "70458825807": "6",
    "83742770308": "NONE",
    "92871505685": "NONE",
    "27945951589": "NONE",
    "34484696836": "миллиона",
    "96390553057": "4000 р",
}

VAL_TARGET_UPDATES = {
    "43835753698": "NONE",
    "20443295146": "3.4",
    "74471906395": "50,к",
    "69103143079": "NONE",
    "87720016436": "косарь",
}


def canonical_payload(value):
    return json.dumps(json.loads(value), ensure_ascii=False, sort_keys=True)


def remove_train_anomalies(df):
    remove_mask = pd.Series(False, index=df.index)
    for chat_id, (vertical, target, payload) in TRAIN_REMOVALS.items():
        payload_key = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        mask = (
            df["chat_id"].eq(chat_id)
            & df["vertical"].eq(vertical)
            & df["target"].eq(target)
            & df["payload"].map(canonical_payload).eq(payload_key)
        )
        remove_mask |= mask
    return df.loc[~remove_mask].copy()


def target_missing_from_conversation(row):
    target = row["target"]
    if pd.isna(target) or str(target).strip().upper() == "NONE":
        return False
    try:
        messages = json.loads(row["payload"])
        target_text = re.sub(r"\s+", "", str(target)).casefold()
        conversation = "".join(
            re.sub(r"\s+", "", str(message["text"])).casefold()
            for message in messages
        )
        return target_text not in conversation
    except (json.JSONDecodeError, TypeError, KeyError):
        return False


def correct_missing_targets(df):
    mask = df.apply(target_missing_from_conversation, axis=1)
    df.loc[mask, "target"] = "NONE"
    return df


def apply_target_updates(df, updates):
    df["target"] = df.apply(
        lambda row: updates.get(str(row["chat_id"]), row["target"]),
        axis=1,
    )
    return df


def clean_train():
    df = pd.read_csv(SOURCE_DIR / "train.csv", dtype=str, keep_default_na=False)
    before_removals = len(df)
    df = remove_train_anomalies(df)
    removed_anomalies = before_removals - len(df)
    before_duplicates = len(df)
    df = df.drop_duplicates(keep="first").copy()
    removed_duplicates = before_duplicates - len(df)
    df = correct_missing_targets(df)
    df = apply_target_updates(df, TRAIN_TARGET_UPDATES)
    df.to_csv(OUTPUT_DIR / "train.csv", index=False, encoding="utf-8")
    print(
        f"train: removed anomalies {removed_anomalies}, "
        f"full duplicates {removed_duplicates}, rows written {len(df)}"
    )


def clean_val():
    df = pd.read_csv(SOURCE_DIR / "val.csv", dtype=str, keep_default_na=False)
    df = correct_missing_targets(df)
    df = apply_target_updates(df, VAL_TARGET_UPDATES)
    df.to_csv(OUTPUT_DIR / "val.csv", index=False, encoding="utf-8")
    print(f"val: rows written {len(df)}")


def copy_test():
    df = pd.read_csv(SOURCE_DIR / "test.csv", dtype=str, keep_default_na=False)
    df.to_csv(OUTPUT_DIR / "test.csv", index=False, encoding="utf-8")
    print(f"test: unchanged, rows written {len(df)}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clean_train()
    clean_val()
    copy_test()
    print(f"Cleaned files saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
