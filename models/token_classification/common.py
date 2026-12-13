import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "cleaned_data"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
VERTICALS = ["Goods", "Transport", "Realty", "Services"]
LABEL2ID = {"O": 0, "B-PRICE": 1, "I-PRICE": 2}
ID2LABEL = {value: key for key, value in LABEL2ID.items()}


def load():
    train = pd.read_csv(DATA_DIR / "train.csv", dtype=str, keep_default_na=False)
    val = pd.read_csv(DATA_DIR / "val.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(DATA_DIR / "test.csv", dtype=str, keep_default_na=False)
    for frame in (train, val, test):
        frame["msgs"] = frame["payload"].map(json.loads)
    return train, val, test


def metric(frame, pred):
    result = {}
    scored = frame.assign(pred=pred)
    for vertical in VERTICALS:
        group = scored.loc[scored["vertical"] == vertical]
        predicted_prices = int((group["pred"] != "NONE").sum())
        gold_prices = int((group["target"] != "NONE").sum())
        correct_prices = int(
            ((group["pred"] != "NONE") & (group["pred"] == group["target"])).sum()
        )
        result[vertical] = (
            2 * correct_prices / (predicted_prices + gold_prices)
            if predicted_prices + gold_prices
            else 0.0
        )
    result["macro"] = sum(result.values()) / len(VERTICALS)
    return {key: round(float(value), 4) for key, value in result.items()}


def target_occurrences(text, target):
    value = str(target).strip()
    if not value or value.upper() == "NONE":
        return []
    parts = value.split()
    pattern = r"\s+".join(re.escape(part) for part in parts)
    try:
        return [(match.start(), match.end()) for match in re.finditer(pattern, text, re.IGNORECASE)]
    except re.error:
        return []


def serialize_dialogue(row):
    parts = [f"[VERTICAL] {row.vertical}"]
    spans = []
    cursor = len(parts[0])
    target = getattr(row, "target", "NONE")
    for message in row.msgs:
        marker = "[BUYER]" if message.get("side") is False else "[SELLER]"
        prefix = f"\n{marker} "
        parts.append(prefix)
        cursor += len(prefix)
        text = str(message.get("text", ""))
        start = cursor
        parts.append(text)
        cursor += len(text)
        spans.extend(
            (start + left, start + right)
            for left, right in target_occurrences(text, target)
        )
    return "".join(parts), spans


def price_value(text):
    lower = text.lower()
    match = re.search(r"\d+(?:[ \u00a0.,:]\d{3})*(?:[.,]\d+)?", text)
    if match:
        number = match.group(0).replace("\u00a0", "").replace(" ", "")
        if re.fullmatch(r"\d{1,3}([.,:]\d{3})+", number):
            number = re.sub(r"[.,:]", "", number)
        number = number.replace(",", ".").replace(":", "")
        try:
            value = float(number)
        except ValueError:
            return np.nan
        unit = lower[match.end():]
        if re.match(r"\s?(кк|млн|мил|лям|м\b|мл)", unit):
            value *= 1e6
        elif re.match(r"\s?(тыс|тис|тысч|т\b|т\.|тр|тч|к\b|k\b)", unit):
            value *= 1e3
        return value
    if re.search(r"миллион|милион|мильон|лям|мл", lower):
        return 1e6
    if "тысяч" in lower:
        return 1e3
    return np.nan


def decode_predictions(frame, candidates, threshold=0.5, mode="prob"):
    predictions = []
    for row_candidates in candidates:
        valid = [item for item in row_candidates if item[1] >= threshold]
        if not valid:
            predictions.append("NONE")
            continue
        if mode == "maxval" and all(not np.isnan(item[2]) for item in valid):
            selected = max(valid, key=lambda item: (item[2], item[1]))
        else:
            selected = max(valid, key=lambda item: item[1])
        predictions.append(selected[0])
    return predictions


def error_counts(frame, pred, candidates):
    counts = {
        "ok_price": 0,
        "ok_none": 0,
        "false_price": 0,
        "missed_price": 0,
        "wrong_price": 0,
        "gold_not_in_candidates": 0,
        "gold_without_literal_match": 0,
        "multiple_literal_matches": 0,
    }
    for index, (prediction, gold) in enumerate(zip(pred, frame["target"])):
        if prediction == gold:
            counts["ok_none" if gold == "NONE" else "ok_price"] += 1
        elif gold == "NONE":
            counts["false_price"] += 1
        elif prediction == "NONE":
            counts["missed_price"] += 1
        else:
            counts["wrong_price"] += 1
        found = [item[0] for item in candidates[index]]
        if gold != "NONE" and gold not in found:
            counts["gold_not_in_candidates"] += 1
        if gold != "NONE":
            occurrences = target_occurrences(" ".join(str(m.get("text", "")) for m in frame.iloc[index].msgs), gold)
            if not occurrences:
                counts["gold_without_literal_match"] += 1
            elif len(occurrences) > 1:
                counts["multiple_literal_matches"] += 1
    return counts
