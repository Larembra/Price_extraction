"""Загрузка данных, генерация кандидатов-цен (регулярки) и метрика соревнования."""
import json
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "cleaned_data"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def load():
    """Читает train/val/test (все колонки как строки) и добавляет колонку msgs со списком сообщений."""
    train = pd.read_csv(DATA_DIR / "train.csv", dtype=str)
    val = pd.read_csv(DATA_DIR / "val.csv", dtype=str)
    test = pd.read_csv(DATA_DIR / "test.csv", dtype=str)
    for df in (train, val, test):
        df["msgs"] = df["payload"].map(json.loads)
    return train, val, test


# ---------- регулярки для кандидатов ----------
LB = r"(?![а-яёa-z])"  # после единицы не должно идти буквы
# единицы разрядности: тысяч, тыс, т.р., к, млн, мил, кк, лям, ...
U1 = (
    r"(?:\s?(?:тысяч\w*|тисич\w*|тысч\w*|тыс\.?|т\.?\s?р\.?|тр\.?|тч|т\.?|кк|к|k|"
    r"млн\.?|мил\w*|миллион\w*|милион\w*|мильон\w*|лям\w*|м\.?|мл\.?)" + LB + ")?"
)
# валюта
U2 = r"(?:\.?\s?(?:руб\w*|р\.?|₽|рублей|р)" + LB + ")?"
# число: 12500, 12 500, 12.500, 12,5
NUM = r"\d+(?:[ \u00a0.,:]\d{3})*(?:[.,]\d+)?"
NUMCAND = re.compile(r"(?<!\d)(?<!\d[.,])" + NUM + U1 + U2, re.I)

# числительные словами и сленг
W = (
    r"(?:один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|"
    r"двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|"
    r"девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|"
    r"девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|"
    r"тысяч\w*|миллион\w*|милион\w*|мильон\w*|лям\w*|полтора|полтинник\w*|сотк\w*|"
    r"десятк\w*|пол\w*|пару|пара)"
)
WORDCAND = re.compile(
    r"(?<![а-яё])" + W + r"(?:\s" + W + r"){0,3}" + U1 + U2 + r"(?![а-яё])", re.I
)


def cands(text):
    """Возвращает список (start, end, text) кандидатов-цен в тексте сообщения."""
    out = []
    for rx in (NUMCAND, WORDCAND):
        for m in rx.finditer(text):
            raw = m.group(0)
            t = raw.strip()
            if t.endswith("."):
                t = t[:-1].rstrip()
            out.append((m.start(), m.start() + len(raw.rstrip().rstrip(".")), t))
    return out


def metric(df, pred):

    res = {}
    for v, g in df.assign(pred=pred).groupby("vertical"):
        P = (g.pred != "NONE").sum()
        T = (g.target != "NONE").sum()
        C = ((g.pred != "NONE") & (g.pred == g.target)).sum()
        res[v] = 2 * C / (P + T) if P + T else 0
    res["macro"] = sum(res.values()) / 4
    return {k: round(float(x), 4) for k, x in res.items()}
