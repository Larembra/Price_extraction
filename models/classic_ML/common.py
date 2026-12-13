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
# единицы разрядности: тысяч, тыщ, тиш, ть, т.р, к, млн, м.р, лям, ...
U1 = re.compile(
    r",?\s{0,2}(?:тысяч\w*|тисяч\w*|тисич\w*|тысч\w*|тыщ\w*|тыс|тиш|тр|тч|ть|т\.?\s?р|т|"
    r"кк|к|k|млн|мил\w*|мельон\w*|мильон\w*|лям\w*|м\.?\s?р|мл|м)" + LB, re.I
)
U2 = re.compile(r"\.?\s?(?:(?:руб\w*|р|₽)" + LB + r"|₽|\$)", re.I)  # валюта
SUF = re.compile(r"\s?/\s?мес\w*|\sв\sмесяц|\s?\+\s?ку" + LB, re.I)  # "руб/мес", "27+ ку"
# число: 12500, 12 500, 12.500, 12,5, 1'5. Группы через пробел - строго по 3 цифры ("2107 4000" не склеиваем)
NUM = re.compile(
    r"(?<!\d)(?<!\d[.,’'])(?:\d{1,4}(?:[  .,:’']\d{3})+(?!\d)|\d+(?:[.,’']\d+)?)"
)
# продолжение после миллионов: "2м 400т", "6мил 900", "1 млн 50", "миллион 100"
TAIL = re.compile(r"[\s.,…]{0,4}\d{1,3}(?![\d%])(?:\s?(?:тыс\w*|тыщ\w*|тр|т\.?\s?р|т|к)" + LB + ")?", re.I)
MILLION = re.compile(r"кк|млн|мил|мель|лям|м", re.I)
PRE = re.compile(r"(?<![а-яё])(?:тысяч[аиу]?|тыс\.?|миллион\w*|лям\w*)\s$", re.I)  # "тысяч 5"

# числительные словами и сленг
W = (
    r"(?:один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|"
    r"двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|"
    r"девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|"
    r"девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|"
    r"двухсот|тр[её]хсот|четыр[её]хсот|пятисот|шестисот|семисот|восьмисот|ста|двадцати|тридцати|"
    r"тысяч\w*|тыщ\w*|миллион\w*|милион\w*|мильон\w*|лям\w*|полтора|полторы|полтинник\w*|"
    r"полмиллиона|полляма|косар\w*|сотк\w*|десятк\w*|пол|пару|пара)"
)
WORDCAND = re.compile(
    r"(?<![а-яё])" + W + r"(?![а-яё])(?:\s" + W + r"(?![а-яё])){0,3}", re.I
)


def _ext(rx, text, pos):
    m = rx.match(text, pos)
    return m.end() if m else pos


def _spans(text):
    """Все варианты границ всех упоминаний цены: с единицей и без, с точкой и без."""
    spans = set()

    def add(a, e):
        while e > a and text[e - 1] in " .,":
            e -= 1
        if e > a:
            spans.add((a, e))
            if text[e:e + 1] == ".":  # в разметке часто "т.р." с точкой
                spans.add((a, e + 1))

    def add_number_like(a, e0):
        e1 = _ext(U1, text, e0)
        e2 = _ext(U2, text, e1)
        for e in (e0, e1, e2, _ext(SUF, text, e2)):
            add(a, e)
        if e1 > e0 and MILLION.search(text[e0:e1]):
            t = TAIL.match(text, e1)
            if t:
                add(a, t.end())
                add(a, _ext(U2, text, t.end()))

    for m in NUM.finditer(text):
        a, e = m.span()
        add_number_like(a, e)
        pre = PRE.search(text[max(0, a - 12):a])
        if pre:
            add_number_like(max(0, a - 12) + pre.start(), e)
    for m in WORDCAND.finditer(text):
        a, e = m.span()
        add(a, e)
        add(a, _ext(U2, text, e))
        if re.search(r"(миллион|милион|мильон|лям)\w*$", m.group(0), re.I):
            t = TAIL.match(text, e)
            if t:
                add(a, t.end())
    return sorted(spans)


def cands(text):
    """Список (start, end, text, group). Варианты одного упоминания (пересекающиеся) имеют общий group."""
    out, group, right = [], -1, -1
    for a, b in _spans(text):
        if a >= right:
            group += 1
        right = max(right, b)
        out.append((a, b, text[a:b], group))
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