"""Признаки для кандидатов-цен: по одной строке на каждый вариант кандидата из реплик покупателя."""
import re

import numpy as np
import pandas as pd

from common import VERTICALS, cands

WORDS = dict(
    один=1, одну=1, два=2, две=2, пару=2, пара=2, три=3, четыре=4, пять=5, шесть=6, семь=7, восемь=8,
    девять=9, десять=10, одиннадцать=11, двенадцать=12, тринадцать=13, четырнадцать=14, пятнадцать=15,
    шестнадцать=16, семнадцать=17, восемнадцать=18, девятнадцать=19, двадцать=20, двадцати=20,
    тридцать=30, тридцати=30, сорок=40, пятьдесят=50, шестьдесят=60, семьдесят=70, восемьдесят=80,
    девяносто=90, сто=100, ста=100, двести=200, двухсот=200, триста=300, трехсот=300, четыреста=400,
    четырехсот=400, пятьсот=500, пятисот=500, шестьсот=600, шестисот=600, семьсот=700, семисот=700,
    восемьсот=800, восьмисот=800, девятьсот=900, полтора=1.5, полторы=1.5,
)
K_UNIT = r"[,\s]{0,3}(тыс|тис|тыщ|тиш|ть|т\.?\s?р|тч|т(?![а-яё])|к(?![а-яё])|k(?![a-z]))"
M_UNIT = r"[,\s]{0,3}(кк|млн|мил|мель|лям|м\.?\s?р|мл|м(?![а-яё]))"

OFFER = re.compile(r"\b(за|могу|готов\w*|предл\w+|дам|бюджет\w*|заберу|куплю|взял\w*|отда\w+|уступ\w+|"
                   r"рассм\w+|договор\w+|устро\w+|налич\w+|максимум|край\w*)\b")
REFUSE = re.compile(r"\b(нет|не|мало|дорого|край\w*|минимум|неинтересно)\b")
AGREE = re.compile(r"\b(да|хорошо|согласен|согласна|приезжайте|договорились|ок|давайте|забирайте)\b")
# число - не цена, если дальше идёт другая единица измерения
NOT_PRICE = re.compile(r"^\s?(км|см|мм|кв|м2|м²|соток|сот\b|шт|год|г\b|гб|л\b|л\.с|дн|день|дней|чел|"
                       r"мес|час|лет|%|кг|вт|градус|-?го\b)")


def val(t):
    """Грубая оценка числового значения цены в рублях (nan, если не удалось)."""
    tl = t.lower().replace("ё", "е").replace(" ", " ")
    m = re.search(r"\d+(?:[ .,:’']\d{3})*(?:[.,’']\d+)?", tl)
    if not m:
        if "косар" in tl:
            return 1e3
        if "полтинник" in tl:
            return 5e4
        if "полмиллион" in tl or "поллям" in tl:
            return 5e5
        total, cur, seen = 0.0, 0.0, False
        for w in re.findall(r"[а-я]+", tl):
            if w in WORDS:
                cur, seen = cur + WORDS[w], True
            elif w.startswith(("тысяч", "тыщ")):
                total, cur, seen = total + (cur or 1) * 1e3, 0.0, True
            elif w.startswith(("миллион", "милион", "мильон", "лям")):
                total, cur, seen = total + (cur or 1) * 1e6, 0.0, True
        return total + cur if seen else np.nan
    n = m.group(0)
    if re.fullmatch(r"\d{1,4}([ .,:’']\d{3})+", n):
        n = re.sub(r"[ .,:’']", "", n)
    n = re.sub(r"[,’']", ".", n)
    try:
        x = float(n)
    except ValueError:
        return np.nan
    head, rest = tl[:m.start()], tl[m.end():]
    mil = re.match(M_UNIT, rest)
    if mil:
        tail = re.match(r"[а-я]*[\s.,…]{0,4}(\d{1,3})(?!\d)", rest[mil.end():])
        return x * 1e6 + (float(tail.group(1)) * 1e3 if tail else 0)
    if "миллион" in head or "лям" in head:  # "миллион 100"
        return 1e6 + x * 1e3
    if x < 1e4 and ("тыс" in head or re.match(K_UNIT, rest)):
        return x * 1e3
    return x


def mentions(text):
    """По одному (значение, start) на упоминание: берём самый длинный вариант."""
    main = {}
    for a, b, t, g in cands(text):
        if g not in main or b - a > main[g][1] - main[g][0]:
            main[g] = (a, b, t)
    return [(val(t), a) for a, b, t in main.values()]


def scale_ratio(v, ref):
    """log10(v/ref) по модулю 1000: "1.8" и "1950" (тысяч) сравниваются корректно."""
    if not (v == v and ref == ref and v > 0 and ref > 0):
        return -9.0, -9.0
    d = np.log10(v / ref)
    return d, (d + 1.5) % 3 - 1.5


def build(df):
    """Возвращает dict: f - числовые признаки, left/right/cand/msg/prev/next - тексты."""
    rows = []
    texts = {k: [] for k in ("left", "right", "cand", "msg", "prev", "next")}
    for di, r in enumerate(df.itertuples()):
        msgs = r.msgs
        nm = len(msgs)
        ment = [mentions(m["text"]) for m in msgs]
        seller = [(i, v) for i, m in enumerate(msgs) if m["side"] for v, _ in ment[i] if v == v]
        seller_vals = [v for _, v in seller]
        smax = max(seller_vals, default=np.nan)
        buyer_idx = [i for i, m in enumerate(msgs) if m["side"] is not True]
        # упоминания покупателя по порядку и их варианты
        groups = []
        for i in buyer_idx:
            by_g = {}
            for a, b, t, g in cands(msgs[i]["text"]):
                by_g.setdefault(g, []).append((a, b, t))
            groups += [(i, vs) for _, vs in sorted(by_g.items())]
        gvals = [val(max(vs, key=lambda x: x[1] - x[0])[2]) for _, vs in groups]
        fin = [v for v in gvals if v == v]
        vmax = max(fin, default=np.nan)
        k = 0
        for gi, (i, vs) in enumerate(groups):
            tx = msgs[i]["text"]
            low = tx.lower()
            bi = buyer_idx.index(i)
            prev_i = next((j for j in range(i - 1, -1, -1) if msgs[j]["side"]), None)
            next_i = next((j for j in range(i + 1, nm) if msgs[j]["side"]), None)
            prev_t = msgs[prev_i]["text"].lower() if prev_i is not None else ""
            # весь ответ продавца: все его подряд идущие реплики после кандидата
            reply = []
            if next_i is not None:
                j = next_i
                while j < nm and msgs[j]["side"]:
                    reply.append(msgs[j]["text"].lower())
                    j += 1
            next_t = " / ".join(reply)
            s_before = next((v for j, v in reversed(seller) if j < i), np.nan)
            s_after = next((v for j, v in seller if j > i), np.nan)
            longest = max(b - a for a, b, _ in vs)
            shortest = min(b - a for a, b, _ in vs)
            for a, b, t in vs:
                v = val(t)
                if v != v:
                    v = gvals[gi]
                right = low[b:b + 30]
                d_max, m_max = scale_ratio(v, smax)
                d_bef, m_bef = scale_ratio(v, s_before)
                d_aft, m_aft = scale_ratio(v, s_after)
                f = dict(
                    di=di, k=k, t=t, v=v, gid=gi,
                    logv=np.log10(v + 1) if v == v else -1,
                    vert=VERTICALS.index(r.vertical),
                    msg_i=i, msg_rel=i / max(nm - 1, 1), nmsg=nm, msgs_after=nm - 1 - i,
                    bi=bi, bi_rev=len(buyer_idx) - 1 - bi,
                    pos=a, pos_rel=a / max(len(tx), 1), mlen=len(tx),
                    ncand_msg=sum(1 for j, _ in groups if j == i), ncand=len(groups),
                    g_rev=len(groups) - 1 - gi,
                    # варианты написания одного упоминания
                    nvar=len(vs), v_len=b - a, v_longest=int(b - a == longest),
                    v_shortest=int(b - a == shortest), v_dot=int(t.endswith(".")),
                    v_cur=int(bool(re.search(r"руб|₽|\$|\bр\b", t.lower()))),
                    has_digit=int(bool(re.search(r"\d", t))),
                    has_unit=int(bool(re.search(r"[а-яa-z₽$]", t, re.I))),
                    # сравнение с другими числами
                    rank_v=sum(1 for x in fin if v == v and x > v),
                    ratio_max=(v / vmax if v == v and vmax == vmax and vmax else -1),
                    d_smax=d_max, m_smax=m_max, d_sbef=d_bef, m_sbef=m_bef, d_saft=d_aft, m_saft=m_aft,
                    eq_seller_before=int(any(v == x for j, x in seller if j < i)),
                    eq_seller_after=int(any(v == x for j, x in seller if j > i)),
                    same_later=sum(1 for x in gvals[gi + 1:] if x == v),
                    other_later=sum(1 for x in gvals[gi + 1:] if x == x and x != v),
                    n_seen=sum(1 for x in gvals if x == v),
                    # локальный контекст
                    has_q_after=int(tx[b:b + 3].strip().startswith("?")),
                    q_in_msg=int("?" in tx),
                    offer_left=len(OFFER.findall(low[max(0, a - 40):a])),
                    offer_msg=len(OFFER.findall(low)),
                    not_price=int(bool(NOT_PRICE.match(right))),
                    is_year=int(v == v and 1950 <= v <= 2030),
                    range_left=int(bool(re.search(r"\d\s?[-–]\s?$", low[max(0, a - 4):a]))),
                    range_right=int(bool(re.match(r"\s?[-–]\s?\d", right))),
                    only_number=int(len(tx.strip()) - (b - a) <= 2),
                    # реакция продавца
                    has_reply=int(bool(reply)),
                    reply_refuse=len(REFUSE.findall(next_t)),
                    reply_agree=len(AGREE.findall(next_t)),
                    seller_prev_len=len(prev_t),
                )
                rows.append(f)
                texts["left"].append(low[max(0, a - 40):a])
                texts["right"].append(right)
                texts["cand"].append(t.lower())
                texts["msg"].append(low[:300])
                texts["prev"].append(prev_t[-80:])
                texts["next"].append(next_t[:100])
                k += 1
    return dict(f=pd.DataFrame(rows), **texts)