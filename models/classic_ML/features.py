"""Признаки для кандидатов-цен: по одной строке на каждого кандидата из реплик покупателя."""
import re

import numpy as np
import pandas as pd

from common import VERTICALS, cands


def val(t):
    """Грубая оценка числового значения цены в рублях (nan, если не удалось)."""
    tl = t.lower()
    m = re.search(r"\d+(?:[ \u00a0.,:]\d{3})*(?:[.,]\d+)?", t)
    if m:
        n = m.group(0).replace("\u00a0", "").replace(" ", "")
        if re.fullmatch(r"\d{1,3}([.,:]\d{3})+", n):
            n = re.sub(r"[.,:]", "", n)
        n = n.replace(",", ".").replace(":", "")
        try:
            x = float(n)
        except ValueError:
            return np.nan
        rest = tl[m.end():]
        if re.match(r"\s?(кк|млн|мил|лям|м\b|мл)", rest):
            x *= 1e6
        elif re.match(r"\s?(тыс|тис|тысч|т\b|т\.|тр|тч|к\b|k\b)", rest):
            x *= 1e3
        return x
    if re.search(r"миллион|милион|мильон|лям|мл", tl):
        return 1e6
    if "тысяч" in tl:
        return 1e3
    return np.nan


def build(df):
    """Возвращает (таблица числовых признаков, левые окна, правые окна, тексты, пред. реплики продавца)."""
    rows, txt_l, txt_r, txt_c, txt_p = [], [], [], [], []
    for di, r in enumerate(df.itertuples()):
        msgs = r.msgs
        nm = len(msgs)
        seller_vals = [
            v for m in msgs if m["side"] for c in cands(m["text"]) for v in [val(c[2])] if v == v
        ]
        smax = max(seller_vals) if seller_vals else np.nan
        buyer_idx = [i for i, m in enumerate(msgs) if m["side"] is False]
        allc = []
        for i in buyer_idx:
            for (a, b, t) in cands(msgs[i]["text"]):
                allc.append((i, a, b, t))
        vals = [val(c[3]) for c in allc]
        fin = [v for v in vals if v == v]
        vmax = max(fin) if fin else np.nan
        for k, (i, a, b, t) in enumerate(allc):
            tx = msgs[i]["text"]
            v = vals[k]
            prev_seller = ""
            for j in range(i - 1, -1, -1):
                if msgs[j]["side"]:
                    prev_seller = msgs[j]["text"]
                    break
            nxt_seller = ""
            for j in range(i + 1, nm):
                if msgs[j]["side"]:
                    nxt_seller = msgs[j]["text"]
                    break
            bi = buyer_idx.index(i)
            f = dict(
                di=di, k=k, t=t, v=v,
                logv=np.log10(v + 1) if v == v else -1,
                vert=VERTICALS.index(r.vertical),
                msg_i=i, msg_rel=i / max(nm - 1, 1), nmsg=nm,
                bi=bi, bi_rev=len(buyer_idx) - 1 - bi,
                is_last_buyer=int(bi == len(buyer_idx) - 1),
                pos=a, pos_rel=a / max(len(tx), 1), mlen=len(tx),
                ncand_msg=sum(1 for c in allc if c[0] == i),
                ncand=len(allc),
                rank_v=sum(1 for x in fin if v == v and x > v),
                is_max=int(v == vmax) if v == v else 0,
                ratio_max=(v / vmax if v == v and vmax and vmax == vmax else -1),
                ratio_seller=(v / smax if v == v and smax == smax and smax > 0 else -1),
                eq_seller=int(any(v == x for x in seller_vals)) if v == v else 0,
                has_digit=int(bool(re.search(r"\d", t))),
                has_unit=int(bool(re.search(r"[а-яa-z₽]", t, re.I))),
                n_seen=sum(1 for c in allc if c[3] == t),
                first_occ=int(all(c[3] != t for c in allc[:k])),
                has_q_after=int(tx[b:b + 3].strip().startswith("?")),
                seller_after_has_no=int(
                    bool(re.search(r"\b(нет|не отдам|не уступ|не торг)", nxt_seller.lower()))
                ),
                seller_prev_len=len(prev_seller),
            )
            rows.append(f)
            txt_l.append(tx[max(0, a - 40):a].lower())
            txt_r.append(tx[b:b + 30].lower())
            txt_c.append(t.lower())
            txt_p.append(prev_seller[-80:].lower())
    return pd.DataFrame(rows), txt_l, txt_r, txt_c, txt_p
