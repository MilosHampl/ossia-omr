"""Flagged recall of per-bar confidences on the public benchmark: of the predicted bars that are wrong, how many have confidence < THR.
usage: python3 -I flagged_bars.py <benchmark checkout> <results subdir with <id>.bars.json> [thr]   (imports the benchmark's score.py: read it first)"""
import json, os, sys
from fractions import Fraction
BENCH = os.path.abspath(sys.argv[1])
sys.path.insert(0, BENCH)
import score as S

sub = sys.argv[2]; thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
ex = S.exports()


def groups(p):
    """Like score.normalize, but also returns, per normalised measure, the raw measure indices merged into it."""
    ms, L, N = p['measure_events'], p['lengths'], p['nominal']
    out, grp, i, n = [], [], 0, len(ms)
    while i < n:
        cur, clen, nom = [(o, q, d) for o, q, d, s in ms[i]], L[i], N[i] or Fraction(4)
        g = [i]
        while clen < nom and i + 1 < n and clen + L[i + 1] <= nom and L[i + 1] > 0:
            cur += [(o + clen, q, d) for o, q, d, s in ms[i + 1]]
            clen += L[i + 1]
            i += 1
            g.append(i)
        if not out and 0 < clen < nom:
            cur = [(o + nom - clen, q, d) for o, q, d in cur]
        held = {}
        for o, q, d in cur:
            held[(o, q)] = max(held.get((o, q), d), d)
        out.append(tuple(sorted((o, q, d) for (o, q), d in held.items())))
        grp.append(g)
        i += 1
    return out, grp


tot_wrong = tot_flag = tot_hit = tot_bars = 0
rows = []
for uid, u in S.UPLOADS.items():
    f = os.path.join(BENCH, 'results', sub, f'{uid}.bars.json')
    key = (sub, uid)
    # exports() keys on the results dir name, so ask for it directly
    paths = [p for (t, i), p in ex.items() if t == sub and i == uid]
    if not paths or not os.path.exists(f):
        continue
    conf = [c for page in json.load(open(f)) for c in page]
    pred = S.A.parse(paths[0])
    pk, grp = groups(pred)
    base = S.BASE[uid]
    keys = S.keys_for(base)
    kk = max((S.normalize(k) for k in keys.values()), key=lambda k: S.lcs_len(pk, k) / max(1, len(k)))
    n, m = len(kk), len(pk)
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i][j] = L[i + 1][j + 1] + 1 if kk[i] == pk[j] else max(L[i + 1][j], L[i][j + 1])
    i = j = 0; ok = set()
    while i < n and j < m:
        if kk[i] == pk[j]: ok.add(j); i += 1; j += 1
        elif L[i + 1][j] >= L[i][j + 1]: i += 1
        else: j += 1
    wrong = [j for j in range(m) if j not in ok]
    flagged = [j for j in range(m) if min((conf[r] for r in grp[j] if r < len(conf)), default=1.0) < thr]
    hit = len(set(wrong) & set(flagged))
    rows.append((uid, m, len(wrong), len(flagged), hit))
    tot_wrong += len(wrong); tot_flag += len(flagged); tot_hit += hit; tot_bars += m
for r in rows:
    print('%-3s bars %3d wrong %3d flagged %3d caught %3d' % r)
print(f'TOTAL bars {tot_bars} wrong {tot_wrong} flagged {tot_flag} ({100*tot_flag/max(1,tot_bars):.0f}% of bars) '
      f'recall {100*tot_hit/max(1,tot_wrong):.0f}% precision {100*tot_hit/max(1,tot_flag):.0f}%')
