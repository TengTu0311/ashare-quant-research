"""重建稳健alpha · 终审: 在真实点位股票池上跑 MV 回测, 看净IR能否转正。

稳健alpha = 价值BP + 成长 + 低波 (扔掉质量, 扔掉买垃圾的反转/换手/彩票)。
风险模型风格 = [size, turn, rev20, maxret, amihud] (我们【不押注】的量价/规模, 用来中性化)
  —— 用上 lesson13 教训: alpha因子(价值/成长/低波)不放进风险模型惩罚。
对照: 量价8因子(杀死的那个, 在真实池上-0.58)。全在 zz500pit + 月度成分。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cvxpy as cp
from datalayer import DataLayer

H, WARM, TE, TOB, CAP, COST = 20, 15, 0.0173, 0.35, 0.05, 0.0010
RISK = ["size", "rev20", "rev5"]   # 风险风格(不押注的): 用价格类, 避开volume类(易NaN)
K = len(RISK)
dl = DataLayer("data/parquet/zz500pit_raw_daily.parquet", "data/parquet/fin_pit2.parquet")
hfq = pd.read_parquet("data/parquet/zz500pit_close_hfq.parquet").sort_index()
meta = pd.read_parquet("data/parquet/zz500pit_meta.parquet")
raw = pd.read_parquet("data/parquet/zz500pit_raw_daily.parquet")
raw["date"] = pd.to_datetime(raw["date"])
vol = raw.pivot_table(index="date", columns="code", values="volume").reindex(hfq.index)
cls = raw.pivot_table(index="date", columns="code", values="close").reindex(hfq.index)
shares = meta.set_index("code")["shares"]
ret = hfq.pct_change()
amount = (cls * vol).replace(0, np.nan)
W = {"rev20": -(hfq / hfq.shift(20) - 1), "lowvol": -ret.rolling(20).std(),
     "maxret": -ret.rolling(20).max(), "turn": -(vol.div(shares, axis=1)).rolling(20).mean(),
     "amihud": (ret.abs() / amount).rolling(20).mean() * 1e8, "rev5": -(hfq / hfq.shift(5) - 1)}
members = pd.read_parquet("data/parquet/zz500_pit_members.parquet")
mem_dates = np.sort(members["date"].unique())
fwd = hfq.shift(-H) / hfq - 1
dates = list(hfq.index[20:len(hfq) - H:H])


def z(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def wz(s):
    m = s.median()
    mad = (s - m).abs().median() * 1.4826
    return z(s.clip(m - 3 * mad, m + 3 * mad) if mad > 0 else s)


def neu(f, ind, lm):
    D = pd.get_dummies(ind, drop_first=True).astype(float)
    X = pd.concat([D.reset_index(drop=True), pd.Series(z(lm).values, name="s"),
                   pd.Series(1.0, index=range(len(f)), name="c")], axis=1)
    b, *_ = np.linalg.lstsq(X.values, f.values, rcond=None)
    return z(pd.Series(f.values - X.values @ b))


def active(T):
    d = mem_dates[mem_dates <= np.datetime64(T)]
    return set(members.loc[members["date"] == d[-1], "code"]) if len(d) else None


def solve_mv(s, F, spec, wp, alpha):
    L = np.linalg.cholesky(F + 1e-6 * np.trace(F) / K * np.eye(K))
    w = cp.Variable(len(alpha)); a = w - s["wb"]
    arisk = cp.norm(cp.hstack([L.T @ (s["B"].T @ a), np.sqrt(spec) * a]))
    cons = [cp.sum(w) == 1, w >= 0, w <= CAP, arisk <= TE, cp.norm1(w - wp) <= TOB,
            s["B"][:, 0] @ a <= 0.10, s["B"][:, 0] @ a >= -0.10]
    for g in pd.unique(s["ind"]):
        idx = np.where(s["ind"] == g)[0]
        cons += [cp.sum(a[idx]) <= 0.03, cp.sum(a[idx]) >= -0.03]
    try:
        cp.Problem(cp.Maximize(alpha @ w), cons).solve()
        return None if w.value is None else np.clip(w.value, 0, None) / np.clip(w.value, 0, None).sum()
    except Exception:
        return None


def tc(cur, prev):
    allc = cur.index.union(prev.index)
    return (cur.reindex(allc, fill_value=0) - prev.reindex(allc, fill_value=0)).abs().sum()


snaps, facret = [], []
for T in dates:
    t = dl.tradeable(T.strftime("%Y-%m-%d"))
    if t.empty:
        continue
    u = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
    am = active(T)
    if am:
        u = u[u["code"].isin(am)]
    u["log_mcap"] = u["size"] = np.log(u["close"] * u["shares"])
    for fld in ["bps", "np_yoy", "rev_yoy", "roe"]:
        u = u.merge(dl.asof_financials(T, fld)[["code", fld]], on="code", how="left")
    for f in W:
        u[f] = u["code"].map(W[f].loc[T])
    u["bp"] = u["bps"] / u["close"]
    u["fwd"] = u["code"].map(fwd.loc[T])
    df = u.dropna(subset=["bp", "np_yoy", "rev_yoy", "lowvol"] + RISK + ["industry", "fwd"]).reset_index(drop=True)
    if len(df) < 50:
        continue
    for c in ["maxret", "turn", "amihud", "roe"]:           # 死量价基准的成分: 缺失补中位数
        df[c] = df[c].fillna(df[c].median())
    N = lambda c: neu(wz(df[c]), df["industry"], df["log_mcap"])
    # 稳健 alpha
    robust = (N("bp") + (N("np_yoy") + N("rev_yoy")) / 2 + N("lowvol")).values / 3
    # 死掉的量价8因子(参照)
    qp = sum(N(c) for c in ["rev20", "rev5", "lowvol", "maxret", "turn", "amihud"]) + N("roe") + N("np_yoy")
    qp = (qp / 8).values
    B = np.column_stack([z(df[s]).values for s in RISK])
    wb = (df["close"] * df["shares"]).values; wb = wb / wb.sum()
    X = np.column_stack([B, np.ones(len(df))])
    coef, *_ = np.linalg.lstsq(X, df["fwd"].values, rcond=None)
    snaps.append({"robust": robust, "qp": qp, "B": B, "wb": wb, "fwd": df["fwd"].values,
                  "codes": df["code"].values, "resid": df["fwd"].values - X @ coef, "ind": df["industry"].values})
    facret.append(coef[:K])
facret = np.array(facret)

rows = []
prev = {"robust": None, "qp": None}
for i in range(WARM, len(snaps)):
    s = snaps[i]
    F, spec = np.cov(facret[:i].T), float(np.mean([np.var(snaps[j]["resid"]) for j in range(i)]))
    bench = s["wb"] @ s["fwd"]
    out = {"bench": float(bench)}
    for k in ["robust", "qp"]:
        wp = prev[k].reindex(s["codes"], fill_value=0).values if prev[k] is not None else s["wb"]
        w = solve_mv(s, F, spec, wp, s[k])
        if w is None:
            out = None; break
        ws = pd.Series(w, index=s["codes"])
        pv = prev[k] if prev[k] is not None else pd.Series(s["wb"], index=s["codes"])
        out[k] = float(w @ s["fwd"] - tc(ws, pv) * COST - bench)
        prev[k] = ws
    if out:
        rows.append(out)

R = pd.DataFrame(rows)
ann = 242 / H
print("=" * 60)
print("真实点位股票池(zz500pit)上的 MV 指增净IR")
print(f"{'alpha':22}{'净年化超额':>12}{'净IR':>9}")
for k, name in [("qp", "量价8因子(已死)"), ("robust", "稳健(价值+成长+低波)")]:
    ax = R[k].mean() * ann
    print(f"{name:22}{ax*100:>11.1f}%{ax/(R[k].std()*np.sqrt(ann)):>9.2f}")
print("=" * 60)

fig, ax = plt.subplots(figsize=(11, 5.5))
for k, lab, c in [("qp", "value-momentum (dead, -0.58 earlier)", "#7f8c8d"), ("robust", "ROBUST: value+growth+lowvol", "#27ae60")]:
    ir = R[k].mean() * ann / (R[k].std() * np.sqrt(ann))
    ax.plot(np.cumsum(R[k]) * 100, lw=2, color=c, label=f"{lab}  (IR {ir:.2f})")
ax.axhline(0, color="k", lw=0.8)
ax.set_title("Robust alpha on the REAL (point-in-time) universe\nfundamentals + low-vol survive where value-momentum died")
ax.set_xlabel("rebalance #"); ax.set_ylabel("cumulative net excess %"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/lesson21_robust.png", dpi=130)
print("图已保存 results/lesson21_robust.png")
