"""④续：ML 版指增也逃不过幸存者偏差吗？

把 lesson17 的 ML 指增(无泄漏LGBM alpha + MV机器)分别在两个股票池上跑:
  biased: 当前固定500 (zz500)
  PIT   : 每日真实成分 (zz500pit + 月度成分过滤)
看 ML 的 1.22 在真实股票池上掉到多少 -> 证明偏差在【股票池】, 不在【线性还是ML】。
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
import lightgbm as lgb
from datalayer import DataLayer

H, STEP, WARM, TE, TOB, CAP, COST = 20, 5, 15, 0.0173, 0.35, 0.05, 0.0010
FEATS = ["rev20", "rev5", "lowvol", "maxret", "turn", "amihud"]
STYLES = ["size", "lowvol", "turn", "rev20", "quality"]
K = len(STYLES)
members = pd.read_parquet("data/parquet/zz500_pit_members.parquet")
mem_dates = np.sort(members["date"].unique())
PARAMS = dict(objective="regression", num_leaves=15, learning_rate=0.05, min_child_samples=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbosity=-1, seed=0, num_threads=4)


def z(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def wz(s):
    m = s.median()
    mad = (s - m).abs().median() * 1.4826
    return z(s.clip(m - 3 * mad, m + 3 * mad) if mad > 0 else s)


def fit_pred(Xtr, ytr, Xte):
    return lgb.train(PARAMS, lgb.Dataset(Xtr, label=ytr), num_boost_round=120).predict(Xte)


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


def active_members(T):
    d = mem_dates[mem_dates <= np.datetime64(T)]
    return set(members.loc[members["date"] == d[-1], "code"]) if len(d) else None


def backtest_ml(prefix, use_pit):
    dl = DataLayer(f"data/parquet/{prefix}_raw_daily.parquet", "data/parquet/fin_pit.parquet")
    hfq = pd.read_parquet(f"data/parquet/{prefix}_close_hfq.parquet").sort_index()
    meta = pd.read_parquet(f"data/parquet/{prefix}_meta.parquet")
    raw = pd.read_parquet(f"data/parquet/{prefix}_raw_daily.parquet")
    raw["date"] = pd.to_datetime(raw["date"])
    vol = raw.pivot_table(index="date", columns="code", values="volume").reindex(hfq.index)
    cls = raw.pivot_table(index="date", columns="code", values="close").reindex(hfq.index)
    shares = meta.set_index("code")["shares"]
    ret = hfq.pct_change()
    amount = (cls * vol).replace(0, np.nan)
    W = {"rev20": -(hfq / hfq.shift(20) - 1), "rev5": -(hfq / hfq.shift(5) - 1),
         "lowvol": -ret.rolling(20).std(), "maxret": -ret.rolling(20).max(),
         "turn": -(vol.div(shares, axis=1)).rolling(20).mean(),
         "amihud": (ret.abs() / amount).rolling(20).mean() * 1e8}
    pos_of = {d: i for i, d in enumerate(hfq.index)}
    fwd = hfq.shift(-H) / hfq - 1
    # 周频训练面板
    Xl, yl, epl = [], [], []
    for T in hfq.index[20:len(hfq) - H:STEP]:
        fr = pd.DataFrame({f: W[f].loc[T] for f in FEATS}); fr["fwd"] = fwd.loc[T]; fr = fr.dropna()
        if len(fr) < 100:
            continue
        Xl.append(np.column_stack([wz(fr[f]).values for f in FEATS]))
        yl.append(z(fr["fwd"]).values); epl.append(np.full(len(fr), pos_of[T] + H))
    Xall, yall, epos = np.vstack(Xl), np.concatenate(yl), np.concatenate(epl)
    # 月度快照(可选成分过滤)
    snaps, facret = [], []
    for T in hfq.index[20:len(hfq) - H:H]:
        t = dl.tradeable(T.strftime("%Y-%m-%d"))
        if t.empty:
            continue
        u = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
        if use_pit:
            am = active_members(T)
            if am:
                u = u[u["code"].isin(am)]
        u["log_mcap"] = np.log(u["close"] * u["shares"])
        u = u.merge(dl.asof_financials(T, "roe")[["code", "roe"]], on="code", how="left")
        for f in FEATS:
            u[f] = u["code"].map(W[f].loc[T])
        u["size"], u["quality"] = u["log_mcap"], u["roe"]
        u["fwd"] = u["code"].map(fwd.loc[T])
        df = u.dropna(subset=FEATS + STYLES + ["industry", "fwd"]).reset_index(drop=True)
        if len(df) < 50:
            continue
        feat = np.column_stack([wz(df[f]).values for f in FEATS])
        B = np.column_stack([z(df[s]).values for s in STYLES])
        wb = (df["close"] * df["shares"]).values; wb = wb / wb.sum()
        X = np.column_stack([B, np.ones(len(df))])
        coef, *_ = np.linalg.lstsq(X, df["fwd"].values, rcond=None)
        snaps.append({"feat": feat, "B": B, "wb": wb, "fwd": df["fwd"].values, "pos": pos_of[T],
                      "codes": df["code"].values, "resid": df["fwd"].values - X @ coef, "ind": df["industry"].values})
        facret.append(coef[:K])
    facret = np.array(facret)
    rows, prev = [], None
    for i in range(WARM, len(snaps)):
        s = snaps[i]
        F, spec = np.cov(facret[:i].T), float(np.mean([np.var(snaps[j]["resid"]) for j in range(i)]))
        mask = epos < s["pos"]
        ml_alpha = z(pd.Series(fit_pred(Xall[mask], yall[mask], s["feat"]))).values
        wp = prev.reindex(s["codes"], fill_value=0).values if prev is not None else s["wb"]
        w = solve_mv(s, F, spec, wp, ml_alpha)
        if w is None:
            continue
        ws = pd.Series(w, index=s["codes"])
        pv = prev if prev is not None else pd.Series(s["wb"], index=s["codes"])
        bench = s["wb"] @ s["fwd"]
        rows.append({"net": float(w @ s["fwd"] - tc(ws, pv) * COST - bench)})
        prev = ws
    return pd.DataFrame(rows)


ann = 242 / H
print("=" * 60)
print("ML指增: 有偏 vs 点位成分股")
print(f"{'版本':22}{'净年化超额':>12}{'净IR':>9}{'评估':>6}")
res = {}
for prefix, pit, name in [("zz500", False, "ML 有偏(固定500)"), ("zz500pit", True, "ML 点位(真实成分)")]:
    R = backtest_ml(prefix, pit)
    res[name] = R
    ax = R["net"].mean() * ann
    print(f"{name:22}{ax*100:>11.1f}%{ax/(R['net'].std()*np.sqrt(ann)):>9.2f}{len(R):>6}")
print("=" * 60)

fig, ax = plt.subplots(figsize=(11, 5.5))
en = {"ML 有偏(固定500)": "ML biased: current members", "ML 点位(真实成分)": "ML point-in-time members"}
for name, c in zip(res, ["#7f8c8d", "#c0392b"]):
    R = res[name]
    ir = R["net"].mean() * ann / (R["net"].std() * np.sqrt(ann))
    ax.plot(np.cumsum(R["net"]) * 100, lw=2, color=c, label=f"{en[name]}  (IR {ir:.2f})")
ax.axhline(0, color="k", lw=0.8)
ax.set_title("ML index enhancement: biased vs point-in-time universe\nML is NOT immune — the bias is in the universe, not the model")
ax.set_xlabel("rebalance #"); ax.set_ylabel("cumulative net excess %"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/lesson19_ml_survivorship.png", dpi=130)
print("图已保存 results/lesson19_ml_survivorship.png")
