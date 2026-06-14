"""④ 修幸存者偏差：点位成分股 vs 当前固定名单

同一台 MV 机器、同一套8因子线性alpha，跑两遍对比净IR:
  biased: 当前固定中证500(zz500数据)        —— 我们之前的(净IR1.18)
  PIT   : 每个调仓日用那天真实成分(zz500pit数据 + 月度成分过滤)
看幸存者偏差/成分前视让 1.18 虚高了多少。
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
FEATS = ["rev20", "rev5", "lowvol", "maxret", "turn", "amihud"]
ALPHAF = FEATS + ["quality", "growth"]
STYLES = ["size", "lowvol", "turn", "rev20", "quality"]
K = len(STYLES)
members = pd.read_parquet("data/parquet/zz500_pit_members.parquet")
mem_dates = np.sort(members["date"].unique())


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
    if len(d) == 0:
        return None
    return set(members.loc[members["date"] == d[-1], "code"])


def backtest(prefix, use_pit):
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
    fwd = hfq.shift(-H) / hfq - 1
    dates = list(hfq.index[20:len(hfq) - H:H])
    snaps, facret = [], []
    for T in dates:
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
        u = u.merge(dl.asof_financials(T, "np_yoy")[["code", "np_yoy"]], on="code", how="left")
        for f in W:
            u[f] = u["code"].map(W[f].loc[T])
        u["quality"], u["growth"], u["size"] = u["roe"], u["np_yoy"], u["log_mcap"]
        u["fwd"] = u["code"].map(fwd.loc[T])
        df = u.dropna(subset=ALPHAF + STYLES + ["industry", "fwd"]).reset_index(drop=True)
        if len(df) < 50:
            continue
        alpha = sum(neu(wz(df[f]), df["industry"], df["log_mcap"]) for f in ALPHAF).values / len(ALPHAF)
        B = np.column_stack([z(df[s]).values for s in STYLES])
        wb = (df["close"] * df["shares"]).values; wb = wb / wb.sum()
        X = np.column_stack([B, np.ones(len(df))])
        coef, *_ = np.linalg.lstsq(X, df["fwd"].values, rcond=None)
        snaps.append({"alpha": alpha, "B": B, "wb": wb, "fwd": df["fwd"].values,
                      "codes": df["code"].values, "resid": df["fwd"].values - X @ coef, "ind": df["industry"].values})
        facret.append(coef[:K])
    facret = np.array(facret)
    rows, prev = [], None
    for i in range(WARM, len(snaps)):
        s = snaps[i]
        F, spec = np.cov(facret[:i].T), float(np.mean([np.var(snaps[j]["resid"]) for j in range(i)]))
        wp = prev.reindex(s["codes"], fill_value=0).values if prev is not None else s["wb"]
        w = solve_mv(s, F, spec, wp, s["alpha"])
        if w is None:
            continue
        ws = pd.Series(w, index=s["codes"])
        pv = prev if prev is not None else pd.Series(s["wb"], index=s["codes"])
        bench = s["wb"] @ s["fwd"]
        rows.append({"net": float(w @ s["fwd"] - tc(ws, pv) * COST - bench), "bench": float(bench)})
        prev = ws
    return pd.DataFrame(rows)


ann = 242 / H
print("=" * 62)
print("修幸存者偏差: 点位成分股 vs 当前固定名单")
print(f"{'版本':24}{'净年化超额':>12}{'跟踪误差':>10}{'净IR':>9}{'评估':>6}")
res = {}
for prefix, pit, name in [("zz500", False, "有偏(当前固定500)"), ("zz500pit", True, "点位(每日真实成分)")]:
    R = backtest(prefix, pit)
    ax, te = R["net"].mean() * ann, R["net"].std() * np.sqrt(ann)
    res[name] = R
    print(f"{name:24}{ax*100:>11.1f}%{te*100:>9.1f}%{ax/te:>9.2f}{len(R):>6}")
print("=" * 62)

fig, ax = plt.subplots(figsize=(11, 5.5))
en = {"有偏(当前固定500)": "biased: current members (look-ahead)",
      "点位(每日真实成分)": "point-in-time members (honest)"}
for name, c in zip(res, ["#7f8c8d", "#c0392b"]):
    R = res[name]
    ax.plot(np.cumsum(R["net"]) * 100, lw=2, color=c,
            label=f"{en[name]}  (IR {R['net'].mean()*ann/(R['net'].std()*np.sqrt(ann)):.2f})")
ax.axhline(0, color="k", lw=0.8)
ax.set_title("Cumulative NET excess: biased (current members) vs point-in-time members\nsurvivorship/membership look-ahead inflates the biased curve")
ax.set_xlabel("rebalance #"); ax.set_ylabel("cumulative net excess %"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/lesson18_survivorship.png", dpi=130)
print("图已保存 results/lesson18_survivorship.png")
