"""M5 · 第二课：ML 驱动的指数增强 (闭环) —— ML alpha × M3 机器

把 lesson16 的诚实 ML 预测当 alpha，喂进 lesson15 的 MV 优化机器，做 ML 指增；
和「等权线性 alpha 指增」头对头比净值。防前视: 每个月度调仓日 T 只用【标签已在 T 前实现】
的周频样本训练 LightGBM，预测 T 的截面。

特征=6量价因子; 风险模型风格=[size,lowvol,turn,rev20,quality]; MV约束=TE+换手+size/行业中性。
用法: python lesson17_ml_enhance.py [zz500|hs300]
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

UNI = sys.argv[1] if len(sys.argv) > 1 else "zz500"
H, STEP, WARM, TE, TOB, CAP, COST = 20, 5, 15, 0.0173, 0.35, 0.05, 0.0010
dl = DataLayer(f"data/parquet/{UNI}_raw_daily.parquet", "data/parquet/fin_pit.parquet")
hfq = pd.read_parquet(f"data/parquet/{UNI}_close_hfq.parquet").sort_index()
meta = pd.read_parquet(f"data/parquet/{UNI}_meta.parquet")
raw = pd.read_parquet(f"data/parquet/{UNI}_raw_daily.parquet")
raw["date"] = pd.to_datetime(raw["date"])
vol = raw.pivot_table(index="date", columns="code", values="volume").reindex(hfq.index)
cls = raw.pivot_table(index="date", columns="code", values="close").reindex(hfq.index)
shares = meta.set_index("code")["shares"]
ret = hfq.pct_change()
amount = (cls * vol).replace(0, np.nan)
W = {
    "rev20": -(hfq / hfq.shift(20) - 1), "rev5": -(hfq / hfq.shift(5) - 1),
    "lowvol": -ret.rolling(20).std(), "maxret": -ret.rolling(20).max(),
    "turn": -(vol.div(shares, axis=1)).rolling(20).mean(),
    "amihud": (ret.abs() / amount).rolling(20).mean() * 1e8,
}
FEATS = list(W.keys())
STYLES = ["size", "lowvol", "turn", "rev20", "quality"]
K = len(STYLES)
pos_of = {d: i for i, d in enumerate(hfq.index)}
fwd = hfq.shift(-H) / hfq - 1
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


# ---- 周频训练面板(只用量价因子, 不做tradeable过滤, 给ML更多数据) ----
Xl, yl, epl = [], [], []
for T in hfq.index[20:len(hfq) - H:STEP]:
    fr = pd.DataFrame({f: W[f].loc[T] for f in FEATS})
    fr["fwd"] = fwd.loc[T]
    fr = fr.dropna()
    if len(fr) < 100:
        continue
    Xl.append(np.column_stack([wz(fr[f]).values for f in FEATS]))
    yl.append(z(fr["fwd"]).values)
    epl.append(np.full(len(fr), pos_of[T] + H))           # 标签实现日 = T的位置+H
Xall, yall, epos = np.vstack(Xl), np.concatenate(yl), np.concatenate(epl)

# ---- 月度调仓快照(真实可交易池 + 风险模型) ----
snaps, facret = [], []
for T in hfq.index[20:len(hfq) - H:H]:
    t = dl.tradeable(T.strftime("%Y-%m-%d"))
    if t.empty:
        continue
    u = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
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
    wb = (df["close"] * df["shares"]).values
    wb = wb / wb.sum()
    X = np.column_stack([B, np.ones(len(df))])
    coef, *_ = np.linalg.lstsq(X, df["fwd"].values, rcond=None)
    snaps.append({"feat": feat, "B": B, "wb": wb, "fwd": df["fwd"].values, "pos": pos_of[T],
                  "codes": df["code"].values, "resid": df["fwd"].values - X @ coef, "ind": df["industry"].values})
    facret.append(coef[:K])
facret = np.array(facret)
nS = len(snaps)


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


rows = []
prev = {"lin": None, "ml": None}
for i in range(WARM, nS):
    s = snaps[i]
    F, spec = np.cov(facret[:i].T), float(np.mean([np.var(snaps[j]["resid"]) for j in range(i)]))
    mask = epos < s["pos"]                                  # 无泄漏: 标签已在T前实现
    ml_alpha = z(pd.Series(fit_pred(Xall[mask], yall[mask], s["feat"]))).values
    lin_alpha = z(pd.Series(s["feat"].mean(axis=1))).values
    bench = s["wb"] @ s["fwd"]
    out = {"bench": float(bench)}
    ok = True
    for k, al in [("lin", lin_alpha), ("ml", ml_alpha)]:
        wp = prev[k].reindex(s["codes"], fill_value=0).values if prev[k] is not None else s["wb"]
        w = solve_mv(s, F, spec, wp, al)
        if w is None:
            ok = False; break
        ws = pd.Series(w, index=s["codes"])
        pv = prev[k] if prev[k] is not None else pd.Series(s["wb"], index=s["codes"])
        out[k + "_net"] = float(w @ s["fwd"] - tc(ws, pv) * COST - bench)
        prev[k] = ws
    if ok:
        rows.append(out)

R = pd.DataFrame(rows)
ann = 242 / H


def perf(c):
    x = R[c]
    return x.mean() * ann, x.std() * np.sqrt(ann), x.mean() * ann / (x.std() * np.sqrt(ann))


print("=" * 64)
print(f"ML指增 vs 线性指增 @ {UNI} | 评估 {len(R)} 次")
print(f"{'alpha来源':18}{'净年化超额':>12}{'跟踪误差':>10}{'净IR':>9}")
for k, name in [("lin", "等权线性"), ("ml", "LightGBM(诚实)")]:
    ax, te, ir = perf(k + "_net")
    print(f"{name:18}{ax*100:>11.1f}%{te*100:>9.1f}%{ir:>9.2f}")
print("=" * 64)

# ---- 净值走势图 ----
lin_nav = (1 + (R["lin_net"] + R["bench"])).cumprod().values
ml_nav = (1 + (R["ml_net"] + R["bench"])).cumprod().values
bench_nav = (1 + R["bench"]).cumprod().values
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax1 = axes[0]
ax1.plot(ml_nav, color="#c0392b", lw=2.0, label=f"ML-enhanced (IR {perf('ml_net')[2]:.2f})")
ax1.plot(lin_nav, color="#2980b9", lw=1.8, label=f"linear-enhanced (IR {perf('lin_net')[2]:.2f})")
ax1.plot(bench_nav, color="#7f8c8d", lw=1.5, label="benchmark (ZZ500 proxy)")
ax1.set_title(f"ML vs linear index enhancement — net value ({UNI})")
ax1.set_ylabel("net value (start=1)"); ax1.set_xlabel("rebalance #"); ax1.legend(); ax1.grid(alpha=0.3)
ax2 = axes[1]
ax2.plot(np.cumsum(R["ml_net"]) * 100, color="#c0392b", label="ML excess")
ax2.plot(np.cumsum(R["lin_net"]) * 100, color="#2980b9", label="linear excess")
ax2.axhline(0, color="k", lw=0.6)
ax2.set_title("Cumulative NET excess over benchmark\nML alpha vs linear composite, same machine")
ax2.set_xlabel("rebalance #"); ax2.set_ylabel("cumulative net excess %"); ax2.legend(); ax2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"results/lesson17_ml_enhance_{UNI}.png", dpi=130)
print(f"图已保存 results/lesson17_ml_enhance_{UNI}.png")
