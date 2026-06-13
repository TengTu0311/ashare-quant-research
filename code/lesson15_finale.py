"""收尾大戏：强 alpha × M3 机器 = 真实指增产品 (闭合 GIGO)

= lesson13(MV+Barra+归因) 的 alpha 从【弱4因子(ICIR0.31)】换成【强8因子综合(ICIR0.60)】。
其余原样: 简化Barra风险模型 + 均值方差(TE约束+换手预算+size/行业中性) + 风险归因。
对照: naive(top20% by 强alpha) / LP / MV; 并与 lesson13 弱alpha的 MV 净IR(0.17) 对比。

用法: python lesson15_finale.py [zz500|hs300]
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

UNI = sys.argv[1] if len(sys.argv) > 1 else "zz500"
H, WARM, TE, TOB, CAP, COST = 20, 15, 0.0173, 0.35, 0.05, 0.0010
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
ALPHA_FACS = list(W.keys()) + ["quality", "growth"]          # 8 强因子做 alpha
STYLES = ["size", "lowvol", "turn", "rev20", "quality"]      # 5 个低共线代表做风险模型/归因
K = len(STYLES)
fwd = hfq.shift(-H) / hfq - 1
dates = list(hfq.index[H:len(hfq) - H:H])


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


snaps, facret = [], []
for T in dates:
    t = dl.tradeable(T.strftime("%Y-%m-%d"))
    if t.empty:
        continue
    u = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
    u["log_mcap"] = np.log(u["close"] * u["shares"])
    u = u.merge(dl.asof_financials(T, "roe")[["code", "roe"]], on="code", how="left")
    u = u.merge(dl.asof_financials(T, "np_yoy")[["code", "np_yoy"]], on="code", how="left")
    for f in W:
        u[f] = u["code"].map(W[f].loc[T])
    u["quality"], u["growth"], u["size"] = u["roe"], u["np_yoy"], u["log_mcap"]
    u["fwd"] = u["code"].map(fwd.loc[T])
    df = u.dropna(subset=ALPHA_FACS + ["industry", "fwd"]).reset_index(drop=True)
    if len(df) < 50:
        continue
    alpha = sum(neu(wz(df[f]), df["industry"], df["log_mcap"]) for f in ALPHA_FACS).values / len(ALPHA_FACS)
    B = np.column_stack([z(df[s]).values for s in STYLES])
    wb = (df["close"] * df["shares"]).values
    wb = wb / wb.sum()
    X = np.column_stack([B, np.ones(len(df))])
    coef, *_ = np.linalg.lstsq(X, df["fwd"].values, rcond=None)
    snaps.append({"B": B, "alpha": alpha, "wb": wb, "fwd": df["fwd"].values, "date": T,
                  "codes": df["code"].values, "resid": df["fwd"].values - X @ coef, "ind": df["industry"].values})
    facret.append(coef[:K])

facret = np.array(facret)
nS = len(snaps)


def solve_lp(s):
    w = cp.Variable(len(s["alpha"])); a = w - s["wb"]
    try:
        cp.Problem(cp.Maximize(s["alpha"] @ w),
                   [cp.sum(w) == 1, w >= 0, w <= CAP, a <= 0.02, a >= -0.02]).solve()
        return None if w.value is None else np.clip(w.value, 0, None) / np.clip(w.value, 0, None).sum()
    except Exception:
        return None


def solve_mv(s, F, spec, wp):
    L = np.linalg.cholesky(F + 1e-6 * np.trace(F) / K * np.eye(K))
    w = cp.Variable(len(s["alpha"])); a = w - s["wb"]
    arisk = cp.norm(cp.hstack([L.T @ (s["B"].T @ a), np.sqrt(spec) * a]))
    cons = [cp.sum(w) == 1, w >= 0, w <= CAP, arisk <= TE, cp.norm1(w - wp) <= TOB,
            s["B"][:, 0] @ a <= 0.10, s["B"][:, 0] @ a >= -0.10]
    for g in pd.unique(s["ind"]):
        idx = np.where(s["ind"] == g)[0]
        cons += [cp.sum(a[idx]) <= 0.03, cp.sum(a[idx]) >= -0.03]
    try:
        cp.Problem(cp.Maximize(s["alpha"] @ w), cons).solve()
        return None if w.value is None else np.clip(w.value, 0, None) / np.clip(w.value, 0, None).sum()
    except Exception:
        return None


def tc(cur, prev):
    allc = cur.index.union(prev.index)
    return (cur.reindex(allc, fill_value=0) - prev.reindex(allc, fill_value=0)).abs().sum()


rows, attr, attr_spec = [], np.zeros(K), 0.0
prev = {"naive": None, "lp": None, "mv": None}
for i in range(WARM, nS):
    s = snaps[i]
    F = np.cov(facret[:i].T)
    spec = float(np.mean([np.var(snaps[j]["resid"]) for j in range(i)]))
    top = s["alpha"] >= np.quantile(s["alpha"], 0.8)
    wn = top / top.sum()
    mvp = prev["mv"].reindex(s["codes"], fill_value=0).values if prev["mv"] is not None else s["wb"]
    sols = {"naive": wn, "lp": solve_lp(s), "mv": solve_mv(s, F, spec, mvp)}
    if sols["lp"] is None or sols["mv"] is None:
        continue
    bench = s["wb"] @ s["fwd"]
    out = {"date": s["date"], "bench": float(bench)}
    for k, w in sols.items():
        ws = pd.Series(w, index=s["codes"])
        pv = prev[k] if prev[k] is not None else pd.Series(s["wb"], index=s["codes"])
        trd = tc(ws, pv)
        out[k + "_net"] = float(w @ s["fwd"] - trd * COST - bench)
        out[k + "_trd"] = trd
        prev[k] = ws
    rows.append(out)
    a = sols["mv"] - s["wb"]
    attr += (s["B"].T @ a) * facret[i]
    attr_spec += float(a @ s["resid"])

R = pd.DataFrame(rows)
ann = 242 / H


def perf(c):
    x = R[c]
    return x.mean() * ann, x.std() * np.sqrt(ann), x.mean() * ann / (x.std() * np.sqrt(ann))


print("=" * 74)
print(f"收尾: 强alpha(8因子,ICIR0.60) × M3机器 @ {UNI} | 评估 {len(R)} 次")
print(f"{'方案':16}{'净年化超额':>12}{'跟踪误差':>10}{'净IR':>9}{'单期换手':>10}")
for k, name in [("naive", "朴素top20%"), ("lp", "LP纯alpha"), ("mv", "MV指增(本课)")]:
    ax, te, ir = perf(k + "_net")
    print(f"{name:16}{ax*100:>11.1f}%{te*100:>9.1f}%{ir:>9.2f}{R[k+'_trd'].mean()*100:>9.0f}%")
print(f"  (对照: lesson13 用【弱4因子】alpha 时 MV 净IR 仅 0.17)")
print("-" * 74)
print("MV指增组合 超额归因(累计):")
for st, c in zip(STYLES, attr):
    print(f"  {st:10}{c*100:+.2f}%")
print(f"  {'特质(选股)':10}{attr_spec*100:+.2f}%")
print("=" * 74)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax1 = axes[0]
for k, lab, c in [("naive", "naive net", "#ff7f0e"), ("lp", "LP net", "#9467bd"), ("mv", "MV enhanced net", "#2ca02c")]:
    ax1.plot(range(len(R)), ((1 + R[k + "_net"]).cumprod() - 1).values * 100, label=lab, color=c)
ax1.axhline(0, color="k", lw=0.8)
ax1.set_title(f"STRONG alpha x M3 machine: cumulative NET excess ({UNI})\nfeeding good alpha -> a real enhanced product")
ax1.set_xlabel("rebalance #"); ax1.set_ylabel("net excess %"); ax1.legend(); ax1.grid(alpha=0.3)
ax2 = axes[1]
contrib = list(attr * 100) + [attr_spec * 100]
labs = STYLES + ["specific"]
bars = ax2.bar(labs, contrib, color=["#1f77b4"] * K + ["#888"])
ax2.axhline(0, color="k", lw=0.8)
ax2.set_title("MV portfolio: excess attribution by factor\nexcess shows as 'specific' — alpha is style-neutral by design (see notes)")
ax2.set_ylabel("cumulative contribution %")
for b, v in zip(bars, contrib):
    ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
ax2.grid(alpha=0.3, axis="y")
for lab in ax2.get_xticklabels():
    lab.set_rotation(20)
fig.tight_layout()
fig.savefig(f"results/lesson15_finale_{UNI}.png", dpi=130)
print(f"图已保存 results/lesson15_finale_{UNI}.png")

# ---- 净值走势图(经典策略成绩单) ----
dts = pd.to_datetime(R["date"]).values
strat = (1 + (R["mv_net"] + R["bench"])).cumprod().values      # 策略净值(扣成本)
benchn = (1 + R["bench"]).cumprod().values                     # 基准净值
excess = (1 + R["mv_net"]).cumprod().values                    # 超额(alpha)净值
yrs = len(R) / ann
s_ann = strat[-1] ** (1 / yrs) - 1
b_ann = benchn[-1] ** (1 / yrs) - 1
e_ann = excess[-1] ** (1 / yrs) - 1
ir = perf("mv_net")[2]
exc_dd = (excess / np.maximum.accumulate(excess) - 1)
mdd = exc_dd.min()

fig2, (axa, axb) = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [2.6, 1]}, sharex=True)
axa.plot(dts, strat, color="#c0392b", lw=2.0, label="Strategy (enhanced), net of cost")
axa.plot(dts, benchn, color="#7f8c8d", lw=1.6, label="Benchmark (ZZ500 proxy)")
axa.plot(dts, excess, color="#27ae60", lw=1.6, ls="--", label="Excess / alpha (strategy / benchmark)")
axa.set_ylabel("net value (start = 1.0)")
axa.legend(loc="upper left", fontsize=9)
axa.grid(alpha=0.3)
axa.set_title(f"ZZ500 Index Enhancement — Net Value Curve ({UNI})\n"
              f"strategy {s_ann*100:.1f}%/yr  vs  benchmark {b_ann*100:.1f}%/yr   |   "
              f"excess {e_ann*100:.1f}%/yr · IR {ir:.2f} · excess MaxDD {mdd*100:.1f}%")
axb.fill_between(dts, exc_dd * 100, 0, color="#27ae60", alpha=0.35)
axb.set_ylabel("excess\ndrawdown %")
axb.grid(alpha=0.3)
fig2.tight_layout()
fig2.savefig(f"results/lesson15_navcurve_{UNI}.png", dpi=130)
print(f"图已保存 results/lesson15_navcurve_{UNI}.png")
