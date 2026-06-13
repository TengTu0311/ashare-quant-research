"""M3 · 第一课：因子加权（ICIR 加权 vs 等权；滚动 vs 前视）

治 M2 收官的"等权稀释强因子"病。对比合成方案：
  equal             各因子等权
  ICIR full (LA)    用全样本IC定权重(偷看未来 -> 前视, 看上限)
  ICIR rolling      只用过去IC定权重(expanding, 真实可用)
  lowvol single     最强单因子参照
权重必须只用历史IC -> 否则隐性前视。

用法: python lesson11_factor_weighting.py [zz500|hs300]
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datalayer import DataLayer

UNI = sys.argv[1] if len(sys.argv) > 1 else "zz500"
H, W = 20, 15   # 预测期; 滚动权重预热期(前W次只攒IC不评估)
dl = DataLayer(f"data/parquet/{UNI}_raw_daily.parquet", "data/parquet/fin_pit.parquet")
hfq = pd.read_parquet(f"data/parquet/{UNI}_close_hfq.parquet").sort_index()
meta = pd.read_parquet(f"data/parquet/{UNI}_meta.parquet")
ret = hfq.pct_change()
mom20, vol20 = hfq / hfq.shift(H) - 1, ret.rolling(H).std()
fwd = hfq.shift(-H) / hfq - 1
dates = list(hfq.index[H:len(hfq) - H:H])
FACS = ["rev", "lowvol", "quality", "growth"]


def winsor_z(s):
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad > 0:
        s = s.clip(med - 3 * mad, med + 3 * mad)
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def neutralize(f, industry, logmcap):
    D = pd.get_dummies(industry, drop_first=True).astype(float)
    size = (logmcap - logmcap.mean()) / logmcap.std(ddof=0)
    X = pd.concat([D.reset_index(drop=True), pd.Series(size.values, name="size"),
                   pd.Series(1.0, index=range(len(f)), name="const")], axis=1)
    beta, *_ = np.linalg.lstsq(X.values, f.values, rcond=None)
    r = pd.Series(f.values - X.values @ beta, index=f.index)
    sd = r.std(ddof=0)
    return (r - r.mean()) / sd if sd > 0 else r


def srank(a, b):
    a, b = pd.Series(np.asarray(a)), pd.Series(np.asarray(b))
    return a.rank().corr(b.rank())   # 排名的Pearson相关 = Spearman, 不依赖 scipy


# Pass1: 存每次调仓的中性化因子矩阵 + fwd, 并记录各因子IC
store, ichist = [], []
for T in dates:
    t = dl.tradeable(T.strftime("%Y-%m-%d"))
    if t.empty:
        continue
    u = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
    u["log_mcap"] = np.log(u["close"] * u["shares"])
    u = u.merge(dl.asof_financials(T, "roe")[["code", "roe"]], on="code", how="left")
    u = u.merge(dl.asof_financials(T, "np_yoy")[["code", "np_yoy"]], on="code", how="left")
    u["rev"], u["lowvol"] = -u["code"].map(mom20.loc[T]), -u["code"].map(vol20.loc[T])
    u["quality"], u["growth"] = u["roe"], u["np_yoy"]
    u["fwd"] = u["code"].map(fwd.loc[T])
    df = u.dropna(subset=FACS + ["industry", "log_mcap", "fwd"]).reset_index(drop=True)
    if len(df) < 50:
        continue
    N = pd.DataFrame({f: neutralize(winsor_z(df[f]), df["industry"], df["log_mcap"]).values for f in FACS})
    store.append((N.values, df["fwd"].values))
    ichist.append([srank(N[f], df["fwd"]) for f in FACS])

ichist = np.array(ichist)
nT = len(store)


def icir_weights(ic):
    m, s = ic.mean(0), ic.std(0)
    icir = np.where(s > 0, m / s, 0.0)
    den = np.abs(icir).sum()
    return icir / den if den > 0 else np.ones(len(FACS)) / len(FACS)


W_FULL = icir_weights(ichist)   # 全样本(前视)


def composite_ic(weight_fn):
    out = []
    for t in range(W, nT):
        w = weight_fn(t)
        N, y = store[t]
        out.append(srank(N @ w, y))
    return np.array(out)


def stats(ics):
    return ics.mean(), ics.mean() / ics.std(), ics.mean() / ics.std() * np.sqrt(len(ics))


schemes = {
    "equal": lambda t: np.ones(len(FACS)) / len(FACS),
    "ICIR full (LA)": lambda t: W_FULL,
    "ICIR rolling": lambda t: icir_weights(ichist[:t]),
    "lowvol single": lambda t: np.array([0, 1, 0, 0.0]),
}

print("=" * 64)
print(f"因子加权 @ {UNI} | 评估 {nT - W} 次(预热{W}) | 因子已中性化")
print(f"{'方案':22}{'合成IC':>10}{'ICIR':>9}{'t值':>8}")
res = {}
for name, fn in schemes.items():
    ics = composite_ic(fn)
    ic, icir, t = stats(ics)
    res[name] = icir
    print(f"{name:22}{ic:>10.4f}{icir:>9.3f}{t:>8.2f}")
print("=" * 64)
print("滚动权重(末次): " + " ".join(f"{f}:{w:.2f}" for f, w in zip(FACS, icir_weights(ichist[:nT]))))
print("=" * 64)

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
names = list(schemes.keys())
vals = [res[n] for n in names]
cols = ["#999", "#d62728", "#2ca02c", "#1f77b4"]
bars = ax.bar(["equal", "ICIR full\n(look-ahead)", "ICIR rolling\n(honest)", "lowvol\nsingle"], vals, color=cols)
ax.axhline(0, color="k", lw=0.8)
ax.set_title(f"Composite ICIR by weighting scheme ({UNI})\nhonest rolling IC-weighting does NOT beat equal — 1/N is hard to beat")
ax.set_ylabel("composite ICIR")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top")
ax.grid(alpha=0.3, axis="y")

ax2 = axes[1]
whist = np.array([icir_weights(ichist[:t]) for t in range(W, nT)])
for i, f in enumerate(FACS):
    ax2.plot(range(W, nT), whist[:, i], marker=".", label=f)
ax2.axhline(0, color="k", lw=0.6)
ax2.set_title("Rolling ICIR weights over time\n(data-driven: strong factors earn more weight)")
ax2.set_xlabel("rebalance #"); ax2.set_ylabel("weight"); ax2.legend(); ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(f"results/lesson11_weighting_{UNI}.png", dpi=130)
print(f"图已保存 results/lesson11_weighting_{UNI}.png")
