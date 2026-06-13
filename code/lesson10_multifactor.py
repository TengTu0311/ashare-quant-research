"""M2 · 第四课(收官)：多因子合成 —— 1+1>2

把 4 个单独都弱、但低相关的因子(反转/低波/质量/成长)各自中性化后等权合成，
验证合成因子的 ICIR 显著高于任何单个(广度法则 IR≈IC×√N)。

参数化 universe: python lesson10_multifactor.py [zz500|hs300]   (默认 zz500)
复用: datalayer(可交易+PIT) · {uni}_close_hfq · {uni}_meta · fin_pit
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
H = 20
dl = DataLayer(f"data/parquet/{UNI}_raw_daily.parquet", "data/parquet/fin_pit.parquet")
hfq = pd.read_parquet(f"data/parquet/{UNI}_close_hfq.parquet").sort_index()
meta = pd.read_parquet(f"data/parquet/{UNI}_meta.parquet")

ret = hfq.pct_change()
mom20 = hfq / hfq.shift(H) - 1
vol20 = ret.rolling(H).std()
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
    X = pd.concat([D.reset_index(drop=True),
                   pd.Series(size.values, name="size"),
                   pd.Series(1.0, index=range(len(f)), name="const")], axis=1)
    beta, *_ = np.linalg.lstsq(X.values, f.values, rcond=None)
    r = pd.Series(f.values - X.values @ beta, index=f.index)
    sd = r.std(ddof=0)
    return (r - r.mean()) / sd if sd > 0 else r


def ric(f, y):
    return f.rank().corr(y.rank())


ics = {c: [] for c in FACS + ["composite"]}
corr_acc, qacc = [], []
for T in dates:
    t = dl.tradeable(T.strftime("%Y-%m-%d"))
    if t.empty:
        continue
    u = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
    u["log_mcap"] = np.log(u["close"] * u["shares"])
    roe = dl.asof_financials(T, "roe")[["code", "roe"]]
    npy = dl.asof_financials(T, "np_yoy")[["code", "np_yoy"]]
    u = u.merge(roe, on="code", how="left").merge(npy, on="code", how="left")
    u["rev"] = -u["code"].map(mom20.loc[T])
    u["lowvol"] = -u["code"].map(vol20.loc[T])
    u["quality"] = u["roe"]
    u["growth"] = u["np_yoy"]
    u["fwd"] = u["code"].map(fwd.loc[T])
    df = u.dropna(subset=FACS + ["industry", "log_mcap", "fwd"]).reset_index(drop=True)
    if len(df) < 50:
        continue
    for fac in FACS:
        df["n_" + fac] = neutralize(winsor_z(df[fac]), df["industry"], df["log_mcap"])
    ncols = ["n_" + f for f in FACS]
    df["composite"] = df[ncols].mean(axis=1)
    for fac in FACS:
        ics[fac].append(ric(df["n_" + fac], df["fwd"]))
    ics["composite"].append(ric(df["composite"], df["fwd"]))
    corr_acc.append(df[ncols].corr(method="spearman").values)
    q = pd.qcut(df["composite"], 5, labels=False, duplicates="drop")
    qacc.append(df["fwd"].groupby(q).mean().reindex(range(5)).values * 100)

n = len(ics["composite"])
qmean = np.nanmean(qacc, axis=0)
corr = np.nanmean(corr_acc, axis=0)


def stat(c):
    s = pd.Series(ics[c])
    icir = s.mean() / s.std()
    return s.mean(), icir, icir * np.sqrt(n), (s > 0).mean() * 100


print("=" * 70)
print(f"多因子合成 @ {UNI} | 调仓 {n} 次 | 因子已行业市值中性化")
print(f"{'因子':12}{'IC均值':>10}{'ICIR':>9}{'t值':>8}{'IC>0':>8}")
for c in FACS + ["composite"]:
    ic, icir, t, pos = stat(c)
    tag = "  <<< 合成" if c == "composite" else ""
    print(f"{c:12}{ic:>10.4f}{icir:>9.3f}{t:>8.2f}{pos:>7.0f}%{tag}")
print("-" * 70)
print("中性化后因子两两相关(越低越好, 合成增益越大):")
print("        " + "".join(f"{f:>9}" for f in FACS))
for i, f in enumerate(FACS):
    print(f"{f:8}" + "".join(f"{corr[i][j]:>9.2f}" for j in range(len(FACS))))
print(f"合成因子分层未来{H}日收益%: " + " ".join(f"Q{i+1}:{v:+.2f}" for i, v in enumerate(qmean)))
print("=" * 70)

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
labels = FACS + ["composite"]
icirs = [stat(c)[1] for c in labels]
colors = ["#999"] * len(FACS) + ["#2ca02c"]
bars = ax.bar(labels, icirs, color=colors)
ax.axhline(0, color="k", lw=0.8)
ax.set_title(f"ICIR by factor vs composite ({UNI})\ncombining low-correlated weak factors lifts ICIR")
ax.set_ylabel("ICIR")
for b, v in zip(bars, icirs):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top")
ax.grid(alpha=0.3, axis="y")

ax2 = axes[1]
ax2.plot([f"Q{i+1}" for i in range(5)], qmean, marker="o", color="#2ca02c")
ax2.axhline(0, color="k", lw=0.6)
ax2.set_title(f"Composite factor: quantile forward {H}-day return (%)\nQ1=worst ... Q5=best composite score")
ax2.set_ylabel(f"avg forward {H}d return %")
ax2.grid(alpha=0.3)
for i, v in enumerate(qmean):
    ax2.text(i, v, f"{v:+.2f}", ha="center", va="bottom")

fig.tight_layout()
fig.savefig(f"results/lesson10_multifactor_{UNI}.png", dpi=130)
print(f"图已保存 results/lesson10_multifactor_{UNI}.png")
