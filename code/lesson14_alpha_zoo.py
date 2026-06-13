"""M3 番外 / M2 强化：扩充因子库("alpha 动物园") —— 喂更强更多样的 alpha

针对 M2-M3 的瓶颈(4个玩具因子太弱)。从已有量价+财报数据造 8 个因子，逐个测 IC，
看相关性(分散度)，并对比【新8因子综合】vs【老4因子综合】的 ICIR。

因子(全部中性化后):
  量价: rev20(-20日涨幅) rev5(-5日) lowvol(-波动) maxret(-月内最大单日, 彩票)
        turn(-换手率, A股强) amihud(非流动性, +)
  财报: quality(ROE,PIT) growth(净利同比,PIT)
用法: python lesson14_alpha_zoo.py [zz500|hs300]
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
raw = pd.read_parquet(f"data/parquet/{UNI}_raw_daily.parquet")
raw["date"] = pd.to_datetime(raw["date"])

# 宽表
vol = raw.pivot_table(index="date", columns="code", values="volume").reindex(hfq.index)
cls = raw.pivot_table(index="date", columns="code", values="close").reindex(hfq.index)
shares = meta.set_index("code")["shares"]
ret = hfq.pct_change()
amount = (cls * vol).replace(0, np.nan)

W = {
    "rev20": -(hfq / hfq.shift(20) - 1),
    "rev5": -(hfq / hfq.shift(5) - 1),
    "lowvol": -ret.rolling(20).std(),
    "maxret": -ret.rolling(20).max(),
    "turn": -(vol.div(shares, axis=1)).rolling(20).mean(),
    "amihud": (ret.abs() / amount).rolling(20).mean() * 1e8,
}
PRICE = list(W.keys())
ALLF = PRICE + ["quality", "growth"]
OLD = ["rev20", "lowvol", "quality", "growth"]
fwd = hfq.shift(-H) / hfq - 1
dates = list(hfq.index[H:len(hfq) - H:H])


def z(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def winsor_z(s):
    m = s.median()
    mad = (s - m).abs().median() * 1.4826
    if mad > 0:
        s = s.clip(m - 3 * mad, m + 3 * mad)
    return z(s)


def neutralize(f, ind, lm):
    D = pd.get_dummies(ind, drop_first=True).astype(float)
    X = pd.concat([D.reset_index(drop=True), pd.Series(z(lm).values, name="sz"),
                   pd.Series(1.0, index=range(len(f)), name="c")], axis=1)
    b, *_ = np.linalg.lstsq(X.values, f.values, rcond=None)
    return z(pd.Series(f.values - X.values @ b))


def sric(a, b):
    return a.rank().corr(b.rank())


ics = {f: [] for f in ALLF + ["comp_old", "comp_new"]}
corr_acc = []
for T in dates:
    t = dl.tradeable(T.strftime("%Y-%m-%d"))
    if t.empty:
        continue
    u = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
    u["log_mcap"] = np.log(u["close"] * u["shares"])
    u = u.merge(dl.asof_financials(T, "roe")[["code", "roe"]], on="code", how="left")
    u = u.merge(dl.asof_financials(T, "np_yoy")[["code", "np_yoy"]], on="code", how="left")
    for f in PRICE:
        u[f] = u["code"].map(W[f].loc[T])
    u["quality"], u["growth"] = u["roe"], u["np_yoy"]
    u["fwd"] = u["code"].map(fwd.loc[T])
    df = u.dropna(subset=ALLF + ["industry", "log_mcap", "fwd"]).reset_index(drop=True)
    if len(df) < 50:
        continue
    N = {f: neutralize(winsor_z(df[f]), df["industry"], df["log_mcap"]) for f in ALLF}
    for f in ALLF:
        ics[f].append(sric(N[f], df["fwd"]))
    comp_old = sum(N[f] for f in OLD) / len(OLD)
    comp_new = sum(N[f] for f in ALLF) / len(ALLF)
    ics["comp_old"].append(sric(comp_old, df["fwd"]))
    ics["comp_new"].append(sric(comp_new, df["fwd"]))
    corr_acc.append(pd.DataFrame({f: N[f] for f in ALLF}).corr().values)

n = len(ics["comp_new"])
corr = np.nanmean(corr_acc, axis=0)


def st(f):
    s = pd.Series(ics[f])
    icir = s.mean() / s.std()
    return s.mean(), icir, icir * np.sqrt(n), (s > 0).mean() * 100


print("=" * 70)
print(f"alpha 动物园 @ {UNI} | 调仓 {n} 次 | 因子已中性化")
print(f"{'因子':12}{'IC均值':>10}{'ICIR':>9}{'t值':>8}{'IC>0':>8}")
for f in ALLF:
    ic, icir, t, pos = st(f)
    star = " *" if abs(t) >= 2 else ""
    print(f"{f:12}{ic:>10.4f}{icir:>9.3f}{t:>8.2f}{pos:>7.0f}%{star}")
print("-" * 70)
for f in ["comp_old", "comp_new"]:
    ic, icir, t, pos = st(f)
    tag = "老4因子" if f == "comp_old" else "新8因子"
    print(f"{tag:12}{ic:>10.4f}{icir:>9.3f}{t:>8.2f}{pos:>7.0f}%  <<<")
print("=" * 70)

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
ax = axes[0]
labels = ALLF + ["comp_old", "comp_new"]
icirs = [st(f)[1] for f in labels]
cols = ["#1f77b4"] * len(ALLF) + ["#999", "#2ca02c"]
bars = ax.bar(labels, icirs, color=cols)
ax.axhline(0, color="k", lw=0.8)
ax.set_title(f"ICIR by factor ({UNI})\nadding stronger/diverse factors lifts the composite")
ax.set_ylabel("ICIR")
for b, v in zip(bars, icirs):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
ax.grid(alpha=0.3, axis="y")
for lab in ax.get_xticklabels():
    lab.set_rotation(35)

ax2 = axes[1]
im = ax2.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax2.set_xticks(range(len(ALLF))); ax2.set_xticklabels(ALLF, rotation=45, ha="right", fontsize=8)
ax2.set_yticks(range(len(ALLF))); ax2.set_yticklabels(ALLF, fontsize=8)
ax2.set_title("Factor correlation matrix (neutralized)\nlow off-diagonal = diversification")
for i in range(len(ALLF)):
    for j in range(len(ALLF)):
        ax2.text(j, i, f"{corr[i][j]:.1f}", ha="center", va="center", fontsize=7,
                 color="white" if abs(corr[i][j]) > 0.5 else "black")
fig.colorbar(im, ax=ax2, fraction=0.046)

fig.tight_layout()
fig.savefig(f"results/lesson14_alpha_zoo_{UNI}.png", dpi=130)
print(f"图已保存 results/lesson14_alpha_zoo_{UNI}.png")
