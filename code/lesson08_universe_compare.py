"""M2 番外：同一因子，不同 universe（沪深300大盘 vs 中证500中盘）

把 L1 的20日动量因子在两个 universe 上跑同样的 IC + 分层，对比效果。
说明"因子效果强烈依赖 universe"——量化最重要的概念之一。
(用各自后复权收盘价；大盘股极少停牌/一字，此处不加 tradeable 过滤以隔离 universe 这一个变量)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = 20
UNIS = {
    "HS300 (large)": "data/parquet/hs300_close_hfq.parquet",
    "ZZ500 (mid)": "data/parquet/zz500_close_hfq.parquet",
}


def momentum_ic(path):
    hfq = pd.read_parquet(path).sort_index()
    mom = hfq / hfq.shift(H) - 1
    fwd = hfq.shift(-H) / hfq - 1
    ics, ls, qs = [], [], []
    for T in hfq.index[H:len(hfq) - H:H]:
        f = mom.loc[T].dropna()
        r = fwd.loc[T].reindex(f.index).dropna()
        idx = f.index.intersection(r.index)
        if len(idx) < 50:
            continue
        f, r = f[idx], r[idx]
        ics.append(f.rank().corr(r.rank()))
        q = pd.qcut(f, 5, labels=False, duplicates="drop")
        g = r.groupby(q).mean().reindex(range(5))
        ls.append((g.iloc[-1] - g.iloc[0]) * 100)
        qs.append(g.values * 100)
    ic = pd.Series(ics)
    return {
        "n": len(ic), "stocks": hfq.shape[1],
        "ic": ic.mean(), "icir": ic.mean() / ic.std(),
        "t": ic.mean() / ic.std() * np.sqrt(len(ic)),
        "pos": (ic > 0).mean() * 100, "ls": float(np.mean(ls)),
        "q": np.nanmean(qs, axis=0),
    }


res = {name: momentum_ic(p) for name, p in UNIS.items()}

print("=" * 66)
print(f"20日动量因子：不同 universe 对比")
print(f"{'':16}{'股票数':>7}{'调仓':>6}{'RankIC':>10}{'ICIR':>8}{'t值':>7}{'IC>0':>7}{'多空%':>8}")
for name, r in res.items():
    print(f"{name:16}{r['stocks']:>7}{r['n']:>6}{r['ic']:>10.4f}{r['icir']:>8.3f}"
          f"{r['t']:>7.2f}{r['pos']:>6.0f}%{r['ls']:>8.2f}")
print("=" * 66)
for name, r in res.items():
    print(f"{name}: 分层未来{H}日收益% " + " ".join(f"Q{i+1}:{v:+.2f}" for i, v in enumerate(r['q'])))
print("=" * 66)

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
names = list(res.keys())
ax = axes[0]
ics = [res[n]["ic"] for n in names]
bars = ax.bar(names, ics, color=["#1f77b4", "#ff7f0e"])
ax.axhline(0, color="k", lw=0.8)
ax.set_title("Mean RankIC of 20-day momentum by universe")
ax.set_ylabel("mean RankIC")
for b, n in zip(bars, names):
    ax.text(b.get_x() + b.get_width() / 2, res[n]["ic"],
            f"{res[n]['ic']:+.4f}\nICIR {res[n]['icir']:+.2f}, t {res[n]['t']:+.1f}",
            ha="center", va="bottom" if res[n]["ic"] >= 0 else "top")
ax.grid(alpha=0.3, axis="y")

ax2 = axes[1]
for n, c in zip(names, ["#1f77b4", "#ff7f0e"]):
    ax2.plot([f"Q{i+1}" for i in range(5)], res[n]["q"], marker="o", label=n, color=c)
ax2.axhline(0, color="k", lw=0.6)
ax2.set_title(f"Quantile mean forward {H}-day return (%)\nQ1=lowest momentum ... Q5=highest")
ax2.set_ylabel(f"avg forward {H}d return %")
ax2.legend()
ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("results/lesson08_universe_compare.png", dpi=130)
print("图已保存 results/lesson08_universe_compare.png")
