"""M5 · 第一课：金融 ML 的头号陷阱 —— 重叠标签 + 随机CV = 泄漏

经典演示(López de Prado Purged CV): 当标签是"未来20日收益"、样本却每周采一次时,
相邻样本的标签重叠15天。此时:
  · 随机KFold: 把相邻(标签重叠)的样本分到训练/测试 -> 训练集"偷看"了测试期 -> IC虚高(假的)
  · 净化split(诚实): 训练只用早期, 与测试间留一个"净化隔离带"(>=标签长度) -> 真实IC
对照 等权综合(基线)。结论: CV 方法错了, 再好的模型都是自欺。

特征=6个量价因子(每周截面winsor-z); 标签=未来20日收益(截面z)。
用法: python lesson16_ml_factor.py [zz500|hs300]
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb

UNI = sys.argv[1] if len(sys.argv) > 1 else "zz500"
HZ = 20            # 标签: 未来20交易日收益
STEP = 5           # 每5个交易日(周)采样一次 -> 标签重叠15天
PURGE = 5          # 净化隔离: 训练与测试间留5周(=25交易日 > 标签20天)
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
FACS = list(W.keys())
fwd = hfq.shift(-HZ) / hfq - 1
weeks = list(hfq.index[20:len(hfq) - HZ:STEP])
PARAMS = dict(objective="regression", num_leaves=15, learning_rate=0.05, min_child_samples=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbosity=-1, seed=0, num_threads=4)
NROUND = 120


def z(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def wz(s):
    m = s.median()
    mad = (s - m).abs().median() * 1.4826
    return z(s.clip(m - 3 * mad, m + 3 * mad) if mad > 0 else s)


def sric(a, b):
    a, b = pd.Series(np.asarray(a)), pd.Series(np.asarray(b))
    return a.rank().corr(b.rank())


def fit_pred(Xtr, ytr, Xte):
    return lgb.train(PARAMS, lgb.Dataset(Xtr, label=ytr), num_boost_round=NROUND).predict(Xte)


# 构建周频面板
rows = []
for wi, T in enumerate(weeks):
    fr = pd.DataFrame({f: W[f].loc[T] for f in FACS})
    fr["fwd"] = fwd.loc[T]
    fr = fr.dropna()
    if len(fr) < 100:
        continue
    for f in FACS:
        fr[f] = wz(fr[f]).values
    fr["label"] = z(fr["fwd"]).values
    fr["wk"] = wi
    rows.append(fr)
P = pd.concat(rows, ignore_index=True)
wlist = sorted(P["wk"].unique())
split = wlist[int(len(wlist) * 0.6)]               # 前60%训练, 后40%测试
test_wks = [w for w in wlist if w >= split]
X, yv = P[FACS].values, P["label"].values

# ① 等权综合(基线)
ic_eq = [sric(P.loc[P.wk == w, FACS].mean(axis=1), P.loc[P.wk == w, "fwd"]) for w in test_wks]

# ② 泄漏: 随机5折(训练折含与测试期标签重叠的相邻样本)
perm = np.random.RandomState(0).permutation(len(P))
predL = np.full(len(P), np.nan)
for fold in np.array_split(perm, 5):
    mask = np.ones(len(P), bool); mask[fold] = False
    predL[fold] = fit_pred(X[mask], yv[mask], X[fold])
P["predL"] = predL
ic_leaky = [sric(P.loc[P.wk == w, "predL"], P.loc[P.wk == w, "fwd"]) for w in test_wks]

# ③ 诚实: 训练只用 < split-PURGE 的早期周, 测试后40%
tr = P[P["wk"] < split - PURGE]
P.loc[P.wk.isin(test_wks), "predH"] = fit_pred(tr[FACS].values, tr["label"].values,
                                                P.loc[P.wk.isin(test_wks), FACS].values)
ic_proper = [sric(P.loc[P.wk == w, "predH"], P.loc[P.wk == w, "fwd"]) for w in test_wks]


def st(ics):
    s = pd.Series(ics)
    return s.mean(), s.mean() / s.std(), s.mean() / s.std() * np.sqrt(len(s)), (s > 0).mean() * 100


print("=" * 70)
print(f"金融ML CV陷阱 @ {UNI} | 周频面板 {len(P):,}行 | 测试 {len(test_wks)} 周(后40%)")
print(f"{'方案':28}{'IC均值':>10}{'ICIR':>9}{'t值':>8}{'IC>0':>8}")
for name, ics in [("等权综合(基线)", ic_eq), ("LightGBM 随机KFold(泄漏)", ic_leaky),
                  ("LightGBM 净化split(诚实)", ic_proper)]:
    ic, icir, t, pos = st(ics)
    print(f"{name:28}{ic:>10.4f}{icir:>9.3f}{t:>8.2f}{pos:>7.0f}%")
print("=" * 70)
lk, hn = st(ic_leaky)[0], st(ic_proper)[0]
print(f"随机KFold 把 IC 虚高了 {(lk-hn)/abs(hn)*100:+.0f}% ({hn:.4f}->{lk:.4f}) = 标签重叠泄漏。")

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
labels = ["equal-weight\n(baseline)", "LGBM random KFold\n(LEAKY)", "LGBM purged split\n(honest)"]
vals = [st(ic_eq)[0], st(ic_leaky)[0], st(ic_proper)[0]]
bars = ax.bar(labels, vals, color=["#999", "#d62728", "#2ca02c"])
ax.axhline(0, color="k", lw=0.8)
ax.set_title(f"Mean RankIC on the SAME test weeks ({UNI})\noverlapping labels + random KFold = leakage = inflated IC")
ax.set_ylabel("mean RankIC")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom")
ax.grid(alpha=0.3, axis="y")

ax2 = axes[1]
ax2.plot(range(len(test_wks)), np.cumsum(ic_leaky), label="LEAKY (random KFold)", color="#d62728")
ax2.plot(range(len(test_wks)), np.cumsum(ic_proper), label="honest (purged split)", color="#2ca02c")
ax2.plot(range(len(test_wks)), np.cumsum(ic_eq), label="equal-weight", color="#999")
ax2.axhline(0, color="k", lw=0.6)
ax2.set_title("Cumulative RankIC on test weeks\nthe LEAKY curve looks great but is a lie")
ax2.set_xlabel("test week #"); ax2.set_ylabel("cumulative IC"); ax2.legend(); ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(f"results/lesson16_ml_{UNI}.png", dpi=130)
print(f"图已保存 results/lesson16_ml_{UNI}.png")
