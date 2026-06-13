"""M3 · 第三课：均值-方差优化 + 简化 Barra 风险模型 + 风险归因

治 L2 纯线性LP的"顶点解换手失控"。三件套：
  1) 简化 Barra 风险模型 Σ = B·F·Bᵀ + spec·I
     B=风格暴露(size/rev/lowvol/quality/growth, 标准化); F=风格因子收益协方差(扩展窗,仅用过去);
     spec=特质方差(残差方差均值, 同质化简化)。
  2) 均值-方差: max alpha·w  s.t. 长仓/个股上限/sum=1/跟踪误差≤目标(SOC)/换手≤预算(L1)。
     —— 二次风险约束 + 换手预算, 平滑、低换手, 不需调λ单位。
  3) 风险归因: 把实现超额 aᵀfwd 拆成 Σ_k(主动暴露_k × 因子收益_k) + 特质。

对照: naive(top20%) / LP(L2纯alpha最大,易高换手) / MV(本课)。
用法: python lesson13_meanvariance_barra.py [zz500|hs300]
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
H, WARM = 20, 15
TE = 0.0173          # 单期跟踪误差上限(≈年化6%)
TOB = 0.35           # 单期换手(L1)上限
CAP = 0.05
COST = 0.0010
dl = DataLayer(f"data/parquet/{UNI}_raw_daily.parquet", "data/parquet/fin_pit.parquet")
hfq = pd.read_parquet(f"data/parquet/{UNI}_close_hfq.parquet").sort_index()
meta = pd.read_parquet(f"data/parquet/{UNI}_meta.parquet")
ret = hfq.pct_change()
mom20, vol20 = hfq / hfq.shift(H) - 1, ret.rolling(H).std()
fwd = hfq.shift(-H) / hfq - 1
dates = list(hfq.index[H:len(hfq) - H:H])
STYLES = ["size", "rev", "lowvol", "quality", "growth"]
FACS = ["rev", "lowvol", "quality", "growth"]
K = len(STYLES)


def z(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def winsor_z(s):
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad > 0:
        s = s.clip(med - 3 * mad, med + 3 * mad)
    return z(s)


def neutralize(f, ind, lm):
    D = pd.get_dummies(ind, drop_first=True).astype(float)
    X = pd.concat([D.reset_index(drop=True), pd.Series(z(lm).values, name="sz"),
                   pd.Series(1.0, index=range(len(f)), name="c")], axis=1)
    b, *_ = np.linalg.lstsq(X.values, f.values, rcond=None)
    return z(pd.Series(f.values - X.values @ b))


# ---- Pass 1: 每期快照 + 当期风格因子收益(回归 fwd ~ B) ----
snaps, facret = [], []
for T in dates:
    t = dl.tradeable(T.strftime("%Y-%m-%d"))
    if t.empty:
        continue
    u = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
    u["log_mcap"] = np.log(u["close"] * u["shares"])
    u = u.merge(dl.asof_financials(T, "roe")[["code", "roe"]], on="code", how="left")
    u = u.merge(dl.asof_financials(T, "np_yoy")[["code", "np_yoy"]], on="code", how="left")
    u["rev"], u["lowvol"] = -u["code"].map(mom20.loc[T]), -u["code"].map(vol20.loc[T])
    u["quality"], u["growth"], u["size"] = u["roe"], u["np_yoy"], u["log_mcap"]
    u["fwd"] = u["code"].map(fwd.loc[T])
    df = u.dropna(subset=STYLES + ["industry", "fwd", "close", "shares"]).reset_index(drop=True)
    if len(df) < 50:
        continue
    B = np.column_stack([z(df[s]).values for s in STYLES])          # n×K 风格暴露
    alpha = sum(neutralize(winsor_z(df[f]), df["industry"], df["log_mcap"]) for f in FACS).values / len(FACS)
    wb = (df["close"] * df["shares"]).values
    wb = wb / wb.sum()
    # 当期因子收益: 回归 fwd ~ [B, const]
    X = np.column_stack([B, np.ones(len(df))])
    coef, *_ = np.linalg.lstsq(X, df["fwd"].values, rcond=None)
    resid = df["fwd"].values - X @ coef
    snaps.append({"B": B, "alpha": alpha, "wb": wb, "fwd": df["fwd"].values,
                  "codes": df["code"].values, "resid": resid, "ind": df["industry"].values})
    facret.append(coef[:K])

facret = np.array(facret)
nS = len(snaps)


def solve_lp(s, w_prev):
    n = len(s["alpha"])
    w = cp.Variable(n)
    a = w - s["wb"]
    cons = [cp.sum(w) == 1, w >= 0, w <= CAP, a <= 0.02, a >= -0.02]
    try:
        cp.Problem(cp.Maximize(s["alpha"] @ w), cons).solve()
        return None if w.value is None else np.clip(w.value, 0, None) / np.clip(w.value, 0, None).sum()
    except Exception:
        return None


def solve_mv(s, F, spec, w_prev):
    n = len(s["alpha"])
    L = np.linalg.cholesky(F + 1e-8 * np.eye(K))
    w = cp.Variable(n)
    a = w - s["wb"]
    arisk = cp.norm(cp.hstack([L.T @ (s["B"].T @ a), np.sqrt(spec) * a]))   # sqrt(aᵀΣa)
    cons = [cp.sum(w) == 1, w >= 0, w <= CAP, arisk <= TE, cp.norm1(w - w_prev) <= TOB,
            s["B"][:, 0] @ a <= 0.10, s["B"][:, 0] @ a >= -0.10]            # size 中性(风险模型外, 用约束摁住)
    for g in pd.unique(s["ind"]):                                          # 行业中性(同理)
        idx = np.where(s["ind"] == g)[0]
        cons += [cp.sum(a[idx]) <= 0.03, cp.sum(a[idx]) >= -0.03]
    try:
        cp.Problem(cp.Maximize(s["alpha"] @ w), cons).solve()
        return None if w.value is None else np.clip(w.value, 0, None) / np.clip(w.value, 0, None).sum()
    except Exception:
        return None


def to_cost(cur, prev):
    allc = cur.index.union(prev.index)
    return (cur.reindex(allc, fill_value=0) - prev.reindex(allc, fill_value=0)).abs().sum()


rows = []
attr = np.zeros(K)
attr_spec = 0.0
prev = {"naive": None, "lp": None, "mv": None}
for i in range(WARM, nS):
    s = snaps[i]
    F = np.cov(facret[:i].T)
    spec = float(np.mean([np.var(snaps[j]["resid"]) for j in range(i)]))
    wbs = pd.Series(s["wb"], index=s["codes"])
    out = {}
    # naive
    top = s["alpha"] >= np.quantile(s["alpha"], 0.8)
    wn = top / top.sum()
    # 上期MV权重对齐到当期股票池(新进股填0)，供换手约束用
    mv_prev = prev["mv"].reindex(s["codes"], fill_value=0).values if prev["mv"] is not None else s["wb"]
    sols = {"naive": wn, "lp": solve_lp(s, None), "mv": solve_mv(s, F, spec, mv_prev)}
    if sols["lp"] is None or sols["mv"] is None:
        continue
    bench = s["wb"] @ s["fwd"]
    for k, w in sols.items():
        ws = pd.Series(w, index=s["codes"])
        pv = prev[k] if prev[k] is not None else wbs
        trd = to_cost(ws, pv)
        out[k + "_ex"] = float(w @ s["fwd"] - bench)
        out[k + "_net"] = float(w @ s["fwd"] - trd * COST - bench)
        out[k + "_trd"] = trd
        prev[k] = ws
    rows.append(out)
    # 风险归因(MV组合的实现超额拆解): aᵀfwd = (Bᵀa)·f + aᵀresid
    a = sols["mv"] - s["wb"]
    attr += (s["B"].T @ a) * facret[i]
    attr_spec += float(a @ s["resid"])

R = pd.DataFrame(rows)
ann = 242 / H


def perf(col):
    x = R[col]
    return x.mean() * ann, x.std() * np.sqrt(ann), x.mean() * ann / (x.std() * np.sqrt(ann))


print("=" * 78)
print(f"均值-方差+Barra @ {UNI} | 评估 {len(R)} 次 | TE上限{TE*100:.1f}%/期 换手上限{TOB*100:.0f}%")
print(f"{'方案':16}{'净年化超额':>12}{'跟踪误差':>10}{'净IR':>8}{'单期换手':>10}")
for k, name in [("naive", "朴素top20%"), ("lp", "LP(L2纯alpha)"), ("mv", "MV(本课)")]:
    ax, te, _ = perf(k + "_net")
    nir = perf(k + "_net")[2]
    print(f"{name:16}{ax*100:>11.1f}%{te*100:>9.1f}%{nir:>8.2f}{R[k+'_trd'].mean()*100:>9.0f}%")
print("-" * 78)
print("MV组合 超额收益归因(累计, 来自各风格主动暴露):")
for st, c in zip(STYLES, attr):
    print(f"  {st:10}{c*100:+.2f}%")
print(f"  {'特质(选股)':10}{attr_spec*100:+.2f}%")
print("=" * 78)

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax1 = axes[0]
for k, lab, c in [("naive", "naive net", "#ff7f0e"), ("lp", "LP net", "#9467bd"), ("mv", "MV net", "#2ca02c")]:
    ax1.plot(range(len(R)), ((1 + R[k + "_net"]).cumprod() - 1).values * 100, label=lab, color=c)
ax1.axhline(0, color="k", lw=0.8)
ax1.set_title(f"Cumulative NET excess vs benchmark ({UNI})\nMV: controlled risk + low turnover")
ax1.set_xlabel("rebalance #"); ax1.set_ylabel("net excess %"); ax1.legend(); ax1.grid(alpha=0.3)

ax2 = axes[1]
contrib = list(attr * 100) + [attr_spec * 100]
labs = STYLES + ["specific"]
cols = ["#1f77b4"] * K + ["#888"]
bars = ax2.bar(labs, contrib, color=cols)
ax2.axhline(0, color="k", lw=0.8)
ax2.set_title("MV portfolio: excess-return attribution by factor\n(where the excess actually came from)")
ax2.set_ylabel("cumulative contribution %")
for b, v in zip(bars, contrib):
    ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
ax2.grid(alpha=0.3, axis="y")
for lab in ax2.get_xticklabels():
    lab.set_rotation(20)

fig.tight_layout()
fig.savefig(f"results/lesson13_mv_barra_{UNI}.png", dpi=130)
print(f"图已保存 results/lesson13_mv_barra_{UNI}.png")
