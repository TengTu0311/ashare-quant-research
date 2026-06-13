"""M3 · 第二课：指数增强 = 带约束的组合优化(cvxpy)

把因子 alpha 变成"紧贴基准、超额稳定、暴露可控"的指增组合。对比:
  朴素法    买 alpha 最高的 20%(等权) -> 超额波动大、暗藏行业/市值豪赌
  优化法    cvxpy 最大化 alpha·w, 约束: 长仓/个股上限/行业中性/市值中性/相对基准偏离上限
关键指标: 信息比率 IR = 年化超额 / 跟踪误差。

用法: python lesson12_index_enhance.py [zz500|hs300]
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
H = 20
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


def optimize(alpha, wb, ind, size, cap=0.05, active=0.02, ind_band=0.03, size_band=0.25):
    n = len(alpha)
    w = cp.Variable(n)
    cons = [cp.sum(w) == 1, w >= 0, w <= cap,
            w - wb <= active, wb - w <= active,
            size @ w - size @ wb <= size_band, size @ wb - size @ w <= size_band]
    for g in pd.unique(ind):
        idx = np.where(ind == g)[0]
        wbg = wb[idx].sum()
        cons += [cp.sum(w[idx]) - wbg <= ind_band, wbg - cp.sum(w[idx]) <= ind_band]
    try:
        cp.Problem(cp.Maximize(alpha @ w), cons).solve()
        if w.value is None:
            return None
        v = np.clip(w.value, 0, None)
        return v / v.sum()
    except Exception:
        return None


COST = 0.0010  # 单边费率近似(佣金+半印花+冲击), 按当期换手的总成交额计提
prev_n = prev_o = None


def turnover_cost(cur, prev):
    """cur/prev 为 code->weight 的 Series; 返回 (总成交额, 成本)。"""
    if prev is None:
        return 1.0, 1.0 * COST          # 初次建仓=满仓买入
    allc = cur.index.union(prev.index)
    traded = (cur.reindex(allc, fill_value=0) - prev.reindex(allc, fill_value=0)).abs().sum()
    return traded, traded * COST


rows = []
for T in dates:
    t = dl.tradeable(T.strftime("%Y-%m-%d"))
    if t.empty:
        continue
    u = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
    u["floatcap"] = u["close"] * u["shares"]
    u["log_mcap"] = np.log(u["floatcap"])
    u = u.merge(dl.asof_financials(T, "roe")[["code", "roe"]], on="code", how="left")
    u = u.merge(dl.asof_financials(T, "np_yoy")[["code", "np_yoy"]], on="code", how="left")
    u["rev"], u["lowvol"] = -u["code"].map(mom20.loc[T]), -u["code"].map(vol20.loc[T])
    u["quality"], u["growth"] = u["roe"], u["np_yoy"]
    u["fwd"] = u["code"].map(fwd.loc[T])
    df = u.dropna(subset=FACS + ["industry", "log_mcap", "fwd", "floatcap"]).reset_index(drop=True)
    if len(df) < 50:
        continue
    alpha = sum(neutralize(winsor_z(df[f]), df["industry"], df["log_mcap"]) for f in FACS) / len(FACS)
    alpha = alpha.values
    wb = (df["floatcap"] / df["floatcap"].sum()).values        # 基准=流通市值加权
    size = ((df["log_mcap"] - df["log_mcap"].mean()) / df["log_mcap"].std(ddof=0)).values
    ind = df["industry"].values
    fwdv = df["fwd"].values

    # 朴素: alpha 前20% 等权
    top = alpha >= np.quantile(alpha, 0.8)
    w_naive = top / top.sum()
    # 优化: 指增
    w_opt = optimize(alpha, wb, ind, size)
    if w_opt is None:
        continue

    def ind_active(w):                                          # 最大行业主动权重(绝对)
        s = pd.Series(w - wb).groupby(ind).sum()
        return s.abs().max()

    codes = df["code"].values
    sn, so = pd.Series(w_naive, index=codes), pd.Series(w_opt, index=codes)
    tr_n, cost_n = turnover_cost(sn, prev_n)
    tr_o, cost_o = turnover_cost(so, prev_o)
    prev_n, prev_o = sn, so
    bench = wb @ fwdv
    rows.append({
        "ex_naive": float(w_naive @ fwdv - bench),
        "ex_opt": float(w_opt @ fwdv - bench),
        "net_naive": float(w_naive @ fwdv - cost_n - bench),    # 扣成本后超额
        "net_opt": float(w_opt @ fwdv - cost_o - bench),
        "trd_naive": tr_n, "trd_opt": tr_o,
        "indact_naive": ind_active(w_naive), "indact_opt": ind_active(w_opt),
        "nstk_naive": int(top.sum()), "nstk_opt": int((w_opt > 1e-4).sum()),
    })

R = pd.DataFrame(rows)
ann = 242 / H


def perf(col):
    s = R[col]
    ax = s.mean() * ann                  # 年化超额
    te = s.std() * np.sqrt(ann)          # 跟踪误差
    return ax, te, ax / te if te > 0 else np.nan


print("=" * 78)
print(f"指数增强 @ {UNI} | 调仓 {len(R)} 次 | 基准=流通市值加权 | 单边费率 {COST*100:.2f}%")
print(f"{'':14}{'毛超额':>8}{'净超额':>8}{'跟踪误差':>9}{'毛IR':>7}{'净IR':>7}{'单期换手':>9}{'行业主动':>9}{'持股':>6}")
for name, gc, nc, ia, nk, tr in [("朴素(top20%)", "ex_naive", "net_naive", "indact_naive", "nstk_naive", "trd_naive"),
                                 ("优化(指增)", "ex_opt", "net_opt", "indact_opt", "nstk_opt", "trd_opt")]:
    gax, te, gir = perf(gc)
    nax, _, nir = perf(nc)
    print(f"{name:14}{gax*100:>7.1f}%{nax*100:>7.1f}%{te*100:>8.1f}%{gir:>7.2f}{nir:>7.2f}"
          f"{R[tr].mean()*100:>8.0f}%{R[ia].mean()*100:>8.1f}%{R[nk].mean():>6.0f}")
print("=" * 78)

# ---- 画图: 扣成本后的累计超额 + 毛/净IR ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax1 = axes[0]
for col, lab, c in [("net_naive", "naive (top 20%), net", "#ff7f0e"),
                    ("net_opt", "optimized, net", "#2ca02c")]:
    ax1.plot(range(len(R)), ((1 + R[col]).cumprod() - 1).values * 100, label=lab, color=c)
ax1.axhline(0, color="k", lw=0.8)
ax1.set_title(f"Cumulative excess vs benchmark, NET of cost ({UNI})")
ax1.set_xlabel("rebalance #"); ax1.set_ylabel("cumulative net excess %"); ax1.legend(); ax1.grid(alpha=0.3)

ax2 = axes[1]
gross = [perf("ex_naive")[2], perf("ex_opt")[2]]
net = [perf("net_naive")[2], perf("net_opt")[2]]
x = np.arange(2)
ax2.bar(x - 0.2, gross, 0.4, label="gross IR", color="#aaa")
ax2.bar(x + 0.2, net, 0.4, label="net IR (after cost)", color="#2ca02c")
ax2.set_xticks(x); ax2.set_xticklabels(["naive", "optimized"])
ax2.set_title("Info ratio: gross vs net of cost\noptimizer's real win is risk control (see table)")
ax2.legend(); ax2.grid(alpha=0.3, axis="y"); ax2.axhline(0, color="k", lw=0.8)
for i in range(2):
    ax2.text(i - 0.2, gross[i], f"{gross[i]:.2f}", ha="center", va="bottom")
    ax2.text(i + 0.2, net[i], f"{net[i]:.2f}", ha="center", va="bottom" if net[i] >= 0 else "top")

fig.tight_layout()
fig.savefig(f"results/lesson12_enhance_{UNI}.png", dpi=130)
print(f"图已保存 results/lesson12_enhance_{UNI}.png")
