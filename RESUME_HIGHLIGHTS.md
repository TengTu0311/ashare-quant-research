# 简历项目亮点 / Resume Highlights

> 把本项目写进简历的几种版本。核心卖点：**不是"做出漂亮回测"，而是"亲手证伪自己的策略并搞懂原因"**——这恰是量化研究最稀缺的素养。

---

## 中文版（简历"项目经历"，3–5 行）

**A股量化指数增强研究（个人项目）**
- 独立搭建端到端 A股量化流水线：基于 DuckDB+Parquet 的**防前视数据底座**、因子研究（IC/中性化/双 universe）、LightGBM 因子合成、cvxpy 均值方差优化 + 简化 Barra 风险模型与风险归因。
- **发现并修复了自己回测中的幸存者偏差**：一个回测 IR 1.18 的中证500指增，在改用**点位成分股**后崩至 IR −0.58；诊断出 alpha 在隐性押注掉出指数的下跌小盘股，重建低波+价值的稳健 alpha 止血。
- 全程贯彻防自欺方法论：Point-in-Time 财报对齐、交易成本、**Purged 时序交叉验证**（防 ML 泄漏）、**Deflated Sharpe / 多重检验校正**——最终诚实结论：扣净所有偏差后仅低波因子勉强显著。

---

## English version (resume "Projects", 3–5 lines)

**A-Share Quantitative Index-Enhancement Research (Personal Project)**
- Built an end-to-end A-share quant pipeline: a **look-ahead-free data layer** (DuckDB+Parquet), factor research (IC / neutralization / dual universe), LightGBM factor combination, and **mean-variance portfolio optimization** with a simplified Barra-style risk model and risk attribution (cvxpy).
- **Discovered and corrected survivorship bias in my own backtest**: a CSI-500 index-enhancement strategy that backtested at **IR 1.18 collapsed to −0.58** under a **point-in-time** universe; diagnosed the cause (alpha implicitly long shrinking/delisting small-caps) and rebuilt a more robust low-vol + value alpha.
- Applied rigorous anti-overfitting methodology throughout: point-in-time fundamentals, transaction costs, **Purged time-series cross-validation** (prevents ML leakage), and the **Deflated Sharpe Ratio** (multiple-testing correction) — concluding honestly that only the low-volatility factor is marginally significant after all corrections.

**Stack:** Python, pandas, NumPy, DuckDB, cvxpy, LightGBM, akshare/baostock.

---

## 一行版（LinkedIn / 自我介绍）

> 搭了个完整的 A股量化研究流水线，然后用点位成分股和 Deflated Sharpe 亲手证明了自己一个 IR 1.18 的策略其实是幸存者偏差——比起做出漂亮回测，我更在乎不骗自己。

---

## 面试讲法（STAR，被问到时怎么展开）

**当被问"讲一个你做过的量化项目"：**

> "我搭了一个中证500指数增强策略，完整流程：防前视的数据底座、因子库、LightGBM、均值方差优化加 Barra 风险模型。回测出来 IR 1.18，净值曲线很漂亮。
>
> 但我没急着收工——我意识到股票池用的是**今天的**中证500名单。于是我用 baostock 抓了**历史每个时点的真实成分股**（含掉出和退市的），重跑回测，IR 直接崩到 **−0.58**。
>
> 我去归因，发现根因是：我的量价因子（反转/换手）在偷偷押注那些**掉出指数的下跌小盘股**——有偏的回测把它们剔除了，所以看不见亏损。我换成**低波+价值**重建（低波买稳定股、天然避开垃圾），把净 IR 从 −0.57 修到了打平。
>
> 最后我用 **Deflated Sharpe** 扣掉多重检验，诚实地承认：只有低波勉强算真因子，而且扣完成本也赚不到钱。**我的结论是：剥掉所有偏差后，真 alpha 极其稀缺——这正是我学到的最重要的东西。**"

**这个故事展示的能力关键词**（面试官在听这些）：
`point-in-time` · `survivorship bias` · `归因诊断` · `Purged CV` · `Deflated Sharpe` · `交易成本` · `减分式/不骗自己` · `端到端工程能力`

**可能的追问 & 你的答案**：
- *"为什么不直接用付费数据（Wind/聚源）？"* → 个人项目用免费源（akshare/baostock），多源冗余容灾；正因数据有限，更要把每个偏差手动堵住。
- *"低波因子为什么能活下来？"* → 它买低波动稳定股，天然避开"暴跌高换手"的垂死小盘，而后者正是杀死量价的元凶。
- *"你这个策略能上实盘吗？"* → 不能，它只是研究原型，净 IR ~0；但它证明了我懂得**怎么判断一个策略不能上实盘**，这比一个过拟合的漂亮回测更重要。
