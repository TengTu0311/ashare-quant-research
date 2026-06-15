# A股量化研究：一次诚实的指数增强研究历程

> 从零搭建一条完整的 A股量化研究流水线（数据→因子→机器学习→组合优化→回测），
> 并用层层递进的严谨性，**亲手证伪了自己一个看起来很漂亮的策略**。
> 这个项目最有价值的不是"做出了 IR 1.18"，而是**"我证明了它是假的，并搞清楚了为什么"**。

**TL;DR (EN).** End-to-end A-share quant research pipeline (point-in-time data layer → factor research → LightGBM → mean-variance optimization with a Barra-style risk model → backtest). The headline result is a lesson in research integrity: a CSI-500 index-enhancement strategy that backtested at **IR 1.18** collapsed to **IR −0.58** once the universe was made point-in-time (survivorship/membership bias removed). I diagnosed the cause (the alpha was implicitly betting on shrinking/delisting small-caps), rebuilt a more robust alpha (low-volatility + value), and used a **Deflated Sharpe Ratio** to honestly conclude that only the low-vol factor is marginally real — and even it does not produce a profitable strategy after costs.

---

## ⭐ 这个项目最特别的地方：一条诚实的研究弧

大多数量化作品集都在展示"我的策略回测多漂亮"。这个项目反着来——它完整记录了一个研究者**如何一步步戳穿自己**：

```
搭好机器 → 看着 IR 1.18 的"成果"（中证500指增 + 净值曲线）
  → 一刀修掉幸存者偏差（点位成分股）→ 真相 IR −0.58（策略其实在亏）
    → 诊断病根：量价因子在偷偷押注"掉出指数的垂死小盘股"
      → 重建稳健 alpha（低波 + 价值，避开垃圾股）→ 止血到 IR ~0
        → Deflated Sharpe 终审：扣掉多重检验后，只有"低波"勉强算真因子
          → 诚实结论：剥掉所有偏差后，真正可交易的 alpha 极其稀缺
```

**为什么这比"赚钱策略"更值钱？** 因为它证明了我具备量化研究最核心、也最稀缺的素养：**不骗自己**。一个懂行的人看到这条弧，立刻知道我理解前视、幸存者偏差、交易成本、多重检验这些"杀手"，并且有能力亲手抓出它们。

---

## 我构建了什么

一条端到端、可复现的 A股量化研究流水线：

| 层 | 内容 | 关键文件 |
|----|------|---------|
| **数据底座** | DuckDB+Parquet；防前视/可成交/财报PIT；经多智能体对抗式审查加固 | `code/datalayer.py` |
| **因子研究** | IC/ICIR/分层回测、去极值→标准化→行业市值中性化、双 universe（沪深300/中证500） | `code/lesson06–10*.py` |
| **机器学习** | LightGBM 合成因子，重点是 Purged 时序交叉验证（防泄漏） | `code/lesson16–17*.py` |
| **组合优化** | cvxpy 均值方差 + 简化 Barra 风险模型 + 风险归因；跟踪误差/换手/行业中性约束 | `code/lesson12–13*.py` |
| **严谨性** | 点位成分股（修幸存者偏差）、交易成本、Deflated Sharpe / 多重检验 | `code/lesson18,21,22*.py` |

**技术栈**：Python · pandas · numpy · DuckDB · cvxpy · LightGBM · akshare/baostock（多源数据容灾）· matplotlib。
远程 64 核服务器跑计算，本地 git 管代码，`sync.sh` 一键同步。

---

## 核心发现

### 1. 那个 1.18，是三层偏差叠出来的幻觉

同一个策略、同一套 alpha、同一台优化机器，**只把股票池从"今天的中证500名单"换成"每个调仓日真实的成分股"**：

| 股票池 | 净年化超额 | 净 IR |
|--------|--:|--:|
| 有偏（当前固定 500 只） | +6.8% | **+1.18** |
| **点位（每日真实成分，含掉出/退市）** | −2.5% | **−0.58** |

![survivorship](results/lesson18_survivorship.png)

> 病根：量价因子（反转/换手/彩票）天然押注"暴跌、高换手"的小票——恰恰就是那 354 只掉出指数的垂死小盘股。有偏的回测用今天的名单把它们的"尸体"剔除了，于是看不见这场屠杀。**ML 版（IR 1.22）同样翻车到 −0.52——证明偏差在股票池，不在模型。**

### 2. 重建：诊断对了病根，止住了血

把垃圾量价换成**低波 + 价值 + 成长**（低波是"反垃圾"的好量价，买稳定股而非垂死股）：

| alpha（真实点位池上） | 净 IR |
|------|--:|
| 量价（押垃圾） | −0.57 |
| **稳健（低波+价值+成长）** | **+0.07** |

![robust](results/lesson21_robust.png)

> 从"亏"修到"打平"。但诚实地说：它**没有真正的超额**——t=3.5 的 IC 经成本/换手/约束层层折损，net 下来就剩 ~0。

### 3. Deflated Sharpe 终审：只有低波勉强为真

扣掉"试了很多因子"的多重检验运气后：

| 因子 | t 值 | 过 HLZ t>3? | DSR（扣多重检验） |
|------|--:|:--:|--:|
| **低波** | 4.04 | ✅ | **95.4%**（勉强过 95%） |
| 稳健组合 | 3.49 | ✅ | 90.9%（**没过**） |
| 价值 BP | 2.46 | ❌ | — |

> **两道独立的高墙**：① 统计上能检测到一个因子（低波勉强过）；② 扣完成本能赚钱的策略（没过，IR 0.07）。二者都极难。

---

## 工程与方法论严谨性（贯穿全程的"减分式"研究文化）

每一个回测，我都默认它在骗我，并逐项证伪：

- ✅ **复权前视**：长周期回测用后复权；判涨跌停用不复权（前复权会随未来分红改写历史）
- ✅ **时间对齐前视**：信号统一 `.shift(1)` 自检（亲手量化"未来函数"能虚增多少）
- ✅ **可成交性**：剔除停牌、一字涨停（买不进）/一字跌停（卖不掉）
- ✅ **财报 PIT**：按真实公告日 `ann_date` 对齐，而非报告期末（年报中位滞后 114 天）
- ✅ **幸存者偏差**：点位成分股（baostock 历史成分 + 退市股）
- ✅ **交易成本**：印花税/佣金/换手计入净值
- ✅ **过拟合**：Purged 时序交叉验证（防 ML 泄漏）、Deflated Sharpe（防多重检验）
- ✅ **基础设施自审**：对数据底座做多智能体对抗式审查，修复隐藏 bug

---

## 仓库导航

- **`notes/`** — 20 篇课程笔记，每篇=一个知识点 + 实证 + 踩坑（按模块 M1→M7 编号，建议从这里读起）
- **`code/`** — 30 个可运行脚本，每个对应一节实证
- **`results/`** — 27 张结果图
- **`ROADMAP.md`** — 12 模块完整学习路线图
- **`SETUP.md`** — 环境与基础设施（远程算力 + 本地代码的工作流）

**推荐阅读顺序**（看故事弧）：
`notes/M2-05-alpha动物园` → `notes/M3-04-收尾强alpha过机器` → **`notes/M7-01-修幸存者偏差点位成分股`**（高潮）→ `notes/M7-02-重建稳健alpha` → `notes/M7-03-DeflatedSharpe多重检验`。

---

## 诚实的结论

> 剥掉所有偏差（前视、幸存者、成本、多重检验）之后，A股中盘里我能（勉强）确信为真的，只有"低波动"一个因子；而它也做不出扣完成本能赚钱的策略。**这不是失败——这是量化研究的真实难度，以及一个研究者该有的诚实。**

**项目规模**：21 commits · 30 脚本 · 20 笔记 · 27 图 · 双 universe 数据管线。

---
*这是一个学习型研究项目，所有"策略"均为研究原型，非投资建议。*
