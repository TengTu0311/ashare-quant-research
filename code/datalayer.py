"""M1 capstone · A股数据底座 (data layer)  —— v2: 经多智能体对抗式审查加固

把前四课的防前视/防不可成交规则整合进一层，基于 DuckDB + Parquet。
对外接口**绝不泄露查询日 T 之后的信息**（核心契约，已对抗式验证通过）：
  trading_days()             交易日历
  tradeable(T)               T日可交易池 + can_buy/can_sell（一字板/次新已剔除）
  asof_financials(T, field)  PIT: 每股只返回 ann_date<=T 的最新一期财报
  quality_report()           数据质量校验

已知边界（显式声明，留待 M7 回测引擎细化，不在本层处理）：
  · 停牌：当前不复权源停牌日无行，"不在 tradeable(T) 返回集 ≠ 不可卖"；
    判断持仓能否卖需上层另接持仓 universe + 停牌/退市清单。
  · 盘中封板：amp0 只识别"全天一字板"；盘中封涨/跌停的票本层仍记可成交，
    其滑点/不可成交由 M7 成交模型处理。
  · 本层为不复权价（用于涨跌停判断）；后复权收益由上层另接 hfq，切勿用本层 close 直接算收益。
"""
import duckdb
import pandas as pd


class DataLayer:
    def __init__(self, daily_parquet, fin_parquet=None):
        self.con = duckdb.connect()
        # 物化日线：补 preclose(前收,判涨跌停)、bar_no(样本内序号)、first_date(该股首次出现日)
        self.con.execute(f"""
            CREATE TABLE dd AS
            SELECT *,
                lag(close)   OVER w               AS preclose,
                row_number() OVER w               AS bar_no,
                min(date)    OVER (PARTITION BY code) AS first_date
            FROM read_parquet('{daily_parquet}')
            WINDOW w AS (PARTITION BY code ORDER BY date)
        """)
        self.data_start = self.con.execute("SELECT min(date) FROM dd").fetchone()[0]
        self.fin = pd.read_parquet(fin_parquet) if fin_parquet else None

    # ---- 交易日历 ----
    def trading_days(self):
        return self.con.execute("SELECT DISTINCT date FROM dd ORDER BY date").df()["date"]

    # ---- T 日可交易池 ----
    def tradeable(self, date, min_listed_days=60):
        d = pd.Timestamp(date).strftime("%Y-%m-%d")
        # 两侧都 CAST 成 DATE 比较，不依赖时间戳恰为午夜（换源也不会静默漏行）
        df = self.con.execute(
            "SELECT code,open,high,low,close,preclose,volume,bar_no,first_date "
            "FROM dd WHERE CAST(date AS DATE) = CAST(? AS DATE)", [d]).df()
        amp0 = (df["high"] - df["low"]).abs() < 1e-6          # 振幅=0 -> 一字板
        df["yizi_up"] = amp0 & (df["close"] > df["preclose"])    # 一字涨停: 不可买
        df["yizi_down"] = amp0 & (df["close"] < df["preclose"])  # 一字跌停: 不可卖
        # 次新判定：仅当该股【首次出现晚于数据起点】(=区间内真上市) 且上市不足N个交易日。
        # 数据起点即在场的股票是"左截断的老股"(上市日未知但必为老股)，绝不判次新——
        # 修复了"用 bar_no 冒充上市天数 → 回测头部整池被误判次新不可买"的 bug。
        df["is_new"] = (df["first_date"] > self.data_start) & (df["bar_no"] < min_listed_days)
        df["suspended"] = df["volume"] <= 0
        df["can_buy"] = ~(df["yizi_up"] | df["is_new"] | df["suspended"])
        df["can_sell"] = ~(df["yizi_down"] | df["suspended"])
        return df   # 空结果也带全部列(布尔运算对空df安全)，schema 恒定，上层不会 KeyError

    # ---- PIT as-of 财报（防前视的核心）----
    def asof_financials(self, date, field="roe"):
        if self.fin is None:
            raise RuntimeError("未加载财报数据(fin_parquet)")
        d = pd.Timestamp(date)
        avail = self.fin[(self.fin["ann_date"] <= d) & self.fin["end_date"].notna()]
        if avail.empty:
            return pd.DataFrame(columns=["code", "end_date", "ann_date", field])
        # 每股取已公告的最新一期；同一报告期有更正/重述时取 ann_date 更晚者(更正版)，
        # 排序后取每组最后一行 -> 结果确定、不依赖物理行序、用最新更正值。
        latest = (avail.sort_values(["code", "end_date", "ann_date"])
                       .groupby("code", as_index=False).tail(1))
        return latest[["code", "end_date", "ann_date", field]].reset_index(drop=True)

    # ---- 数据质量校验 ----
    def quality_report(self):
        c = self.con
        start = "(SELECT min(date) FROM dd)"
        # 板块感知：超过板块涨跌停+缓冲 = 物理不可能 -> 疑似数据错误(豁免在场IPO前5个交易日的无限制行情)
        jump = c.execute(f"""
            SELECT count(*) FROM dd WHERE preclose>0
              AND abs(close/preclose-1) > CASE WHEN code LIKE '300%' OR code LIKE '688%'
                                               THEN 0.205 ELSE 0.105 END
              AND NOT (first_date > {start} AND bar_no <= 5)
        """).fetchone()[0]
        return {
            "重复(code,date)": c.execute(
                "SELECT count(*) FROM (SELECT code,date FROM dd GROUP BY 1,2 HAVING count(*)>1)").fetchone()[0],
            "价格<=0": c.execute("SELECT count(*) FROM dd WHERE close<=0 OR open<=0").fetchone()[0],
            "成交量<=0": c.execute("SELECT count(*) FROM dd WHERE volume<=0").fetchone()[0],
            "异常涨跌幅(超板块限)": jump,
            "财报ann_date缺失": int(self.fin["ann_date"].isna().sum()) if self.fin is not None else 0,
        }
