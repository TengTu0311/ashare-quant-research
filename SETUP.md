# 环境与基础设施

> 分工：**代码/笔记/资料在本地（git 管理，真相源）**；**数据与重计算在服务器**。

## 服务器

| 项 | 值 |
|----|----|
| 别名 | `your-ssh-host`（`~/.ssh/config` 已配，经 `your-ssh-jump` 跳板） |
| 主机 | `<server-ip>:22`（内网，via `your-ssh-jump`=`<gateway-ip>:1529`） |
| 配置 | 64 核 Xeon Gold 6326 · 251G 内存 · 5.3T 可用磁盘 |
| 用户 | `tt` ｜ home `/home/<user>` |
| 选它的理由 | 三台里磁盘最大、最空（仅用 21%），长期最不怕被塞满 |

## Python 环境

- conda：`/home/<user>/data/miniconda3`（conda 4.12，base=Py3.9）—— **是你已有的，未改动其配置**
- 本项目专用环境：**`qt`（Python 3.11.15）**，隔离，不影响 `base/datval/qwen3`
- 解释器：`/home/<user>/data/miniconda3/envs/qt/bin/python`
- 装包走清华镜像：`pip install -i https://pypi.tuna.tsinghua.edu.cn/simple <pkg>`
- 已装(M1)：akshare · baostock · tushare · duckdb · pyarrow · pandas · numpy · matplotlib
- 原则：**按模块即装即用**，不一次性装全栈（省空间）

## 目录

| 位置 | 用途 |
|------|------|
| 本地 `QT/code/` | 源码（git，推送到服务器运行） |
| 本地 `QT/notes/` | 课程讲义/笔记（git） |
| 本地 `QT/results/` | 小结果与图表（git，从服务器拉回） |
| 服务器 `~/data/qt-quant/code/` | 代码运行副本（由 sync 推送） |
| 服务器 `~/data/qt-quant/data/` | **数据仓库（Parquet 等，只存这，不进 git）** |
| 服务器 `~/data/qt-quant/results/` | 运行产物（拉回本地查看） |

## 日常用法（在本地 QT 目录）

```bash
./sync.sh run lesson01.py    # 推代码 → 服务器 qt 环境跑 → 拉回 results/
./sync.sh push               # 只推代码
./sync.sh pull               # 只拉结果
./sync.sh shell              # 登入服务器项目目录
```
