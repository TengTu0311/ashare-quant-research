# 环境与基础设施

> 分工：**代码/笔记/资料在本地（git 管理，真相源）**；**数据与重计算在服务器**。
> 这是工作流的模式说明；真实服务器/路径放在 git 忽略的 `sync.local`（见 `sync.local.example`）。

## 工作流模式

| 角色 | 内容 |
|------|------|
| 本地（Mac） | 代码 / 笔记 / 小结果图（git 真相源） |
| 计算服务器 | 数据仓库（Parquet，不进 git）+ 重计算（下载/回测/训练） |
| 同步 | `sync.sh`：代码本地→服务器跑→结果拉回；经 SSH（支持跳板/ProxyJump） |

计算节点：一台多核 Linux 服务器（本项目用了 64 核 / 251G 内存级别的机器；日频量化只吃 CPU+磁盘，无需 GPU）。

## Python 环境

- 在服务器 home 下用 Miniconda 建**项目专用隔离环境**（本项目用 Python 3.11），不污染 base。
- 装包走国内镜像加速：`pip install -i https://pypi.tuna.tsinghua.edu.cn/simple <pkg>`。
- 按模块**即装即用**（akshare/baostock/duckdb/cvxpy/lightgbm…），不一次装全栈。
- 经验：LightGBM 在小数据上务必 `num_threads=4`，64 核全开会被线程同步开销拖死。

## 目录

| 位置 | 用途 |
|------|------|
| 本地 `code/` `notes/` `results/` | 源码 / 笔记 / 结果图（git） |
| 服务器 `<remote>/code/` | 代码运行副本（由 sync 推送） |
| 服务器 `<remote>/data/` | **数据仓库（Parquet，只存这，不进 git）** |
| 服务器 `<remote>/results/` | 运行产物（拉回本地查看） |

## 首次配置

```bash
cp sync.local.example sync.local   # 填入你自己的 QT_SERVER / QT_RDIR / QT_PY
```

## 日常用法

```bash
./sync.sh run lesson01.py    # 推代码 → 服务器目标环境跑 → 拉回 results/
./sync.sh push               # 只推代码
./sync.sh pull               # 只拉结果
./sync.sh shell              # 登入服务器项目目录
```
