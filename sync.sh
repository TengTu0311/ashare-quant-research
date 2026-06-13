#!/usr/bin/env bash
# 本地 <-> 服务器(your-ssh-host) 同步助手
# 设计: 代码/笔记/结果以本地为真相源(git管理)，数据与计算在服务器。
set -euo pipefail

SERVER="your-ssh-host"                                  # ~/.ssh/config 已配(经 your-ssh-jump 跳板)
RDIR="data/qt-quant"                                 # 远端项目目录(相对 home)
PY="/home/<user>/data/miniconda3/envs/qt/bin/python"     # 服务器 qt 环境的 python

push(){ rsync -avz --delete --exclude __pycache__ ./code/ "$SERVER:$RDIR/code/"; }
pull(){ rsync -avz "$SERVER:$RDIR/results/" ./results/; }

cmd="${1:-help}"
case "$cmd" in
  push) push ;;
  pull) pull ;;
  run)
    shift
    [ $# -ge 1 ] || { echo "用法: ./sync.sh run <code下的脚本> [参数...]"; exit 1; }
    script="$1"; shift
    push
    echo "── 在 $SERVER 运行 code/$script ──"
    ssh "$SERVER" "cd $RDIR && $PY code/$script $*"
    pull
    echo "── 结果已拉回本地 results/ ──"
    ;;
  shell) ssh -t "$SERVER" "cd $RDIR && exec bash -l" ;;
  *) cat <<'EOF'
用法:
  ./sync.sh push             本地 code/ ──> 服务器
  ./sync.sh pull             服务器 results/ ──> 本地
  ./sync.sh run X.py [args]  推代码 → 服务器上用 qt 环境跑 → 拉回结果(一条龙)
  ./sync.sh shell            登入服务器项目目录(qt 环境)
EOF
    ;;
esac
