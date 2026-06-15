#!/usr/bin/env bash
# 本地 <-> 计算服务器 同步助手
# 设计: 代码/笔记/结果以本地为真相源(git管理)，数据与计算在服务器。
# 配置: 真实服务器/路径放在 git 忽略的 sync.local(见 sync.local.example)。
set -euo pipefail

# 本地私有配置(不进 git); 没有则用占位符默认值
[ -f "$(dirname "$0")/sync.local" ] && source "$(dirname "$0")/sync.local"
SERVER="${QT_SERVER:-your-ssh-host}"          # ~/.ssh/config 里的别名
RDIR="${QT_RDIR:-data/qt-quant}"              # 远端项目目录(相对 home)
PY="${QT_PY:-python}"                         # 服务器上目标环境的 python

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
