#!/usr/bin/env bash
###############################################################################
#  这是自动生成的任务脚本：Delete_all_calibration.sh
#  修改思路：
#    1) 把下面 TODO 部分替换为真正的任务逻辑；
#    2) 如需用到 app.py 保存的参数，可在脚本里解析
#       ../task/params.txt 或者直接读取环境变量；
###############################################################################
set -euo pipefail

echo "[INFO ] $(date '+%F %T') ▶ 开始执行 Delete_all_calibration"

## -------------------- TODO: 实际任务逻辑 -------------------- ##
# 这里演示几种可选做法，按需保留 / 修改 / 删除：
#
#!/bin/bash
SCRIPT_DIR="$(dirname "$0")"
cd "$SCRIPT_DIR/task"           
sudo python3 Delete_all_calibration.py "$@"

#
## ----------------------------------------------------------- ##

echo "[INFO ] $(date '+%F %T') ✔ Delete_all_calibration 完成"
