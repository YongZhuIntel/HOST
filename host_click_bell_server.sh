#!/usr/bin/env bash
# 启动 HOST RoboTwin 推理 server（默认加载 Stage 1 第 500 步 checkpoint，端口 8080）。
# 用法：bash host_click_bell_server.sh
set -euo pipefail

export HOST_CHECKPOINT_DIR="${HOST_CHECKPOINT_DIR:-/llm/models/HOST/robotwin_stage1_fixed_20261030_153945/step_500}"
export HOST_DATASET_NAME="${HOST_DATASET_NAME:-robotwin_aloha_joint}"
export HOST_ROBOTWIN_PORT="${HOST_ROBOTWIN_PORT:-8080}"
export HOST_DEVICE="${HOST_DEVICE:-xpu:0}"
# 策略模型和 UMT5 文本编码器放在一张 24 GB 的卡上会 OOM，所以文本编码器放第二张卡
export HOST_TEXT_DEVICE="${HOST_TEXT_DEVICE:-xpu:1}"

exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/host_robotwin_server.sh"
