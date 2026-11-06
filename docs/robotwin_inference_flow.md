# HOST 在 RoboTwin 上的推理流程

本文说明 RoboTwin 仿真评测时，从读取观测到执行动作的完整调用链，以及每一步对应的代码位置。
行号对应 2026-11-06 的代码，之后可能有偏移，以函数名为准。

## 整体结构

推理分为两个进程，通过 WebSocket + msgpack 通信：

- **客户端**：RoboTwin 仿真，`robotwin_test` 环境，负责读取观测、执行动作。
- **服务端**：HOST 模型，`HOST_Policy` 环境。策略模型在 `xpu:0`，UMT5 文本编码器在 `xpu:1`。

```
RoboTwin 仿真 (robotwin_test 环境)              HOST server (HOST_Policy 环境，xpu:0 + xpu:1)
────────────────────────────────              ─────────────────────────────────────────
eval_policy.py 主循环
 ├─ 每回合开始: reset_model ── {reset, 演示帧} ──▶ _reset → set_task_video_frames
 └─ 每步: eval
     ├─ 读取观测 (3 路相机 + 14 维 qpos)
     ├─ ──────── {图像, qpos, 指令} ────────────▶ infer → infer_real
     │                                              ├─ 预处理: 图像 / qpos / 文本 / 演示窗口
     │                                              ├─ infer_joint
     │                                              │   ├─ 阶段 1: 预测进度（10 步去噪）
     │                                              │   └─ 阶段 2: 视频 + 动作联合去噪（20 步）
     │                                              └─ 反归一化 + 加回当前 qpos
     ◀─────────── {action: [24, 14] 绝对 qpos} ──
     └─ 逐个 take_action(qpos)，执行 24 步
```

启动命令：

```bash
# 服务端（容器内，HOST 仓库根目录）
bash host_click_bell_server.sh
# 客户端（容器内，RoboTwin 仓库根目录）
bash host_vla_eval.sh test_num 1
```

## 1. 启动

### 服务端

[host_click_bell_server.sh](../host_click_bell_server.sh) 设置 checkpoint、端口和设备，然后调用
[host_robotwin_server.sh](../host_robotwin_server.sh)（离线模型路径、`conda run`），最终运行
[deploy/host_robotwin_policy.py](../deploy/host_robotwin_policy.py)：

- `main` 创建 `SelfGroundedPredictorEval`（[host_robotwin_policy.py:168](../deploy/host_robotwin_policy.py#L168)）：
  - 构建模型并加载 checkpoint：[self_grounded_predictor_eval.py](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py) 的 `__init__`。
  - 如果配置里有 `action_lora` / `video_lora`，挂载对应的 LoRA：
    [`_attach_lora`](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L482)。
  - 指定 `text_device` 时，文本编码器单独加载到第二张卡。
- 启动 WebSocket 服务（[host_robotwin_policy.py:181](../deploy/host_robotwin_policy.py#L181)）。收发循环沿用
  lingbot 的 `lingbot-vla/deploy/websocket_policy_server.py`（`_handler`）：每收到一条消息调用一次
  `policy.infer(obs)`，返回值打包后发回。

### 客户端

`RoboTwin/host_vla_eval.sh` 调用 `script/eval_policy.py`，策略模块为 `RoboTwin/policy/host_wrapper.py`：

- `get_model`（`host_wrapper.py:84`）：从 HDF5 读取演示视频的头部、左腕、右腕三路相机帧，用和训练数据
  相同的 `resample_indices(n, 30, 24)` 抽帧，然后连接服务端。
- 演示默认为 `data/click_bell/aloha-agilex_clean/data/episode3.hdf5`，可用 `demo_episode N` 或
  `demo_hdf5 <路径>` 覆盖。

## 2. 每个回合开始：发送演示视频

- **客户端**：`reset_model`（`host_wrapper.py:100`）调用 `reset`（`host_wrapper.py:73`），发送
  `{"reset": True, "demo_frames": ...}`。
- **服务端**：[`_reset`](../deploy/host_robotwin_policy.py#L107) 把左右腕部画面横向拼成一张，然后调用
  [`set_task_video_frames`](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L499)：
  - 每帧缩放到 224×224，缓存为演示视频；
  - 重置演示窗口位置，从演示开头开始。

## 3. 每次推理

### 3.1 客户端打包观测

`eval`（`host_wrapper.py:104`）从 RoboTwin 观测中取：

- 头部、左腕、右腕三路 RGB 图像（320×240）；
- `joint_action.vector`：14 维 qpos（每只手臂 6 个关节 + 1 个夹爪）；
- 任务指令 `TASK_ENV.get_instruction()`。

### 3.2 服务端整理输入

[`HostRobotwinPolicy.infer`](../deploy/host_robotwin_policy.py#L58)：检查字段，把左右腕部画面横向拼接，把
14 维 qpos 拆成 `left_arm / left_gripper / right_arm / right_gripper`，然后调用
[`infer_real`](../deploy/host_robotwin_policy.py#L93)。

### 3.3 评估器预处理：`infer_real`

代码：[self_grounded_predictor_eval.py:1014](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L1014)，
内部用注释分成几个阶段：

| 阶段 | 内容 | 位置 |
|---|---|---|
| Phase 1 | 当前画面：每个视角缩放到 224×224，头部在上、腕部在下竖直拼接成 `[1,3,448,224]`，缩放到 [-1,1]。qpos 按训练集的最小值和范围归一化到 [-1,1]，再补零到 20 维 | [L1060](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L1060)、[`_preprocess_image`](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L699)、[`_normalize_joints`](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L751) |
| Phase 2 | 演示窗口：以上一次预测的进度位置为中心，取 6 个关键帧（间隔 24 帧），再展开成 21 帧 | [L1064](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L1064)、[`_get_task_video_window`](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L593) |
| Phase 3 | 指令文本由 UMT5 在 `xpu:1` 上编码；指令不变时使用缓存 | [L1102](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L1102) |
| Phase 4 | 调用模型 `infer_joint` | [L1122](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L1122) |

### 3.4 模型推理：`infer_joint`

代码：[self_grounded_predictor.py:1924](../policy_training/src/self_grounded_prediction/models/wan22/self_grounded_predictor.py#L1924)。

1. **编码条件信息**
   - 当前画面经 VAE 编码，作为视频的第 1 帧（[L2032](../policy_training/src/self_grounded_prediction/models/wan22/self_grounded_predictor.py#L2032)）。
   - qpos 经关节状态编码器变成一个 token，拼接在文本向量后面
     （[`_append_proprio_to_context`](../policy_training/src/self_grounded_prediction/models/wan22/self_grounded_predictor.py#L392)）。
   - 演示视频经视频专家预处理并缓存（[L2073–2078](../policy_training/src/self_grounded_prediction/models/wan22/self_grounded_predictor.py#L2073)）。
2. **阶段 1：预测进度**
   （[`_infer_progress_stage1`](../policy_training/src/self_grounded_prediction/models/wan22/self_grounded_predictor.py#L1825)，
   调用位置 [L2115](../policy_training/src/self_grounded_prediction/models/wan22/self_grounded_predictor.py#L2115)）：
   只用视频专家，经过 10 步去噪，得到"当前处于演示窗口的哪一段"，即 [start, end]，范围 [-1,1]。
   传入 `progress_override` 时跳过这一步，直接使用给定的进度（诊断用的"真实进度"模式）。
3. **阶段 2：视频和动作联合去噪**
   （[L2125–2180](../policy_training/src/self_grounded_prediction/models/wan22/self_grounded_predictor.py#L2125)）：
   - 未来视频（5 帧）的潜变量和动作（24×22）都从纯噪声开始，按 shift=5 的时间表走 20 步。
   - 每一步调用 [`_predict_joint_noise`](../policy_training/src/self_grounded_prediction/models/wan22/self_grounded_predictor.py#L1481)：
     视频专家和动作专家通过 MoT 共享注意力，同时预测视频的速度场和干净的动作。条件包括文本加 qpos token、
     演示视频和阶段 1 的进度。
   - 每一步再用调度器的 `step` 更新一次
     （[scheduler_continuous.py](../policy_training/src/self_grounded_prediction/models/wan22/schedulers/scheduler_continuous.py)）；
     最后一步直接取模型预测的干净动作。
4. **返回结果**（[L2265](../policy_training/src/self_grounded_prediction/models/wan22/self_grounded_predictor.py#L2265)）：
   未来视频经 VAE 解码成 5 帧画面，加上动作 `[24,22]`（20 维动作 + 进度 + 掩码）和进度 `[2]`。

### 3.5 后处理（回到 `infer_real`）

- **截断**：动作取前 14 维，按训练目标的范围截断。增量列截断到 ±`qpos_delta_clip`，其他列截断到 [-1,1]
  （[L1149](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L1149)）。
- **反归一化**（Phase 5）：手臂列先还原成增量，再加回当前 qpos，得到绝对目标关节角
  （[L1182](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L1182)、
  [action_utils.py](../policy_training/eval/real_openloop/action_utils.py) 的 `add_qpos_reference`）。
  夹爪本来就是绝对值，直接反归一化。
- **推进演示窗口**（Phase 6）：根据预测的结束进度，确定下一次窗口的中心位置
  （[L1204](../policy_training/eval/real_openloop/self_grounded_predictor_eval.py#L1204)）。
- 返回 `action_raw`：`[24, 14]` 的绝对 qpos。

## 4. 执行动作

- 服务端返回 `{"action": [24,14]}`。
- 客户端（`host_wrapper.py:126–128`）逐行调用 `TASK_ENV.take_action(action, action_type="qpos")`。
  RoboTwin 对每个目标关节角做插值，并用 mplib 做时间参数化后执行，不依赖 cuRobo。
- 任务成功或步数达到上限（click_bell 为 400 步）时停止；否则回到第 3 步，读取新的观测继续推理。

## 时间开销

- 每次推理约 11–14 秒：2 个阶段共 30 步去噪，外加 VAE 解码 5 帧画面。
- 每次推理返回 24 步动作，click_bell 一个回合最多约 17 次推理，约 3–4 分钟。

## 与离线评估的关系

开环检查（`policy_training/scripts/evaluate_robotwin_xpu_openloop.py`）和画面质量检查
（`policy_training/scripts/evaluate_robotwin_xpu_video.py`）直接调用 `SelfGroundedPredictorEval.infer_real`，
第 3.3 节之后的流程完全相同，只是观测换成了数据集里的专家回合，不经过 WebSocket 和 RoboTwin 仿真。
