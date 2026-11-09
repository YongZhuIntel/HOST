# HOST 在 RoboTwin 仿真 + Intel XPU 上的部署方案与计划

目标：让机器人看一段演示视频即可模仿操作。在 docker 容器 `test-image_zy_b8.1_conda` 中，
用一条命令启动推理 server，再用 RoboTwin 的评测脚本完成闭环评测：

```bash
# 推理 server
(host) root@intel-ws03:/llm/zhuyong/vla/HOST# bash host_robotwin_server.sh
# 评测 client
(robotwin_test) root@intel-ws03:/llm/zhuyong/RoboTwin# bash host_vla_eval.sh test_num 1
```

调研日期：2026-10-30。

## 最新阶段记录（2026-11-07）

完整的背景、故障定位经过、修复决策、代码入口、短训/恢复验证、200 步长训、
配对动作/视频质量结果、风险与复现命令，见
[动态注意力反馈修复与训练评估阶段记录](robotwin_xpu_feedback_investigation_20261107.md)。
当前结论：数值稳定性通过本轮验证，但策略质量及闭环成功率尚未验收。
下方“实施进展”保留早期时间点的历史，不应将其中“长训未启动”等描述当作最新状态。

**2026-11-09 复核**（详见阶段记录第 9 节）：progress key 屏蔽修复合理，可作为默认配置；
原续训命令未设 `VIDEO_PROGRESS_KEYS=mask` 时会继承 legacy 并再次出现尖峰，后续应从 step_404 继续。
“训练 loss 降、训练回合上推理不变”的主因不是输入不一致（图像、关节状态、文本已逐位核对；
演示和进度对输出几乎无影响），而是没有拟合：动作 loss 仍接近“恒预测 0”的水平，
8 回合共 1,105 帧每帧只训练约 1.5 次，早期“loss 明显下降”主要来自视频、夹爪和进度通道。
下一步：先补齐 GT 片段与演示窗口的逐位核对，再用 4–8 个固定帧做记忆能力测试，
根据结果决定是加训练量还是查容量/梯度通路。
第 1 步已完成（阶段记录 9.5 节）：输入与动作目标逐位一致；演示窗口由设计决定与训练不同，但对当前误差无影响。
step_404 用训练张量推理已平均优于“保持”（0.106 / 0.136 rad）；主要问题是静止片段乱动和采样方差。
下一步先在配对片段上对比一步 x0、多种子平均与 20 步采样，再做记忆能力测试（9.6 节）。

## 实施进展（2026-10-30）

- **P0 已通过真实发布权重 XPU 验收**：`HOST_Policy` 环境为 Torch 2.10.0+xpu。
  `policy_training/scripts/validate_robotwin_xpu.py` 合并官方训练 task 的 headwise
  门控覆盖，严格加载全部 checkpoint 模块；DINOv2 禁用 CUDA xFormers，走 PyTorch SDPA。
  使用真实 T5 文本编码、假图像/状态，20 步动作/视频 + 10 步进度、21 帧演示窗口：
  输出动作 `[24,22]`、进度 `[2]`、5 帧预测图像；推理 13.54 秒，峰值 allocated
  18.26 GiB（reserved 18.89 GiB）。验收报告位于容器
  `/llm/models/HOST/validation/xpu_full/report.json`。此场景无需另行生成 ActionDiT backbone。
- **P1 通信链路已验证，真实模型仿真回合尚未完成**：HOST server 与 RoboTwin wrapper
  已存在；跨 `robotwin_test` / `HOST_Policy` 的 WebSocket/msgpack reset、infer 和
  模拟 qpos 执行测试通过。23 个部署/数据/Stage 1 回归测试通过。发布模型输出仍是预训练末端动作空间，
  不允许用“输出恰好也是 14 维”将其当作 RoboTwin qpos；服务端检查字段语义和绝对动作配置。
- **修正演示输入**：本地不仅有单路 MP4，也有多相机 HDF5
  `data/click_bell/aloha-agilex_clean/data/episode*.hdf5`。客户端解码头部、左右腕部 JPEG，
  发送帧数组；演示与在线观测均采用“头部 + 左右腕横拼”的双视角布局，不再复制单路视频。
- **演示帧率对齐（2026-11-02）**：训练数据按 `resample_indices(n, 30, 24)` 每 5 帧丢 1 帧，
  原先在线演示未重采样，演示窗口只覆盖训练时 80% 的时长。客户端现在用相同公式抽帧
  （click_bell episode3：78→62 帧），抽帧结果已与训练脚本逐一核对。注意 RoboTwin 实际
  录制频率约 16.7 Hz（仿真步长 1/250 s，每 15 步存一帧），“30→24 FPS”只是名义比例；
  只要训练与推理一致即可，可通过 `demo_source_fps` / `demo_target_fps` 覆盖。
- **下一阻塞项**：P2 的长期微调/验证和有效 RoboTwin qpos checkpoint。
  还需验证真实 checkpoint 的常驻文本编码/显存策略，以及仿真专家检查与指令生成能否完全
  避开 cuRobo。目前不能将 P0 假输入成功等同于真实闭环成功或任务成功率。
- 用户已选择先准备少量非留出任务：`adjust_bottle`、`lift_pot`、`press_stapler`、
  `stack_blocks_two`，各 50 条 aloha-agilex clean 回合，约 1.30 GiB 压缩数据。
  下载脚本 `policy_training/scripts/download_robotwin_xpu_data.py` 固定官方仓库版本并检查
  SHA-256；用户已下载完成并通过本地完整性检查，不包含 `click_bell`。
- **P2 数据准备已验收**：`prepare_robotwin_xpu_data.py` 已将 200 回合转换到容器
  `/llm/datasets/HOST/robotwin_prepared`（约 79 秒）；每任务 45/5，合计训练 180、
  验证 20。显式 30→24 FPS 重采样，头相机 + 左右腕横拼双视角，14 维绝对 qpos。
  训练集独占归一化、同 split/task 演示 peer、训练集中位长度 canonical exact qpos-DTW
  标签均已生成。`validate_robotwin_xpu_data.py` 完成 177 条独立指令真实 T5 编码，
  逐个直接加载/拼批全部 200 个样本并核验划分隔离；报告为输出目录的
  `data_validation_report.json`。
- **按用户确认保留模型维度**：显式 `pad_to_model_dims` 将 qpos/proprio 补零至 20，
  动作末尾保留 progress/valid，得到 22 维。逐动作维 loss mask 屏蔽 6 个补零通道，
  辅助通道保留，推理同步补零；不开启时保持旧行为。新增可配置最短回合门限，
  RoboTwin 使用 0.5 秒，默认仍为 4 秒。数据可加载不等于微调或闭环成功。
- **用户已选择复用 Stage 1**：共享仓库已有冻结规则，31,889,432 参数可训练；
  新增 `train_robotwin_xpu_stage1.py` 和手动长训入口 `run_robotwin_xpu_stage1.sh`。
  单卡直接训练第二步资源不足；梯度检查点 + 非锁页 CPU 激活卸载后，4 次梯度累积
  的峰值 allocated 18.62 GiB / reserved 19.01 GiB，连续更新通过。完整 checkpoint
  保存、严格重新加载、优化器/采样/RNG 恢复第 5 步已实测；长训未启动。
- **初始动作尖峰已定位一个触发因素并处理**：原配置动作 loss 出现 `1e7`–`1e8` 尖峰，
  无优化器更新的发布模型前向也可复现；head 输入/动作输出分别达到约 14336/10176，
  而目标在 `[-1,1]`。固定输入/RNG 消融定位到 qpos 沿用末端位姿 proprio 编码器语义，
  导致视频动态交叉注意力放大并污染动作分支；关闭 autocast、eval、数学 SDPA 都不消除。
  经用户确认新增显式 `--qpos-encoder-init neutral`，新训练只清零该编码器权重、
  保留偏置和真实 qpos 输入，恢复训练不重置。Python 默认保留旧初始化，
  RoboTwin shell 显式选择新初始化；单微批次加权动作 loss 超过 10000 则在更新前报错停止。
- **修复后短步验收**：10 次更新、每次累积 4 个微批次，总 loss `3.63–7.12`，
  最大微批次动作 loss `9.26`；有效 qpos 列权重确实学习，补零列保持零。
  完整保存/严格恢复第 11 步通过，loss `3.42`，峰值 allocated 18.62 GiB。
  报告在 `/llm/models/HOST/validation/stage1_neutral_10steps/` 和 `stage1_neutral_resume/`；
  诊断脚本可重放固定样本并记录逐层数值。仅说明本次短步尖峰消除，不保证长期稳定或成功率。
  500 步、累积 4 次预计约 3 小时，长训尚未启动，由用户手动执行。
- 用户要求：估计单次超过半小时的操作（大规模数据下载/转换、微调等）应提供脚本和
  容器/conda 执行说明，由用户手动执行，不由助手直接启动。

## 1. 结论

HOST 本身就是"看一段演示视频、推理时学会新技能、不更新参数"的方法，方向完全匹配。
但要在 RoboTwin 上跑出成功率，还缺三样东西：

1. **在线推理服务和 RoboTwin 客户端**：仓库里只有离线回放评测
   （`policy_training/.../eval/real_openloop/`，入口是 `SelfGroundedPredictorEval.infer_real`），
   没有任何闭环或 server 代码，需要新写。
2. **XPU 移植**：工作量不大。代码里没用 flash-attn、xformers 或自定义 kernel，
   注意力全部走 `F.scaled_dot_product_attention`；主要是把写死的 `device="cuda"` 改成可配置。
   这套代码目前还没在 XPU 上实际跑过。
3. **在 RoboTwin 数据上微调**：这一步绕不开。发布的权重（HF `Guangyan/HOST`，
   单文件 `model.pt`，约 17 GB）是在内部双臂真机数据（数据集 10042 等）上训练的。
   它的相机视角、状态和动作空间（末端位姿 + 夹爪的 20 维相对动作）都和 RoboTwin 的
   aloha-agilex 仿真不同，直接零样本跑，成功率大概率接近 0。

## 2. 已查清的事实

| 项 | 情况 |
|---|---|
| 硬件 | 2 张 Intel B60，每张约 22.7 GB；容器内 torch 2.10+xpu 可用；已有 `lingbot`、`robotwin_test` 两个 conda 环境 |
| 模型结构 | 视频专家为 Wan2.2-TI2V-5B DiT（30 层，hidden 3072）；动作专家为 ActionDiT（30 层，hidden 1024）；两者通过 MoT 共享注意力。另有 UMT5-XXL 文本编码器、Wan2.2 VAE、DINOv2 + SigLIP 视觉编码器 |
| 推理时的显存（估算） | 主模型 bf16 约 12 GB；UMT5-XXL 约 11 GB。两张卡分开放，或者预先算好指令的文本向量，就能放下 |
| 推理输入 | 2 路相机，各缩放到 224×224 后上下拼接；20 维本体状态（双臂末端位置 + 6D 旋转 + 夹爪，归一化到 [-1,1]）；指令文本；演示视频的全部帧 |
| 推理输出 | 动作 `[24, 22]`（chunk 长 24；20 维动作 + 进度 + 掩码），反归一化后得到 `[24, 14]` 的末端位姿 + 夹爪；同时会预测未来视频帧和进度 |
| 进度定位 | 在策略模型内部完成（第一阶段先预测当前处于演示视频的哪个进度）。推理时**不需要** Qwen3-VL-Embedding-8B 对齐模型，它只用于离线生成训练标签 |
| 采样步数 | 默认进度 10 步 + 动作/视频 20 步扩散 |
| RoboTwin 观测 | `head_camera`、`left_camera`、`right_camera`，均为 320×240；关节状态在 `obs["joint_action"]["vector"]`，14 维（每臂 6 关节 + 1 夹爪） |
| RoboTwin 动作执行 | **只能用 qpos 关节控制**。ee 末端模式会调用 `plan_path`，没有 cuRobo（依赖 CUDA）时必然失败（`RoboTwin/envs/_base_task.py:1578-1581`） |
| 演示数据 | 本地已有 click_bell 的 50 条专家演示视频（`RoboTwin/data/click_bell/aloha-agilex_clean/video/`）。没有 CUDA 无法采集新任务；但通过 hf-mirror 可以下载 RoboTwin2.0 官方数据集（`TianxingChen/RoboTwin2.0`，覆盖 50 个任务） |
| 权重下载 | `huggingface.co` 直连不可用，`hf-mirror.com` 可以访问 |
| 现有 lingbot client 的 bug | `RoboTwin/policy/lingbot_wrapper.py:26` 读取的是不存在的 `qpos` 键，关节状态一直是全零，应改为 `observation['joint_action']['vector']` |

## 3. 方案设计

### 3.1 整体结构

完整的推理调用链和代码位置见 [robotwin_inference_flow.md](robotwin_inference_flow.md)。

沿用 lingbot 的 websocket + msgpack 协议，直接复用
`lingbot-vla/deploy/websocket_policy_server.py`、`websocket_client_policy.py` 和 `msgpack_numpy.py`。

| 新增文件 | 作用 |
|---|---|
| `HOST/deploy/host_robotwin_policy.py` | 推理 server，封装 `SelfGroundedPredictorEval` |
| `HOST/host_robotwin_server.sh` | 启动 server（host 环境，从 lingbot 克隆） |
| `RoboTwin/policy/host_wrapper.py` | RoboTwin 客户端，提供 `get_model` / `reset_model` / `eval` |
| `RoboTwin/host_vla_eval.sh` | 评测脚本，沿用 `linbot_vla_eval.sh` 里的 Vulkan/SAPIEN 设置 |

### 3.2 通信协议

- **reset**：发送 `{"reset": True, "demo_video": <路径或帧数组>, "task": 指令}`。
  server 收到后加载演示视频（调用 `set_task_video`），并缓存指令的文本向量。
- **infer**：发送 `observation.images.cam_high`、`cam_left_wrist`、`cam_right_wrist`、
  14 维 `observation.state` 和 `task`，返回 `{"action": [K, 14]}`。
- **演示视频的选择**：RoboTwin 的 `reset_model(model)` 拿不到环境对象，所以用
  `--overrides demo_task click_bell demo_episode 3` 这样的参数传进来。
  client 在每个回合第一次推理时，先把演示视频发给 server。

### 3.3 关键设计决定（推荐做法）

1. **动作空间用关节空间**：状态和动作都改成 14 维 qpos，补零到模型的 20 维并配掩码，
   这样不需要 IK，也不依赖 cuRobo。代价是丢掉一部分预训练动作的语义，但反正要微调。
   之后可以再试一版"保持末端位姿空间，执行前用 mplib 做 IK"作为对比。
2. **相机保持 2 路，不改模型结构**（`num_cameras: 2`）：第 1 路是 head_camera；
   第 2 路把左、右腕部相机左右拼成一张，再缩放到 224。
3. **用什么当"演示视频"**：仿真里没有人，就用同一任务、不同随机种子（物体位置、场景都不同）
   的机器人专家视频。这和 HOST 训练时的做法一致，其 README 说明演示来自同任务的其他机器人回合。
   进阶做法是用其他机器人本体的演示视频（RoboTwin2.0 里有 franka、ur5、ARX 等），
   更接近"人到机器人"的跨本体差异。
4. **进度标签不训练对齐模型**：仿真专家轨迹是脚本生成的，结构很一致，
   直接对关节或末端轨迹做 DTW 生成 `info_dtw.json`，省掉 Qwen3-VL-8B 的对齐训练。
5. **评测要体现真正的 one-shot**：微调时**排除** click_bell（以及另外几个留出任务）。
   评测时只给一段 click_bell 演示视频，不更新任何参数。另做两组对照：不给演示、给错误任务的演示。

## 4. 分阶段计划

| 阶段 | 内容 | 验收标准 | 预估 |
|---|---|---|---|
| P0 环境、权重、XPU 移植 | ① 从 lingbot 环境克隆出 host 环境，按 `policy_training/environment.yml` 补齐 diffusers 0.36、hydra、timm、decord 等，去掉 flash-attn 和 nvidia-* 包 ② 通过 hf-mirror 下载 `model.pt`、Wan2.2-TI2V-5B、UMT5 和 VAE（DiffSynth 转换版）、DINOv2 和 SigLIP，用 `scripts/preprocess_action_dit_backbone.py` 生成 ActionDiT backbone ③ 把 `device="cuda"`、seed 等改成可配置（涉及 `runtime.py`、`self_grounded_predictor_eval.py`、`self_grounded_predictor.py`、`wan22.py`、`action_dit.py`、`helpers/loader.py`、`utils/pytorch_utils.py`） | XPU 上能加载发布的权重，用假输入跑通 `infer_joint`，记录显存和单次推理耗时 | 2–3 天 |
| P1 跑通闭环链路 | 新写 HOST server（增加接收帧数组的 `set_task_video` 版本，跳过 VAE 解码）、`policy/host_wrapper.py` 和两个 sh 脚本；先用发布的权重 | `bash host_vla_eval.sh test_num 1` 能完整跑完一个回合，产出视频和 `_result.txt`（此时成功率约 0 属正常） | 2–3 天 |
| P2 RoboTwin 数据与微调 | ① 下载 RoboTwin2.0 aloha-agilex 多任务数据 ② 写 hdf5 到 HOST 格式的转换脚本（逐帧 json、图像目录、instruction、`task_paths.json`、cam/joint 映射和归一化统计，格式见 [`data_preprocessing/README.md`](../data_preprocessing/README.md)） ③ 用 DTW 生成进度标签 ④ 从 HOST 权重开始，在训练任务上微调 | 在训练任务上闭环评测有可观的成功率 | 1–2 周（取决于算力） |
| P3 one-shot 评测 | 留出 click_bell 等任务，每个回合给一段演示视频，跑 `test_num 100`，加上对照组 | 输出留出任务的成功率和对照结果 | 3–5 天 |
| P4 优化 | 减少扩散步数、调整每次执行的 chunk 长度、跨两卡切分、torch.compile | 单回合耗时明显下降 | 视需要 |

## 5. 主要风险

1. **训练算力是最大的不确定因素**：模型约 6B 参数，用 Adam 全量微调，优化器状态就要上百 GB，
   2 张 24 GB 的 B60 跑不动。可行路线有两条：冻结视频专家，只训动作专家、编码器和 LoRA；
   或者在外部 CUDA 集群上训练，B60 只负责推理和评测。
2. **仿真里没有"人类视频"**：只能用机器人演示替代。要验证真正的"人到机器人"，需要真机，
   或者自己录视频再做域对齐，这超出 RoboTwin 的范围。
3. **新任务演示只能靠下载**：没有 CUDA 就用不了 cuRobo，生成不了新的专家轨迹。
   用已有种子重新渲染 click_bell 可以，但新任务只能用官方数据集。
4. **HOST 仓库代码官方说明未在开源环境验证过**：内部路径已清空（见
   [`OPEN_SOURCE_PATH_TODOS.md`](../OPEN_SOURCE_PATH_TODOS.md)），`cam_mapping_dir`、
   `joint_action_mapping_dir` 需要自己补；真机映射文件可参考 [`格式说明/`](../格式说明/)。
5. **RMS 续训中的动态注意力反馈放大**：2026-11-06 固定第 341/343 步现场回放，
   仅屏蔽视频第 0 层动态 cross-attn 的 progress key，动作 loss 从 `1.872e8/1.131e7`
   降到 `1.020/2.206`；只屏蔽第 7 层无效。单层 CPU FP32 同样复现后续放大，
   不能归为纯 XPU 噪声。未标准化的动态 context 经 V/O 与残差反馈污染演示 token，
   再传入动作专家。已新增显式 `video_progress_keys: mask`，屏蔽视频各层的 progress key，
   保留演示与动作侧进度输入；旧 checkpoint 默认行为不变，续训自动继承已保存策略。
   有界验证脚本覆盖尖峰梯度、3 次更新、保存恢复 1 次及评估器推理，
   已实测通过：最大微批次动作 loss `5.633`、零跳过，恢复 step_204 通过，
   推理输出 `[24,22]` 且有限。不代表长训稳定或闭环成功率。详见
   [`policy_training/README_zh.md`](../policy_training/README_zh.md) 的 RMS 续训诊断。
   后续 step_205–404 的 800 个微批次已零跳过跑完；step_204/404 配对开环评估显示
   训练任务路径 MAE `0.14044 → 0.10587 rad`，但 16/19 片段仍差于保持当前姿态，
   留出任务 `0.21330 rad` 仍差于保持 `0.07449`；视频预测也不及复制当前帧。
   数值稳定已有改善，P2 策略质量及 P3 one-shot 成功率仍未验收。

## 6. 待决定事项

1. **微调用什么算力**：在 2 张 B60 上做部分参数或 LoRA 微调，还是使用外部 CUDA 集群？
2. **演示视频的类型**：先用同本体、不同种子的演示（推荐，最容易跑通），还是一开始就做跨本体演示？
3. **是否先修 lingbot client 的全零状态 bug**：修掉后可得到一个干净的对照基线。
