# Self-Grounded Prediction (policy_training/)

本模块实现 **self-grounded prediction（自我校准预测）**，这是 **HOST (Human-to-robot One-shot
Skill Transfer)** 中负责从耦合的视觉示范中恢复执行的机制：先定位机器人在视觉示范中的当前进度，
再基于该定位片段预测机器人自身的未来观测，最后从预测的未来中推导出运动指令。整个过程由一个
带双专家（视频专家 + 动作专家）的 Mixture-of-Transformers 架构自回归扩散模型实现，代码库构建于
[Fast-WAM](https://arxiv.org/abs/2603.16666) 之上 —— 详见 [致谢](#致谢)。

[![English](https://img.shields.io/badge/README-English-111111.svg)](./README.md)
[![中文](https://img.shields.io/badge/README-%E4%B8%AD%E6%96%87-d14836.svg)](./README_zh.md)

## 目录

- [文件结构](#文件结构)
- [环境配置](#环境配置)
- [模型准备](#模型准备)
- [数据准备](#数据准备)
- [训练](#训练)
- [评测](#评测)
- [致谢](#致谢)
- [BibTeX](#bibtex)

## 文件结构

```text
policy_training/
├── environment.yml           # 完整的 HOST_Policy Conda 环境
├── pyproject.toml            # Python 可编辑安装配置
├── configs/
│   ├── data/                 # 数据集配置（data_path、cam_mapping_dir、joint_action_mapping_dir 等）
│   ├── model/                # 模型架构配置（self_grounded_predictor_joint*.yaml）
│   └── task/                 # 任务级配置（组合 data + model 配置，设置训练超参）
├── scripts/
│   ├── train.py
│   ├── run_train.sh                             # DeepSpeed ZeRO-1 训练入口
│   ├── eval_openloop.sh                          # 真机开环评测入口
│   ├── preprocess_action_dit_backbone.py         # 训练前预处理 ActionDiT backbone
│   └── precompute_text_embeds.py                 # 训练前预计算 T5 文本 embedding 缓存
├── eval/real_openloop/       # 真机开环评测工具
├── src/self_grounded_prediction/   # 核心代码（包名；见环境配置）
│   ├── models/wan22/         # SelfGroundedPredictor(Joint)、视频/动作 DiT、MoT、VAE、文本编码器
│   ├── datasets/custom/      # CustomDataset 加载器 —— 见数据准备
│   └── runtime.py            # Hydra 工厂函数（create_self_grounded_predictor）
├── runs/                     # 训练输出（ckpt、日志）
├── checkpoints/              # 预训练或外部权重
└── data/                     # 数据目录
```

## 环境配置

```bash
conda env create -f environment.yml
conda activate HOST_Policy
pip install -e . --no-deps
```

`environment.yml` 从本地已验证的 `lingbot` 环境导出，并在本仓库中重命名为
`HOST_Policy`。Python 包名仍为 `self_grounded_prediction`，环境名与包名有意区分。
仓库内训练/评测脚本也会通过 `scripts/_ensure_project_src.py` 直接将 `src/` 加入
`sys.path`。

训练和文本 embedding 预计算的 `device` 默认值为 `auto`，按 XPU、CUDA、CPU 的顺序选择；
也可通过 Hydra 覆盖为 `device=xpu:0` 或 `device=xpu:1`。现有 `environment.yml` 含 CUDA/
NVIDIA 专用依赖，不应直接用于 XPU；XPU 部署应使用目标容器中的 Intel XPU PyTorch 环境。

### RoboTwin 闭环 WebSocket

在 `test-image_zy_b8.1_conda` 容器内启动服务，要求 `HOST_Policy` 环境已安装 HOST 依赖，
且 checkpoint 是 RoboTwin 关节空间微调输出（目录内有 `config.yaml` 和
`checkpoints/weights/step_*.pt`；发布的原始 `model.pt` 尚不能直接用作此评测 checkpoint）：

```bash
cd /llm/zhuyong/vla/HOST
export HOST_CHECKPOINT_DIR=/llm/models/HOST/robotwin
export HOST_DATASET_NAME=robotwin_aloha_joint
export HOST_ROBOTWIN_VIEWS=head_camera,wrist_camera
bash host_robotwin_server.sh
```

另一个终端在同一容器的 RoboTwin 目录启动评测（默认使用 click_bell 的第 3 条专家视频）：

```bash
cd /llm/zhuyong/RoboTwin
bash host_vla_eval.sh test_num 1 demo_task click_bell demo_episode 3
```

服务端由 `HOST_Policy` conda 环境运行；仿真客户端由 `robotwin_test` 环境运行。
`HOST_DATASET_NAME`、`HOST_ROBOTWIN_VIEWS` 必须与微调 checkpoint 的数据集配置一致；
可用 `HOST_ROBOTWIN_PORT` 和 `HOST_SERVER_HOST` 配置端口与服务地址。当前 RoboTwin 专家
HDF5 中的 `head_camera`、`left_camera`、`right_camera` 由客户端解码，通过 msgpack 发送帧数组；
服务端和在线观测采用相同的双视角布局（头部一路，左右腕部横向拼接一路），不在 XPU 进程中
加载 decord。可通过 `demo_hdf5 /绝对路径/episode3.hdf5` 覆盖演示文件。
评测输入和输出固定为 14 维绝对 qpos，不调用依赖 CUDA/cuRobo 的末端位姿规划。
checkpoint 的 `joint_keys`、`action_keys` 必须均为
`["left_arm", "left_gripper", "right_arm", "right_gripper"]`，维度依次为 `[6,1,6,1]`，
且关闭 `use_6d_rotation` 和 `use_relative_action`；服务端会拒绝末端位姿 checkpoint，
即使反归一化输出同样为 14 维也不允许作为 qpos 执行。

策略模型与 UMT5 文本编码器无法同时放进一张 24 GB 的 B60。设置 `HOST_TEXT_DEVICE=xpu:1`
可把文本编码器放到第二张卡（`xpu:0` 上策略约 18.5 GB，`xpu:1` 上文本编码器约 11.5 GB）。
`bash host_click_bell_server.sh` 已设置该项，并默认加载 Stage 1 第 500 步 checkpoint。
演示帧会按准备训练数据时相同的 `resample_indices(n, 30, 24)` 抽帧，可用
`demo_source_fps` / `demo_target_fps` 覆盖。

### RoboTwin 开环检查（闭环评测前先跑）

`evaluate_robotwin_xpu_openloop.py` 不启动仿真，直接拿专家 qpos 给 checkpoint 打分。
它沿每个回合按时间顺序，每隔 `max_action_len` 帧预测一次动作片段，中途不重置评估器，
因此演示窗口会像闭环一样向前推进。每个片段都与专家接下来的轨迹、以及"保持当前 qpos"
基线比较。评估覆盖：每个训练任务各一个验证回合（`seen`）、留出的 click_bell 回合
（`heldout`），以及 click_bell 配上不相关任务演示的对照（`wrong_demo`）：

```bash
cd /llm/zhuyong/vla/HOST
conda activate HOST_Policy
python policy_training/scripts/evaluate_robotwin_xpu_openloop.py \
  --checkpoint-dir /llm/models/HOST/robotwin_stage1_fixed_20261030_153945/step_500 \
  --output-dir /llm/models/HOST/validation/openloop_step500
```

约 6 分钟（28 个片段），策略用 `xpu:0`，文本编码器用 `xpu:1`。`summary.json` 按组给出
手臂关节平均绝对误差（弧度，`mae_model` 对比 `mae_hold`）、预测与专家的移动幅度、夹爪误差，
以及 `wrong_demo_vs_correct`：同一观测分别配正确演示和不相关演示时的误差。
`beats_hold_on_seen_tasks: false` 表示该 checkpoint 尚未学会可用动作；若正确与错误演示误差
相近，说明策略没有利用演示视频。Stage 1 第 500 步的结果：训练任务 0.497 对基线 0.130，
28 个片段全部不如基线；正确与错误演示为 0.319 对 0.320。

## 模型准备

以下步骤在训练和推理前都需要完成。

RoboTwin XPU 部署所需的发布权重和 Wan/视觉编码器缓存可由新环境中的脚本下载
（脚本只负责下载，不会自动转换 HOST checkpoint）：

```bash
conda activate HOST_Policy
bash scripts/download_robotwin_xpu_models.sh /llm/models/HOST
```

当前发布的 `model.pt` 还需整理为评测器要求的 checkpoint 目录；部署配置中的 DINOv2 /
SigLIP 内部路径也需清空或替换为本地路径，脚本末尾会打印相应环境变量和配置说明。
DiffSynth 转换版 T5/VAE 通过 ModelScope 下载，以绕过 Hugging Face 镜像对该仓库返回的 401。

### 发布权重 XPU 验收（不执行机器人动作）

在 `test-image_zy_b8.1_conda` 容器内运行，脚本不会下载模型或修改发布权重：

```bash
cd /llm/zhuyong/vla/HOST
conda run --no-capture-output -n HOST_Policy \
  python policy_training/scripts/validate_robotwin_xpu.py \
  --model-root /llm/models/HOST \
  --device xpu:0 --text-device xpu:1 \
  --steps 20 --progress-steps 10 --task-video-frames 21 \
  --output-dir /llm/models/HOST/validation/xpu_full
```

脚本合并官方训练 task `real_joint_2cam_224_1e-4_pac_headwise_ncp_ve` 的 headwise
门控覆盖项，而不是直接使用底层模型 YAML 的 value_headwise 默认值；严格匹配全部权重键。
发布 checkpoint 已包含两个 DiT 的完整权重，因此此验收无需先生成 ActionDiT backbone。
T5 在第二张卡编码后释放，HOST、VAE 和视觉编码器在第一张卡运行；DINOv2 使用官方
`XFORMERS_DISABLED=1` 开关走 PyTorch SDPA，避免调用 CUDA xFormers。

2026-10-30 容器实测：Torch 2.10.0+xpu，2 张 B60，输入为假图像和 20 维假状态，
文本使用真实 T5 编码。完整 20+10 步、21 帧演示窗口通过：动作 `[24,22]`、进度 `[2]`，
以及 5 张 224×448 预测帧；推理 13.54 秒，峰值 allocated 18.26 GiB（reserved 18.89 GiB）。
输出保存在指定目录的 `report.json`、`outputs.pt`、`predicted_*.png`。
这验证了 P0 的真实权重 XPU 执行，不代表已通过 RoboTwin 闭环或具备任务成功率。
更长的数据转换、下载、微调需另行准备脚本；不要将发布权重的末端位姿输出直接当关节动作。

### RoboTwin 微调数据下载（手动执行）

已选择 4 个训练任务：`adjust_bottle`、`lift_pot`、`press_stapler`、`stack_blocks_two`，
各下载 aloha-agilex clean 50 条，共 200 回合、约 1.30 GiB 压缩数据。
`click_bell` 保持留出，不进入此训练下载清单。

在 **`test-image_zy_b8.1_conda` 容器的 `HOST_Policy` conda 环境**执行：

```bash
cd /llm/zhuyong/vla/HOST
# 仅查看清单，不下载、不创建目录：
conda run --no-capture-output -n HOST_Policy \
  python policy_training/scripts/download_robotwin_xpu_data.py --dry-run

# 实际下载，由用户手动执行：
conda run --no-capture-output -n HOST_Policy \
  python policy_training/scripts/download_robotwin_xpu_data.py \
  --output-dir /llm/datasets/HOST/robotwin_raw
```

默认使用 `hf-mirror.com`（可通过 `HF_ENDPOINT` 覆盖），固定官方数据仓库版本，
支持下载中断后原命令重跑；下载后检查文件大小和 SHA-256，全部通过才写入
`download_manifest.json`。损坏下载可追加 `--force-download` 重新下载。
只下载这 4 个压缩包，不下载其他本体、500 条随机化数据、仿真素材或模型。
脚本**不解压、不转换、不训练**；完成后再执行后续 HOST 格式转换、DTW 标签生成和微调。
下载耗时受网络影响，可能超过半小时；此任务未由助手启动。

### RoboTwin 转换、DTW 与文本缓存

在同一 **Docker 容器的 `HOST_Policy` 环境**执行（不是宿主机或 `robotwin_test`）：

```bash
cd /llm/zhuyong/vla/HOST
conda run --no-capture-output -n HOST_Policy \
  python policy_training/scripts/prepare_robotwin_xpu_data.py \
  --output-dir /llm/datasets/HOST/robotwin_prepared
conda run --no-capture-output -n HOST_Policy \
  python policy_training/scripts/validate_robotwin_xpu_data.py \
  --data-dir /llm/datasets/HOST/robotwin_prepared --encode-text --all-samples
```

转换直接读取校验通过的 ZIP 内 HDF5/JSON，不加载 pickle、不修改原始包，也不覆盖已有输出目录。
可用 `--limit-episodes 4` 和新的输出目录快速试跑；完整转换默认 50 条/任务。
按回合编号划分每任务前 45 条训练、后 5 条验证；归一化只统计训练集，任务演示 peer
仅来自同任务、同 split。使用训练集中长度最接近中位数的回合作为 canonical reference，
对训练/验证回合的标准化 14 维 qpos 做 exact DTW，生成单调 `[0,1]` 进度。

默认按源 30 FPS 显式重采样至 24 FPS（`--source-fps` 可覆盖），索引记录在每回合
`source.json`；`dataset_fps` 本身不执行此重采样。图像使用头相机和左右腕横拼双视角，
每视角 224×224；指令选择 `seen[0]` 原文，并使用真实 T5 编码生成每回合 `instruction.pt`，
不使用缺失文本的 dummy fallback。文本可单独重算/重新验收，去掉 `--encode-text` 则只验收。

生成的 `data_config.yaml` 显式启用 `pad_to_model_dims: true`：
14 维绝对 qpos 补零至 20 维，动作再追加 progress/valid 两维得到 `[24,22]`；
`action_dim_mask` 只屏蔽中间 6 个补零通道，辅助两维仍参与损失。
训练与推理的 proprio 补零行为一致。`min_episode_seconds: 0.5` 保留短回合；
旧配置默认不补零、最短长度仍为 4 秒。

2026-10-30 已实测：200 回合完成转换（约 79 秒），180/20 训练/验证，177 条独立指令
完成真实 T5 编码；全部 200 个样本直接加载并 collate 通过，未使用随机重试。
动作 `[1,24,22]`、proprio `[1,1,20]`、agent video `[1,3,5,448,224]`、
task video `[1,3,21,448,224]`。验收报告为输出目录的 `data_validation_report.json`。
这只表示数据可用于训练；Stage 1 的执行验收和当前损失异常见下节，尚未完成有效 qpos 微调或真实闭环。

### RoboTwin Stage 1 微调（实验性，长任务手动执行）

复用现有 staged-unfreeze 的 Stage 1：冻结视频/动作 transformer blocks 和视觉编码器，
仅训练动作输入/输出、时间/文本 embedding 及 proprio/progress 模块，共 31,889,432 参数。
使用单卡 `xpu:0`，T5 已缓存，不常驻训练卡；bf16、学习率 `1e-5`、梯度裁剪 1.0。
不使用原 CUDA/DeepSpeed 启动脚本；此入口使用 PyTorch AdamW，并默认启用梯度检查点及
CPU 激活卸载。容器默认 1024 个文件句柄不足，启动脚本将当前进程上限提高至 65536。

**已定位并处理初始动作损失尖峰的一个触发因素**：qpos 虽补零到 20 维，
却沿用末端位姿的预训练 `proprio_encoder` 列语义。逐层追踪发现视频动态交叉注意力
放大后污染动作分支；同一异常输入在关闭 autocast、eval 或数学 SDPA 下仍异常。
仅中性初始化 proprio 编码器权重（零权重、保留原偏置），不改变真实 qpos、图像、
文本或 loss，四个固定样本总 loss 从约 `2.81 / 5.27e7 / 1.33 / 3.52e5`
降至 `2.14 / 7.18 / 1.15 / 4.06`。这支持输入语义迁移是触发因素，但不代表已证明
所有样本或长期训练都稳定。

按用户确认增加显式 `--qpos-encoder-init neutral`：只在新训练开始时执行，
恢复训练绝不重置已学习的权重。Python 入口默认 `released` 以保留旧行为；
RoboTwin 启动脚本显式选择 `neutral`。不要恢复旧的异常训练 checkpoint；
应从发布模型重新开始。真实 qpos 仍参与训练，编码器梯度/更新均需通过检查，
不是永久把输入状态置零。

新增 `--max-action-loss 10000` 安全上限：任一微批次的加权动作损失超过上限或非有限，
立即报错并在本次优化器更新前停止，不裁剪预测、不静默跳过样本。此阈值是事故防护，
不是收敛判据；不要为绕过异常而提高它。

以下保留可复现命令，**正式训练超过半小时，只能由用户确认后手动执行**：

```bash
# 均在 test-image_zy_b8.1_conda 容器内，不在宿主机：
source /root/miniforge3/etc/profile.d/conda.sh
conda activate HOST_Policy
cd /llm/zhuyong/vla/HOST

# 短步执行验收；输出目录必须不存在：
ulimit -n 65536
python policy_training/scripts/train_robotwin_xpu_stage1.py \
  --probe --max-steps 2 --gradient-accumulation-steps 4 \
  --qpos-encoder-init neutral \
  --output-dir /llm/models/HOST/validation/my_stage1_probe

# 长训入口（实验性、仅手动执行）：500 次更新，每次累积 4 个 batch_size=1 样本
bash policy_training/scripts/run_robotwin_xpu_stage1.sh
```

实测累积 4 次后的更新约 21 秒/步，500 步约 3 小时（非耗时保证），默认输出
`/llm/models/HOST/robotwin_stage1`。每 100 步保留完整 checkpoint，500 步约需 80–90 GB
磁盘空间；CPU 激活卸载也需要足够宿主内存。可在脚本后追加
`--output-dir /new/path --max-steps N --save-every N` 覆盖默认值。

每个 `step_N/` 内含 `config.yaml`、`checkpoints/weights/step_NNNNNN.pt`、
`training_state.pt` 和完整写入后才生成的 `complete.json`。可用
`--resume /path/to/step_N --output-dir /new/path --max-steps M` 恢复优化器、
采样顺序和 CPU/XPU/Python/NumPy RNG；需保持数据/模型/学习率/累积/初始化/安全上限配置不变，
`M` 是恢复后的总目标步数。只从本机可信 checkpoint 恢复训练状态。

2026-10-30 已实测：中性初始化后连续 10 次更新（40 个微批次），总 loss 范围
`3.63–7.12`、最大微批次动作 loss `9.26`，峰值 allocated 18.62 GiB /
reserved 19.01 GiB。保存的编码器 14 个有效输入列共 57344 个权重均已学习为非零，
6 个补零列仍为零。严格重新加载后恢复第 11 步通过，总 loss `3.42`；
23 项回归通过。报告在容器
`/llm/models/HOST/validation/stage1_neutral_10steps/training_report.json` 和
`stage1_neutral_resume/`。`passed` 仅指执行和短步数值防护，
**不表示损失已收敛、策略有效或闭环成功**。

**关节增量动作与 qpos 编码器修复（需显式开启）。** 之后跑的 500 步训练（学习率 1e-5）和
8 回合过拟合测试（学习率 1e-4，`run_robotwin_xpu_overfit.sh`）在开环检查中都不如
"保持当前 qpos"，即使在训练过的回合上也是如此。模型能跟上大幅动作，但专家静止时仍有约
0.2 弧度的误差。训练 200 步后，清零初始化的 qpos 编码器列标准差只有约 0.004，而发布权重中
约为 0.12，策略几乎感知不到自身状态。为此新增两个选项：

- `--action-mode qpos_delta`：`left_arm` / `right_arm` 动作改为相对观测帧 qpos 的增量，
  预测 0 即保持当前姿态；夹爪仍为绝对值。增量使用对称的 `<key>_delta` 归一化范围，
  `prepare_robotwin_xpu_data.py` 现在会用训练回合统计偏移不超过
  `action_frames * sampling_interval_max_mult`（48 帧）的范围并写入映射。之前准备的数据集
  没有这些条目，需要准备到新目录。评估器从 checkpoint 配置读取 `qpos_delta_keys` 并加回
  当前 qpos，服务端返回的仍是绝对 qpos。
- `--qpos-encoder-init random`：14 个 qpos 列按发布权重的逐列尺度随机初始化（方向随机），
  补零列保持为零，保留偏置。`--proprio-lr-scale` 为编码器单独设置学习率倍数（默认 1）。

`run_robotwin_xpu_overfit.sh` 现在默认使用 `qpos_delta` + `random`，数据目录为
`/llm/datasets/HOST/robotwin_overfit4_delta`。探测（2 次更新 × 4 个微批次，学习率 1e-4）
未出现 loss 尖峰（最大微批次动作 loss 4.9），qpos 编码器梯度为 0.03–0.06，
清零初始化时约为 0.016。

**动作专家 LoRA（需显式开启）。** 使用 `qpos_delta` + `random` 在同样 8 个回合上续训 200 步，
手臂误差只从 0.200 降到 0.183，动作 loss 在约 0.21 处平台化，静止片段仍有约 0.14 弧度误差。
`--lora-rank R`（alpha 用 `--lora-alpha` 设置，默认 `2R`）给动作专家每个 block 的线性层
（自注意力、文本交叉注意力、演示视频交叉注意力的 q/k/v/o，以及 FFN 两层）加低秩适配器，
block 本身仍冻结。适配器以前向钩子方式叠加在层输出上，不合并进 bf16 权重，以免小幅更新被舍入
掉。适配器保存为 `step_N/action_lora.pt`，权重文件格式不变，并在 `config.yaml` 中记录为
`action_lora`；评估器（因此 server 也一样）会自动挂载，文件缺失或配置不一致时直接报错。
rank 32 在 420 个层上新增 6100 万参数（共 9300 万可训练），峰值 allocated 19.5 GiB /
reserved 20.0 GiB，每步（4 个微批次）约 27 秒。`run_robotwin_xpu_overfit.sh` 默认
`LORA_RANK=32`；续训脚本从 checkpoint 中读取 LoRA 设置。

**偶发的动作 loss 尖峰。** 第一次 rank 32 过拟合训练前 40 步正常（loss 约 1），第 41 步某个
微批次的动作 loss 达到 1.6e7。用相同种子重跑，前 40 步 loss 一致到小数点后约 3 位，但 60 步
内再未出现尖峰（最大 4.9）。这只能说明运行间数值差异会影响尖峰复现，
不能排除模型的放大路径或权重状态问题；2026-11-06 的固定现场诊断见下文。三项保护：

- `--max-skipped-microbatches N`（默认 0，仍为原来的直接中止）：动作 loss 超过
  `--max-action-loss` 的微批次最多跳过 N 个（不做反向传播），再出现就中止。跳过记录写入
  `training_report.json`，并在 `metrics.jsonl` 中逐步记录。过拟合和续训脚本默认
  `MAX_SKIPPED=8`。
- 前 3 次尖峰各保存为 `spike_case_step<N>_<k>.pt`（约 340 MB：样本、随机数状态、可训练参数和
  LoRA）。`scripts/replay_robotwin_xpu_spike.py --case ... --output-dir ...` 会还原该状态，
  分别以训练时状态、关闭全部 LoRA、逐组关闭 LoRA 回放该样本，并把动作专家逐层输出幅度写入
  `replay.json`。回放一个已保存现场时复现出了原动作 loss（4.903 对 4.900）。
- 评估器把归一化动作输出截断到训练目标的范围 [-1, 1]，输出超过 1.5 时打印警告。

**RMS 续训尖峰的放大源（2026-11-06）。** 从 `robotwin_overfit_20261106_094251`
恢复的 checkpoint 实际没有动作/视频 LoRA，不能用新脚本的默认 LoRA 配置解释本次运行。
背景、完整定位经过、修复选择及后续长训/质量评估结论集中记录于
[阶段记录（2026-11-07）](../docs/robotwin_xpu_feedback_investigation_20261107.md)。
固定第 341、343 步保存的权重、样本及 Torch CPU/XPU RNG，得到以下动作 loss：

| 消融 | step 341 | step 343 |
|---|---:|---:|
| 原路径 | 1.872e8 | 1.131e7 |
| 仅屏蔽视频第 0 层动态 cross-attn 的 progress key | 1.020 | 2.206 |
| 仅屏蔽视频第 7 层的 progress key | 6.141e7 | 2.637e7 |
| 视频各层动态 K/V context 做无仿射 LayerNorm | 1.059 | 2.570 |

触发点是视频第 0 层的 progress 自反馈：CPU FP32 回放中，progress query 的第 15 个
head（0 起始）的注意力有约 99.6% 落在自身 key 上。后续未标准化的 `[progress|task_video]`
经 V/O 投影、残差回写，演示 token 也被放大，再作为动态 context 传入动作专家。
第 7 层是明显放大点，第 11/12 层 K 投影首次超过 1000 是结果，不是起点。
第 0/7/10 层同输入、同权重的 CPU FP32 输出峰值与 XPU bf16 相差不到 2%，
表明这条放大路径不是仅由 XPU 算子错误产生；完整 FP32 模型尚未测试。
清零/更换 proprio、关闭 autocast、math SDPA 均未消除尖峰。

上述消融保留了演示视频、动作侧 progress 通路，**仅用于诊断**。
它不证明策略质量或训练稳定性；下一步应显式配置反馈处理，并验证训练/推理一致性、
梯度、短步训练和恢复，而不是提高 loss 阈值或跳过额度。当前 skip 不补足有效微批次，
仍按原 accumulation 缩放；正常最大 loss 也不包含被跳过的尖峰，不能作为稳定性证明。
报告在容器 `/llm/models/HOST/validation/rms_feedback_layers_{341,343}/`。
回放脚本保存全部逐层 trace 和无视频 LoRA 时的单层 CPU FP32 对照。
在 **Docker `test-image_zy_b8.1_conda` 的 `HOST_Policy`** 中复现（约 2 分钟，输出目录必须不存在）：

```bash
cd /llm/zhuyong/vla/HOST
ulimit -n 65536
OMP_NUM_THREADS=4 /root/miniforge3/envs/HOST_Policy/bin/python \
  policy_training/scripts/replay_robotwin_xpu_spike.py \
  --case /llm/models/HOST/robotwin_overfit_20261106_094251/train_resume_step400/spike_case_step341_0.pt \
  --diagnose-amplification \
  --output-dir /llm/models/HOST/validation/rms_feedback_manual_341
```

**显式处理 progress K/V 反馈。** 用户选择的方案为
`--video-progress-keys mask`：屏蔽视频每层 `prepend_cross_attn` 的 progress key，
保留 progress query、演示 keys、动作侧 progress key，以及隔离的进度去噪分支。
处理放在 MoT 的共享 post-block 路径，训练、checkpoint 反向重算及推理使用相同逻辑；
不新增参数，不改变权重文件格式。

- 新训练默认 `legacy`，旧 checkpoint 缺字段也按 `legacy` 加载。
- 新设置保存到 `config.model.video_progress_keys`；评估器及 server 自动继承。
- 续训未指定该参数时继承 checkpoint；只有显式指定才能切换，切换会打印 warning，
  并写入训练报告 `feedback_policy_transition`。其余恢复配置仍严格匹配，
  不重置 qpos 权重、optimizer、sampler 或 RNG。
- 过拟合/续训 shell 支持 `VIDEO_PROGRESS_KEYS=mask`，默认不更改既有行为。
  验证期间使用 `--max-skipped-microbatches 0`，不靠跳过掩盖异常。

有界验证脚本会依次运行指定尖峰现场的生产路径前向/反向、从源 checkpoint 恢复
3 次更新、保存后再恢复 1 次更新（不重复指定策略，用于验证自动继承），
最后用评估器严格加载并做 2 步扩散推理 smoke test。该检查不评估成功率或长训稳定性。
预计约 5–10 分钟，需约 35 GB 新 checkpoint 空间；输出必须是新目录。
执行环境：**Docker `test-image_zy_b8.1_conda`，conda `HOST_Policy`**。

```bash
cd /llm/zhuyong/vla/HOST
ulimit -n 65536
OMP_NUM_THREADS=4 /root/miniforge3/envs/HOST_Policy/bin/python \
  policy_training/scripts/validate_robotwin_xpu_feedback.py \
  --resume /llm/models/HOST/robotwin_overfit_20261106_094251/train/step_200 \
  --spike-case /llm/models/HOST/robotwin_overfit_20261106_094251/train_resume_step400/spike_case_step341_0.pt \
  --spike-case /llm/models/HOST/robotwin_overfit_20261106_094251/train_resume_step400/spike_case_step343_1.pt \
  --output-dir /llm/models/HOST/validation/rms_feedback_manual_short_resume
```

输出包括各阶段日志、`train/step_203/`、`resume/step_204/`、
`inference_report.json` 和最终 `validation_report.json`；原 checkpoint 和失败续训目录不变。

2026-11-06 实测通过：第 341/343 步现场动作 loss 为 `0.950/2.421`，
全部可训练梯度有限；从 step_200 更新至 step_203（12 个微批次），最大动作 loss
`5.633`、总 loss `1.608–2.754`。保存后自动继承策略恢复 step_204（4 个微批次），
最大动作 loss `1.693`，总 loss `1.469`；无跳过，动作头和 qpos 编码器均更新，
峰值 allocated `18.621 GiB`。26 个 optimizer 状态计数均保留并加 1，
sampler cursor 按有效微批次推进至 8。评估器严格加载并完成真实推理，
输出 `[24,22]` 且动作/进度均有限；60 次视频 cross-attn 的 progress key 全部屏蔽，
60 次动作 cross-attn 保留 progress key。报告在容器
`/llm/models/HOST/validation/rms_feedback_short_resume_20261106/validation_report.json`。
该目录的 `resume/step_204/` 是可恢复的新 checkpoint；未启动长训。

**受监控长训（手动启动）。** `run_robotwin_xpu_feedback_long.sh` 默认从上述 step_204
恢复至 step_404（200 次更新），沿用 lr=1e-4、accumulation=4、RMS/clip=5、
固定跨度和无 LoRA 配置；开启视频 progress key 屏蔽、零跳过。
每 50 步及最后一步保存，预计约 1.2–1.7 小时、约 85 GB 新 checkpoint 空间。
这仍是 8 回合过拟合数据的稳定性验证，不是全量训练或成功率验收。
在 Docker `test-image_zy_b8.1_conda` 的 `HOST_Policy` 环境执行：

```bash
cd /llm/zhuyong/vla/HOST
RUN_DIR=/llm/models/HOST/robotwin_feedback_long_$(date +%Y%m%d_%H%M%S) \
  bash policy_training/scripts/run_robotwin_xpu_feedback_long.sh
```

可用 `RESUME_FROM`、`MAX_STEPS`、`SAVE_EVERY`、`RUN_DIR` 覆盖恢复路径、
总目标步数、保存间隔及输出目录；恢复 checkpoint 的其他配置必须与脚本匹配。
`random` 初始化参数在恢复时不会重新初始化权重。
异常会中止，不提高阈值或自动重启；从最后带 `complete.json` 的 checkpoint
恢复前须先检查异常原因。日志为 `<RUN_DIR>/train.log`。

2026-11-06 长训 `robotwin_feedback_long_20261106_143530` 已完成 step_205–404：
200 次更新 / 800 个微批次，耗时约 70 分钟，零跳过；最大动作 loss `20.433`，
总 loss 前 50 步均值 `2.154`、后 50 步 `1.389`。250/300/350/400/404 的
checkpoint 均有完整标记，视频 progress key 屏蔽保持生效。这只证明该运行未复现
先前的数值爆炸，下一步必须检查策略质量。

**长训前后质量对比。** `run_robotwin_xpu_feedback_eval.sh` 用相同 seed=0、
每回合最多 6 个按时间排序的片段，对 step_204 / step_404 分别运行开环动作与未来视频评估。
两者都使用已保存的屏蔽配置，避免将配置变化和训练效果混淆；包含训练任务、
留出 click_bell 和错误演示动作对照。动作比较固定跨度 24 的路径 MAE 与保持当前 qpos，
视频比较 `pred_span24` PSNR 与复制当前帧（不以 best-span 代替固定跨度指标）。
输出 `comparison.json`、各评估的 `summary.json` / `cases.json` 及画面对比图；
脚本核对前后样本配对与指标有限性。它不是仿真闭环或成功率验收。
在同一 Docker/conda 环境手动复现（预计约 20–30 分钟，输出目录必须不存在）：

```bash
cd /llm/zhuyong/vla/HOST
OUTPUT=/llm/models/HOST/validation/feedback_quality_$(date +%Y%m%d_%H%M%S) \
  bash policy_training/scripts/run_robotwin_xpu_feedback_eval.sh
```

配对实测报告：容器
`/llm/models/HOST/validation/feedback_quality_20261106_2351/comparison.json`。
step_204 → step_404，训练任务 19 个片段路径 MAE `0.14044 → 0.10587 rad`
（下降 24.6%，保持当前 qpos 为 `0.10691`）；但 16/19 片段仍差于保持，
四个任务只有 lift_pot 的任务均值优于保持。留出 click_bell 6 个片段
`0.28039 → 0.21330 rad`（下降 23.9%），仍差于保持 `0.07449`，且 6/6 均更差。
训练任务夹爪 MAE `0.13192 → 0.13990`，未随手臂指标改善。
训练任务头/腕相机固定跨度视频 PSNR `16.36/16.05 → 16.44/16.17 dB`，
仍低于复制当前帧 `19.24/22.24 dB`；正确/错误演示的留出回合动作 MAE
分别 `0.11561/0.12064 rad`，不足以证明策略正确利用演示。
因此当前只通过数值稳定性，未通过策略质量或闭环验收。
建议保留 step_404 作为稳定基线，下一轮在相同数据、反馈屏蔽和 seed 下做
可训练容量（动作/视频 LoRA）受控对照及短步验证；冻结视频专家是否限制质量
仍是假设，不能把这些指标直接当作因果证明或直接启动更大规模训练。

**诊断结果与视频专家 LoRA。** rank 32 的动作 LoRA 只把过拟合路径误差从 0.163 降到 0.155
（基线 0.041）。两项诊断都指向被冻结的视频专家：

- `evaluate_robotwin_xpu_openloop.py --oracle-progress` 直接输入 DTW 真实进度（仅训练任务组）。
  动作误差几乎不变（0.155 → 0.149），即使预测进度卡在任务开头的片段也一样，说明动作既不看
  进度也不看演示。
- `evaluate_robotwin_xpu_video.py` 把每个片段预测的 5 帧未来画面与专家画面比较（按视角计算
  PSNR），并与"复制当前帧"基线对比，同时保存对比图。VAE 重建为 43–47 dB，但预测画面
  （16 dB）在头部 16/19、腕部 18/19 个片段上都不如复制当前帧（19–22 dB）：画面真实，但运动过程
  不对（例如专家静止时预测出移动），动作也跟着这段错误的预测走。

`--video-lora-rank R`（`--video-lora-alpha`，默认 `2R`）给冻结的视频专家 block 加同样的适配器，
保存为 `step_N/video_lora.pt`，配置项为 `video_lora`；评估器、server、续训和尖峰回放都同时支持
两个专家（见 `models/wan22/lora.py` 中的 `LORA_EXPERTS`）。动作 rank 32 + 视频 rank 16：
1.45 亿可训练参数，峰值 allocated 20.3 GiB / reserved 20.85 GiB，每步约 30 秒。
`run_robotwin_xpu_overfit.sh` 默认 `VIDEO_LORA_RANK=16`，并新增第 5 步画面质量检查。

**固定片段跨度（`--fixed-chunk-span`）。** 同时开启两个 LoRA 后训练 loss 大约减半（动作约 0.10，
视频约 0.21），但预测画面反而变差（14.7/15.3 dB），路径误差只降到 0.142。训练时每个片段的跨度在
`action_frames * [0.5, 2.0]`（12–48 帧）里均匀随机抽取，而跨度只能从演示窗口中看出来，策略又不看
演示，所以同一个观测可能对应长短相差 4 倍的片段。该参数把 `sampling_interval_{min,max}_mult`
都设为 1.0，每个片段固定覆盖 24 帧；开环检查的路径指标从 checkpoint 读取跨度范围，因此只比较
24 帧。`run_robotwin_xpu_overfit.sh` 默认 `FIXED_SPAN=1`，续训脚本会沿用该设置。不加 LoRA、
随机跨度、第 200 步的对照：路径误差 0.163，预测画面 16.3/16.4 dB，复制当前帧 19.2/22.2 dB。

**按 RMS 归一化的关节增量（`--delta-norm rms`、`--qpos-delta-clip`）。** 用训练时完全相同的张量
做推理（`scripts/compare_robotwin_xpu_train_infer.py`），评估器构造的输入与之逐位一致，但仍不如
"原地不动"。噪声强度网格（`scripts/diagnose_robotwin_xpu_noise_levels.py`，强制指定动作/视频噪声
强度各做一步预测）表明真实的未来画面没有帮助，而且即使动作噪声只有 0.1，一步预测误差（0.090 弧度）
也超过"原地不动"（0.083）。按最大值归一化（约 ±2.6 弧度）时，典型增量归一化后只有约 0.05，相对单位
方差的扩散噪声几乎处处被淹没（shift=5 时训练噪声强度中位数约 0.83）。`prepare_robotwin_xpu_data.py
--delta-norm rms`（现为默认）按每个手臂关节在 1–24 帧内增量的均方根缩放，使目标为单位尺度（8 回合
数据上 RMS 1.05、平均幅度 0.50，0.7% 被 ±5 截断）。训练时使用 `--qpos-delta-clip 5`（并配合
`--fixed-chunk-span`，24 帧统计以此为前提）；截断范围保存为 `qpos_delta_clip`，评估器按此截断。
不同归一化下的动作 loss 不可直接比较，应比较开环检查的弧度误差。

诊断脚本 `scripts/diagnose_robotwin_xpu_actions.py` 可保存固定样本/RNG 和逐层数值。
使用 `--neutral-qpos-encoder` 做中性初始化消融，或 `--replay /path/to/case_1.pt`
比较精度/SDPA/输入条件消融；每次须指定新的 `--output-dir`。

第一步：设置 Wan 模型目录（可选，默认 `./checkpoints`）：

```bash
mkdir -p checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"
```

第二步：预生成 ActionDiT backbone（由 Wan2.2 DiT 插值得到）：

```bash
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/self_grounded_predictor_joint_cross_attn_ve.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda \
  --dtype bfloat16
```

## 数据准备

`policy_training/` 和 `alignment/` 共用同一套磁盘数据规范 —— 完整的、唯一权威的格式说明见仓库
根目录的 [`data_preprocessing/README.md`](../data_preprocessing/README.md)（视频路径列表、
episode 目录结构、相机映射、关节/动作归一化）。仓库自带的配置（`configs/data/custom*.yaml`）
指向的是内部集群路径 —— 请将 `data_path` / `cam_mapping_dir` / `joint_action_mapping_dir`
替换成你自己按该格式准备的数据。

`policy_training/` 具体要求 **必须** 提供动作/关节轨迹（`episode_001.json`）和文本指令
（`instruction.txt`/`instruction.pt`）字段 —— 各模块的具体要求差异见
[`data_preprocessing/README.md` 第 2.6 节](../data_preprocessing/README.md#26-per-module-differences)。
此外还需在 `configs/data/custom_cross_all.yaml` 中按 dataset id 设置：`dataset_fps`（用于最短长度过滤与
动作帧采样）和 `dataset_image_size`（`[width, height]`）。如果你的数据集动作维度与示例不同，
需同步更新 `processor.action_output_dim` / `processor.proprio_output_dim`，以及模型配置里对应的
`action_dim`。

## 训练

### 1) 训练前预计算 T5 embedding 缓存

```bash
python scripts/precompute_text_embeds.py task=real_joint_2cam_224_1e-4_pac_headwise_ncp_ve
# 多卡:
torchrun --standalone --nproc_per_node=8 scripts/precompute_text_embeds.py task=real_joint_2cam_224_1e-4_pac_headwise_ncp_ve
```

### 2) 训练

首次跑一个新任务时，先将对应 `configs/data/*.yaml` 中的 `pretrained_norm_stats` 设为 `null`。
跑完一次训练后，运行目录下会生成 `dataset_stats.json`
（`runs/{task_name}/{run_id}/dataset_stats.json`）；之后的训练可将 `pretrained_norm_stats`
指向该文件。

```bash
bash scripts/run_train.sh
```

这是已验证的生产训练入口 —— 它组合了
`configs/task/real_joint_2cam_224_1e-4_pac_headwise_ncp_ve.yaml`，该配置选择了
`self_grounded_predictor_joint_cross_attn_ve` 模型配置和 `custom_cross_all` 数据配置。可在命令行
覆盖任意 Hydra 字段，例如 `batch_size=4`。

## 评测

`eval/real_openloop/` 用你自己的 episode 数据（格式同[数据准备](#数据准备)）对训练好的模型做
开环评测，即根据当前观测预测一段动作 chunk 并与真值对比 —— **不是**实时机器人控制闭环，而是回放
一个已录制的数据集：

```bash
bash scripts/eval_openloop.sh
```

Checkpoint 和 dataset-stats 路径在脚本内设置；视觉编码器
（`configs/model/*.yaml` 中的 `visual_encoder.backbone_local_repo`/`backbone_weights_path`/
`siglip_local_weights_path`）目前默认指向内部权重路径，并在这些字段为空时自动回退到公开下载
（通过 `torch.hub` 下载 `facebookresearch/dinov2`，通过 TIMM 下载 SigLIP）。请将这些字段设置为
本机可访问的路径，或将其清空以使用公开模型回退。

## 致谢

本模块的代码库构建于
[Fast-WAM: Do World Action Models Need Test-time Future Imagination?](https://arxiv.org/abs/2603.16666)
（Yuan et al.）之上，感谢 Fast-WAM 作者开源其代码库。

## BibTeX

如果我们的工作对你有帮助，欢迎引用：

```bibtex
@article{chen2026host,
  title   = {Robots acquire manipulation skills in seconds from a single human video},
  author  = {Chen, Guangyan and Wang, Meiling and Cui, Te and Zhou, Zichen and others},
  year    = {2026}
}
```
