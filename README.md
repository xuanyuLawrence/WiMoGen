# WiMoGen

WiMoGen 是一个基于扩散 Transformer（DiT）的 CSI 生成项目。模型以场景图像、人体姿态/指令向量和无线信道状态为条件，预测复数 CSI 的实部与虚部，输出张量形状为 `[2, 10, 56]`。

当前实现采用论文对齐的 `epsilon` 预测方式，包含：

- 图像、姿态和状态三模态条件编码；
- 带记忆 token 和物理 FiLM 调制的 Transformer；
- 1000 步 DDPM 采样；
- CSI 分通道标准化及可选输出细化器；
- MSE、RMSE、MAE、R²、SSIM、PSNR 和 FID 评估；
- 从头训练、微调、CPU 推理、重复随机种子实验和消融实验。

## 项目结构

```text
wimogen_new/
├── main.py                    # 推荐使用的统一命令行入口
├── DitMiniPSNR_TD.py          # 训练与验证实现
├── inference_cpu.py           # CPU DDPM 推理实现
├── wimogen/
│   ├── network.py             # DiT 网络与模型注册表
│   ├── diffusion.py           # 扩散调度器
│   ├── preprocessing.py       # 状态和姿态滤波
│   ├── normalization.py       # CSI 标准化/反标准化
│   ├── physics.py             # 电磁正则项
│   ├── finetune.py            # 检查点校验与微调工具
│   └── pipeline.py            # CLI 编排
├── tests/                     # 单元测试与论文对齐测试
├── requirements.txt           # 运行依赖（PyTorch 需单独安装）
├── requirements-dev.txt       # 测试依赖
├── DiTs.yml                   # 原始 Conda 环境记录
└── out/                       # 示例检查点、配置和指标
```

## 环境安装

建议使用 Python 3.10。先创建独立环境：

```bash
cd /mnt/data/chenghao/cvpr/wimogen_new
conda create -n wimogen python=3.10 -y
conda activate wimogen
```

根据机器的 CUDA 版本安装相互匹配的 PyTorch 和 torchvision。仅使用 CPU 时可安装：

```bash
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

开发和测试环境使用：

```bash
pip install -r requirements-dev.txt
```

安装后可检查环境。该命令会在独立子进程中测试 PyTorch，避免导入异常导致主进程无法退出：

```bash
python main.py doctor
```

> `DiTs.yml` 是已有环境的完整记录，其中同时出现了 CPU PyTorch 和 CUDA 运行库。新环境更建议按实际硬件选择一套一致的 PyTorch/torchvision 构建，不要混装 CPU 与 CUDA wheel。

## 数据格式

数据根目录应包含 `index.txt`、`images/` 和 `json/`：

```text
datasss/
├── index.txt
├── images/
│   ├── sample_0001.png
│   └── sample_0002.png
└── json/
    ├── sample_0001.json
    └── sample_0002.json
```

`index.txt` 每行写一个样本名；扩展名可有可无，程序使用其文件主名查找同名 PNG 和 JSON：

```text
sample_0001
sample_0002
```

单个 JSON 的必要结构如下：

```json
{
  "instruction": [0.0, 0.0, 0.0],
  "state": {
    "rssi": [0.0],
    "phase": [0.0],
    "distance": [0.0],
    "rp": [0.0],
    "ip": [0.0]
  },
  "csi": [
    {"real0": 0.0, "imag0": 0.0}
  ],
  "meta": {
    "scene_id": "scene_1",
    "subject_id": "subject_1",
    "session_id": "session_1",
    "sequence_id": "sequence_1",
    "source": "dataset_name"
  }
}
```

模型实际要求：

- `instruction` 展平后长度为 **39**；
- `state` 的 5 个序列长度均为 **50**，最终形状为 `[5, 50]`；
- `csi` 应提供 **10 × 56 = 560** 个有效条目，最终形成实部/虚部 `[2, 10, 56]`；
- 图像会被转换为 RGB 并缩放到 `256 × 256`；
- 默认对状态序列应用 Butterworth 低通滤波，并在同一 `meta` 序列内对姿态做 Savitzky–Golay 滤波。可用 `--no-filter` 关闭。

## 快速开始

查看命令和可用模型：

```bash
python main.py --help
python main.py list-models
```

### 训练

```bash
python main.py train \
  --data /path/to/datasss \
  --out ./out/experiment_01 \
  --epochs 250 \
  --batch-size 32 \
  --num-workers 4 \
  --seed 0
```

训练时按固定随机种子将数据划分为 80% 训练集和 20% 验证集。默认网络为 `cnn_transformer`，优化器为 Adam，学习率从 `3e-4` 指数衰减至 `3e-5`。每 50 个 epoch（以及最后一个 epoch）执行评估，并按验证 SSIM 保存最佳检查点。

多随机种子实验：

```bash
python main.py train \
  --data /path/to/datasss \
  --out ./out/multi_seed \
  --seeds 0 1 2
```

各次运行会写入 `seed_0/`、`seed_1/`、`seed_2/`，汇总结果保存在 `seed_summary.json`。

### 微调

```bash
python main.py finetune \
  --ckpt ./out/best_model_epoch250_ssim20.8806.pt \
  --data /path/to/datasss \
  --out ./out/finetune_01 \
  --epochs 50 \
  --batch-size 16 \
  --lr 3e-5 \
  --final-lr 3e-6 \
  --freeze-encoders
```

微调会沿用源检查点中的 CSI 均值和标准差。网络类型、标准化方式、滤波设置和消融开关必须与检查点一致；`--freeze-encoders` 可冻结图像、姿态和状态条件编码器。

### CPU 推理

```bash
python main.py infer \
  --ckpt ./out/best_model_epoch250_ssim20.8806.pt \
  --data /path/to/datasss \
  --out ./out/infer_cpu \
  --batch-size 4 \
  --steps 1000 \
  --seed 0
```

论文对齐的 DDPM 采样必须使用全部 1000 步，其他 `--steps` 值会被拒绝。该推理入口固定在 CPU 上执行，因此完整数据集可能耗时较长。

推理目录包含：

```text
out/infer_cpu/
├── images/
│   ├── <id>_pred_real.png
│   ├── <id>_pred_imag.png
│   ├── <id>_gt_real.png
│   └── <id>_gt_imag.png
└── json/
    └── <id>.json             # 展平后的预测值和真值
```

`validate` 当前与 `infer` 使用同一 CPU 采样和指标计算流程：

```bash
python main.py validate \
  --ckpt ./out/best_model_epoch250_ssim20.8806.pt \
  --data /path/to/datasss \
  --out ./out/validation
```

## 消融实验

可用网络：

- `cnn_transformer`：完整模型；
- `ablation_cnn_transformer`：允许关闭 refiner 或物理 FiLM gate。

示例：

```bash
python main.py train \
  --model ablation_cnn_transformer \
  --no-refiner \
  --no-physics-film-gate \
  --data /path/to/datasss \
  --out ./out/ablation
```

推理或微调时必须传入与检查点完全相同的模型及消融参数。

## 训练输出

每个训练目录通常包含：

- `best_model_epoch*_ssim2*.pt`：按验证 SSIM 更新的检查点；
- `run_config.json`：模型配置、随机种子、学习率和数据划分索引；
- `metrics_log_mini_psnr_dit2.csv`：历次评估指标；
- `last_metrics.json`：最近一次评估结果；
- `best_metrics.json`：最佳检查点对应的评估结果；
- 可视化结果及临时评估文件。

仓库 `out/` 中现有示例的最佳记录位于 epoch 250：SSIM `0.8806`、PSNR `29.6649`、R² `0.8587`。这些数值仅描述当前保存的实验产物，不代表在其他数据划分或环境中的保证结果。

## 测试

```bash
pytest -q
```

如只需验证统一 CLI，无需先导入 PyTorch：

```bash
python main.py --help
python main.py list-models
```

## 常见问题

**检查点无法加载**  
检查点必须使用当前架构版本 `paper_epsilon_v1` 和 `epsilon` 预测方式生成。旧版仅保存 `state_dict` 的文件与当前推理格式不兼容，需要使用对齐后的代码重新训练。

**微调或推理提示参数不匹配**  
保持 `--model`、`--norm`、`--no-filter`、`--no-refiner` 和 `--no-physics-film-gate` 与训练检查点一致。

**PyTorch 导入卡住或 CUDA 不可用**  
运行 `python main.py doctor`，然后确认 torch 与 torchvision 来自同一种 CPU/CUDA 构建。必要时在新环境中重新安装。

**显存不足**  
减小 `--batch-size`。训练会自动使用可用 CUDA，否则退回 CPU；CPU 训练通常非常慢。
