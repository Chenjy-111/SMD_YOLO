# SMD Ship Detection — YOLOv8

基于 Singapore Maritime Dataset-Plus (SMD-Plus) 的船舶目标检测，使用 YOLOv8 迁移学习实现 3 类海上船舶识别。

## 环境

- Python 3.14
- PyTorch 2.12 + CUDA 12.6
- Ultralytics 8.4
- NVIDIA GeForce RTX 4060 Laptop GPU (8GB)

## 数据集

SMD-Plus 包含 51 段海上监控视频 (11 Onboard + 40 Onshore)，原始格式为 AVI 视频 + MAT 标注文件。

| 项目 | 数值 |
|---|---|
| 序列数 | 51 |
| 总帧数 (2fps 抽帧) | 1,571 |
| 有效标注帧 | 1,551 |
| 划分 | train 1,108 / val 301 / test 162 |

### 类别映射 (原始 7 类 → 合并 3 类)

| 目标类别 | SMD-Plus 原始类别 |
|---|---|
| small_craft (id=0) | Speed boat, Motor yacht, Small boat, Boat, Buoy, Kayak, Sail boat |
| medium_vessel (id=1) | Ferry, Tugboat, Barge, Patrol boat |
| large_ship (id=2) | Cargo ship, Container ship, Tanker, Vessel/Ship |

### 类别分布

| 类别 | Box 数 | 占比 |
|---|---|---|
| large_ship | 8,743 | 83.7% |
| small_craft | 1,429 | 13.7% |
| medium_vessel | 268 | 2.6% |

## 使用流程

```bash
cd scripts

# 1. 数据准备 (解压 + 抽帧 + YOLO 格式转换)
python prepare_smd_plus.py --config config.yaml

# 2. 训练
python train.py --config config.yaml

# 3. 评估
python eval.py --config config.yaml

# 4. 可视化
python visualize.py --config config.yaml
```

## 模型

使用 YOLOv8s (11M 参数) 作为预训练基础模型。YOLOv8s 已在 COCO 数据集 (11.8 万张图，80 类) 上完成预训练，底层卷积层学会了通用的边缘、纹理、形状特征。在此基础上用 SMD 船舶数据微调分类头，将检测能力迁移到船舶识别任务。

训练时模型将检测拆为三个子问题同时求解：
- **目标定位**：将输入图切分为多尺度网格，预测物体中心位置
- **边界框回归**：预测框的 (x, y, w, h)，与真实标注的差距作为 box_loss
- **类别分类**：每个框输出 3 类概率，与真实类别的交叉熵作为 cls_loss

通过反向传播 + 梯度下降在 1,571 张图上迭代优化 1,100 万个参数，最小化定位误差与分类误差之和。

## 实验结果

训练 21 epoch 提前停止 (patience=15)，best 在 epoch 6。

### 测试集评估

| 指标 | 值 |
|---|---|
| mAP@50 | 0.122 |
| mAP@50-95 | 0.055 |
| small_craft AP@50 | 0.099 |
| medium_vessel AP@50 | 0.000 |
| large_ship AP@50 | 0.266 |

### 分析

- **large_ship 可识别** (AP 0.27)：占数据集 83.7%，样本充足，模型能学到有效特征
- **small_craft 近乎随机** (AP 0.10)：小目标本身检测难度大，且标注为视频级静态框，物体移动后框位不准
- **medium_vessel 完全失效** (AP 0.00)：仅 268 个 box，30:1 的类别不平衡导致模型对该类别无学习能力

### 核心问题

SMD-Plus 的标注是每段视频共用一组静态框，不随船舶移动更新。同一艘船在不同帧里位置不同但框不变，引入系统性标注噪声，并变相加剧了类别不平衡（大量帧共享同一个 large_ship 标注）。

## 改进方向

- 增大抽帧间隔减少冗余帧，降低静态标注噪声的影响
- 对 medium_vessel 帧做过采样缓解类别不平衡
- 换用更大模型 (yolov8m/l) 增强少样本类别学习能力
- 若条件允许，使用逐帧标注的数据集替代静态标注

## 目录结构

```
SMD_YOLO/
├── scripts/              # 所有脚本
│   ├── config.yaml       # 统一配置文件
│   ├── prepare_smd_plus.py  # 数据准备 (SMD-Plus 专用)
│   ├── download_smd.py   # 原始 SMD 下载脚本
│   ├── preprocess.py     # 原始 SMD 预处理脚本
│   ├── train.py          # 训练
│   ├── eval.py           # 评估
│   └── visualize.py      # 可视化
├── data/raw/             # 原始数据 (视频 + MAT 标注)
├── smd_plus/             # YOLO 格式数据集
├── runs/                 # 训练产物 (权重 + 训练曲线)
├── results/              # 评估产物 (指标 + 图表 + 预测样本)
└── requirements.txt
```

## 作者

Chen Jiayi — Ocean University of China
