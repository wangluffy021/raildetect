# RailObstacleDetect

基于 YOLO 的铁路轨道障碍物检测系统，支持行人、落石、塌方、野猪、倒伏树木 5 类障碍物检测。

## 快速开始

```bash
# 环境
conda create -n rail python=3.10 -y && conda activate rail
pip install -r requirements.txt
```

### Web 演示（推荐）

```bash
PYTHONPATH=src python scripts/app.py
# 浏览器打开 http://127.0.0.1:5000
```

上传图片 → 自动显示带检测框的结果，支持各类别独立阈值过滤。

### 命令行推理

```bash
# 单张图片
PYTHONPATH=src python scripts/detect.py \
  --weights outputs/training/rail_obstacle_v3_s_balanced/weights/best.pt \
  --source /path/to/image.jpg \
  --thresholds-json outputs/thresholds_v3_s/optimized_thresholds.json \
  --device 0

# 批量
PYTHONPATH=src python scripts/detect.py \
  --weights outputs/training/rail_obstacle_v3_s_balanced/weights/best.pt \
  --source /path/to/dir \
  --thresholds-json outputs/thresholds_v3_s/optimized_thresholds.json \
  --device 0
```

输出保存在 `outputs/inference/`。

---

## 目录结构

```
RailObstacleDetect/
├── src/rail_obstacle_detect/   # 核心代码（常量、工具函数、可视化）
├── scripts/                     # 脚本
│   ├── app.py                   # Web 演示后端 (Flask)
│   ├── templates/index.html     # Web 前端页面
│   ├── train.py                 # 训练
│   ├── evaluate.py              # 评估（P/R/F1 指标）
│   ├── detect.py                # 命令行推理
│   ├── prepare_yolo_dataset.py  # 数据标准化
│   ├── balance_dataset.py       # 过采样少数类
│   └── optimize_thresholds.py   # 各类别最优阈值搜索
├── configs/
│   ├── dataset.yaml             # 标准数据集配置
│   └── dataset_balanced.yaml    # 平衡数据集配置
├── data/                        # 原始数据
│   ├── train/  images/ + label/
│   ├── val/    images/ + label/
│   └── test/   images/ + label/  # 独立测试集，未参与训练
├── dataset_yolo/                # 标准数据集（prepare 生成）
├── dataset_yolo_balanced/       # 平衡数据集（balance 生成，训练用）
└── outputs/
    ├── training/rail_obstacle_v3_s_balanced/  # 最佳模型
    ├── evaluation*/             # 评估结果
    └── thresholds*/             # 阈值优化
```

---

## 类别

| ID | 类别 | 英文 |
| :-: | :--- | :--- |
| 0 | 倒伏树木 | fallen_tree |
| 1 | 行人 | pedestrian |
| 2 | 落石 | falling_rock |
| 3 | 野猪 | wild_boar |
| 4 | 塌方 | landslide |

---

## 数据准备

数据按以下结构放入 `data/`（标注目录名为单数 `label`）：

```
data/
├── train/  images/  *.jpg, *.png
│          label/   *.txt   # YOLO 格式: class_id x_center y_center w h (归一化)
├── val/    images/  *.jpg, *.png
│          label/   *.txt
└── test/   images/  *.jpg, *.png
           label/   *.txt
```

生成标准化数据集：

```bash
PYTHONPATH=src python scripts/prepare_yolo_dataset.py \
  --source-root data --output-root dataset_yolo
```

平衡少数类（推荐，解决类别不平衡）：

```bash
PYTHONPATH=src python scripts/balance_dataset.py \
  --source-root dataset_yolo \
  --output-root dataset_yolo_balanced \
  --target-ratio 0.4
```

---

## 训练

```bash
export PYTHONPATH=src

# YOLOv8n（快速基线）
python scripts/train.py --model-size n --data configs/dataset.yaml \
  --epochs 100 --batch 16 --device 0 --name my_model

# YOLOv8s（推荐，需先下载 yolo 2v8s.pt）
python scripts/train.py --model-size s --data configs/dataset_balanced.yaml \
  --epochs 100 --batch 4 --device 0 --name my_model_s
```

---

## 评估

### 验证集评估

```bash
# 默认阈值
python scripts/evaluate.py \
  --weights outputs/training/my_model/weights/best.pt \
  --images-dir dataset_yolo/val/images \
  --labels-dir dataset_yolo/val/labels \
  --conf 0.25 --output-dir outputs/eval_default

# 阈值优化
python scripts/optimize_thresholds.py \
  --weights outputs/training/my_model/weights/best.pt \
  --images-dir dataset_yolo/val/images \
  --labels-dir dataset_yolo/val/labels \
  --output-dir outputs/thresholds

# 各类别独立阈值
python scripts/evaluate.py \
  --weights outputs/training/my_model/weights/best.pt \
  --images-dir dataset_yolo/val/images \
  --labels-dir dataset_yolo/val/labels \
  --thresholds-json outputs/thresholds/optimized_thresholds.json \
  --output-dir outputs/eval_perclass
```

### 测试集评估

测试集 `data/test/` 独立于训练/验证集，用于最终性能报告。

```bash
# 默认阈值
python scripts/evaluate.py \
  --weights outputs/training/rail_obstacle_v3_s_balanced/weights/best.pt \
  --images-dir data/test/images \
  --labels-dir data/test/label \
  --conf 0.25 \
  --output-dir outputs/evaluation_v3_s_test_default

# 各类别独立阈值
python scripts/evaluate.py \
  --weights outputs/training/rail_obstacle_v3_s_balanced/weights/best.pt \
  --images-dir data/test/images \
  --labels-dir data/test/label \
  --thresholds-json outputs/thresholds_v3_s/optimized_thresholds.json \
  --output-dir outputs/evaluation_v3_s_test_perclass
```

---

## 当前最佳模型

| 项 | 值 |
| :--- | :--- |
| 模型 | YOLOv8s |
| 权重 | `outputs/training/rail_obstacle_v3_s_balanced/weights/best.pt` |
| 训练数据 | 平衡采样 (1100 张) |
| 验证集 | 179 张 |
| 测试集 | 180 张（独立，未参与训练） |
| 输入尺寸 | 640×640 |
| **val F1** (各类别阈值) | **0.510** |
| **test F1** (默认阈值) | **0.715** |
| **test F1** (各类别阈值) | **0.692** |

### 各类别性能 (val, 各类别阈值)

| 类别 | Precision | Recall | F1 |
| :--- | :--: | :--: | :--: |
| wild_boar | 0.889 | 0.755 | **0.816** |
| pedestrian | 0.705 | 0.597 | **0.647** |
| landslide | 0.600 | 0.667 | **0.632** |
| falling_rock | 0.522 | 0.405 | **0.456** |
| fallen_tree | 0.290 | 0.290 | **0.290** |
| **整体** | 0.568 | 0.463 | **0.510** |

### 各类别性能 (test, 默认阈值 conf=0.25)

| 类别 | Precision | Recall | F1 |
| :--- | :--: | :--: | :--: |
| wild_boar | 0.889 | 0.873 | **0.881** |
| landslide | 0.758 | 0.904 | **0.825** |
| fallen_tree | 0.810 | 0.760 | **0.784** |
| falling_rock | 0.853 | 0.707 | **0.773** |
| pedestrian | 0.865 | 0.534 | **0.660** |
| **整体** | 0.846 | 0.619 | **0.715** |

### 各类别性能 (test, 各类别阈值)

| 类别 | Precision | Recall | F1 |
| :--- | :--: | :--: | :--: |
| wild_boar | 0.889 | 0.873 | **0.881** |
| landslide | 0.824 | 0.808 | **0.816** |
| fallen_tree | 0.858 | 0.705 | **0.774** |
| falling_rock | 0.848 | 0.683 | **0.757** |
| pedestrian | 0.612 | 0.686 | **0.647** |
| **整体** | 0.677 | 0.708 | **0.692** |

### 各类别最优阈值

| 类别 | 阈值 |
| :--- | :--: |
| fallen_tree | 0.32 |
| pedestrian | 0.09 |
| falling_rock | 0.42 |
| wild_boar | 0.26 |
| landslide | 0.28 |

---

## 已知局限

- **falling_rock（落石）** 是主要瓶颈，Recall 仅 0.40。验证集中 71% 的 GT 是落石（689 个），且多数为小目标
- **fallen_tree（倒伏树木）** 训练样本少（142 个框），泛化能力弱
- 模型在训练集分布外的场景（不同光照、角度）可能退化
