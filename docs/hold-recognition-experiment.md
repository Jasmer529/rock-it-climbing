# 岩点识别实验记录（2026-11-05）

## 目标与数据

目标是提高视频墙面岩点的物理实例识别：两个相邻岩点保持两个 ID，同一岩点上的两只脚共用一个 ID，起始接触能归属到正确岩点。ClimbInst 的 1,169/290/50 张 train/validation/test 图按原划分使用；旧 [Indoor Climbing Hold and Route Segmentation](https://github.com/xiaoxiae/Indoor-Climbing-Hold-and-Route-Segmentation) 的小目标处理思路用于训练切片设计。ClimbInst 已收齐 1,509 张图，Labelme 多边形转换为 5,943/1,305/159 个 train/validation/test 切片。全部标签的类别、顶点数和归一化坐标已检查。

## 已完成的对照

| 方法 | ClimbInst test 50 张、3,433 实例：框 P@0.5 | 框 R@0.5 | 岩点中心被候选框覆盖 | The Way Up test 接触 F1@0.5 |
| --- | ---: | ---: | ---: | ---: |
| 原有全局墙色候选 | 0.244 | 0.226 | 0.361 | 0.380 |
| 局部墙色候选，阈值 56 | 0.324 | 0.479 | 0.774 | 0.355 |

局部阈值 56 来自 validation 中固定哈希选取的 60 张图；test 只用于上表最终对照。两种方法的 ClimbInst 数值是**候选框的一对一匹配**，不是论文里的 mask AP，也不是 App 最终接触 F1。局部候选在静态图上明显更好，但直接替换后 The Way Up 接触 F1 下降，所以目前没有将它作为 App 默认检测器。视频列已在同一版分析规则下重算；早期报告里的 0.385/0.374 不再与当前结果混用。

在 `lxt2` 现有会话的原始姿态和墙面图上重新构建，得到 12 个岩点、16 条接触、3 条起始接触；8/9 仍为不同 ID。第 5 号岩点同时有左脚和右脚的接触记录，两者在 20.751–21.029 秒重叠并共用编号。不同候选实例不会再仅因一条颜色线被判为连续而合并。相关合成回归检查覆盖“同点双脚”和“相邻同色岩点”；这些当前输出仍不能代替人工标注的物理实例真值。

## 实例分割模型实验

实例分割基线使用 YOLO11n-seg 的 COCO 预训练权重，ClimbInst 单类多边形微调；使用 1024 像素墙面切片，避免整面墙缩小后小岩点消失。训练脚本是 `climbvision/eval/train_hold_model.py`。CPU 实验先用 80 张 train 图、640 像素输入，再从该权重继续用 300 张 train 图、512 像素输入训练 5 轮；两次均用 validation 选择权重，以下 ClimbInst 数值来自独立 test。300 图仍只是完整 1,169 张 train 集的子集。

| 方法 | ClimbInst test | The Way Up test 接触 F1@0.5 |
| --- | --- | ---: |
| 80 图模型切片实例分割 | mask AP50 0.885、AP50–95 0.589；box AP50 0.910 | — |
| 300 图模型切片实例分割 | mask AP50 0.894、AP50–95 0.594；box AP50 0.919 | — |
| 80 图模型整图候选（置信度 ≥0.15） | 框 P@0.5 0.791、R@0.5 0.913；岩点中心覆盖 0.963 | 0.372（直接替换） |
| 300 图模型整图候选（置信度 ≥0.15） | 框 P@0.5 0.749、R@0.5 0.936；岩点中心覆盖 0.977 | 0.368（直接替换） |
| 旧颜色候选 + 80/300 图模型高置信度实例身份（≥0.8） | 静态检测仍用旧候选 | 0.380 / 0.380 |
| 旧颜色候选 | 框 P@0.5 0.244、R@0.5 0.226 | 0.380 |

配对 bootstrap（按 test 参与者重采样，7 人、每人两条线路；pooled 事件 F1）：80 图直接替换 Δ=-0.008，95% CI [-0.036,+0.022]；300 图 Δ=-0.012，[-0.043,+0.022]。两个区间都包含 0，所以数据支持“没有提升”，不支持“显著变差”。

300 图模型的静态召回更高，严格 mask AP 略升，但整图候选精度下降，视频接触 F1 没有提高。因此不能把 mask AP 当作系统准确率，也没有让模型直接替换视频的颜色候选。本地已把验证集选出的 300 图权重安装为 `models/hold_seg.pt`：高置信度实例仅辅助岩点 ID，点击补岩点可吸附到模型建议框；没有权重或依赖时自动回退旧流程。重算 `lxt2` 后得到 12 个岩点、16 条接触、3 条起始接触，8/9 为不同 ID，左右脚仍共用第 5 号。权重已从 Git 忽略；ClimbInst 的 CC BY-NC-SA 4.0 和 Ultralytics 的许可均需在分发权重前核对，本地训练产物留在 `outputs/`。

## 复现与限制

在安装可选的 `ultralytics` 后，可用以下命令重算这两种互不替代的评测：

```powershell
.venv\Scripts\python.exe -m climbvision.eval.evaluate_hold_model --weights outputs/hold_training/quick80_cpu/weights/best.pt --output outputs/hold_training/quick80_test.json
.venv\Scripts\python.exe climbvision/eval/benchmark.py --cv --hold-mode replace --hold-tag quick80 --hold-model outputs/hold_training/quick80_cpu/weights/best.pt
.venv\Scripts\python.exe -m climbvision.eval.evaluate_hold_model --weights outputs/hold_training/sample300_cpu/weights/best.pt --output outputs/hold_training/sample300_test.json
.venv\Scripts\python.exe climbvision/eval/benchmark.py --cv --hold-mode replace --hold-tag sample300 --hold-model outputs/hold_training/sample300_cpu/weights/best.pt
.venv\Scripts\python.exe climbvision/eval/benchmark.py --cv --hold-mode fuse --hold-model outputs/hold_training/sample300_cpu/weights/best.pt
.venv\Scripts\python.exe climbvision/eval/stats.py
```

第一条在 ClimbInst 的 50 张 test 图上测静态岩点，第二条在 The Way Up 的固定 test 攀爬上测自动岩点与接触。ClimbInst 按图像划分，但同一场馆/岩壁是否跨划分出现尚未逐一核验；The Way Up 只覆盖特定顶绳场景。要证明同点双脚、相邻同色岩点和起始点普遍得到改善，还需要按墙面划分的本地实例与接触真值集。
