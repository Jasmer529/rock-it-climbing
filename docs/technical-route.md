# 技术路线 v0.1

更新：2026-10-06。此文件是项目决策基线，参数和验收阈值均为待实验验证的工程目标。

## 1. 产品切口

目标用户：会拍摄攀岩视频、想复盘线路的室内抱石爱好者及教练。第一版只支持固定机位、单人、完整入镜、同一条线路的两次尝试。用户上传视频后，可查看和修正四肢触点、按关键触点变化切出的 move、动作标签与时间线。两段视频按相同岩点对齐，显示每个 move 的用时、额外换点和停顿。

第一版不输出“标准动作”“最佳路线”或总能量消耗。这些结论需要身体条件、岩壁几何、握点受力等视频无法可靠提供的信息。

## 2. 核心技术判断

先建立 **岩点—四肢接触—move 事件**，再识别 heel hook 等动作词。固定画面中一个 move 的可复核定义是“某只手从已建立的支撑状态出发，在目标岩点建立新支撑的尝试”；脚的换点记录为该 move 内的事件。对没有手部换点的独立脚法，允许创建 footwork move。见[动作词典](move-dictionary-v0.1.md)。

动作标签是多标签：一次到点可以同时包含 dyno 与 heel hook 准备，不能强制七选一。标签还需要“不可判断”，避免把遮挡误判成没有动作。对 dyno / dead point 先作为候选提示；对 flag / drop knee / gaston / heel hook 等，早期优先人工确认。

研究证据解释：J-STAGE 论文用 71 段固定机位视频做七类逐帧分类，七类 macro-F1 为 0.32；其中 Dyno F1 0.66、Heel Hook 0.52、Flagging 0.13、Drop Knee 0.01。它证明可以建模，也说明不能直接把细粒度自动标签当成稳定产品能力。该论文是 **2025 年会议论文，2026-03-26 在 J-STAGE 上线**。[原文](https://www.jstage.jst.go.jp/article/sit/2025/0/2025_A-2-2/_pdf/-char/ja)

## 3. 处理链

```mermaid
flowchart LR
  A[上传视频] --> B[质量检查与抽帧]
  B --> C[单人姿态与岩点标注]
  C --> D[四肢接触时间段]
  D --> E[move 切分]
  E --> F[动作候选标签]
  F --> G[人工校正]
  G --> H[序列图与同线路对比]
```

| 模块 | 第一版做法 | 升级条件 |
| --- | --- | --- |
| 视频 | Python + FFmpeg/OpenCV；保留原始时间戳、帧率与画面尺寸 | 移动机位需求明确后再做稳定化 |
| 岩点 | 用户在无人的参考帧点击岩点中心和大致范围，给每个点稳定 ID | 累积足够标注后再训练检测器 |
| 姿态 | 先试 MediaPipe Pose Landmarker 的视频模式，保存关键点与置信度；用少量样本与 ViTPose / MMPose 比较遮挡表现 | 手脚定位误差成为主要瓶颈时换高精度或含指尖/脚尖的模型 |
| 接触 | 手脚关键点与岩点距离、低速度、持续时间、进出阈值、短遮挡补全；每只肢体同一时刻最多占一个主岩点 | 标注集证实规则不足时训练时序模型 |
| 切分 | 用稳定接触状态的变化生成事件，人工可拆分/合并 | 事件边界错误集中出现后再训练边界模型 |
| 动作标签 | 规则产生少量候选，人工确认；多标签且可填“不可判断” | 每类足量样本且标注一致后训练时序分类器 |
| 展示 | 本地 Streamlit 原型：视频、可拖动时间线、岩点图、编辑标签、两次尝试并排 | 使用验证后再拆 FastAPI 服务和正式前端 |

接触检测的简洁方案有研究支持：2026 年一篇预印本在 The Way Up 的 22 段视频上，使用指尖/脚尖关键点、接近岩点和时序持续规则，报告了留出集事件 F1 90.2%。但该实验 **预先给定岩点框**，数据主要来自一面竖直墙；不能把结果外推到自由拍摄的抱石视频。[原文](https://arxiv.org/abs/2609.30026)

## 4. 数据与标注

公开数据只用于明确对应任务的验证或预训练，不假设它们含有可直接训练动作词典的标签。

| 数据 | 已核实内容 | 项目用途与限制 |
| --- | --- | --- |
| [The Way Up](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Maschek_The_Way_Up_A_Dataset_for_Hold_Usage_Detection_in_CVPRW_2025_paper.pdf) | 22 段攀爬视频，标注岩点位置、使用顺序与时间；论文引用 [Zenodo 数据记录](https://doi.org/10.5281/zenodo.15196866) | 验证触点检测；线路与视角很少，下载时核实数据使用条款 |
| [CIMI4D](https://arxiv.org/abs/2303.17948) | 约 18 万帧，含 RGB、LiDAR、IMU 和触点标注 | 姿态研究参考；采集设置重，非第一版动作词典主数据 |
| [J-STAGE 2025/2026](https://www.jstage.jst.go.jp/article/sit/2025/0/2025_A-2-2/_pdf/-char/ja) | 71 段视频、七类逐帧标签的论文结果 | 分类设计与误差基线；论文未证明原视频和标签可下载 |

自采第一批：同一岩馆的 2–3 条抱石线路，每条线路至少 5 次尝试，总计约 20–30 段；同时保留不同身高、成功与失败、正面与斜侧面样本。录制前确认出镜者和场馆允许使用视频。标注最少包含 `route_id`、`attempt_id`、岩点 ID/位置、四肢触点区间、move 起止、动作多标签、遮挡状态和标注者。先双人独立标注约 5 段并讨论分歧，再冻结 v0.1 规则；后续按攀岩者与线路划分训练/验证/测试，避免相邻帧或同一尝试泄漏。

建议的事件数据结构：

```json
{
  "attempt_id": "a001",
  "route_id": "r001",
  "move_id": "m004",
  "start_ms": 4120,
  "end_ms": 5680,
  "limb": "right_hand",
  "from_hold_id": "h03",
  "to_hold_id": "h07",
  "contact_events": [{"limb": "left_foot", "hold_id": "h02", "start_ms": 4380, "end_ms": 5510}],
  "tags": ["dyno"],
  "visibility": "clear",
  "source": "human_corrected"
}
```

## 5. 效率与对比

先按岩点 ID 对齐同线路尝试，再比较“到同一目标岩点”的 move。序列不同可用事件级动态规划对齐，并明确显示跳过或新增的岩点。不同身材可能产生合理的不同 beta，比较只描述差异。

第一版展示：每个 move 用时、静止/犹豫时长（手脚都无明显换点且躯干速度低）、重复触点或试探次数、手脚移动次数、躯干路径长度的画面归一化代理量。所有阈值需要从人工样本校准。热力图颜色可以叠在 move 时间线或躯干轨迹上，明确颜色代表“用时”或“停顿”，不命名为能量效率。跨相机角度的像素轨迹不直接比较。

## 6. 验证与交付门槛

| 阶段 | 可交付结果 | 建议检查项 |
| --- | --- | --- |
| A：人工基线 | 标注规范、约 20–30 段样本、可编辑序列图 | 双人对 5 段标注；记录 move 边界容差内一致率与标签分歧 |
| B：自动触点 | 岩点给定条件下的四肢接触时间线 | 按肢体/岩点匹配的事件 precision、recall、F1；另报遮挡与脚点结果 |
| C：自动切分 | 可人工修正的 move 草稿 | 边界在 ±0.5 秒内的事件 F1；每段视频需要人工修正的次数与时间 |
| D：动作候选 | dyno 等候选及置信度，用户确认 | 各类事件 precision/recall、误报数；低置信度不自动断言 |
| E：对比试用 | 同路线两次尝试并排、按岩点对齐 | 约 5 位攀岩者能否从结果找到具体可复盘的差异；记录错误解释 |

这些是评估方法，不预设通过分数。第一轮先拿人工基线；如果触点错误大量来自姿态关键点，再决定是否更换姿态模型。若触点准确但 move 定义分歧大，优先修订标注规范。

## 7. 近期工作顺序

1. 收集 5 段样本并人工画出岩点与四肢触点，验证视频拍摄约束。
2. 实现可编辑时间线和动作词典标注，建立人工基线。
3. 实现姿态导出、触点候选和 move 切分；用同一批视频对照人工结果。
4. 加入同线路尝试对齐与用时/停顿可视化。
5. 数据量和标签一致性足够后，再训练动作分类模型。

### 参考

- [J-STAGE：Extraction of Climbing Moves for Performance Quantification in Bouldering](https://www.jstage.jst.go.jp/article/sit/2025/0/2025_A-2-2/_pdf/-char/ja)
- [CVPRW 2025：The Way Up](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Maschek_The_Way_Up_A_Dataset_for_Hold_Usage_Detection_in_CVPRW_2025_paper.pdf)
- [2026 预印本：Training-Free Hold-Usage Detection](https://arxiv.org/abs/2609.30026)
- [EPFL：Move sequence detection on bouldering problems](https://www.epfl.ch/labs/mlo/wp-content/uploads/2022/10/crpmlcourse-paper1272.pdf)
- [MediaPipe Pose Landmarker 官方文档](https://ai.google.dev/edge/api/mediapipe/python/mp/tasks/vision/PoseLandmarkerOptions)
