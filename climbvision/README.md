# ClimbVision（重新设计版）

从零重新设计的攀岩复盘 App。它和仓库根目录下的旧原型（`webapp.py` 等）没有共用业务代码，复用同一姿态模型文件。

## App 页面

App 按手机竖屏设计，底部有三个标签页：

| 页面 | 内容 |
| --- | --- |
| **记录** | 上传攀爬视频；查看历史攀爬 |
| **回放** | 视频上叠加骨架、岩点、四肢轨迹和效率热力图，图层可分别开关。手或脚接触岩点时，岩点框改用该肢体的颜色。时间条显示每一步换手；动作序列可点，点击后跳到该步 |
| **洞察** | 四个指标（用时、换手、停顿、直线度）；高度—时间曲线（悬停显示数值，点击跳回放）；墙面效率热力图；四肢接触统计；岩点编辑（点击增加或删除，再重新计算）；识别灵敏度 |
接触识别和复盘指标的评测保留在 `eval/`，供论文实验使用；App 页面只展示用户自己的攀爬记录与复盘结果。

## 和旧版的区别

| | 旧版 | 新版 |
| --- | --- | --- |
| 岩点 | 用户逐个圈选，或靠颜色找候选 | **由“手脚停下来的位置”聚类自动发现**，再吸附到岩壁色块，用户只需修正 |
| 接触判定 | 关键点落在岩点框内并停留 N 帧 | **肢体末端的“静止段”**（速度以身长/秒为单位）；肢体被遮挡后若在原处重新出现，就视为一直抓着 |
| 尺度 | 像素与比例阈值 | 全部以身长（肩到髋）为单位，分辨率和拍摄距离不影响阈值 |
| 热力图 | 无 | 每个墙面格子记录“爬升 / 路程”和停留时间 |
| 墙面坐标 | 直接使用数据集自带的单应矩阵 | 发现自带矩阵有错（见下），改为从螺栓点重新求解 |

自动岩点会结合停留位置、岩壁色块和两点间的颜色判断：连线上出现连续的墙面颜色时保留两个岩点；属于同一个色块且没有分离证据时才可能合并为一个编号，同时保留两只脚各自的接触记录。不同候选实例不会仅凭一条连续颜色线合并。较大的色块也会再次分割，以免阴影把相邻岩点连在一起。手部被遮挡后若姿态点明显漂移，会优先采用遮挡前较清晰的抓点，并限制颜色规则继续跨距离合并。视频开头稳定约 0.5 秒的手脚位置，以及覆盖第一帧且位置一致的长接触，会标为起始接触；起始手点不计为一次换手。

## 运行

```powershell
# 依赖与旧版相同（mediapipe / opencv / numpy / starlette / uvicorn），模型位于 ../models/
.venv\Scripts\python.exe -m uvicorn climbvision.server.app:app --port 8770
```

在浏览器中打开 `http://127.0.0.1:8770`，桌面端会以手机外框居中显示。

## 论文评测（The Way Up）

```powershell
.venv\Scripts\python.exe climbvision/eval/extract_way_up.py --workers 6            # 姿态缓存，约 4 分钟
.venv\Scripts\python.exe climbvision/eval/benchmark.py                               # 未调参基线
.venv\Scripts\python.exe climbvision/eval/benchmark.py --tune                        # dev 网格搜索 → test
.venv\Scripts\python.exe climbvision/eval/extract_way_up.py --model lite
.venv\Scripts\python.exe climbvision/eval/benchmark.py --model lite
```

划分方式：p1、p2a、p2b、p3 为 dev，只用于选参数；p4–p10 为 test。报告写入 `storage/way_up/report_*.{md,json}`，供论文实验分析。

### 当前结果（test，n = 14，full 姿态模型，交叉验证选择的默认参数）

| 设置 | F1@0 | F1@0.5 | 手 F1@0.5 | 脚 F1@0.5 | 序列 NED |
| --- | --- | --- | --- | --- | --- |
| 给定岩点 | 0.794 | 0.643 | 0.472 | 0.821 | 0.380 |
| 自动岩点，端到端 | 0.480 | 0.380 | 0.353 | 0.407 | 0.564 |

当前端到端被用岩点召回为 0.659；手部 F1 仍低于脚部，遮挡 ≥50% 的真值接触召回为 0.273。给定岩点的分数明显更高，说明岩点身份归属仍是主要误差来源。完整分项、指标一致性和旧参数对照保存在 `storage/way_up/report_full_cv.md` 与历史报告中。

ClimbInst 岩点实例分割实验见 `docs/hold-recognition-experiment.md`。300 张训练图的模型在该数据集独立 test 上达到 mask AP50 0.894，但直接替换视频岩点候选后接触 F1 为 0.368（vs 颜色基线 0.380；按参与者配对的 bootstrap 95% CI [-0.043,+0.022]）；80 图直接替换为 0.372（CI [-0.036,+0.022]）；用高置信度实例辅助旧候选时为 0.380，与旧流程持平。两个直接替换的区间都包含 0，所以结论是“没有端到端提升”，不是“显著变差”。本地 App 已安装该权重用于高置信度岩点身份辅助和点击补点建议，仍用旧颜色候选发现接触岩点。权重位于被 Git 忽略的 `models/hold_seg.pt`；其他机器未安装权重或 `ultralytics` 时自动回退旧流程。

复现直接替换：`benchmark.py --cv --hold-mode replace --hold-tag sample300 --hold-model outputs/hold_training/sample300_cpu/weights/best.pt`；身份辅助用 `--hold-mode fuse`；区间用 `eval/stats.py`。

### 数据集单应矩阵的问题

在 22 个 `*_bolt_holes.json` 中，有 20 个四点文件的顶部两个世界坐标点与图像点左右顺序相反。直接使用自带的 `homography_mat` 会把墙面“折叠”：旧版报告里平均 17 km 的躯干路程就来自这个问题。p2a/green 没有矩阵，但提供了 350 个螺栓点。`eval/dataset.py::homography` 对四点文件按几何位置配对四个角，对 p2a/green 用最小二乘拟合。修正后，22 次攀爬的“垂直爬升”平均为 4.5 m，与墙高一致。

## 目录

```
climbvision/
  server/  pose.py（姿态→npz）  wall.py（无人岩壁、色块、投影）  analysis.py（静止段→接触→岩点/动作/指标/热力）
           sessions.py（后台任务与存储）  app.py（API + 静态页）
  web/     index.html  styles.css  app.js
  eval/    dataset.py  scoring.py  benchmark.py  extract_way_up.py
  tools/   shoot.mjs（用无头 Edge 截取三个页面）
  storage/ 运行时生成（会话、姿态缓存、报告），不入库
```

## 局限

- 需要固定机位、单人、拍到全身。移动镜头时，“静止段”这一假设不成立。
- 没有标定时，墙面尺寸按“肩到髋约 50 cm”估算；热力图和高度曲线只能做相对比较。
- The Way Up 是自动保护器上的顶绳攀爬，只有一面竖直墙、两条线路，结论不能直接推广到抱石和仰角墙。
