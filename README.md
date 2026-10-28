# 攀岩动作效率分析

> 岩点自动候选实验版：上传固定机位视频后，在岩点标注页点击“寻找接触过的岩点”。程序抽取最多 31 帧合成参考岩墙图，先提出颜色明显的岩点轮廓，再按四肢持续接触证据筛选；重新识别会提示并替换当前标注。可点击候选编号移除误检，或在画面上点击补充遗漏。白色、黑色及与墙面颜色接近的岩点仍需人工补标；若同一位置在整段视频中始终被遮挡，也无法从视频恢复。当前是颜色与姿态规则基线，并非训练过的岩点分割模型。

> 固定机位素材更新（2026-10-06）：App 默认只显示已核验的固定画面视频。15 秒样片为 `data/samples/warp-fixed-input.mp4`；先前下载的竞赛片段仅保留作镜头移动压力测试。带岩点和接触真值的正式基准首选 [The Way Up](https://zenodo.org/records/15196867)，获取状态及续传命令见[数据源记录](docs/data-sources.md)。

> Move 序列原型：生成接触候选后，网页会给出可点击回放的 move 时间轴。可以修改主导肢体和目标岩点、拖动相邻段边界、按当前播放位置拆分、合并下一段，并保存 `moves.json`。切分依赖当前岩点与接触标注，属于可校正草稿；dyno、heel hook 等具体技术标签由人看过视频后确认，尚未支持两段视频对比。

> 视频字幕：Move 编号、主导肢体和目标岩点会显示在视频顶部。具体动作分类暂不在用户界面展示，待自动识别模型完成后再接入。导出视频保留原片音轨，便于后续剪辑和解说。

> 首页采用单一上传入口。点击大上传区选择 MP4、MOV 或 M4V 后会自动分析视频并进入岩点标注；第二步可填写“从第几秒开始分析”并用同一视频重新分析。标注完成后点击“生成视频”，工作台分为“动作复盘、剪辑成片、接触校正”三个页面。剪辑页使用可拖动时间轴：拖黄色边缘裁切，拖片段调整顺序，也可在播放位置分割和删除，最后导出保留字幕与音轨的 MP4。

从固定机位的室内抱石视频中生成可校正的动作序列，并比较同一条线路的不同尝试。

现在有一个可运行的本地 Web App。输入固定机位攀岩视频，在画面上点击并圈定岩点，系统生成四肢接触候选，在播放中给接触岩点描边。人体骨架始终显示；躯干轨迹默认开启，四肢轨迹可单独勾选。接触事件可以删除、补录并重绘，Move 序列可以回放和修正，基础视频剪辑可在网页完成。效率评分尚未实现。

## 运行

需要 Python 3.12 和 FFmpeg。PowerShell：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn webapp:app --host 127.0.0.1 --port 8765
```

打开 `http://127.0.0.1:8765`。点击首页的大上传区选择 MP4/MOV/M4V 固定机位视频，系统会自动分析并进入岩点标注。在参考帧点击岩点内部，系统使用 Lab 颜色、连通区域和 GrabCut 生成不规则轮廓；可以调节识别范围和颜色容差。岩点被手遮挡时，勾选“补选最后一个岩点”并点击另一块可见区域，系统会合并两次分割并只保留外轮廓。完成后点击“生成视频”。接触判断会使用轮廓而非外接圆。自动接触只是候选，第三个工作台页面可移除误报、补录漏报，再应用修正。首次运行前还需要下载 Google 官方模型到 `models/pose_landmarker_full.task`：

```powershell
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task' -OutFile 'models/pose_landmarker_full.task'
```

命令行也可直接生成文件：

```powershell
.venv\Scripts\python.exe demo.py data/samples/climbing-example.mp4 --roi-right 0.8 --output outputs/demo
```

网页输出带描边的 MP4、线路图 PNG、接触事件 JSON 和岩点 JSON。命令行原型另输出 `trajectory.mp4`、`route_map.png`、`landmarks.json`。本地已放入样例视频和模型；二者被 `.gitignore` 排除。其他机器可从[样例原始地址](https://github.com/tommyjtl/climbing-analysis-toolbox/blob/main/examples/videos/body-trajectory-input.mp4)下载视频。样例仅约 3.3 秒，用于跑通流程；更长视频请上传自己的固定机位视频。

The Way Up 是接触识别的评测集，不用于动作分类。它提供人工确认的肢体、岩点和接触时间，可用下面的命令把 App 输出与标准答案比较；报告包含 temporal IoU 0、0.3、0.5 下的 Precision、Recall、F1 和匹配事件的平均边界误差：

```powershell
.venv\Scripts\python.exe evaluate_contacts.py ground_truth.json contacts.json --fps 25
```

在完整的 The Way Up（22 次尝试）上批量评测 App 流程，含接触、岩点使用、Move 切分、效率指标一致性和参数消融：

```powershell
.venv\Scripts\python.exe scripts/eval_way_up.py --ablation
```

指标定义、实验设置和当前结果见[评估方案](docs/evaluation-plan.md)。

新增测试素材的列表、来源与适用场景见[数据源记录](docs/data-sources.md)，完整元数据在 [manifest.json](data/samples/manifest.json)。在另一台机器获取同样素材：

```powershell
.venv\Scripts\python.exe scripts/fetch_test_videos.py
```

## 项目资料

- [技术路线](docs/technical-route.md)：范围、架构、数据、验证标准与实施顺序。
- [动作词典 v0.1](docs/move-dictionary-v0.1.md)：事件定义、动作标签和标注规则。
- [数据源记录](docs/data-sources.md)：可下载的数据集、样例和适用范围。
- [评估方案](docs/evaluation-plan.md)：基于 The Way Up 的论文评估指标、复现命令与结果。

第一版产品仍计划支持可人工修改的触点时间线、move 序列和同线路对比。效率指标只表示可观测的动作特征，不推断真实能量消耗。
