# 数据源记录

## 固定机位正式测试素材（2026-10-06 核查）

当前 App 默认列表只显示 [`fixed_manifest.json`](../data/samples/fixed_manifest.json) 中实际已下载的视频。过去下载的竞赛片段存在跟拍或变焦，保留作镜头运动压力测试，但已从默认列表移除。

已下载 [`warp-fixed-input.mp4`](../data/samples/warp-fixed-input.mp4)，来自 [climbing-analysis-toolbox 的 fixed camera 示例](https://github.com/tommyjtl/climbing-analysis-toolbox/blob/main/examples/videos/warp-fixed-input.mp4)。它长 15.08 秒、1080×1440、25 fps。用 SIFT 背景特征和 RANSAC 仿射变换比较首帧与中帧、末帧，背景平移分别约为 (-0.17, -0.22) 和 (-0.16, -0.24) 像素；岩墙在整个片段中基本静止。SHA-256 及来源见 manifest。该视频**没有岩点/接触真值**，只能做功能演示。开源仓库采用 MIT 许可，但视频单独的再分发权利尚未核实。

正式评测首选 [The Way Up v1.0.0](https://zenodo.org/records/15196867)：CVPR 2025 Workshop 论文使用的公开基准，22 段视频、10 名攀岩者、两条同一室内岩墙上的线路，提供岩点位置、四肢使用时段、顺序和遮挡标注。官方记录注明经过视频稳像；论文描述使用 camera lock 固定透视。它适合评测接触识别，但只有两条垂直墙线路，不能代表全部抱石动作类型。官方 `dataset.zip` 大小为 20,889,661,515 字节，MD5 为 `a46cbca826a7f28ab591a4900ce5a1c9`。在可访问 Zenodo 的网络中运行 `python scripts/download_way_up.py`，脚本支持断点续传并在下载后核对大小和 MD5，保存到 `data/datasets/the_way_up/dataset.zip`。官方页面未显示明确的许可名称，对外发布原视频前需核对使用条款。

**2026-10-27 更新：** 数据包已手动下载到 `data/dataset.zip`（大小与官方记录一致）。评测只需 720×1280 / 25 fps 版本，已解压其中 44 个小视频与全部标注到 `data/datasets/the_way_up/`（4K 的 `*_large.mp4` 未解压）。实际内容：10 名参与者（p2 爬了两次，记为 p2a、p2b）× green / orange 两条线路，共 22 次尝试；每次尝试有 `*_holdUsage.csv`（肢体、岩点编号、起止帧、遮挡帧段）、`*_routeAnnotation.json`（岩点框与是否脚点）、`*_bolt_holes.json`（墙面单应矩阵，单位 cm）；另有 `participant_form_data.csv`（年龄、身高、攀龄、对线路的熟悉程度）。标注中 939 条接触里有 31 条是墙面摩擦（`w`），1 条写作 `lf (wrong hold)`，评测时都不计分。注意该数据是**自动保护器上的顶绳攀爬**，不是抱石。评测方法与结果见[评估方案](evaluation-plan.md)。

核查日期：2026-10-06。

| 来源 | 实际可用性 | 当前用途 |
| --- | --- | --- |
| [The Way Up v1.0.0，Zenodo DOI 10.5281/zenodo.15196867](https://zenodo.org/records/15196867) | 官方公开记录；22 段视频，含岩点位置、使用顺序、接触时间及遮挡信息；`dataset.zip` 约 20.9 GB。记录页的许可字段未显示具体许可，正式复用前须核实。 | 后续触点检测的基准；已备可续传下载脚本，当前网络阻断 Zenodo。 |
| [Climbing Analysis Toolbox 样例视频](https://github.com/tommyjtl/climbing-analysis-toolbox/blob/main/examples/videos/body-trajectory-input.mp4) | 仓库为 MIT 许可；单个样例约 6.4 MB、3.3 秒，固定画面。已下载到 `data/samples/climbing-example.mp4`。 | 验证端到端姿态追踪和可视化；长度太短，不用于性能评测。 |
| [CIMI4D](https://arxiv.org/abs/2303.17948) | 论文报告约 18 万帧多模态数据；访问与体量不适合本次轻量 demo。 | 后续姿态/接触研究参考。 |

## 已下载的补充测试视频

以下原片来自 Wikimedia Commons，已核对许可和 SHA-1，保留在 `data/samples/originals/`。可直接上传的 MP4 放在 `data/samples/`；转换时移除了音轨，宽度最大 960 px。具体元数据和原片校验值见 [manifest.json](../data/samples/manifest.json)。这批视频没有接触真值标注，适合功能和鲁棒性检查，不能用于计算接触检测准确率。

| 本地 MP4 | 时长 | 作者 / 许可 | 适合检查 |
| --- | ---: | --- | --- |
| [competition_alex.mp4](../data/samples/competition_alex.mp4) | 19 秒 | [Voltmetro，CC0](https://commons.wikimedia.org/wiki/File:2020-11-28_-_IFSC_Euros_-_Combined_M-B_-_Alex_Khazanov_-_Video_3.webm) | 单人、清楚的大岩点和动态动作；优先测试描边 |
| [competition_anna.mp4](../data/samples/competition_anna.mp4) | 25 秒 | [Shev123，CC0](https://commons.wikimedia.org/wiki/File:Anna_Stohr_JMM_2013_Annecy_Bloc.webm) | 大幅张开、身体遮挡和岩点接触 |
| [competition_klemen.mp4](../data/samples/competition_klemen.mp4) | 35 秒 | [Shev123，CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:Klemen_Becan_finale_bloc_hommes_JMM_2013.webm) | 原片从第 42 秒起裁切；镜头变焦/移动的压力测试 |
| [competition_mina.mp4](../data/samples/competition_mina.mp4) | 44 秒 | [Shev123，CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:Mina_Markovic_finale_bloc_JMM_2013.webm) | 斜壁、遮挡和可能的镜头移动 |
| [indoor_v3_lowres.mp4](../data/samples/indoor_v3_lowres.mp4) | 46 秒 | [Cryptic C62，CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:Indoor_Bouldering_V3_Rock_Spot.webm) | 固定机位但仅 204×360，低分辨率压力测试 |

当前 App 假设镜头固定。对移动镜头的竞赛片段，用户手动圈出的岩点不会随镜头运动，这是已知限制。公开素材的转换版本若要对外再发布，须遵守各自页面的署名及相同方式共享要求。

当前 demo 使用 Google [Pose Landmarker Full 官方模型](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/index)的 33 个身体关键点。模型文件约 9.4 MB，已下载到 `models/pose_landmarker_full.task`。模型、公开样例及生成结果均保留在本地，不纳入代码仓库。

后续数据策略：先用 The Way Up 验证“已知岩点位置时的接触时段”；再自采固定机位抱石视频，覆盖斜壁、遮挡和不同拍摄角度。The Way Up 只覆盖两条竖直墙路线，不能代表全部抱石场景。
