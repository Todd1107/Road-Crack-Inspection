# Road Crack Inspection · 路面裂缝检测工作台

面向室外道路正投影全景的裂缝检测及量测工具。在 Windows 工作台上选择可用路面，使用 YOLO11 分割模型做 CUDA 分块检测和回拼，再复核、量测及导出结果。本仓库包含推理源码、运行配置和八份配套权重。

## 安装与启动

使用 Python 3.11。建议先创建独立环境。下面的 CUDA 12.8 命令适用于支持该版本的 NVIDIA 驱动。其他显卡和驱动组合请选用 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 中匹配的命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
.\.venv\Scripts\python.exe workflow_gui.py
```

Windows 下也可以双击 `start_workflow.cmd`，它优先使用仓库内的 `.venv`。使用其他虚拟环境时，请从已激活的终端运行下文中的 `python` 命令，或用该环境的 Python 完整路径替换。

GPU 检测和微调使用 CUDA:0。已生成的掩膜可在没有 GPU 的环境中复核、量测和导出。

## 输入和操作

| 入口 | 所需文件与操作 |
|---|---|
| 路面全景 | 将每段室外全景放入 `panoramas/<session>/`，包含带透明覆盖的 BGRA `panorama.png` 和 `metadata.json`。在工作台选择会话并自动、矩形或多边形裁剪。 |
| 已裁剪全景 | 打开包含 `cropped_panorama.png` 和 `crop.json` 的目录。裁剪图保留原像素尺度，透明区域的颜色值为零。 |
| 原始道路录制 | 单独安装并标定 [Video-to-Panorama](https://github.com/Todd1107/Video-to-Panorama)。在启动工作台前设置 `ROAD_PANORAMA_PROJECT` 为该仓库的本地路径，工作台即可调用其转换入口并读取 `converted/`。 |

裁剪后选择兼顾版、分支补检 V3、V4 工程候选或 V4 精细筛选。精细筛选限制细化向外增长，对可信细线及短连通段作保护。它还会清理已验证为成组重复施工缝的窄边残留，保留细裂缝补检、盖旁候选和已保护的短连接。该处理只约束已验证接缝附近，移除证据单独存到 `precision_joint_fringe.png`。检测结果可补画、擦除、整段删除及复核，或导入自己已审的 0/255 二值掩膜。

报告使用已审范围和确认掩膜输出长度、中位宽、P90 宽、面积及几何分型。绘制道路中心线后可给出几何方向初判。两点标定用于根据现场实测定距换算局部尺度。结果包括 HTML、Excel、CSV、JSON 和原尺度掩膜。

## 命令行和合成样例

下列命令生成一个完全合成的裁剪图及参考掩膜，用于检查流程。合成线条的检测结果不能作为真实路段精度。

首次安装后也可一次跑完权重校验、V1 和 V4 精细筛选 CUDA 推理及报告检查。请选择一个新输出目录。

```powershell
.\.venv\Scripts\python.exe tools/smoke_test.py --output workflow_results/setup-check
```

```powershell
python tools/make_demo.py --output workflow_results/synthetic-demo
python -m tile_inference.detector --crop-dir workflow_results/synthetic-demo --output workflow_results/synthetic-detection --engineering-v4-precise
python -m distress_analysis.measure --crop-dir workflow_results/synthetic-demo --mask workflow_results/synthetic-demo/reference_mask.png --output workflow_results/synthetic-measurement
python -m distress_analysis.reporting --crop-dir workflow_results/synthetic-demo --measurement workflow_results/synthetic-measurement --output workflow_results/synthetic-report
```

对于包含多个已导出裁剪目录的父目录，可运行 `python -m tile_inference.batch --crop-root <父目录> --output <批次目录> --engineering-v4-precise`。同一输出目录再次运行会核对输入和筛选版本，复用已完成项目。更新筛选版本后请选择新的批次输出目录。各入口的参数见 `--help`。

## 权重与数据

- `models/` 包含四份 YOLO11 分割权重，以及两份细裂缝辅助网络、Guard 分类器和局部掩膜细化权重。用 [checksums.json](models/checksums.json) 校验 SHA-256。推理权重保留模型参数和必要配置，并清除了私有训练路径、数据集位置及优化器等元数据。
- 仓库内的合成样例由代码生成。真实道路录制、全景、实地标注、训练集和验收结果保存在发布仓库之外。
- 可用自己的单类室外分割数据运行 `python train_segmentation.py --data <dataset.yaml> --epochs 40`。该入口使用已发布模型作初始化。公开副本提供模型和推理实现，历史训练实验依赖本地素材。
- 适用于原尺度、带有效覆盖区的室外全景。缩小总览附带 detail atlas 时，应先准备原尺度分析图。裂缝几何分型与量测需检查弱纹理、断裂、接缝及尺度误差。

## 模型评估结果

下表比较各组推理方案在相同的 9 个历史测试参考区上的表现。参考区包含 4 个裂缝区和 5 个纯背景区。兼顾版、V1、V2、V3、V4 及 V4 精细筛选对应仓库中的推理路径。Guard 和原细化是单独评估过的中间方案。

| 方案 | 像素召回率 ↑ | 像素精确率 ↑ | 掩膜 IoU ↑ | 背景候选面积 ↓ | 背景告警 ↓ |
|---|---:|---:|---:|---:|---:|
| 兼顾版 | 92.31% | 47.41% | 26.22% | 6,633 px² | 2/5 |
| V1、V2 | 92.64% | 63.60% | 33.73% | 3,297 px² | 2/5 |
| V3 分支补检 | 93.49% | 64.69% | 35.74% | 3,297 px² | 2/5 |
| V3 + Guard | 93.49% | 92.54% | 48.50% | 98 px² | 1/5 |
| Guard + 原细化 | 91.82% | **94.27%** | **54.88%** | 98 px² | 1/5 |
| V4 工程候选 | **95.74%** | 92.19% | 50.20% | 137 px² | 1/5 |
| V4 精细筛选（切缝清理前） | **95.74%** | 93.07% | 50.67% | 47 px² | 1/5 |
| **V4 精细筛选（当前）** | **95.74%** | 93.55% | 50.91% | **0 px²** | **0/5** |

- 召回率和精确率采用原尺度 3 px 容差，IoU 按原掩膜计算。纯背景区有至少 16 个候选像素时计一次背景告警。V1 与 V2 在这 9 区的汇总指标相同。
- 另有 12 个验证参考区，其中 3 个裂缝区和 9 个纯背景区。V4 工程候选和当前精细筛选的召回均为 94.76%，背景候选从 11,473 降至 10,380 px²，告警均为 6/9。
- 原细化在历史测试区的边界重合度最高。当前精细筛选保留 V4 的召回，四条切割线检查带的背景候选由 V4 工程候选的 1,329 降至 812 px²。切割线检查带单独统计。
- 这些参考区来自既有开发全景，指标用于版本回归。表中的 0/5 只对应这 5 个历史纯背景区。新路段的准确率还需独立标注和验证。仓库公开汇总结果，保留原素材与逐区标注在本地。

## 参考资料

- 上游全景输入格式和标定工具。[Todd1107/Video-to-Panorama](https://github.com/Todd1107/Video-to-Panorama)
- 分割模型架构和推理框架。[Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [Ultralytics 8.3.163 源码发布](https://pypi.org/project/ultralytics/8.3.163/#files)
- 历史检测权重及实验所用的公开数据来源。[Crack-Seg](https://docs.ultralytics.com/datasets/segment/crack-seg/) · [CrackForest](https://github.com/cuilimeng/CrackForest-dataset) · [Crack500 / FPHBN](https://github.com/fyangneil/pavement-crack-detection)。数据本身随各自原发布者的条款获取。
- 裂缝骨架细化的算法出处。Zhang 与 Suen（1984），[*A Fast Parallel Algorithm for Thinning Digital Patterns*](https://doi.org/10.1145/357994.358023)。

## 许可证

含 Ultralytics YOLO 权重的整合发行遵循 [AGPL-3.0](LICENSE)。项目独立原创源代码另保留 [MIT 授权](LICENSE-MIT)。MIT 文件的授权范围为原创代码。Ultralytics 的第三方权重和框架适用其 [许可说明](https://www.ultralytics.com/license)，第三方数据集依原发布条款。
