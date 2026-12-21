# 推理权重

| 文件 | 用途 |
|---|---|
| primary-seg.pt | 室外全景主分割模型 |
| secondary-seg.pt、legacy-seg.pt | 兼顾版的两份辅助分割模型 |
| joint-cover-seg.pt | 细裂缝与井盖附近的辅助分割 |
| filament-v1/filament.pt、filament-v2/filament.pt | 局部细缝响应与分支补检 |
| guard/best.pt | 干扰物候选分类 |
| refinement/local.pt | 局部掩膜边界细化 |

[balanced.json](balanced.json) 配置默认 YOLO 分块融合。[checksums.json](checksums.json) 记录所有权重的 SHA-256。发布检查确认四份 YOLO 权重的参数张量和原有模型逐项一致。发布格式保留推理核心，适合初始化微调。训练数据与历史实验使用本地设施管理。

权重的许可及数据来源见 [项目 README](../README.md)。
