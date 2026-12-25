---
license: other
pipeline_tag: image-segmentation
library_name: segmentation-models-pytorch
tags:
- pytorch
- safetensors
- medical imaging
- skin lesion segmentation
- isic2017
---
# U-Net++ EfficientNet-B3 for Skin Lesion Segmentation / 皮肤病灶分割

[![GitHub CI](https://github.com/dongtingshuo/medical-image-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/dongtingshuo/medical-image-segmentation/actions/workflows/ci.yml) [![Documentation validation](https://github.com/dongtingshuo/medical-image-segmentation/actions/workflows/docs.yml/badge.svg)](https://github.com/dongtingshuo/medical-image-segmentation/actions/workflows/docs.yml)

Inference-only model for pixel-level binary skin lesion segmentation adapted from [Medical Image Segmentation](https://github.com/dongtingshuo/medical-image-segmentation). The default model remains the verified v1.0.0 artifact, with later experimental checkpoints not replacing it. / 默认推理模型为 v1.0.0 版本，后续实验未替换该权重。

| Metric / 指标 (150-image validation split) | Value |
|---|---:|
| Dice | 0.872120 |
| IoU | 0.792033 |
| Precision | 0.905242 |
| Recall | 0.881161 |
| Validation loss | 0.153719 |
| Recommended threshold | 0.35 |

These are selected validation-split metrics, not clinical validation or independent-test results. Original architecture is U-Net++ with EfficientNet-B3 encoder initialized from ImageNet. / 指标来自单一 150 张验证集，不代表临床或独立测试成绩。

## Inference / 推理
The reviewed `model.safetensors` export contains inference tensors, not optimizer state. The source checkpoint is the [v1.0.0 GitHub release](https://github.com/dongtingshuo/medical-image-segmentation/releases/tag/v1.0.0); use the documented architecture, input size 384 and threshold 0.35. Consult the [source model card](https://github.com/dongtingshuo/medical-image-segmentation/blob/main/MODEL_CARD.md) and `model_manifest.yaml`. / 使用源仓库记录的架构及预处理配置，不包含续训状态。

## Limitations and licensing / 局限与许可
This model is for engineering research and mask visualization only; do not use it for clinical diagnosis, treatment recommendations or medical decisions. The code is MIT; encoder weights and source data have their own terms. See `CODE_LICENSE.txt`, `model_manifest.yaml` and the source data documentation. The ISIC 2017 task data is released under CC0; separate upstream ImageNet weight-specific redistribution terms remain unconfirmed, and the metadata does not assert that model weights have a blanket MIT license. / 仅用于科研与工程验证；禁止用于临床诊断、治疗建议或医疗决策。模型、代码和数据许可范围应分别核对。
