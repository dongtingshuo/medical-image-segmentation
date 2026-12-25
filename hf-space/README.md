---
title: Skin Lesion Segmentation Studio
short_description: U-Net++ mask and overlay | Research demo only
sdk: gradio
sdk_version: "5.49.1"
app_file: app.py
license: mit
---
# Skin Lesion Segmentation Studio / 皮肤病灶分割研究演示

[![GitHub CI](https://github.com/dongtingshuo/medical-image-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/dongtingshuo/medical-image-segmentation/actions/workflows/ci.yml) [![Documentation validation](https://github.com/dongtingshuo/medical-image-segmentation/actions/workflows/docs.yml/badge.svg)](https://github.com/dongtingshuo/medical-image-segmentation/actions/workflows/docs.yml)

A synthetic-image mask and overlay demo of the reviewed U-Net++ EfficientNet-B3 v1.0.0 checkpoint. Validation Dice: 0.872120; IoU: 0.792033. Scores are from 150 validation images, not clinical results. / 采用合成图片演示掩膜和叠加显示；分数为验证集结果，不代表临床表现。

The app is intended for engineering research only and must not be used for diagnosis, treatment recommendations or medical decisions. Do not upload patient data. / 仅用于算法研究及工程验证，请勿上传患者数据或用于临床决策。

[Source code and experiment documentation](https://github.com/dongtingshuo/medical-image-segmentation). Deployment requires the reviewed app package, inference weights and successful runtime verification; this card alone does not establish that the app is online.
