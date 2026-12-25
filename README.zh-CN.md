# K230D BOX 番茄叶片健康识别

> [English](README.md) | 简体中文

系统在 640 × 480 画面中测量中央 368 × 368 区域。合格画面显示健康或非健康、非健康分数、绿度和可见投影像素数。空框、裁边、背景失效及大面积反光时提示重新取景。模型缺失或推理失败时，仍显示合格画面的颜色读数。枯萎和虫害接口返回 `None`，表示尚未检测。

## 电脑端复现

在 Python 环境安装 `requirements.txt`。从 PlantVillage 下载 `data.zip`、`splits/color_train.txt`、`splits/color_test.txt` 和 `leaf_grouping/leaf-map.json`，按文件名放到 `data/plantvillage/`。`pc.prepare` 只解出彩色番茄图，保留原子类名称、叶片分组和官方测试划分。原始图像和许可来自 [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage/tree/main)。

```powershell
python -m pc.prepare
python -m pc.train
python -m pc.evaluate public data/tomato/manifest.csv
```

训练默认使用 torchvision 的 ImageNet 权重。若已下载 `mobilenet_v2-7ebf99e0.pth`，可在训练命令中添加 `--weights` 与本地路径。脚本在训练部分抽取验证组，排除与官方测试集审计匹配的训练样本。冻结 MobileNetV2 主干，以每批 16 张、学习率 0.0003 训练分类头 5 轮。每轮对两类平衡抽样，并覆盖九个非健康原子类。缓存的训练特征来自每张训练图片的一次可复现颜色和几何扰动。选择验证集宏平均 F1 最高的权重和阈值，再评估独立测试集。

`artifacts/tomato.onnx` 的输入是 1 × 3 × 224 × 224 的 RGB float32，取值 0–255。ImageNet 归一化已内置。`tomato.pt` 是训练权重，`model.json` 记录阈值、模型版本和 ONNX 对照误差。

## 编译和部署

按板端固件选择同版本的 `nncase` 与 `nncase-kpu`。Windows 需要厂商发布的 KPU wheel，以及 .NET 7 运行时。编译脚本核对两个包版本，用 64 张均衡训练样本校准并生成 `deploy/tomato/tomato.kmodel`。部署模型接受 RGB NCHW uint8，分类程序仅对两个 logits 做一次 Softmax。参考 [CanMV 模型转换指南](https://www.kendryte.com/k230_canmv/zh/main/ai_dev_doc.html) 和 [nncase 发布页](https://github.com/kendryte/nncase/releases)。

```powershell
python -m pc.compile_kmodel --nncase-version <固件匹配版本>
```

将 `deploy/tomato/` 放到板端 `/sdcard/tomato/`，通过 CanMV IDE 打开并运行 `/sdcard/tomato/tomato_manual.py`。安装位置和手动启动步骤见 [安装说明](deploy/安装与手动启动.md)。初始 LAB 阈值在 `board/settings.py`。请在哑光蓝底、固定距离和漫射光下，用空背景、绿叶和黄褐叶校准。板端 LAB 查表与电脑的 OpenCV LAB 近似会有边界差异。显示以投影像素为单位。

如需按实物追溯，在 `/sdcard/tomato/sample.txt` 首行填写叶片编号。程序每 10 秒按场次与采样秒数关联 `measurements.csv` 和 `predictions.csv`。`timing.csv` 记录每个场次前 30 个成功分类帧的采集至显示调用耗时，随采样批量写入。三类日志均在 `/sdcard/tomato/logs/`。

设备已恢复到部署前的原厂启动脚本。回滚前的板端文件和日志已备份到 `results/board-backup-before-rollback-20261221-145004/`。离线稳定性修订包位于 `artifacts/K230D-tomato-SD-manual-r2.zip`，证据和待验证项见 [卡死排查报告](results/卡死排查报告.md)。

## 验收和实拍对照

将完整 640 × 480 原图和清单放到同一目录。使用 `field_manifest.csv` 的字段。`split` 为 `calibration` 或 `test`，`lighting` 为 `standard` 或 `dark`，人工外观标签为 `0` 健康或 `1` 非健康。`leaf_mask` 和 `green_mask` 可选，填写 640 × 480 的黑白标注文件。校准集需要两类独立叶片。测试每类建议 10 片、来自至少 3 株，每片在两种光照各拍一张。

```powershell
python -m pc.evaluate field <实拍清单.csv>
python -m pc.plot_logs <导出的日志目录>
```

对照实验把标准光作为主结果，较暗光另列。两路都在相同合格照片上计算混淆矩阵，另报失效照片及其中的非健康数量。运行独立供电冷启动 3 次和连续运行 30 分钟，再保存 LCD 视频、CSV 和耗时汇总。
