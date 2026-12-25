# K230D BOX Tomato Leaf Health Recognition

> English | [简体中文](README.zh-CN.md)

The system measures the central 368 × 368 region of a 640 × 480 frame. For a valid frame it shows healthy or non-healthy, the non-healthy score, greenness and the number of visible projected pixels. When the frame is empty, clipped at the edge, has a failed background or a large reflective area, it asks for a new shot. When the model is missing or inference fails, it still shows the colour readings of the valid frame. The wilt and pest interfaces return `None`, meaning not detected yet.

## Reproducing on a PC

Install `requirements.txt` in a Python environment. Download `data.zip`, `splits/color_train.txt`, `splits/color_test.txt` and `leaf_grouping/leaf-map.json` from PlantVillage and place them under `data/plantvillage/` by file name. `pc.prepare` extracts only the colour tomato images and keeps the atomic class names, the leaf grouping and the official test split. The original images and their licence come from [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage/tree/main).

```powershell
python -m pc.prepare
python -m pc.train
python -m pc.evaluate public data/tomato/manifest.csv
```

Training uses the torchvision ImageNet weights by default. If `mobilenet_v2-7ebf99e0.pth` has already been downloaded, add `--weights` with the local path to the training command. The script draws a validation group from the training part and excludes training samples that match the official test-set audit. It freezes the MobileNetV2 backbone and trains the classification head for 5 epochs with batch size 16 and learning rate 0.0003. Each epoch samples both classes in a balanced way and covers the nine non-healthy atomic classes. The cached training features come from one reproducible colour and geometry perturbation per training image. The weights and threshold with the highest validation macro-average F1 are selected, and the independent test set is then evaluated.

The input of `artifacts/tomato.onnx` is 1 × 3 × 224 × 224 RGB float32 with values 0–255. ImageNet normalisation is built in. `tomato.pt` holds the trained weights, and `model.json` records the threshold, the model version and the ONNX comparison error.

## Compiling and deploying

Pick the `nncase` and `nncase-kpu` versions that match the board firmware. Windows needs the vendor's KPU wheel and the .NET 7 runtime. The compile script checks that the two package versions match, calibrates with 64 balanced training samples and produces `deploy/tomato/tomato.kmodel`. The deployed model takes RGB NCHW uint8, and the classification program applies a single Softmax over the two logits. See the [CanMV model conversion guide](https://www.kendryte.com/k230_canmv/zh/main/ai_dev_doc.html) and the [nncase releases](https://github.com/kendryte/nncase/releases).

```powershell
python -m pc.compile_kmodel --nncase-version <version matching the firmware>
```

Copy `deploy/tomato/` to `/sdcard/tomato/` on the board, then open and run `/sdcard/tomato/tomato_manual.py` through the CanMV IDE. The install location and the manual start steps are in [the install note](deploy/安装与手动启动.md). The initial LAB thresholds are in `board/settings.py`. Calibrate them with an empty background, a green leaf and a yellow-brown leaf on a matte blue background, at a fixed distance and under diffuse light. The board-side LAB lookup and OpenCV's LAB approximation on the PC differ slightly at the boundaries. Displayed values are in projected pixels.

For traceability to real leaves, write the leaf number on the first line of `/sdcard/tomato/sample.txt`. Every 10 seconds the program correlates `measurements.csv` and `predictions.csv` by session and sampling second. `timing.csv` records, for the first 30 successfully classified frames of each session, the time from capture to the display call, written in sampling batches. All three logs are in `/sdcard/tomato/logs/`.

The device has been restored to the factory boot script it had before deployment. The board files and logs from before the rollback were backed up to `results/board-backup-before-rollback-20261221-145004/`. The offline stability revision package is `artifacts/K230D-tomato-SD-manual-r2.zip`; the evidence and the items still to be verified are in the [freeze investigation report](results/卡死排查报告.md).

## Acceptance and field comparison

Put the full 640 × 480 original images and the manifest in the same directory. Use the fields of `field_manifest.csv`. `split` is `calibration` or `test`, `lighting` is `standard` or `dark`, and the manual appearance label is `0` for healthy or `1` for non-healthy. `leaf_mask` and `green_mask` are optional and take 640 × 480 black-and-white annotation files. The calibration set needs independent leaves of both classes. For the test set, 10 leaves per class from at least 3 plants are recommended, with one shot per leaf under each of the two lighting conditions.

```powershell
python -m pc.evaluate field <field manifest.csv>
python -m pc.plot_logs <exported log directory>
```

The comparison experiment reports standard light as the main result and lists the darker light separately. Both paths compute the confusion matrix on the same set of valid photos, and additionally report the invalid photos and how many non-healthy ones they contain. Run 3 cold starts on independent power and 30 minutes of continuous running, then save the LCD video, the CSVs and the timing summary.
