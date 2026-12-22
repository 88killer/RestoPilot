# RestoPilot

**面向复杂退化图像的区域自适应修复智能体**

RestoPilot 研究如何对图像中的不同退化区域自主选择修复工具，并结合修复反馈决定是否保留结果或继续处理。项目借鉴了 [AgenticIR](https://github.com/Kaiwen-Zhu/AgenticIR) 将感知、工具调度、执行和反馈组织为修复流程的思路，在此基础上关注区域定位与局部工具调度。

> 当前仓库是研究原型。Windows 启动流程已完成静态检查，尚未经过 Windows GPU 实机端到端验证。

## 冻结版 386339888

使用冻结的 51 维排序器，耗时代价倍率固定为 **λc = 0.5**，每张图最多调用修复工具两次。每次工具调用均计入预算，反馈拒绝时回滚图像。第二步重新定位，并仅用刷新后的复合区标记计算排序分数。反馈验收继续使用首步的标记和原有规则。冻结配置与依赖权重的校验值见 [版本清单](frozen/manifest.json)。

### 开发集结果

以下为 Kaggle 双 T4 上的预算 2 闭环结果。PSNR 和退化图调用数统计 180 例退化图，干净图单独统计 30 例。

| 方法 | 整图 PSNR | 退化图调用 | 干净图调用 / 改动 |
| --- | ---: | ---: | ---: |
| **冻结版 386339888** | **33.5406 dB** | **239** | **1 次 / 0 张** |
| 原 51 维版 385975157，λc = 0.5 | 33.5207 dB | 241 | 1 次 / 0 张 |
| 冻结面积加权 | 33.5052 dB | 280 | 7 次 / 3 张 |

相对原 51 维版，逐图平均提高 0.0200 dB，按来源图配对重采样的 95% 区间为 [−0.0025, +0.0630] dB。30 例全图退化对照中，无掩码执行沿用原工具顺序与 34 次调用，平均 PSNR 低 0.0555 dB。本版沿用区域掩码。

### 运行冻结版

使用 Python 3.11、NVIDIA GPU、CUDA 版 PyTorch 2.7.1 和 Git LFS。以下命令从退化图片直接推理，输入只需提供待修复图。开发集验证使用 512×512 图像。

```bash
git lfs install
git clone --branch release/frozen-386339888 https://github.com/88killer/RestoPilot.git
cd RestoPilot
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python infer_frozen.py degraded.png output_frozen
```

输出目录应为新目录。`restored.png` 保存修复图，`trace.json` 记录区域、工具、接受或回滚、停止原因、调用数和耗时。运行入口会校验冻结权重和配置。若权重文件仍是 LFS 指针，可先运行 `git lfs pull`。

新版的预算 2 路径已在 Kaggle Linux 双 T4 上验证。Windows 下使用相同入口需要实机验证。下文的 `开始运行.bat` 对应早期合成退化评估流程。

## 修复效果

[![RestoPilot 三组修复对照，附方法、整图 PSNR 和同位置局部放大](docs/media/restoration/comparison-overview.png)](docs/media/restoration/comparison-overview.png)

C013 取自冻结版之后的跨区调度实验（Kaggle `383717390`，预算 2）。面积加权把第二次调用用在键盘去模糊上，这一例的 PSNR 从直接跨区打分的 27.27 dB 提升至 32.74 dB，与原面积顺序持平。图中另外两组 0813 展示早期局部修复相对全图固定基线的效果。

### 更多修复样例

以下是早期实验的典型案例，分数为整图 PSNR。0814 右栏使用区域固定规则，其余两例右栏为学习式区域修复。

| 场景 | 退化输入 | 全图固定基线 | 区域修复 |
| --- | --- | --- | --- |
| **0813 · 三区域退化**<br>看左侧灰衣附近的彩色噪点 | ![0813 退化输入](docs/media/restoration/0813-three-regions-input.webp)<br>29.07 dB | ![0813 全图固定基线](docs/media/restoration/0813-three-regions-whole-fixed.webp)<br>29.93 dB | ![0813 学习式区域修复](docs/media/restoration/0813-three-regions-regional.webp)<br>**31.30 dB** |
| **0814 · 大部分区域清晰**<br>看建筑中央模糊区的窗灯 | ![0814 退化输入](docs/media/restoration/0814-local-blur-input.webp)<br>26.70 dB | ![0814 全图固定基线](docs/media/restoration/0814-local-blur-whole-fixed.webp)<br>26.70 dB | ![0814 区域固定规则](docs/media/restoration/0814-local-blur-regional.webp)<br>**28.88 dB** |
| **0815 · 全图退化**<br>比较菌盖表面的纹理 | ![0815 退化输入](docs/media/restoration/0815-global-input.webp)<br>27.39 dB | ![0815 全图固定基线](docs/media/restoration/0815-global-whole-fixed.webp)<br>27.57 dB | ![0815 学习式区域修复](docs/media/restoration/0815-global-regional.webp)<br>**28.58 dB** |

## 早期合成退化评估流程

1. **生成测试样本**：从清晰原图合成噪声、运动模糊、JPEG 压缩及其组合，同时保存区域标注。
2. **定位退化**：使用 U-Net 预测退化位置与类型，构建待修复区域。
3. **选择工具**：MLP 排序器根据区域状态、历史操作及预算，对候选修复工具打分。
4. **执行与反馈**：对选定区域调用修复模型，通过画质与区域保护等反馈规则决定是否保留结果，再根据状态决定下一步操作。
5. **记录结果**：保存 PSNR、SSIM、LPIPS、耗时、调用次数和逐步反馈等记录。

排序器使用离线采集的候选路径及收益标签训练；当前推理过程不会自动更新排序器参数。早期批量入口面向**合成退化数据评估**，需要清晰参考图来生成输入和计算参考指标。

## 环境要求

- Windows 10/11，64 位，NVIDIA GPU 与兼容 CUDA 的驱动；建议至少 8 GB 显存，实际可用性以设备为准。
- 64 位 Python 3.11 和 Python Launcher。
- 启动脚本安装 PyTorch **2.7.1**、torchvision **0.22.1** 的 **CUDA 12.8** 构建，以及 `requirements.txt` 中的依赖。
- 首次安装依赖需要联网，并为权重、运行环境、生成数据和中间结果预留磁盘空间。

Windows 版及具体依赖组合仍需在目标机器上验证。完整步骤见 [Windows 详细操作指南](Windows详细操作指南.md)。

## 早期 Windows 评估入口

仓库中的模型权重使用 Git LFS。先安装 [Git LFS](https://git-lfs.com/)，再在终端执行：

```bash
git lfs install
git clone https://github.com/88killer/RestoPilot.git
cd RestoPilot
```

1. 自行下载并解压清晰原始图像。可以参考 [CLIC 数据页面](https://archive.compression.cc/2021/tasks/index.html)或 [DIV2K 数据页面](https://data.vision.ee.ethz.ch/cvl/DIV2K/)。
2. 在仓库根目录**新建** `原图` 文件夹，将要处理的图片放入其中。支持 PNG、JPG、JPEG、BMP、WEBP，宽高均需至少 512 像素；程序会递归处理该目录下的所有支持格式图片。
3. 在 Windows 上双击 `开始运行.bat`。首次运行会创建 `.venv` 并安装依赖，然后生成测试样本并运行修复。
4. 逐例指标和反馈保存在 `输出结果/ablation_cases.jsonl`，修复过程图片及日志位于 `输出结果/过程记录/`。

程序会从每张原图中心裁切 512×512，并生成两种双重退化、三重复合退化、多区域退化、单一退化和干净图六种情况。首次验证建议先使用少量图片，确认环境和输出后再运行完整数据。

重新运行前，请按[详细指南](Windows详细操作指南.md)备份或移走原来的生成数据和输出；当前流程不提供自动断点续跑。

## 目录结构

```text
RestoPilot/
├── infer_frozen.py               冻结版预算 2 单图入口
├── frozen/                       51 维权重与版本清单
├── 开始运行.bat                  早期 Windows 评估入口
├── Windows详细操作指南.md        数据、环境和运行说明
├── generate_data.py              合成退化数据
├── prepare_manifest.py           检查并整理样本清单
├── run_best.py                   当前残余容忍方案入口
├── config.json                   定位器及运行参数
├── feedback.json                 反馈规则配置
├── cloud_tools.json              修复工具调用配置模板
├── calibrated_ranker.npz         校准后的排序器权重
├── calibrated_training.json      排序器训练记录与权重校验
├── requirements.txt              Python 依赖
└── AgenticIR/
    ├── region_ir/                 定位、调度、反馈与评价代码
    ├── runs/                      seed 43 定位器与校准文件
    └── work/                      修复模型代码、权重和缓存
```

`AgenticIR/` 沿用了原工程目录名；当前 RestoPilot 入口使用的是区域修复流程，不是直接运行原始 AgenticIR 的完整大语言模型工作流。

## 致谢与参考

本项目受以下研究和开源实现启发，或在运行流程中使用其模型代码、权重或评价工具：

- [AgenticIR](https://github.com/Kaiwen-Zhu/AgenticIR) · [论文](https://arxiv.org/abs/2410.17809)
- [Restormer](https://github.com/swz30/Restormer)
- [SwinIR](https://github.com/JingyunLiang/SwinIR)
- [FBCNN](https://github.com/jiaxi-jiang/FBCNN)
- [IQA-PyTorch / pyiqa](https://github.com/chaofengc/IQA-PyTorch) 和 [LPIPS](https://github.com/richzhang/PerceptualSimilarity)

第三方代码、模型权重及数据集分别受其原始许可约束；使用或再分发前请查阅相应项目的许可条款。
