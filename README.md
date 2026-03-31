# Multi-Dataset Digit Recognition Benchmark

一个用于比较轻量特征方法与轻量 CNN 的数字识别实验项目。

当前项目提供两类模型：

- `HOG + BP`：先提取 HOG 特征，再用轻量 MLP 分类
- `MobileNetV3`：使用轻量级卷积网络作为对比基线

当前脚本支持以下数据集：

- `SVHN`
- `MNIST`
- `FashionMNIST`
- `USPS`

这样可以覆盖两类实验场景：

- 简单灰度图像分类
- 真实街景数字识别

## 项目结构

```text
.
├── data/               # 数据缓存目录（原始数据默认不上传）
├── requirements.txt    # Python 依赖
├── README.md           # 项目说明
└── 算法.py              # 主实验脚本
```

## 环境依赖

建议使用 Python 3.9 及以上版本。

安装依赖：

```bash
pip install -r requirements.txt
```

## 运行方式

默认运行：

```bash
python3 算法.py
```

默认会执行：

- `SVHN`
- `MNIST`
- `FashionMNIST`

指定数据集运行：

```bash
python3 算法.py --datasets SVHN MNIST USPS --epochs 5
```

快速烟雾测试：

```bash
python3 算法.py --datasets SVHN --epochs 1 --max-train-samples 512 --max-test-samples 128 --timing-samples 16 --num-workers 0
```

## 脚本能力

主脚本包含以下能力：

- 自动下载和加载支持的数据集
- 统一处理灰度图和 RGB 图像
- 将不同尺寸图像统一缩放到 `32x32`
- 自动训练 `HOG + BP` 与 `MobileNetV3`
- 输出每个数据集上的准确率、参数量和单张推理时间
- 最终打印汇总表，便于写实验结果

## 实验输出说明

每个数据集都会输出两份评估结果：

- `Test Accuracy`
- `Parameters`
- `Inference`

最后还会打印一张汇总表，便于比较：

- 在简单灰度数据集上的表现
- 在真实街景数据集上的表现
- 方法的轻量化程度与泛化能力

## 数据说明

仓库中的 `data/` 目录仅作为本地缓存目录使用。

由于原始数据文件体积较大，默认不纳入 Git 版本管理。运行脚本时，`torchvision` 会自动下载所需数据集到本地 `data/` 目录。

如果你已经手动放入了数据文件，脚本也会优先复用本地缓存。

## 后续可扩展方向

- 增加更多数据集对比
- 保存训练日志和实验结果到文件
- 增加混淆矩阵与可视化分析
- 增加命令行参数用于单独运行某个模型
- 增加预训练权重或模型导出功能

