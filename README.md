# TensorFlow 石头剪刀布手势模型生成

本项目逐项完成《实验 5_2 TensorFlow 石头剪刀布手势模型生成》的要求：

1. 从实验指定地址下载训练集 `rps.zip` 和测试集 `rps-test-set.zip`。
2. 验证数据集并生成 `outputs/dataset_samples.png`，打印三个类别的样本图片。
3. 使用 `ImageDataGenerator` 完成缩放、旋转、平移、剪切、缩放和水平翻转等预处理。
4. 使用 Keras `Sequential` 定义卷积神经网络。
5. 使用 `compile` 指定 RMSprop 优化器、交叉熵损失函数和 accuracy 指标。
6. 使用 `fit` 训练模型，并在指定测试集上验证。
7. 绘制准确率/损失曲线、混淆矩阵及测试集预测图片。
8. 保存 Keras 与 TensorFlow Lite 模型。

## 项目结构

```text
软件实践5_2/
├── .venv/                       # 独立 Python 虚拟环境
├── data/
│   ├── archives/                # PDF 指定的两个压缩包
│   ├── rps/                     # 训练集
│   └── rps-test-set/            # 测试集
├── models/
│   ├── labels.txt
│   ├── rps_classifier.keras
│   └── rps_classifier.tflite
├── outputs/
│   ├── dataset_samples.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── prediction_samples.png
│   ├── model_summary.txt
│   └── experiment_results.json
├── src/train_rps.py
├── requirements.txt
└── run.sh
```

## 运行

```bash
cd /Volumes/nair/App/Py/软件实践5_2
source .venv/bin/activate
./run.sh --epochs 10
```

环境快速检查：

```bash
./run.sh --quick
```

重复运行时会复用已经下载和解压的数据集。

## 本次实际运行结果
![](./image.png)

详细训练历史和混淆矩阵原始数据见
`outputs/experiment_results.json`。
