# 软件实践 5_2：TensorFlow 石头剪刀布手势模型生成

本项目完成实验 5_2 的 TensorFlow 模型生成要求：下载石头剪刀布图片数据集，使用 TensorFlow/Keras 完成图片预处理、模型训练和性能验证，并绘制图形验证模型性能。

## 环境隔离

项目使用当前目录下的 `.venv` 虚拟环境，依赖只安装在本项目中，不影响本机 Python 或其他项目。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 运行训练

```bash
source .venv/bin/activate
python src/train_rps.py --epochs 10
```

脚本会自动下载实验指定的数据集：

- 训练集：`rps.zip`
- 测试集：`rps-test-set.zip`

程序将完成以下实验步骤：

- 下载并解压训练集和测试集
- 打印并绘制数据集样本图片
- 对图片进行归一化和数据增强预处理
- 使用 Keras `Sequential` 定义卷积神经网络
- 使用 `compile` 设置优化器、损失函数和准确率指标
- 使用 `fit` 训练模型
- 使用测试集验证模型性能
- 绘制模型准确率和损失变化曲线

## 本次已生成结果

已在 `.venv` 虚拟环境中完成 10 个 epoch 的模型训练。

数据集信息：

- 训练集：2520 张图片
- 测试集：372 张图片
- 类别：`paper`、`rock`、`scissors`
- 图片输入尺寸：`150 × 150`
- 最终测试集准确率：`1.0000`
- 最终测试损失：`0.0316`

生成文件：

- `models/rps_classifier.keras`：训练生成的模型
- `outputs/dataset_samples.png`：数据集样本图片
- `outputs/training_curves.png`：模型准确率和损失曲线
- `outputs/experiment_results.json`：训练与测试结果

## 运行图片

![](./image.png)

