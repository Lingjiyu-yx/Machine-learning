# 第 3 讲　哪些手写数字容易认错？

[Digit Recognizer 数据](https://www.kaggle.com/competitions/digit-recognizer/data) · [随机森林脚本](../digit-recognizer/train.py) · [离线练习](../learn/11-images.ipynb)

将比赛的 train.csv 和 test.csv 放进 kaggle/digit-recognizer，在该目录运行 `python train.py`。程序以 20% 的训练样本做分层验证，打印准确率和混淆矩阵，再用完整训练集拟合并写入 submission.csv。

## 从一行数据恢复图像

比赛中每个样本有 784 个灰度值。按行还原成 28 × 28 的网格后，像素编号 56 位于第三行第一列。离线练习用的是另一套 8 × 8 数字图像，两套数据不能混用。

```python
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("train.csv", nrows=6)
fig, axes = plt.subplots(2, 3, figsize=(6, 4))
for i, ax in enumerate(axes.flat):
    image = data.drop(columns="label").iloc[i].to_numpy().reshape(28, 28)
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(str(data.label.iloc[i]))
    ax.axis("off")
plt.show()
```

## 读懂混淆矩阵

下面只看数字 3 和 8，数值为课堂示例。每一行表示真实数字，每一列表示预测数字。

| 真实值 | 预测为 3 | 预测为 8 |
| --- | ---: | ---: |
| 3 | 84 | 16 |
| 8 | 4 | 96 |

共猜对 180 个，准确率为 90%。但真实的 3 有 16% 被误判为 8，真实的 8 只有 4% 被误判为 3。只报告整体准确率就看不到这种差异。

## 实验

在 train.py 计算 pred 后、重新拟合前加入以下代码，找出最多的单向误判。把对应的图像画出来，再检查它们是否存在笔画粘连或偏移。

```python
cm = confusion_matrix(y_valid, pred, labels=range(10))
np.fill_diagonal(cm, 0)
a, b = np.unravel_index(cm.argmax(), cm.shape)
wrong = X_valid[(y_valid.to_numpy() == a) & (pred == b)]
print(a, b, len(wrong))
```

**思考题**　误判总数最多的类别一定最难吗？

<details><summary>参考答案</summary>

不一定。样本多的类别也可能产生更多错误。先将原始矩阵的每一行除以该行样本数，再比较对角线上的召回率。归一化之前要保留对角线。

</details>

提交前确认 ImageId 从 1 开始连续递增，Label 是 0 到 9 的整数。
