# 第 8 讲　从反向传播到手写数字识别

[用 NumPy 验算梯度](../learn/16-backprop.ipynb) · [训练全连接网络](../learn/17-pytorch.ipynb) · [训练卷积网络](../learn/18-cnn.ipynb)

## 一个权重怎样影响损失？

先看单个二分类样本。设隐藏层输出为 $h=\max(0,wx)$，输出层得分为 $z=vh$，预测概率为 $p=\sigma(z)$。由[第 7 讲](07-math.md)可知，二元交叉熵对得分的导数为 $p-y$。沿计算路径向前一层求导，得到

$$\frac{\partial L}{\partial v}=(p-y)h,\qquad
\frac{\partial L}{\partial w}=(p-y)v\,\mathbf{1}_{wx>0}x.$$

取 $x=2,w=0.5,v=1,y=1$，得到 $h=1$，$p$ 约为 0.731。对 $v$ 和 $w$ 的梯度分别约为 −0.269 和 −0.538。学习率为 0.1 时，用同一次前向传播的结果同时更新参数，得到 $v$ 约为 1.027，$w$ 约为 0.554。

**练习**　将初始权重改为 −0.5，为什么这个样本不能推动隐藏层更新？

<details><summary>查看答案</summary>

此时输入乘权重为 −1，ReLU 输出为零，局部导数也为零。若用中心差分核对梯度，应避免让扰动跨过 ReLU 的折点。

</details>

## 从 8 × 8 迁移到 28 × 28

练习 18 使用 sklearn 自带的 8 × 8 图像，比赛脚本使用 Kaggle 的 28 × 28 图像。两者都用单通道输入。图像尺寸和像素范围决定了以下两处实现差别。

| 环节 | 离线练习 | 比赛脚本 |
| --- | --- | --- |
| 像素缩放 | 除以 16 | 除以 255 |
| 首次池化后 | 16 × 4 × 4 | 16 × 14 × 14 |
| 第二次池化后 | 无第二次池化 | 32 × 7 × 7 |
| 全连接层输入 | 256 | 1568 |

网络输出十个类别得分。训练时将得分直接交给 CrossEntropyLoss，预测时取最大得分的下标。若要查看概率，再对得分做 softmax。

## 动手比较

安装进阶依赖后，在 kaggle/digit-recognizer 目录放好比赛 CSV，依次执行以下命令。

```bash
python train.py
python cnn.py --epochs 3
```

[随机森林](../digit-recognizer/train.py)和 [CNN](../digit-recognizer/cnn.py)使用相同的分层留出规则。记录准确率、运行时间和训练轮数。两者分别生成 submission.csv 和 submission_cnn.csv。若多次用同一留出集选择轮数，请另留独立样本评估最终表现。
