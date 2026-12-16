# 第 10 讲　保留最大方差，能否保留分类信息？

[练习 21：PCA 与 SVD](../learn/21-pca.ipynb) · [练习 22：支持向量机](../learn/22-svm.ipynb)

## 从奇异值读出方差

设中心化数据矩阵为 $X=U\Sigma V^T$，每一行是一个样本。由于 $U$ 的列正交归一，样本协方差矩阵满足

$$\frac{X^TX}{n-1}=V\frac{\Sigma^2}{n-1}V^T.$$

因此第一个主方向是最大奇异值对应的右奇异向量。把中心化数据投影到前 $k$ 个主方向，再映射回原空间，得到 $XV_k V_k^T$。方向向量整体乘以负一不会改变投影矩阵，所以核对两个实现时可以比较重构结果。

## 四个样本的反例

| 横坐标 | 纵坐标 | 类别 |
| ---: | ---: | ---: |
| −10 | −1 | −1 |
| 10 | −1 | −1 |
| −10 | 1 | 1 |
| 10 | 1 | 1 |

横坐标的平方和是 400，纵坐标是 4，交叉乘积之和为零。只保留第一主成分可以解释约 99.01% 的总方差，但此时同一个横坐标对应两种相反的标签。任何只依赖横坐标的确定性分类器在这四个样本上最多答对两个。

## 支持向量机选择哪个方向？

用 $w=(0,1)^T$ 和 $b=0$，超平面是纵坐标为零的直线。两侧最近样本到超平面的距离都是 1。对于满足 $y_i(w^Tx_i+b)\geq 1$ 的硬间隔模型，两条支持平面之间的距离为 $2/\|w\|$。最小化权重范数便能最大化间隔。

## 验证你的判断

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import SVC

X = np.array([[-10, -1], [10, -1], [-10, 1], [10, 1]])
y = np.array([-1, -1, 1, 1])
pca = PCA(n_components=1)
z = pca.fit_transform(X)
print(pca.explained_variance_ratio_)
for features in (X, z):
    model = SVC(kernel="linear").fit(features, y)
    print(model.score(features, y))
```

这里用训练集评分展示信息损失。真实任务中应将标准化和 PCA 放进 Pipeline，在每一折内拟合，再比较验证分数。
