# Kaggle 竞赛实战专章

学完这一章，你将能独立读懂比赛要求，设计验证方案，完成一次有对照的改进，并检查提交文件。第一次参赛建议跟着 Titanic 做一遍。已有参赛经验可以直接看[六道比赛的对照表](#六道比赛的对照表)和[复盘记录](experiment.md)。

| 学习任务 | 打开材料 | 完成标志 |
| --- | --- | --- |
| 跑通完整流程 | [实验 43　Titanic](../learn/43-kaggle-titanic.ipynb) | 拿到折外分数和一份通过检查的 CSV |
| 理解比赛评分 | [实验 44　四种指标](../learn/44-kaggle-metrics.ipynb) | 解释准确率和 F1 为什么会给出相反排名 |
| 改进一个方案 | [实验 32　家庭特征](../learn/32-titanic-features.ipynb) | 说出改动在哪几折有效 |
| 准备正式提交 | [提交检查工具](check_submission.py) · [实验记录模板](experiment.md) | ID、标签、文件来源和实验版本均可追溯 |

## 1　第一道题怎么选？

先从 [Titanic 比赛](https://www.kaggle.com/competitions/titanic) 开始。读完题目，先写下四个答案。

- **一行表示什么？** 一位乘客。同一位乘客的编号要从测试文件保留到提交文件。
- **模型要预测什么？** Survived。生存为 1，未生存为 0。
- **怎样评分？** 预测正确的人数除以总人数，越高越好。
- **提交什么？** 按测试集顺序写出 PassengerId 和 Survived 两列。概率需要先转成类别。

### 两种运行方式

**本地运行。** 从仓库根目录执行下面两行，在 JupyterLab 中打开 43-kaggle-titanic.ipynb。先不下载数据也可跑通示例。

```bash
python -m pip install -r kaggle/learn/requirements.txt
python -m jupyterlab kaggle/learn
```

正式练习时按[比赛数据页](https://www.kaggle.com/competitions/titanic/data)提示加入比赛，将 train.csv 和 test.csv 放进 kaggle/titanic/，重启内核并从第一格执行。若首格显示“模拟数据”，先核对工作目录。模拟模式只生成 demo_only.csv，不能上传参赛。

**在 Kaggle 上运行。** 导入实验 43，给 Notebook 挂载 Titanic 比赛数据。如果首格没有发现文件，把实际输入目录加入 folders 列表。输出保存在当前工作目录。只需 CPU，整份笔记无需导入本仓库其他脚本。

## 2　哪些文件能参与训练？

| 文件 | 常见用途 | 容易犯的错误 |
| --- | --- | --- |
| train.csv | 构造特征、拟合和本地验证 | 在切分前用全表统计量填空 |
| test.csv | 生成最终预测，保留样本顺序 | 当作有标签的验证集 |
| 样例提交文件 | 核对列名和预测格式 | 把示例预测当成真实标签 |

先跑一个容易复查的规则。例如所有乘客都预测为 0，准确率就是训练集中 0 的比例。这条规则没有用到乘客特征，可以帮助判断模型究竟学到了多少信息。

## 3　固定验证方式，再动模型

将带标签的乘客按生存比例划分为五折。轮到第 1 折时，模型只看第 2 到第 5 折，预测第 1 折。轮换五次后，每人都有一份来自未见过自己的模型的预测，称为折外预测。

实验 43 使用逻辑回归，数值列填补中位数并标准化，类别列填补众数并独热编码。预处理和分类器放在同一个 Pipeline 中，每折重新拟合。不要先把全表标准化再分折。

**课堂推演。** 验证集中 10 人，实际有 2 人生存。模型 A 预测全员未生存。模型 B 猜对了这两人，同时把另外 3 人误报成生存。

| 模型 | 准确率 | 生存类别 F1 |
| --- | ---: | ---: |
| A | 8/10 = 0.80 | 0 |
| B | 7/10 = 0.70 | 4/7 ≈ 0.571 |

Titanic 按准确率选 A。如果另一个比赛使用正类 F1，则 B 更好。打开实验 44 逐行核对。比较模型前要先确定评分函数、正类及优化方向。

## 4　只改变一件事

在基线基础上加入一个布尔特征，表示家庭人数是否在 2 到 4 之间。家庭人数等于 SibSp 加 Parch 再加本人。其余特征、模型、划分与随机种子全部不变。

先记录每折的准确率变化，再看平均变化。若某一折大幅改善而其他四折都退步，检查异常折的乘客构成。不要把反复尝试后的最佳验证分数当作独立评估。更多参数选择方法见[嵌套交叉验证](../learn/31-nested-cv.ipynb)。

## 5　生成并检查正式文件

实验 43 在比赛数据模式下用全部训练样本重拟合，写出 submission_tutorial.csv。本地若按前面的命令从 learn 目录启动，可在仓库根目录执行下面的命令检查。路径不同则按最后一个单元打印的位置修改。

```bash
python kaggle/chapter/check_submission.py --competition titanic --test kaggle/titanic/test.csv --submission kaggle/learn/submission_tutorial.csv
```

也可以完整跳过 Notebook，直接运行现有基线。该脚本只训练逻辑回归，不会自动采用实验 43 中新增的家庭特征。

```bash
python kaggle/titanic/train.py --train kaggle/titanic/train.csv --test kaggle/titanic/test.csv --output kaggle/titanic/submission.csv
python kaggle/chapter/check_submission.py --competition titanic --test kaggle/titanic/test.csv --submission kaggle/titanic/submission.csv
```

工具只读本地文件。它可以发现列名、行数、顺序和取值等结构错误，无法判断预测是否准确或数据是否来自官方。核对无误后，进入对应比赛的提交页面，按页面要求上传 CSV，记录提交说明和返回分数。

## 6　排行榜和本地结果不同，先查什么？

1. 先用相同数据和随机种子重跑，确认结果可复现，检查提交时是否打乱了 ID。
2. 对照本地和比赛的评分公式。例如房价用自然对数，销量允许为零，要先加 1 再取对数。
3. 检查验证集是否代表测试任务。预测新家庭可以按家庭分组，预测未来销量必须按时间留出。
4. 把线上分数写进[实验记录](experiment.md)。若新增特征只在线上提高一次，先补做不同划分的实验再决定是否保留。

## 六道比赛的对照表

下表验证方案是仓库脚本的实现选择。比赛入口及 CSV 放置目录见[运行手册](../README.md)。检查工具的 --competition 参数与表中目录名一致。

| 比赛目录 | 指标 | 验证设计 | 下一步实验 |
| --- | --- | --- | --- |
| [titanic](../titanic/train.py) | Accuracy ↑ | 分层五折 | [打乱原始列](../lessons/12-importance.md) |
| [house-prices](../house-prices/train.py) | 对数 RMSE ↓ | 随机五折 | [嵌套选权](../lessons/20-weighted.md) |
| [digit-recognizer](../digit-recognizer/train.py) | Accuracy ↑ | 分层留出 | [随机森林与 CNN](../lessons/08-neural-networks.md) |
| [spaceship-titanic](../spaceship-titanic/train.py) | Accuracy ↑ | 按同行组五折 | [比较分组和按行划分](../lessons/04-spaceship.md) |
| [disaster-tweets](../disaster-tweets/train.py) | 正类 F1 ↑ | 重复文本分组五折 | [选择阈值](../lessons/05-tweets.md) |
| [store-sales](../store-sales/train.py) | RMSLE ↓ | 按测试期长度留出 | [比较历史窗口](../lessons/06-sales.md) |

## 章末作业

从上表任选一题。提交一次基线和一次只改变一个因素的实验记录。附上运行命令、验证划分、分数变化、错误案例及是否保留改动的理由。没有 Kaggle 账号时可完成实验 43 的模拟流程，线上分数留空并注明使用了模拟数据。
