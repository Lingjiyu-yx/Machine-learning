# Kaggle 竞赛练习

[进入竞赛实战专章](chapter/README.md) · [提交预检工具](chapter/check_submission.py) · [实验复盘模板](chapter/experiment.md)

在仓库根目录执行 `python -m pip install -r kaggle/requirements.txt`。六个比赛的数据文件同名，请分别解压。按 Kaggle 页面提示登录并接受对应比赛规则。

| 比赛与数据 | 放置 train.csv 和 test.csv 的目录 | 提交文件列名 |
| --- | --- | --- |
| [Titanic](https://www.kaggle.com/competitions/titanic/data) | `kaggle/titanic/` | PassengerId,Survived |
| [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) | `kaggle/house-prices/` | Id,SalePrice |
| [Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer/data) | `kaggle/digit-recognizer/` | ImageId,Label |
| [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic/data) | `kaggle/spaceship-titanic/` | PassengerId,Transported |
| [Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started/data) | `kaggle/disaster-tweets/` | id,target |
| [Store Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) | `kaggle/store-sales/` | id,sales |

## 运行

**Disaster Tweets 和 Store Sales**　进入各自目录执行 `python train.py`，读取 train.csv 和 test.csv，生成 submission.csv。前者按重复文本分组并计算折外 F1，后者按时间留出并计算 RMSLE。详见[推文分类](lessons/05-tweets.md)与[销量预测](lessons/06-sales.md)。

**Digit Recognizer 和 Spaceship Titanic**　进入上表对应的目录，执行 `python train.py`，结果写入当前目录的 submission.csv。前者使用分层留出验证并输出混淆矩阵，后者使用同行组五折验证。详见[数字识别](lessons/03-digits.md)和[乘客分组](lessons/04-spaceship.md)讲义。

**Titanic 和 House Prices**

在仓库根目录执行需要的命令。每条命令会打印五折分数的均值和标准差，再用完整训练集重新拟合，按测试集原顺序写入预测。

```bash
python kaggle/titanic/train.py --train kaggle/titanic/train.csv --test kaggle/titanic/test.csv --output kaggle/titanic/submission.csv
python kaggle/house-prices/train.py --train kaggle/house-prices/train.csv --test kaggle/house-prices/test.csv --output kaggle/house-prices/submission.csv
```

上传前检查行数与 test.csv 一致、ID 顺序相同、预测无空值。将相应目录的 submission.csv 上传至对应比赛。重复运行会更新该文件。

## 如何解读分数

**Titanic** 使用分层五折，尽量保持每折的生存比例。逻辑回归预测 0 或 1。若 100 人中预测对 81 人，准确率就是 0.81，越高越好。想比较模型，可在装有 Jupyter 的环境下打开 [compare.ipynb](titanic/compare.ipynb)，将工作目录设为该笔记所在目录。没有训练文件时会自动演示合成数据。

**House Prices** 用岭回归预测房价的自然对数，再取指数还原价格。每折先计算预测与真实对数价格之差的平方均值，再开平方，越低越好。例如 10 万估成 11 万和 20 万估成 22 万的对数误差相同，都是 ln(1.1)。脚本报告五折误差的平均值。

Titanic 和 House Prices 两条流水线都在每折的训练部分学习中位数、众数、缩放参数和类别列表。随机种子固定为 42。若要比较新特征，保持划分不变，每次只改一个因素。线下结果与排行榜分数可能不同。

## Digit Recognizer 的卷积网络实验

在仓库根目录执行 `python -m pip install -r kaggle/learn/advanced.txt`，然后运行 `python kaggle/tests/cnn_smoke.py` 检查合成数据的提交流程。用比赛数据时，进入 kaggle/digit-recognizer 目录执行 `python cnn.py --epochs 3`，得到 submission_cnn.csv。原有随机森林的 submission.csv 会保留。详见[第 8 讲](lessons/08-neural-networks.md)。

## Titanic 置换重要性

在仓库根目录执行 `python kaggle/titanic/explain.py --train kaggle/titanic/train.csv --output kaggle/titanic/importance.csv`。脚本只使用训练数据，生成五折的重要性报告。解释方法见[第 12 讲](lessons/12-importance.md)。

## 房价预测融合

在仓库根目录执行 `python kaggle/house-prices/ensemble.py --train kaggle/house-prices/train.csv --test kaggle/house-prices/test.csv --output kaggle/house-prices/submission_ensemble.csv`。脚本依次打印 Ridge、ExtraTrees 和对数等权融合的折外误差。详见[第 17 讲](lessons/17-house-ensemble.md)。

## 房价融合自动选权

在 kaggle/house-prices 目录执行 `python weighted.py`。外层五折评价，内层三折选择权重。输出 submission_weighted.csv，不覆盖原有等权结果。详见[第 20 讲](lessons/20-weighted.md)。
