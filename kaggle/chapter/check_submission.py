"""检查 Kaggle 提交文件。通过时退出码为 0，失败时为 1。"""

import argparse
import sys

import numpy as np
import pandas as pd


# 配置依次给出 ID 列、预测列和预测类型。
COMPETITIONS = {
    "titanic": ("PassengerId", "Survived", "binary"),
    "house-prices": ("Id", "SalePrice", "positive"),
    "digit-recognizer": ("ImageId", "Label", "digit"),
    "disaster-tweets": ("id", "target", "binary"),
    "spaceship-titanic": ("PassengerId", "Transported", "boolean"),
    "store-sales": ("id", "sales", "nonnegative"),
}


def check_submission(competition, test_path, submission_path):
    id_column, target_column, kind = COMPETITIONS[competition]
    # 以字符串读取 ID，保留前导零及原始格式。
    test = pd.read_csv(test_path, dtype=str, usecols=[0] if competition == "digit-recognizer" else [id_column])
    submission = pd.read_csv(submission_path, dtype=str)
    if test.empty or submission.empty:
        return ["测试文件和提交文件都必须包含数据行"]
    errors = []
    expected = [id_column, target_column]
    if list(submission.columns) != expected:
        return [f"表头应为 {expected}，实际为 {list(submission.columns)}"]

    if id_column in test:
        expected_ids = test[id_column].reset_index(drop=True)
    elif competition == "digit-recognizer":
        expected_ids = pd.Series(
            [str(i) for i in range(1, len(test) + 1)], dtype="object"
        )
    else:
        return [f"测试文件缺少 ID 列 {id_column}"]

    ids = submission[id_column].reset_index(drop=True)
    values = submission[target_column]
    if len(submission) != len(test):
        errors.append(f"行数应为 {len(test)}，实际为 {len(submission)}")
    if submission.isna().any().any() or submission.apply(
        lambda col: col.str.strip().eq("")
    ).any().any():
        errors.append("提交文件含空值")
    if ids.duplicated().any():
        errors.append("提交文件含重复 ID")
    if not ids.astype("string").equals(expected_ids.astype("string")):
        errors.append("ID 或 ID 顺序与测试文件不一致")

    if kind == "boolean":
        if not values.isin(["True", "False"]).all():
            errors.append("预测值必须为 True 或 False")
        return errors

    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        errors.append("预测值必须为有限数值")
        return errors
    if kind == "binary" and not numeric.isin([0, 1]).all():
        errors.append("预测值必须为整数 0 或 1")
    if kind == "digit" and not (
        numeric.between(0, 9) & numeric.eq(np.floor(numeric))
    ).all():
        errors.append("预测值必须为 0 到 9 的整数")
    if kind == "positive" and not numeric.gt(0).all():
        errors.append("预测值必须大于 0")
    if kind == "nonnegative" and not numeric.ge(0).all():
        errors.append("预测值必须大于或等于 0")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", choices=COMPETITIONS, required=True)
    parser.add_argument("--test", required=True, help="测试集 CSV 路径")
    parser.add_argument("--submission", required=True, help="提交 CSV 路径")
    args = parser.parse_args()

    try:
        errors = check_submission(args.competition, args.test, args.submission)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        print(f"读取文件失败：{exc}", file=sys.stderr)
        return 1
    if errors:
        for error in errors:
            print(f"检查失败：{error}", file=sys.stderr)
        return 1
    print("提交文件检查通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
