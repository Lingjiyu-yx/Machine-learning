"""Spaceship Titanic: evaluate on passenger groups absent from the training fold."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

COSTS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
NUMERIC = ["Age", *COSTS, "TotalSpend"]
CATEGORIES = ["HomePlanet", "Destination", "CryoSleep", "VIP", "Deck", "Side"]


def features(frame):
    data = frame.copy()
    cabin = data["Cabin"].fillna("Unknown/0/Unknown").str.split("/", expand=True)
    data["Deck"], data["Side"] = cabin[0], cabin[2]
    # Keep an entirely unknown bill distinct from an observed zero.
    data["TotalSpend"] = data[COSTS].sum(axis=1, min_count=1)
    for col in CATEGORIES:
        data[col] = data[col].astype("string").fillna("Unknown").astype(str)
    return data[NUMERIC + CATEGORIES]


def main():
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    groups = train.PassengerId.str.split("_").str[0]
    X, y = features(train), train["Transported"]
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
    ])
    model = make_pipeline(
        prep, RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                     random_state=42, n_jobs=2)
    )
    scores = cross_val_score(model, X, y, groups=groups, cv=GroupKFold(5),
                             scoring="accuracy", error_score="raise")
    print("Group accuracy:", scores.round(4), "mean:", scores.mean())
    model.fit(X, y)
    pred = model.predict(features(test))
    pd.DataFrame({"PassengerId": test.PassengerId, "Transported": pred}).to_csv(
        "submission.csv", index=False
    )


if __name__ == "__main__":
    main()
