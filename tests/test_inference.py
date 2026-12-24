import json

import joblib
import pandas as pd
import pytest
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest


@pytest.fixture(scope="module")
def metrics():
    with open("models/metrics.json", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def scored_test_set():
    """The same 2,000 held-out customers as churn_analysis.py, scored by the shipped model."""
    df = pd.read_csv("Bank_Churn_Classification_Dataset.csv")
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    model = joblib.load("models/bank_churn_pipeline.joblib")
    return X_test, y_test, model.predict_proba(X_test)[:, 1]


def test_shipped_model_reproduces_published_scores(metrics, scored_test_set):
    _, y_test, proba = scored_test_set
    published = next(m for m in metrics["metrics"] if m["Model"] == metrics["best_model"])
    assert roc_auc_score(y_test, proba) == pytest.approx(published["ROC-AUC"], abs=1e-6)
    assert precision_score(y_test, proba >= 0.5) == pytest.approx(published["Precision"], abs=1e-6)
    assert recall_score(y_test, proba >= 0.5) == pytest.approx(published["Recall"], abs=1e-6)


def test_cutoff_and_group_scores_match_predictions(metrics, scored_test_set):
    X_test, y_test, proba = scored_test_set
    flagged = proba >= metrics["cutoff"]["value"]
    published = metrics["cutoff"]["test"]
    assert int(flagged.sum()) == published["flagged"]
    assert precision_score(y_test, flagged) == pytest.approx(published["precision"], abs=1e-6)
    assert recall_score(y_test, flagged) == pytest.approx(published["recall"], abs=1e-6)

    for group in metrics["groups"]:
        if group["attribute"] == "Age":
            continue
        column = {"Gender": "Gender", "Country": "Geography"}[group["attribute"]]
        members = (X_test[column] == group["group"]).to_numpy()
        assert recall_score(y_test[members], flagged[members]) == pytest.approx(group["recall"], abs=1e-6)


def test_app_predicts_and_shows_all_charts(metrics):
    app = AppTest.from_file("../app.py", default_timeout=90).run()
    assert not app.exception
    assert len(app.get("image")) == 6  # five saved charts and the campaign bar chart

    # Campaign defaults: 1,000 contacted, 28% success. Only real leavers can be saved.
    saved = int(1000 * metrics["cutoff"]["test"]["precision"] * 0.28)
    assert any(f'<div class="kpi-val">{saved:,}</div>' in m.value for m in app.markdown)

    app.button[0].click().run()
    assert not app.exception
    assert not app.warning  # the app turns a failed SHAP chart into a warning
    assert app.metric[0].label == "Predicted Attrition Risk"
