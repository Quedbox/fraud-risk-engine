"""SHAP для исходных прогнозов: калибровка меняет вероятность после модели."""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.pipeline import Pipeline

from fraud_risk.features import add_features
from fraud_risk.models.classical import prepare_catboost


def shap_values(bundle: dict, raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    features = add_features(
        raw, tuple(bundle["groups"]), bundle["feature_set"], bundle["sentinel_strategy"]
    )[bundle["feature_columns"]]
    model = bundle["model"]
    names = list(features.columns)
    if isinstance(model, CatBoostClassifier):
        pool = Pool(prepare_catboost(features), cat_features=model.get_cat_feature_indices())
        values = model.get_feature_importance(pool, type="ShapValues", thread_count=4)
        return values[:, :-1], values[:, -1], names
    import shap

    if isinstance(model, Pipeline):
        transformed = model.named_steps["preprocessing"].transform(features)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        names = list(model.named_steps["preprocessing"].get_feature_names_out())
        estimator = model.named_steps["classifier"]
        if bundle["model_name"] == "logistic":
            # Фон фиксируется из train при финализации, а не берётся из объясняемой выборки.
            background = model.named_steps["preprocessing"].transform(bundle["shap_background"])
            if hasattr(background, "toarray"):
                background = background.toarray()
            explanation = shap.LinearExplainer(estimator, background)(transformed)
        else:
            explanation = shap.TreeExplainer(estimator)(transformed)
        return np.asarray(explanation.values), np.asarray(explanation.base_values), names
    if bundle["model_name"] == "pytorch":
        from fraud_risk.config import CATEGORICAL

        background = bundle["shap_background"].head(20)

        def margin_predict(array):
            frame = pd.DataFrame(array, columns=names)
            for col in names:
                if col not in CATEGORICAL:
                    frame[col] = pd.to_numeric(frame[col])
            scores = np.clip(model.predict_proba(frame)[:, 1], 1e-7, 1 - 1e-7)
            return np.log(scores / (1 - scores))

        # Небольшой фон и бюджет масок ограничивают время модельно-независимого SHAP.
        explainer = shap.KernelExplainer(margin_predict, background)
        values = explainer.shap_values(features, nsamples=2 * len(names) + 1, silent=True)
        bases = np.full(len(features), float(explainer.expected_value))
        return np.asarray(values), bases, names
    raise ValueError("SHAP не поддерживает выбранную модель")


def local_explanations(bundle: dict, raw: pd.DataFrame, top: int = 5) -> list[dict]:
    values, bases, names = shap_values(bundle, raw)
    explanations = []
    for i, row in enumerate(values):
        selected = np.argsort(-np.abs(row))[:top]
        explanations.append(
            {
                "base_value": float(np.ravel(bases)[i]),
                "output_space": "raw_model_margin",
                "note": (
                    "Вклады относятся к исходной модели до калибровки и не доказывают причинность."
                ),
                "factors": [{"feature": names[j], "contribution": float(row[j])} for j in selected],
            }
        )
    return explanations


def explanation_frame(bundle: dict, raw: pd.DataFrame) -> pd.DataFrame:
    """Данные в том же пространстве признаков, что и SHAP-вклады модели."""
    frame = add_features(
        raw, tuple(bundle["groups"]), bundle["feature_set"], bundle["sentinel_strategy"]
    )[bundle["feature_columns"]]
    model = bundle["model"]
    if isinstance(model, Pipeline):
        preprocessor = model.named_steps["preprocessing"]
        transformed = preprocessor.transform(frame)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        return pd.DataFrame(
            transformed, index=raw.index, columns=preprocessor.get_feature_names_out()
        )
    return frame


def create_shap_diagnostics(
    bundle: dict, selection: pd.DataFrame, test: pd.DataFrame, output_dir, mode: str = "full"
) -> None:
    """Глобальные направления влияния и шесть локальных разборов фиксированной модели."""
    import json
    from pathlib import Path

    import matplotlib.pyplot as plt
    import shap

    from fraud_risk.config import CATEGORICAL, TARGET
    from fraud_risk.decisioning import decide
    from fraud_risk.inference import score_frame

    output_dir = Path(output_dir)
    figures = output_dir / "figures" if mode == "full" else output_dir / "figures" / "quick"
    figures.mkdir(parents=True, exist_ok=True)
    sample = selection.sample(min(500, len(selection)), random_state=42)
    values, bases, names = shap_values(bundle, sample)
    features = explanation_frame(bundle, sample)
    shap.summary_plot(values, features, feature_names=names, max_display=15, show=False)
    plt.title("Selection месяца 6: SHAP beeswarm, raw margin")
    plt.tight_layout()
    plt.savefig(figures / "shap_beeswarm.png", dpi=140, bbox_inches="tight")
    plt.close()
    importance = pd.Series(np.abs(values).mean(axis=0), index=names).sort_values(ascending=False)
    categorical = [name for name in importance.index if name in CATEGORICAL][:2]
    numeric = [name for name in importance.index if name not in CATEGORICAL][: 4 - len(categorical)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    direction_records = []
    for axis, name in zip(axes.flat, categorical + numeric, strict=False):
        contribution = pd.Series(values[:, names.index(name)], index=features.index)
        if name in CATEGORICAL or features[name].nunique() <= 10:
            groups = features[name].fillna("<missing>").astype(str)
        else:
            groups = pd.qcut(features[name], 5, duplicates="drop").astype(str)
        grouped = (
            pd.DataFrame({"group": groups, "shap": contribution})
            .groupby("group")
            .agg(mean_shap=("shap", "mean"), rows=("shap", "size"))
        )
        grouped["feature"] = name
        direction_records.append(grouped.reset_index())
        if name in CATEGORICAL:
            grouped.mean_shap.plot.bar(ax=axis, color="#456B8A", rot=25)
            axis.set_xlabel("Категория")
        else:
            axis.scatter(features[name], contribution, s=14, alpha=0.4, color="#456B8A")
            axis.set_xlabel(name)
        axis.axhline(0, color="gray", linewidth=0.8)
        axis.set(title=name, ylabel="SHAP-вклад в raw margin")
    fig.suptitle("Selection: направление влияния наиболее значимых признаков", fontsize=12)
    plt.tight_layout()
    plt.savefig(figures / "shap_dependence.png", dpi=140, bbox_inches="tight")
    plt.close()
    pd.concat(direction_records, ignore_index=True).to_csv(
        output_dir / f"shap_direction_{mode}.csv", index=False
    )

    scores = pd.Series(score_frame(bundle, test.drop(columns=TARGET)), index=test.index)
    predicted = scores >= bundle["operating_thresholds"]["01"]
    labels = test[TARGET]
    masks = {
        "TP": predicted & labels.eq(1),
        "TN": ~predicted & labels.eq(0),
        "FP": predicted & labels.eq(0),
        "FN": ~predicted & labels.eq(1),
    }
    chosen = {}
    for kind, mask in masks.items():
        candidates = scores.loc[mask].sort_values(ascending=kind == "TN")
        if not candidates.empty:
            chosen[kind] = candidates.index[0]
    near = (scores - bundle["policy"].review_threshold).abs().sort_values()
    chosen["near_review"] = next(index for index in near.index if index not in chosen.values())
    chosen["high_risk"] = next(
        index for index in scores.sort_values(ascending=False).index if index not in chosen.values()
    )
    selected = test.loc[list(chosen.values())]
    local_values, local_bases, local_names = shap_values(bundle, selected)
    local_features = explanation_frame(bundle, selected)
    records = []
    for i, (kind, index) in enumerate(chosen.items()):
        explanation = shap.Explanation(
            values=local_values[i],
            base_values=float(local_bases[i]),
            data=local_features.iloc[i].to_numpy(),
            feature_names=local_names,
        )
        shap.plots.waterfall(explanation, max_display=9, show=False)
        plt.gcf().set_size_inches(11, 6.5)
        threshold = bundle["operating_thresholds"]["01"]
        plt.title(
            f"{kind}: риск {scores.loc[index]:.6f}; бинарный порог {threshold:.6f}\n"
            "SHAP-вклады в raw margin до калибровки"
        )
        plt.tight_layout()
        plt.savefig(figures / f"shap_waterfall_{kind}.png", dpi=130, bbox_inches="tight")
        plt.close()
        top = np.argsort(-np.abs(local_values[i]))[:5]
        application_id = str(index)
        if isinstance(index, (int, np.integer)) and bundle["dataset_id"].startswith("BAF_Base_"):
            application_id = f"{bundle['dataset_id'].removeprefix('BAF_Base_')}:{index}"
        records.append(
            {
                "case": kind,
                "application_id": application_id,
                "fraud_bool": int(labels.loc[index]),
                "risk_score": float(scores.loc[index]),
                "decision": decide([scores.loc[index]], bundle["policy"])[0],
                "base_value": float(local_bases[i]),
                "raw_margin": float(local_bases[i] + local_values[i].sum()),
                "top_factors": json.dumps(
                    [{"feature": local_names[j], "shap": float(local_values[i, j])} for j in top],
                    ensure_ascii=False,
                ),
            }
        )
    pd.DataFrame(records).to_csv(output_dir / f"shap_local_cases_{mode}.csv", index=False)
