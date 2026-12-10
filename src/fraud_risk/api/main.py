"""Модель загружается один раз; обучение не запускается при старте сервиса."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.exceptions import MlflowException
from sqlalchemy.exc import SQLAlchemyError

from fraud_risk.api.schemas import Application, BatchRequest, Prediction
from fraud_risk.config import CATEGORICAL, PROJECT_DIR, RAW_FEATURES
from fraud_risk.database import make_engine, store_predictions
from fraud_risk.explainability import local_explanations
from fraud_risk.inference import load_bundle, predict_frame

LOGGER = logging.getLogger(__name__)


def application_frame(applications: list[Application]) -> pd.DataFrame:
    frame = pd.DataFrame([application.model_dump() for application in applications])
    for col in RAW_FEATURES:
        if col not in CATEGORICAL:
            frame[col] = pd.to_numeric(frame[col], errors="raise")
    return frame


def create_app(
    bundle: dict | None = None,
    *,
    model_path: str | Path | None = None,
    database_engine=None,
    persist: bool | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.bundle = bundle
        app.state.engine = database_engine
        app.state.persist = (
            persist
            if persist is not None
            else os.getenv("PERSIST_PREDICTIONS", "false").lower() == "true"
        )
        if app.state.bundle is None:
            try:
                registry_uri = os.getenv("MODEL_URI")
                if registry_uri:
                    import mlflow.pyfunc

                    app.state.bundle = (
                        mlflow.pyfunc.load_model(registry_uri).unwrap_python_model().bundle
                    )
                else:
                    path = model_path or os.getenv(
                        "MODEL_PATH", str(PROJECT_DIR / "artifacts/full/final_bundle.joblib")
                    )
                    app.state.bundle = load_bundle(path)
            except (FileNotFoundError, ValueError, OSError, MlflowException) as error:
                LOGGER.error("Модель не готова: %s", error)
        if app.state.persist and app.state.engine is None:
            try:
                app.state.engine = make_engine()
            except ValueError as error:
                LOGGER.error("Хранилище не настроено: %s", error)
        yield
        if app.state.engine is not None:
            app.state.engine.dispose()

    app = FastAPI(
        title="Fraud Risk Engine",
        version="0.2.0",
        lifespan=lifespan,
        description="Локальная демонстрация скоринга на синтетических банковских заявках BAF.",
    )

    def ready():
        if app.state.bundle is None:
            raise HTTPException(status_code=503, detail="Модель ещё не загружена")
        return app.state.bundle

    def predict(applications):
        model_bundle = ready()
        frame = application_frame(applications)
        try:
            result = predict_frame(model_bundle, frame)
            if app.state.persist:
                if app.state.engine is None:
                    raise HTTPException(status_code=503, detail="Хранилище не настроено")
                store_predictions(app.state.engine, frame, result)
            return result.to_dict("records")
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except SQLAlchemyError as error:
            LOGGER.exception("Не удалось сохранить прогноз")
            raise HTTPException(status_code=503, detail="Хранилище прогнозов недоступно") from error

    @app.get("/health")
    def health():
        model_bundle = ready()
        if app.state.persist:
            if app.state.engine is None:
                raise HTTPException(status_code=503, detail="Хранилище не настроено")
            try:
                from sqlalchemy import text

                with app.state.engine.connect() as connection:
                    connection.execute(text("SELECT 1"))
            except SQLAlchemyError as error:
                raise HTTPException(status_code=503, detail="PostgreSQL недоступен") from error
        return {"status": "ready", "model_version": model_bundle["model_version"]}

    @app.get("/model/info")
    def model_info():
        model_bundle = ready()
        return {
            key: model_bundle[key]
            for key in ["model_name", "model_version", "dataset_id", "feature_set", "metrics"]
        }

    @app.post("/predict", response_model=Prediction)
    def predict_one(application: Application):
        return predict([application])[0]

    @app.post("/predict/batch", response_model=list[Prediction])
    def predict_batch(request: BatchRequest):
        return predict(request.applications)

    @app.post("/explain")
    def explain(application: Application):
        model_bundle = ready()
        try:
            explanation = local_explanations(model_bundle, application_frame([application]))[0]
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return {"prediction": predict([application])[0], **explanation}

    return app


app = create_app()
