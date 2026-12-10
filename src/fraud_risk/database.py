"""PostgreSQL: импорт CSV через COPY и хранение прогнозов без обязательной метки."""

import io
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

from fraud_risk.config import PROJECT_DIR, RAW_FEATURES, TARGET
from fraud_risk.data import file_sha256, validate_data


def make_engine(url: str | None = None):
    connection_url = url or os.environ.get("DATABASE_URL")
    if not connection_url:
        raise ValueError("Задайте DATABASE_URL или явно выберите источник csv")
    return create_engine(connection_url, pool_pre_ping=True)


def initialize_database(engine) -> None:
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cursor:
            for name in ["schema.sql", "indexes.sql", "views.sql"]:
                cursor.execute((PROJECT_DIR / "sql" / name).read_text(encoding="utf-8"))
        raw.commit()
    finally:
        raw.close()


def ingest_csv(path: str | Path, engine, chunk_size: int = 25000) -> dict:
    path = Path(path)
    checksum = file_sha256(path)
    dataset_id = f"BAF_Base_{checksum}"
    initialize_database(engine)
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cursor:
            # Два параллельных импорта одной версии не должны создать два набора строк.
            cursor.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (dataset_id,))
            cursor.execute(
                "SELECT row_count FROM dataset_imports WHERE dataset_id = %s", (dataset_id,)
            )
            existing = cursor.fetchone()
            if existing is not None:
                return {
                    "dataset_id": dataset_id,
                    "sha256": checksum,
                    "rows": existing[0],
                    "already_imported": True,
                }
            cursor.execute(
                "INSERT INTO dataset_imports(dataset_id, sha256, row_count) VALUES (%s, %s, 0)",
                (dataset_id, checksum),
            )
            offset = 0
            for frame in pd.read_csv(path, chunksize=chunk_size):
                validate_data(frame)
                ids = [f"{checksum}:{i}" for i in range(offset, offset + len(frame))]
                applications = frame[list(RAW_FEATURES) + ["month"]].copy()
                applications.insert(0, "application_id", ids)
                applications.insert(1, "dataset_id", dataset_id)
                applications.insert(2, "row_number", range(offset, offset + len(frame)))
                labels = pd.DataFrame(
                    {"application_id": ids, "fraud_bool": frame[TARGET].to_numpy()}
                )
                for table, content in [("applications", applications), ("fraud_labels", labels)]:
                    columns = ", ".join(content.columns)
                    buffer = io.StringIO()
                    content.to_csv(buffer, index=False, header=False, na_rep="")
                    with cursor.copy(
                        f"COPY {table} ({columns}) FROM STDIN WITH (FORMAT CSV)"
                    ) as copy:
                        copy.write(buffer.getvalue())
                offset += len(frame)
            cursor.execute(
                "UPDATE dataset_imports SET row_count = %s WHERE dataset_id = %s",
                (offset, dataset_id),
            )
        raw.commit()
        return {
            "dataset_id": dataset_id,
            "sha256": checksum,
            "rows": offset,
            "already_imported": False,
        }
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()


def latest_dataset(engine) -> str:
    with engine.connect() as connection:
        dataset_id = connection.execute(
            text(
                "SELECT dataset_id FROM dataset_imports WHERE row_count > 0 "
                "ORDER BY imported_at DESC LIMIT 1"
            )
        ).scalar_one_or_none()
    if dataset_id is None:
        raise ValueError("Сначала импортируйте Base.csv в PostgreSQL")
    return dataset_id


def load_database(engine, dataset_id: str | None = None) -> pd.DataFrame:
    dataset_id = dataset_id or latest_dataset(engine)
    columns = ", ".join(f"a.{col}" for col in RAW_FEATURES)
    query = text(f"""
        SELECT a.application_id, {columns}, a.month, f.fraud_bool
        FROM applications a JOIN fraud_labels f USING (application_id)
        WHERE a.dataset_id = :dataset_id ORDER BY a.row_number
    """)
    frame = pd.read_sql(query, engine, params={"dataset_id": dataset_id})
    frame = frame.set_index("application_id", drop=False)
    validate_data(frame)
    return frame


def record_model_version(engine, model_version: str, model_name: str, run_id: str) -> None:
    with engine.begin() as connection:
        connection.execute(
            text("""
            INSERT INTO model_versions(model_version, mlflow_run_id, model_name, status)
            VALUES (:version, :run_id, :name, 'champion')
            ON CONFLICT (model_version) DO NOTHING
        """),
            {"version": model_version, "run_id": run_id, "name": model_name},
        )


def store_predictions(engine, inputs: pd.DataFrame, predictions: pd.DataFrame) -> None:
    with engine.begin() as connection:
        for (_, application), (_, prediction) in zip(
            inputs.iterrows(), predictions.iterrows(), strict=True
        ):
            application_id = prediction["application_id"]
            fields = {col: application.get(col) for col in RAW_FEATURES}
            fields = {col: None if pd.isna(value) else value for col, value in fields.items()}
            fields.update({"application_id": application_id, "month": application.get("month")})
            columns = list(fields)
            placeholders = ", ".join(f":{col}" for col in columns)
            connection.execute(
                text(
                    f"INSERT INTO applications ({', '.join(columns)}) VALUES ({placeholders}) "
                    "ON CONFLICT (application_id) DO NOTHING"
                ),
                fields,
            )
            # Один идентификатор нельзя незаметно связать с другой входной заявкой.
            saved = (
                connection.execute(
                    text(
                        f"SELECT {', '.join(RAW_FEATURES)} FROM applications "
                        "WHERE application_id = :id"
                    ),
                    {"id": application_id},
                )
                .mappings()
                .one()
            )
            for col in RAW_FEATURES:
                old, new = saved[col], fields[col]
                if old is None and new is None:
                    continue
                if old != new:
                    raise ValueError(f"application_id уже связан с другими данными: {col}")
            connection.execute(
                text("""
                INSERT INTO predictions(application_id, model_version, risk_score, decision)
                VALUES (:application_id, :model_version, :risk_score, :decision)
            """),
                prediction.to_dict(),
            )
