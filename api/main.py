from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.prediction_service import PredictionService


class PredictionRequest(BaseModel):
    restaurant: str = Field(..., description="학생식당 이름")
    observed_at: str = Field(..., description="현재 관측 시각 ISO8601. 5분 슬롯으로 반올림해 사용한다.")
    current_count: Optional[float] = Field(
        None,
        ge=0,
        description="현재 혼잡도. 값을 모르면 0이 아니라 생략(null)할 것. 생략하면 평소 기준선으로 대체한다.",
    )
    horizons: list[int] = Field(
        ..., min_length=1, description="예측 horizon 목록. 예: [10,20,30,60]"
    )
    debug: bool = Field(False, description="항별 분해값 포함 여부")


class RetrainRequest(BaseModel):
    source: str = Field("db", description="학습 원천. 기본값 db")
    train_end: Optional[str] = Field(
        None,
        description="Exclusive training end timestamp. 비우면 이번 달 1일 00:00 기준.",
    )


@lru_cache(maxsize=1)
def get_service() -> PredictionService:
    return PredictionService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_service()
    yield


app = FastAPI(
    title="Cafeteria Congestion Prediction API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/internal/health")
def health() -> dict:
    return get_service().health()


@app.get("/internal/connection/prediction/model")
def prediction_info() -> dict:
    return get_service().model_info()


@app.post("/internal/connection/prediction")
def predict_connection(payload: PredictionRequest) -> dict:
    try:
        return get_service().predict(
            restaurant=payload.restaurant,
            observed_at=payload.observed_at,
            current_count=payload.current_count,
            horizons=payload.horizons,
            debug=payload.debug,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/internal/connection/prediction/retrain")
def retrain_prediction_model(payload: RetrainRequest) -> dict:
    try:
        return get_service().refresh_model(
            source=payload.source,
            train_end=payload.train_end,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
