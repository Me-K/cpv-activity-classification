"""Local FastAPI endpoint for classification from submitted text."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
import joblib
from pydantic import BaseModel, StringConstraints

from cpv import demo_model


class ClassificationRequest(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20000)]


class Classification(BaseModel):
    division: str
    label: str | None
    model: Literal["demo", "trained"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.environ.get("CPV_MODEL")
    app.state.artifact = joblib.load(Path(model_path)) if model_path else demo_model()
    yield


app = FastAPI(title="CPV activity classification", lifespan=lifespan)


@app.post("/classify")
def classify(body: ClassificationRequest, request: Request) -> Classification:
    artifact = request.app.state.artifact
    pipeline = artifact["pipeline"]
    vectors = pipeline["tfidf"].transform([body.text])
    if vectors.nnz == 0:
        raise HTTPException(status_code=422, detail="Aucun terme reconnu par le modèle.")
    division = pipeline["svm"].predict(vectors)[0]
    return Classification(
        division=division,
        label=artifact["divisions"].get(division),
        model=artifact["mode"],
    )
