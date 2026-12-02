from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

import pandas as pd
from predict import load_model

class Vehiculo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cylinders: int = Field(ge=1, le=16)#Field(..., description="Number of cylinders in the vehicle")
    displacement: float = Field(ge=0)#Field(..., description="Engine displacement")
    horsepower: float | None = Field(default=None, ge=0)#Field(..., description="Engine horsepower")
    weight: float = Field(gt=0)#Field(..., description="Vehicle weight")
    acceleration: float = Field(gt=0)#Field(..., description="Vehicle acceleration")
    year: int = Field(..., description="Model year of the vehicle")
    origin: Literal["USA", "Europe", "Japan"] = Field(..., description="Origin of the vehicle")

class Prediccion(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    prediction_mpg: float = Field(gt=0)
    model_run_id: str
    unit: Literal["mpg"] = "mpg"

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.seleccion = load_model()
    yield

app = FastAPI(title="Autho MPG", lifespan=lifespan)

@app.get("/")
def inicio():
    return {"servicio": "Autho MPG", "documentacion": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=Prediccion)
def predict(vehiculo: Vehiculo, request: Request):
    datos = vehiculo.model_dump()
    datos["model_year"] = datos.pop("year")
    entrada = pd.DataFrame([datos])
    resultado = float(request.app.state.model.predict(entrada)[0])
    return Prediccion(
        prediction_mpg=resultado,
        model_run_id=request.app.state.seleccion["run_id"],
        unit="mpg"
    )
