import sys
import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
from solver import compute, generate_pressure_series, estimate_spray_time

app = FastAPI(title="Cordy-Solver", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ComputeRequest(BaseModel):
    pressure_series: List[float] = Field(..., description="气压序列 (hPa)")
    temperature: float = Field(..., ge=-20, le=40, description="温度 (°C)")
    humidity: float = Field(..., ge=0, le=100, description="相对湿度 (%)")
    time_step: float = Field(1.0, gt=0, description="时间步长 (小时)")


class SimulateRequest(BaseModel):
    base_pressure: float = Field(600.0, ge=400, le=800, description="基准气压 (hPa)")
    amplitude: float = Field(15.0, ge=0, le=100, description="气压波动幅度 (hPa)")
    period_hours: float = Field(24.0, gt=0, description="波动周期 (小时)")
    noise_std: float = Field(3.0, ge=0, le=50, description="噪声标准差 (hPa)")
    duration_hours: float = Field(72.0, gt=0, le=720, description="模拟时长 (小时)")
    time_step: float = Field(0.5, gt=0, le=6, description="时间步长 (小时)")
    temperature: float = Field(10.0, ge=-20, le=40, description="温度 (°C)")
    humidity: float = Field(85.0, ge=0, le=100, description="相对湿度 (%)")


@app.post("/api/compute")
def api_compute(req: ComputeRequest):
    result = compute(
        pressure_series=req.pressure_series,
        temperature=req.temperature,
        humidity=req.humidity,
        time_step=req.time_step,
    )
    return result


@app.post("/api/simulate")
def api_simulate(req: SimulateRequest):
    pressure_series = generate_pressure_series(
        base_pressure=req.base_pressure,
        amplitude=req.amplitude,
        period_hours=req.period_hours,
        noise_std=req.noise_std,
        duration_hours=req.duration_hours,
        time_step=req.time_step,
    )
    result = compute(
        pressure_series=pressure_series,
        temperature=req.temperature,
        humidity=req.humidity,
        time_step=req.time_step,
    )
    return result


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "cordy-solver"}


class SprayTimeRequest(BaseModel):
    pressure_series: List[float] = Field(..., description="气压序列 (hPa)")
    temperature: float = Field(..., ge=-20, le=40, description="温度 (°C)")
    humidity: float = Field(..., ge=0, le=100, description="相对湿度 (%)")
    time_step: float = Field(1.0, gt=0, description="时间步长 (小时)")


@app.post("/api/spray-time")
def api_spray_time(req: SprayTimeRequest):
    return estimate_spray_time(
        pressure_series=req.pressure_series,
        temperature=req.temperature,
        humidity=req.humidity,
        time_step=req.time_step,
    )


if __name__ == "__main__":
    import uvicorn
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8900
    uvicorn.run(app, host="127.0.0.1", port=port)
