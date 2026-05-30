import numpy as np
from typing import List, Dict, Any

P_STANDARD_HPA = 1013.25
P_STANDARD_KPA = P_STANDARD_HPA / 10.0
LAMBDA_V = 2.45
CP_AIR = 0.001013
EPSILON = 0.622
SOIL_HEAT_FLUX = 0.1
NET_RADIATION = 8.64
AERODYNAMIC_RES = 100.0
SURFACE_RES = 70.0

RH_GOLDEN_LOW = 80.0
RH_GOLDEN_HIGH = 90.0
SOIL_DEPTH_MM = 80.0
THETA_FIELD_CAPACITY = 0.35
THETA_WILTING_POINT = 0.15
THETA_SPRAY_THRESHOLD = 0.25
CHAMBER_VOLUME_M3 = 0.5
SOIL_AREA_M2 = 0.3
VENTILATION_RATE = 0.05

SPORE_RH_CRIT = 75.0
SPORE_T_OPT = 12.0
SPORE_T_SIGMA = 4.0
K_RH = 0.15
K_T = 0.6
K_P = 0.004


def saturation_vapor_pressure(T: float) -> float:
    es_hpa = 6.1078 * np.exp(17.27 * T / (T + 237.3))
    return es_hpa / 10.0


def psychrometric_constant(P_kpa: float) -> float:
    return CP_AIR * P_kpa / (EPSILON * LAMBDA_V)


def slope_saturation_curve(T: float) -> float:
    es_kpa = saturation_vapor_pressure(T)
    return 4098.0 * es_kpa / (T + 237.3) ** 2 / 10.0


def evaporation_rate(P_hpa: float, T: float, RH: float) -> float:
    P_kpa = P_hpa / 10.0
    es_kpa = saturation_vapor_pressure(T)
    ea_kpa = es_kpa * RH / 100.0
    delta = slope_saturation_curve(T)
    gamma = psychrometric_constant(P_kpa)
    Rn = NET_RADIATION
    G = SOIL_HEAT_FLUX
    ra = AERODYNAMIC_RES
    rs = SURFACE_RES

    rho_air = 3.486 * P_kpa / (T + 273.15)
    vpd = es_kpa - ea_kpa

    numerator = 0.408 * delta * (Rn - G) + gamma * (900.0 / (T + 273.15)) * 2.0 * vpd / ra
    denominator = delta + gamma * (1 + rs / ra)

    E = numerator / denominator
    return max(0.0, float(E))


def spore_infection_probability(P_hpa: float, T: float, RH: float) -> float:
    if RH < SPORE_RH_CRIT:
        base = 0.0
    else:
        base = K_RH * (RH - SPORE_RH_CRIT) / 25.0

    t_factor = K_T * (1.0 - ((T - SPORE_T_OPT) / SPORE_T_SIGMA) ** 2)

    delta_p = P_STANDARD_HPA - P_hpa
    p_factor = K_P * max(0.0, delta_p - 400.0) / 100.0

    z = base + t_factor + p_factor
    prob = 1.0 / (1.0 + np.exp(-z))
    return float(np.clip(prob, 0.0, 1.0))


def compute(
    pressure_series: List[float],
    temperature: float,
    humidity: float,
    time_step: float = 1.0,
) -> Dict[str, Any]:
    n = len(pressure_series)
    time_points = [round(i * time_step, 2) for i in range(n)]

    evap_series = [round(evaporation_rate(P, temperature, humidity), 4) for P in pressure_series]
    inf_prob_series = [round(spore_infection_probability(P, temperature, humidity), 6) for P in pressure_series]

    p_mean = float(np.mean(pressure_series))
    evap_mean = round(evaporation_rate(p_mean, temperature, humidity), 4)
    inf_prob_mean = round(spore_infection_probability(p_mean, temperature, humidity), 6)

    return {
        "time_points": time_points,
        "pressure_series": pressure_series,
        "evaporation_rate_series": evap_series,
        "infection_probability_series": inf_prob_series,
        "summary": {
            "pressure_mean_hPa": round(p_mean, 2),
            "pressure_min_hPa": round(min(pressure_series), 2),
            "pressure_max_hPa": round(max(pressure_series), 2),
            "evaporation_rate_mean_mm_day": evap_mean,
            "infection_probability_mean": inf_prob_mean,
            "temperature_C": temperature,
            "humidity_pct": humidity,
        },
    }


def generate_pressure_series(
    base_pressure: float,
    amplitude: float,
    period_hours: float,
    noise_std: float,
    duration_hours: float,
    time_step: float = 0.5,
) -> List[float]:
    steps = int(duration_hours / time_step)
    t = np.linspace(0, duration_hours, steps)
    pressure = base_pressure + amplitude * np.sin(2 * np.pi * t / period_hours)
    if noise_std > 0:
        rng = np.random.default_rng(42)
        pressure += rng.normal(0, noise_std, steps)
    return [round(float(p), 2) for p in pressure]


def estimate_spray_time(
    pressure_series: List[float],
    temperature: float,
    humidity: float,
    time_step: float = 1.0,
) -> Dict[str, Any]:
    theta_current = THETA_WILTING_POINT + (THETA_FIELD_CAPACITY - THETA_WILTING_POINT) * (
        (humidity - 50.0) / 50.0
    )
    theta_current = float(np.clip(theta_current, THETA_WILTING_POINT, THETA_FIELD_CAPACITY))

    theta_deficit = theta_current - THETA_SPRAY_THRESHOLD
    if theta_deficit <= 0:
        return {
            "hours_until_spray": 0.0,
            "needs_spray_now": True,
            "current_soil_moisture": round(theta_current, 4),
            "golden_moisture_range": [THETA_SPRAY_THRESHOLD, THETA_FIELD_CAPACITY],
            "golden_humidity_range": [RH_GOLDEN_LOW, RH_GOLDEN_HIGH],
            "current_humidity": humidity,
            "evaporation_rate_mm_day": 0.0,
            "depletion_rate_per_hour": 0.0,
            "urgency": "urgent",
            "recommendation": "立即喷雾！土壤湿度已低于黄金阈值",
        }

    p_mean = float(np.mean(pressure_series))
    E_mm_day = evaporation_rate(p_mean, temperature, humidity)

    depletion_per_day = E_mm_day / SOIL_DEPTH_MM
    depletion_per_hour = depletion_per_day / 24.0

    if depletion_per_hour <= 0:
        return {
            "hours_until_spray": 999.0,
            "needs_spray_now": False,
            "current_soil_moisture": round(theta_current, 4),
            "golden_moisture_range": [THETA_SPRAY_THRESHOLD, THETA_FIELD_CAPACITY],
            "golden_humidity_range": [RH_GOLDEN_LOW, RH_GOLDEN_HIGH],
            "current_humidity": humidity,
            "evaporation_rate_mm_day": round(E_mm_day, 4),
            "depletion_rate_per_hour": round(depletion_per_hour, 6),
            "urgency": "safe",
            "recommendation": "当前蒸发极低，暂无需喷雾",
        }

    hours_until_spray = theta_deficit / depletion_per_hour

    if hours_until_spray <= 2:
        urgency = "urgent"
        recommendation = "立即喷雾！土壤将在2小时内跌破黄金湿度下限"
    elif hours_until_spray <= 6:
        urgency = "warning"
        recommendation = f"预计 {hours_until_spray:.1f} 小时后需要喷雾，请做好准备"
    elif hours_until_spray <= 24:
        urgency = "caution"
        recommendation = f"预计 {hours_until_spray:.1f} 小时后需要喷雾，可稍后安排"
    else:
        urgency = "safe"
        recommendation = f"土壤湿度充足，约 {hours_until_spray:.1f} 小时后才需喷雾"

    return {
        "hours_until_spray": round(hours_until_spray, 2),
        "needs_spray_now": hours_until_spray <= 2,
        "current_soil_moisture": round(theta_current, 4),
        "golden_moisture_range": [THETA_SPRAY_THRESHOLD, THETA_FIELD_CAPACITY],
        "golden_humidity_range": [RH_GOLDEN_LOW, RH_GOLDEN_HIGH],
        "current_humidity": humidity,
        "evaporation_rate_mm_day": round(E_mm_day, 4),
        "depletion_rate_per_hour": round(depletion_per_hour, 6),
        "urgency": urgency,
        "recommendation": recommendation,
    }
