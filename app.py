"""
CloudGuard PyME: Predictor de Sobrecostos en la Nube.

Aplicación interactiva en Streamlit para modelar, simular y visualizar el gasto
acumulado en infraestructura cloud durante eventos de alto tráfico (CyberDay,
Navidad, Black Friday), incorporando degradación por fallos de caché, tráfico
malicioso de bots/scraping y latencia de desaprovisionamiento (cooldown).
"""

from __future__ import annotations

from datetime import datetime
import io
import textwrap
from typing import Any

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuración de página y estilos FinOps
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CloudGuard PyME | Predictor FinOps",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            max-width: 1320px;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(59, 130, 246, 0.08);
            border: 1px solid rgba(96, 165, 250, 0.28);
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
        }
        div[data-testid="stMetricLabel"] > div {
            font-size: 0.85rem !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.5rem !important;
            line-height: 1.25 !important;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.8rem !important;
        }
        div[data-testid="stButton"] button {
            min-height: 2.75rem;
        }
        div[data-testid="stButton"] p {
            white-space: normal !important;
            line-height: 1.25 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Escenarios preconfigurados (Presets FinOps)
# ---------------------------------------------------------------------------
PRESETS: dict[str, dict[str, Any]] = {
    "CyberDay Estándar (Recomendado)": {
        "moneda": "CLP ($)",
        "horizonte": 120,
        "crb": 1_500_000.0,
        "b": 4_500.0,
        "m": 120.0,
        "A": 3_500.0,
        "B": 0.2618,
        "C": 0.0,
        "D": 4_500.0,
        "gamma_bot": 1.20,
        "alpha_cache": 1.15,
        "tau": 4,
    },
    "Navidad / Black Friday (Alta Demanda)": {
        "moneda": "CLP ($)",
        "horizonte": 144,
        "crb": 2_200_000.0,
        "b": 6_000.0,
        "m": 155.0,
        "A": 5_500.0,
        "B": 0.2618,
        "C": 0.0,
        "D": 6_800.0,
        "gamma_bot": 1.35,
        "alpha_cache": 1.25,
        "tau": 6,
    },
    "Ataque de Bots / Scraping Severo": {
        "moneda": "CLP ($)",
        "horizonte": 120,
        "crb": 1_500_000.0,
        "b": 4_500.0,
        "m": 115.0,
        "A": 4_200.0,
        "B": 0.3142,
        "C": 0.0,
        "D": 5_200.0,
        "gamma_bot": 1.85,
        "alpha_cache": 1.30,
        "tau": 6,
    },
    "Degradación Crítica de Caché": {
        "moneda": "CLP ($)",
        "horizonte": 120,
        "crb": 1_500_000.0,
        "b": 4_500.0,
        "m": 140.0,
        "A": 3_000.0,
        "B": 0.2618,
        "C": 0.0,
        "D": 4_000.0,
        "gamma_bot": 1.15,
        "alpha_cache": 1.75,
        "tau": 5,
    },
    "Operación Controlada (Sin Sobrecosto)": {
        "moneda": "CLP ($)",
        "horizonte": 96,
        "crb": 1_800_000.0,
        "b": 3_200.0,
        "m": 75.0,
        "A": 2_200.0,
        "B": 0.2618,
        "C": 0.0,
        "D": 2_800.0,
        "gamma_bot": 1.00,
        "alpha_cache": 1.00,
        "tau": 2,
    },
}

MONEDAS: dict[str, dict[str, Any]] = {
    "CLP ($)": {"simbolo": "$", "sufijo": "CLP", "decimales": 0},
    "USD (US$)": {"simbolo": "US$", "sufijo": "USD", "decimales": 2},
}

MODOS_COOLDOWN: tuple[str, str] = (
    "Retención horaria de instancias (τ) + extensión post-evento",
    "Suma acumulada directa de C(t) + extensión post-evento (T + τ)",
)

COLORES_ALERTA: dict[str, str] = {
    "🟢 Verde (<50%)": "#d4edda",
    "🟡 Amarillo (50-75%)": "#fff3cd",
    "🟠 Naranja (75-90%)": "#ffe0b2",
    "🔴 Rojo (>90%)": "#f8d7da",
    "🚨 Crítico (>=100%)": "#f5c6cb",
}

TEXTO_ALERTA: dict[str, str] = {
    "🟢 Verde (<50%)": "#155724",
    "🟡 Amarillo (50-75%)": "#856404",
    "🟠 Naranja (75-90%)": "#9a4b00",
    "🔴 Rojo (>90%)": "#721c24",
    "🚨 Crítico (>=100%)": "#580912",
}

COLUMNAS_MONEDA: tuple[str, ...] = (
    "Base f(t)",
    "Estacional g(t)",
    "Integrado C(t)",
    "Efectivo C ef(t)",
    "Acumulado F(t)",
)

CLAVES_MONETARIAS: tuple[str, ...] = ("crb", "b", "m", "A", "D")


# ---------------------------------------------------------------------------
# Funciones puras de modelamiento matemático
# ---------------------------------------------------------------------------
def f_lineal_base(t: np.ndarray, m: float, b: float) -> np.ndarray:
    """Modelo lineal base de costo operacional sin penalización de caché: f_base(t) = m*t + b."""
    return m * t + b


def f_lineal(t: np.ndarray, m: float, b: float, alpha_cache: float = 1.0) -> np.ndarray:
    """Costo base lineal ajustado por falla de caché: f(t) = (alpha_cache * m * t) + b."""
    return (alpha_cache * m * t) + b


def g_trigonometrica_base(
    t: np.ndarray, A: float, B: float, C: float = 0.0, D: float = 0.0
) -> np.ndarray:
    """Función trigonométrica estacional base: g_base(t) = A * sin(B * t + C) + D."""
    return A * np.sin(B * t + C) + D


def g_trigonometrica(
    t: np.ndarray,
    A: float,
    B: float,
    C: float = 0.0,
    D: float = 0.0,
    gamma_bot: float = 1.0,
) -> np.ndarray:
    """Costo trigonométrico estacional ajustado por tráfico de bots: g(t) = gamma_bot * A * sin(B * t + C) + D."""
    return gamma_bot * A * np.sin(B * t + C) + D


def c_instantaneo(f_t: np.ndarray, g_t: np.ndarray) -> np.ndarray:
    """Suma integrada de costos instantáneos: C(t) = f(t) + g(t)."""
    return f_t + g_t


def calcular_trafico_proyectado(
    t: np.ndarray,
    A: float,
    B: float,
    C: float,
    D: float,
    gamma_bot: float,
    alpha_cache: float,
) -> np.ndarray:
    """Estima usuarios concurrentes por hora de forma coherente y escalada a la onda estacional."""
    referencia = max(abs(D), 1.0) if D > 0 else max(abs(A), 1.0)
    base_usuarios = 1000.0
    componente_estacional = base_usuarios * gamma_bot * (A / referencia) * np.sin(B * t + C)
    tendencia_crecimiento = 8.0 * alpha_cache * t
    usuarios = base_usuarios + componente_estacional + tendencia_crecimiento
    return np.maximum(0, np.round(usuarios)).astype(int)


def calcular_gasto_acumulado(
    t: np.ndarray,
    f_t: np.ndarray,
    g_t: np.ndarray,
    c_t: np.ndarray,
    tau: int,
    modo_tau: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula el gasto acumulado F(t) mediante np.cumsum considerando la latencia tau de cooldown.

    En el modo de retención horaria, las instancias escaladas en picos estacionales permanecen
    activas durante tau horas adicionales antes de liberarse. En el modo directo, se integra
    estrictamente C(t) sobre el horizonte extendido T + tau.
    """
    if modo_tau == MODOS_COOLDOWN[0] and tau > 0:
        g_retenido = np.array(
            [np.max(g_t[max(0, idx - tau) : idx + 1]) for idx in range(len(t))],
            dtype=float,
        )
        c_efectivo = np.maximum(0.0, f_t + g_retenido)
    else:
        c_efectivo = np.maximum(0.0, c_t)

    f_acumulado = np.cumsum(c_efectivo)
    return f_acumulado, c_efectivo


def determinar_t_critico(t: np.ndarray, f_acumulado: np.ndarray, crb: float) -> dict[str, Any]:
    """Determina numéricamente el instante discreto y continuo exacto donde F(t) >= CRB."""
    indices = np.where(f_acumulado >= crb)[0]
    if len(indices) == 0:
        return {
            "alcanzado": False,
            "indice": None,
            "t_discreto": None,
            "t_exacto": None,
            "costo_en_t": None,
        }

    idx = int(indices[0])
    t_discreto = int(t[idx])
    costo_en_t = float(f_acumulado[idx])

    if idx == 0:
        f_curr = float(f_acumulado[0])
        t_exacto = float(t[0]) * (crb / f_curr) if f_curr > 0 else float(t[0])
    else:
        f_prev = float(f_acumulado[idx - 1])
        f_curr = float(f_acumulado[idx])
        t_prev = float(t[idx - 1])
        t_curr = float(t[idx])
        if f_curr > f_prev:
            fraccion = (crb - f_prev) / (f_curr - f_prev)
            t_exacto = t_prev + fraccion * (t_curr - t_prev)
        else:
            t_exacto = t_curr

    return {
        "alcanzado": True,
        "indice": idx,
        "t_discreto": t_discreto,
        "t_exacto": float(t_exacto),
        "costo_en_t": costo_en_t,
    }


def clasificar_estado_alerta(porcentaje_crb: float) -> str:
    """Clasifica el nivel de riesgo presupuestario según el porcentaje de consumo del CRB."""
    if porcentaje_crb >= 100.0:
        return "🚨 Crítico (>=100%)"
    if porcentaje_crb >= 90.0:
        return "🔴 Rojo (>90%)"
    if porcentaje_crb >= 75.0:
        return "🟠 Naranja (75-90%)"
    if porcentaje_crb >= 50.0:
        return "🟡 Amarillo (50-75%)"
    return "🟢 Verde (<50%)"


def formatear_moneda(valor: float, moneda_cfg: dict[str, Any], con_sufijo: bool = True) -> str:
    """Formatea un monto numérico según la divisa seleccionada."""
    simbolo = moneda_cfg["simbolo"]
    decimales = moneda_cfg["decimales"]
    sufijo = f" {moneda_cfg['sufijo']}" if con_sufijo else ""
    return f"{simbolo}{valor:,.{decimales}f}{sufijo}"


def formatear_sin_dolar(valor: float, moneda_cfg: dict[str, Any]) -> str:
    """Formatea montos con código de divisa (CLP/USD) para evitar conflictos LaTeX con '$' en banners."""
    decimales = moneda_cfg["decimales"]
    sufijo = moneda_cfg["sufijo"]
    return f"{valor:,.{decimales}f} {sufijo}"


def formatear_tiempo_calendario(horas: float) -> str:
    """Convierte horas continuas en formato Día, Horas y Minutos."""
    dia = int(horas // 24) + 1
    horas_restantes = horas % 24
    hh = int(horas_restantes)
    mm = int(round((horas_restantes - hh) * 60))
    if mm == 60:
        hh += 1
        mm = 0
    return f"Día {dia}, {hh:02d}:{mm:02d} h"


def calcular_curva_hard_cap(
    c_efectivo: np.ndarray,
    c_t: np.ndarray,
    crb: float,
) -> dict[str, Any]:
    """
    Calcula el techo horario C_cap y la función por tramos C_opt(t) = min(C(t), C_cap).

    Cuando el gasto acumulado supera el presupuesto CRB, determina mediante búsqueda
    binaria el límite horario máximo C_cap tal que la suma acumulada F_opt(t) con
    cooldown (tau) cierre <= CRB.
    """
    f_opt_acum = np.cumsum(c_efectivo)
    gasto_total = float(f_opt_acum[-1]) if len(f_opt_acum) > 0 else 0.0
    if crb <= 0 or gasto_total <= crb or float(np.max(c_efectivo)) <= 0:
        return {
            "activo": False,
            "c_cap": None,
            "c_opt_efectivo": c_efectivo.copy(),
            "c_opt_inst": c_t.copy(),
            "f_opt_acumulado": f_opt_acum,
            "ahorro_total": 0.0,
        }

    lo = 0.0
    hi = float(np.max(c_efectivo))
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if float(np.cumsum(np.minimum(c_efectivo, mid))[-1]) <= crb:
            lo = mid
        else:
            hi = mid

    c_cap = float(lo)
    c_opt_efectivo = np.minimum(c_efectivo, c_cap)
    c_opt_inst = np.minimum(c_t, c_cap)
    f_opt_acumulado = np.cumsum(c_opt_efectivo)
    ahorro_total = max(0.0, gasto_total - float(f_opt_acumulado[-1]))

    return {
        "activo": True,
        "c_cap": c_cap,
        "c_opt_efectivo": c_opt_efectivo,
        "c_opt_inst": c_opt_inst,
        "f_opt_acumulado": f_opt_acumulado,
        "ahorro_total": ahorro_total,
    }


def ejecutar_simulacion(
    horizonte_horas: int,
    crb: float,
    b: float,
    m: float,
    A: float,
    B: float,
    C: float,
    D: float,
    gamma_bot: float,
    alpha_cache: float,
    tau: int,
    modo_tau: str,
) -> dict[str, Any]:
    """Ejecuta la simulación completa del modelo FinOps y construye el DataFrame de resultados."""
    total_horas = int(horizonte_horas) + int(tau)
    t = np.arange(1, total_horas + 1, dtype=float)

    # Escenario con factores externos (Pauta Pregunta 5)
    f_t = f_lineal(t, m=m, b=b, alpha_cache=alpha_cache)
    g_t = g_trigonometrica(t, A=A, B=B, C=C, D=D, gamma_bot=gamma_bot)
    c_t = c_instantaneo(f_t, g_t)
    f_acumulado, c_efectivo = calcular_gasto_acumulado(
        t=t, f_t=f_t, g_t=g_t, c_t=c_t, tau=tau, modo_tau=modo_tau
    )
    hard_cap = calcular_curva_hard_cap(c_efectivo=c_efectivo, c_t=c_t, crb=crb)

    # Escenario ideal sin fricciones externas (gamma_bot=1, alpha_cache=1, tau=0)
    t_base = np.arange(1, int(horizonte_horas) + 1, dtype=float)
    f_base_t = f_lineal_base(t_base, m=m, b=b)
    g_base_t = g_trigonometrica_base(t_base, A=A, B=B, C=C, D=D)
    c_base_t = c_instantaneo(f_base_t, g_base_t)
    f_acumulado_base = np.cumsum(np.maximum(0.0, c_base_t))

    trafico = calcular_trafico_proyectado(
        t=t, A=A, B=B, C=C, D=D, gamma_bot=gamma_bot, alpha_cache=alpha_cache
    )
    porcentaje_crb = (f_acumulado / crb) * 100.0 if crb > 0 else np.zeros_like(f_acumulado)
    estados = [clasificar_estado_alerta(pct) for pct in porcentaje_crb]

    df_simulacion = pd.DataFrame(
        {
            "Hora (t)": t.astype(int),
            "Usuarios": trafico,
            COLUMNAS_MONEDA[0]: np.round(f_t, 2),
            COLUMNAS_MONEDA[1]: np.round(g_t, 2),
            COLUMNAS_MONEDA[2]: np.round(c_t, 2),
            COLUMNAS_MONEDA[3]: np.round(c_efectivo, 2),
            COLUMNAS_MONEDA[4]: np.round(f_acumulado, 2),
            "Alerta": estados,
        }
    )

    critico = determinar_t_critico(t=t, f_acumulado=f_acumulado, crb=crb)
    critico_base = determinar_t_critico(t=t_base, f_acumulado=f_acumulado_base, crb=crb)

    return {
        "t": t,
        "t_base": t_base,
        "f_t": f_t,
        "g_t": g_t,
        "c_t": c_t,
        "c_efectivo": c_efectivo,
        "f_acumulado": f_acumulado,
        "f_acumulado_base": f_acumulado_base,
        "hard_cap": hard_cap,
        "trafico": trafico,
        "porcentaje_crb": porcentaje_crb,
        "df": df_simulacion,
        "critico": critico,
        "critico_base": critico_base,
        "total_horas": total_horas,
    }


def aplicar_hard_cap_en_simulacion(sim: dict[str, Any], crb: float) -> dict[str, Any]:
    """Retorna una vista de la simulación aplicando el límite horario C cap."""
    hard_cap = sim["hard_cap"]
    if not hard_cap["activo"]:
        return sim

    f_opt = hard_cap["f_opt_acumulado"]
    c_inst_opt = hard_cap["c_opt_inst"]
    c_ef_opt = hard_cap["c_opt_efectivo"]
    porcentaje_crb = (f_opt / crb) * 100.0 if crb > 0 else np.zeros_like(f_opt)
    estados = [clasificar_estado_alerta(pct) for pct in porcentaje_crb]

    df_opt = sim["df"].copy()
    df_opt[COLUMNAS_MONEDA[2]] = np.round(c_inst_opt, 2)
    df_opt[COLUMNAS_MONEDA[3]] = np.round(c_ef_opt, 2)
    df_opt[COLUMNAS_MONEDA[4]] = np.round(f_opt, 2)
    df_opt["Alerta"] = estados

    return {
        **sim,
        "c_t": c_inst_opt,
        "c_t_sin_cap": sim["c_t"],
        "c_efectivo": c_ef_opt,
        "f_acumulado": f_opt,
        "f_acumulado_sin_cap": sim["f_acumulado"],
        "porcentaje_crb": porcentaje_crb,
        "df": df_opt,
        "critico": {
            "alcanzado": False,
            "indice": None,
            "t_discreto": None,
            "t_exacto": None,
            "costo_en_t": None,
        },
        "critico_sin_cap": sim["critico"],
        "cap_aplicado": True,
    }


def _configurar_ejes_limpios(ax: plt.Axes, simbolo: str) -> None:
    """Aplica estilo visual limpio a los ejes de Matplotlib."""
    ax.set_facecolor("#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#334155", labelsize=9.5)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{simbolo}{x:,.0f}"))
    ax.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")


def generar_grafico_acumulado(
    sim: dict[str, Any],
    crb: float,
    horizonte_horas: int,
    tau: int,
    moneda_cfg: dict[str, Any],
) -> plt.Figure:
    """Genera el gráfico principal de Costo Acumulado F(t), Hard Cap F_opt(t), CRB y semáforo."""
    t = sim["t"]
    t_base = sim["t_base"]
    f_acumulado = sim.get("f_acumulado_sin_cap", sim["f_acumulado"])
    f_acumulado_base = sim["f_acumulado_base"]
    hard_cap = sim["hard_cap"]
    critico = sim.get("critico_sin_cap", sim["critico"])
    cap_aplicado = bool(sim.get("cap_aplicado", False))
    simbolo = moneda_cfg["simbolo"]

    fig, ax = plt.subplots(figsize=(12, 5.2), constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")
    _configurar_ejes_limpios(ax, simbolo)

    y_max = max(float(np.max(f_acumulado)), crb * 1.15) * 1.08
    ax.set_ylim(0, y_max)
    ax.set_xlim(float(t[0]), float(t[-1]))

    # Franjas de semáforo preventivo (50%, 75%, 90% y >=100%) sin saturar la leyenda
    franjas = [
        (0.0, 0.50 * crb, "#22c55e", 0.08),
        (0.50 * crb, 0.75 * crb, "#eab308", 0.11),
        (0.75 * crb, 0.90 * crb, "#f97316", 0.12),
        (0.90 * crb, crb, "#ef4444", 0.12),
        (crb, y_max, "#991b1b", 0.10),
    ]
    for y0, y1, color, alpha in franjas:
        if y1 > y0:
            ax.axhspan(y0, y1, color=color, alpha=alpha)

    # Ventana de cooldown post-evento
    if tau > 0:
        ax.axvspan(
            horizonte_horas,
            horizonte_horas + tau,
            color="#64748b",
            alpha=0.14,
            label=f"Cooldown ({tau} h)",
        )
        ax.axvline(horizonte_horas, color="#64748b", linestyle=":", linewidth=1.2)

    # Curvas acumuladas
    ax.plot(
        t_base,
        f_acumulado_base,
        color="#64748b",
        linestyle="--",
        linewidth=1.6,
        alpha=0.85,
        label="Base ideal (sin Pauta 5)",
    )
    ax.plot(
        t,
        f_acumulado,
        color="#1D4ED8",
        linestyle="--" if cap_aplicado else "-",
        linewidth=1.9 if cap_aplicado else 2.8,
        alpha=0.75 if cap_aplicado else 1.0,
        label="Proyección sin límite F(t)" if cap_aplicado else "Gasto Acumulado Proyectado F(t)",
        zorder=4,
    )

    # Simulación visual con Hard Cap (F_opt) y área de sobrecosto evitado
    if hard_cap["activo"]:
        f_opt = hard_cap["f_opt_acumulado"]
        ahorro = hard_cap["ahorro_total"]
        ax.fill_between(
            t,
            f_opt,
            f_acumulado,
            where=(f_acumulado >= f_opt),
            color="#10B981",
            alpha=0.18,
            interpolate=True,
            zorder=3,
            label=f"Sobrecosto Evitado ({formatear_moneda(ahorro, moneda_cfg)})",
        )
        ax.plot(
            t,
            f_opt,
            color="#10B981",
            linestyle="-" if cap_aplicado else "--",
            linewidth=2.9 if cap_aplicado else 2.6,
            zorder=5,
            label=(
                r"Gasto con Techo Máximo $F_{opt}(t)$"
                if cap_aplicado
                else r"Proyección con Hard Cap $F_{opt}(t)$"
            ),
        )
        ax.scatter(
            [t[-1]],
            [f_opt[-1]],
            color="#10B981",
            edgecolor="#ffffff",
            linewidth=1.8,
            s=95,
            zorder=6,
        )

    # Línea roja horizontal punteada del Límite Presupuestario (CRB)
    ax.axhline(
        crb,
        color="#dc2626",
        linestyle="--",
        linewidth=2.2,
        zorder=5,
        label=f"Límite CRB ({formatear_moneda(crb, moneda_cfg, con_sufijo=False)})",
    )

    # Punto de corte exacto t crítico
    if critico["alcanzado"]:
        t_c = critico["t_exacto"]
        ax.axvline(t_c, color="#b91c1c", linestyle=":", linewidth=1.6, zorder=5)
        ax.scatter(
            [t_c],
            [crb],
            color="#dc2626",
            edgecolor="#ffffff",
            linewidth=2.0,
            s=130,
            zorder=6,
            label=rf"$t_{{crítico}}$ = {t_c:.2f} h",
        )
        offset_x = -125 if t_c > (t[-1] * 0.65) else 18
        ax.annotate(
            rf"$t_{{crítico}}$: {t_c:.2f} h" + f"\n({formatear_tiempo_calendario(t_c)})",
            xy=(t_c, crb),
            xytext=(offset_x, -48),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color="#7f1d1d",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#dc2626", lw=1.2),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5),
            zorder=7,
        )

    ax.set_xlabel("Tiempo transcurrido t (horas)", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_ylabel("Costo Acumulado F(t)", fontsize=10, fontweight="bold", color="#1e293b")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        fontsize=8.3,
    )
    return fig


def generar_grafico_descomposicion(
    sim: dict[str, Any],
    horizonte_horas: int,
    tau: int,
    moneda_cfg: dict[str, Any],
) -> plt.Figure:
    """Genera el gráfico de descomposición horaria: f(t), g(t), C(t) y techo Hard Cap C cap."""
    t = sim["t"]
    f_t = sim["f_t"]
    g_t = sim["g_t"]
    c_t = sim.get("c_t_sin_cap", sim["c_t"])
    hard_cap = sim["hard_cap"]
    simbolo = moneda_cfg["simbolo"]

    fig, ax = plt.subplots(figsize=(12, 4.6), constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")
    _configurar_ejes_limpios(ax, simbolo)

    ax.set_xlim(float(t[0]), float(t[-1]))
    ax.plot(
        t,
        f_t,
        color="#0284C7",
        linestyle="-.",
        linewidth=1.8,
        label=r"Costo Base Lineal $f(t) = (\alpha \cdot m \cdot t) + b$",
    )
    ax.plot(
        t,
        g_t,
        color="#ea580c",
        linestyle=":",
        linewidth=1.9,
        label=r"Costo Estacional $g(t) = \gamma \cdot A \cdot \sin(B \cdot t + C) + D$",
    )
    ax.plot(
        t,
        c_t,
        color="#1D4ED8",
        linewidth=2.3,
        label=r"Costo Instantáneo Integrado $C(t) = f(t) + g(t)$",
    )

    if hard_cap["activo"]:
        c_cap = hard_cap["c_cap"]
        c_opt_inst = hard_cap["c_opt_inst"]
        c_cap_fmt = formatear_moneda(c_cap, moneda_cfg, con_sufijo=False).replace("$", r"\$")
        ax.axhline(
            c_cap,
            color="#10B981",
            linestyle="--",
            linewidth=2.1,
            zorder=4,
            label=rf"Techo Hard Cap $C_{{cap}}$ = {c_cap_fmt}/h",
        )
        ax.plot(
            t,
            c_opt_inst,
            color="#059669",
            linewidth=2.2,
            zorder=5,
            label=r"Costo Limitado por Tramos $C_{opt}(t) = \min(C(t), C_{cap})$",
        )
        ax.fill_between(
            t,
            c_opt_inst,
            c_t,
            where=(c_t > c_cap),
            color="#10B981",
            alpha=0.16,
            interpolate=True,
            label="Demanda Recortada por Hard Cap",
        )

    if tau > 0:
        ax.axvspan(horizonte_horas, horizonte_horas + tau, color="#64748b", alpha=0.14)
        ax.axvline(horizonte_horas, color="#64748b", linestyle=":", linewidth=1.2)

    ax.set_xlabel("Tiempo transcurrido t (horas)", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_ylabel("Costo Horario", fontsize=10, fontweight="bold", color="#1e293b")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )
    return fig


def construir_styler_tabla(df: pd.DataFrame, moneda_cfg: dict[str, Any]) -> Any:
    """Construye el pandas Styler de la tabla de simulación con formato monetario y semáforo."""
    simbolo = moneda_cfg["simbolo"]
    dec = int(moneda_cfg["decimales"])
    formato_cols: dict[str, str] = {
        "Hora (t)": "{:,.0f}",
        "Usuarios": "{:,.0f}",
    }
    for col in COLUMNAS_MONEDA:
        formato_cols[col] = f"{simbolo}{{:,.{dec}f}}"

    return df.style.format(formato_cols).map(estilizar_alerta, subset=["Alerta"])


def generar_plantilla_csv_ejemplo(b_base: float = 4_500.0) -> bytes:
    """Genera una plantilla CSV de ejemplo con 72 horas históricas simuladas de un CyberDay."""
    horas = np.arange(1, 73, dtype=int)
    frecuencia_24h = 2.0 * np.pi / 24.0
    rng = np.random.default_rng(42)

    sobrecosto_estacional = (
        5_000.0
        + 3_800.0 * np.sin(frecuencia_24h * horas)
        + rng.normal(0.0, 120.0, size=len(horas))
    )
    sobrecosto_estacional = np.maximum(800.0, sobrecosto_estacional)
    usuarios = np.maximum(
        180,
        np.round(
            1_150.0
            + 850.0 * np.sin(frecuencia_24h * horas)
            + rng.normal(0.0, 35.0, size=len(horas))
        ),
    ).astype(int)
    costos_clp = np.round(b_base + sobrecosto_estacional, 2)

    df_ejemplo = pd.DataFrame(
        {
            "hora": horas,
            "usuarios_concurrentes": usuarios,
            "costo_cloud_clp": costos_clp,
        }
    )
    return df_ejemplo.to_csv(index=False).encode("utf-8-sig")


def leer_archivo_historico(nombre_archivo: str, contenido: bytes) -> pd.DataFrame:
    """Lee un archivo histórico CSV o Excel (.xlsx) desde bytes en memoria."""
    nombre_lower = nombre_archivo.lower()
    if nombre_lower.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(contenido), engine="openpyxl")

    for codificacion in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            texto = contenido.decode(codificacion)
            return pd.read_csv(io.StringIO(texto), sep=None, engine="python")
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.BytesIO(contenido))


def _normalizar_nombre_col(nombre: Any) -> str:
    """Normaliza un nombre de columna para mapeo flexible."""
    return str(nombre).strip().lower().replace(" ", "_").replace("-", "_")


def _resolver_columna_costo(df: pd.DataFrame) -> str:
    """Identifica la columna de costo en el archivo histórico usando mapeo flexible."""
    mapeo = {_normalizar_nombre_col(col): col for col in df.columns}
    candidatas = (
        "costo_cloud_clp",
        "costo_cloud",
        "costo_clp",
        "costo",
        "gasto_cloud",
        "gasto",
        "cost",
        "total_cost",
    )
    for candidata in candidatas:
        if candidata in mapeo:
            return mapeo[candidata]

    for col_norm, col_orig in mapeo.items():
        if any(clave in col_norm for clave in ("costo", "cost", "gasto")):
            return col_orig

    cols_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
    if cols_numericas:
        return cols_numericas[-1]

    raise ValueError(
        "No se encontró una columna numérica de costos válida en el archivo."
    )


def calibrar_desde_dataframe_historico(
    df_raw: pd.DataFrame, b_actual: float
) -> dict[str, Any]:
    """
    Calibra A, D y B descontando el costo fijo diario b a partir de datos históricos.

    Fórmulas aplicadas:
    - sobrecosto = max(0, costo - b)
    - A = (sobrecosto_max - sobrecosto_min) / 2
    - D = (sobrecosto_max + sobrecosto_min) / 2
    - B = 2 * pi / 24
    """
    if df_raw.empty:
        raise ValueError("El archivo histórico cargado está vacío.")

    col_costo = _resolver_columna_costo(df_raw)
    costos = pd.to_numeric(df_raw[col_costo], errors="coerce").dropna().to_numpy(dtype=float)
    if len(costos) < 2:
        raise ValueError(
            f"La columna '{col_costo}' requiere al menos 2 registros numéricos válidos."
        )

    sobrecosto = np.maximum(0.0, costos - float(b_actual))
    sobrecosto_max = float(np.max(sobrecosto))
    sobrecosto_min = float(np.min(sobrecosto))

    A_calc = round((sobrecosto_max - sobrecosto_min) / 2.0, 2)
    D_calc = round((sobrecosto_max + sobrecosto_min) / 2.0, 2)
    B_calc = round(float(2.0 * np.pi / 24.0), 4)

    return {
        "A": A_calc,
        "D": D_calc,
        "B": B_calc,
        "filas": int(len(costos)),
        "columna_costo": str(col_costo),
        "sobrecosto_max": sobrecosto_max,
        "sobrecosto_min": sobrecosto_min,
    }


def generar_recomendacion_finops(
    gasto_final: float,
    crb: float,
    duracion_horas: int,
    tau: int,
    moneda_cfg: dict[str, Any],
    c_cap: float | None = None,
    pico_horario: float | None = None,
) -> dict[str, Any]:
    """Calcula la recomendación prescriptiva FinOps (Hard Cap horario o margen disponible)."""
    simbolo = moneda_cfg["simbolo"]
    dec = int(moneda_cfg["decimales"])
    sufijo = moneda_cfg["sufijo"]
    simbolo_md = simbolo.replace("$", r"\$")
    sufijo_tau = f" (+{tau} h de cooldown)" if tau > 0 else ""

    if gasto_final > crb and gasto_final > 0:
        porcentaje_permitido = (crb / gasto_final) * 100.0
        exceso = gasto_final - crb
        c_cap_val = c_cap if c_cap is not None else (crb / max(duracion_horas + tau, 1))
        pct_pico = (
            (c_cap_val / pico_horario) * 100.0
            if (pico_horario is not None and pico_horario > 0)
            else porcentaje_permitido
        )
        recorte_pct = max(0.0, 100.0 - pct_pico)
        crb_txt = f"{simbolo_md}{crb:,.{dec}f} {sufijo}"
        c_cap_txt = f"{simbolo_md}{c_cap_val:,.{dec}f} {sufijo}/h"
        exceso_txt = f"+{simbolo_md}{exceso:,.{dec}f} {sufijo}"
        mensaje = (
            f"💡 **Acción FinOps Recomendada:** Para cubrir las {duracion_horas} horas{sufijo_tau} "
            f"sin exceder tu CRB de {crb_txt}, fija un techo máximo (Hard Cap) de **{c_cap_txt}** "
            f"(equivalente al **{pct_pico:.0f}%** del pico máximo horario proyectado), o aprueba "
            f"una ampliación presupuestaria de **{exceso_txt}**."
        )
        return {
            "excede": True,
            "porcentaje_permitido": pct_pico,
            "recorte_pct": recorte_pct,
            "c_cap": c_cap_val,
            "exceso": exceso,
            "margen": 0.0,
            "mensaje": mensaje,
        }

    margen = max(0.0, crb - gasto_final)
    margen_pct = (margen / crb) * 100.0 if crb > 0 else 0.0
    margen_txt = f"{simbolo_md}{margen:,.{dec}f} {sufijo}"
    mensaje = (
        f"✅ **Acción FinOps Recomendada:** Dispones de un margen presupuestario de "
        f"**{margen_txt}** ({margen_pct:.1f}% del CRB libre). La capacidad proyectada es "
        f"sostenible para todo el horizonte de {duracion_horas} horas{sufijo_tau} del evento."
    )
    return {
        "excede": False,
        "porcentaje_permitido": 100.0,
        "recorte_pct": 0.0,
        "c_cap": None,
        "exceso": 0.0,
        "margen": margen,
        "mensaje": mensaje,
    }


def _limpiar_texto_pdf(texto: str) -> str:
    """Limpia sintaxis Markdown y emojis para renderizado nítido en fuentes estándar PDF."""
    limpio = texto.replace("**", "").replace(r"\$", "$")
    for emoji in ("💡", "✅", "🚨", "🔴", "🟠", "🟡", "🟢", "⚠️"):
        limpio = limpio.replace(emoji, "")
    return " ".join(limpio.split())


def generar_reporte_pdf(
    sim: dict[str, Any],
    params: dict[str, Any],
    recomendacion: dict[str, Any],
    moneda_cfg: dict[str, Any],
    fig_acum: plt.Figure | None = None,
) -> bytes:
    """Genera el Reporte Ejecutivo FinOps en PDF en memoria (BytesIO) usando PdfPages."""
    crb = float(params["crb"])
    fig_temporal = fig_acum is None
    if fig_temporal:
        fig_acum = generar_grafico_acumulado(
            sim=sim,
            crb=crb,
            horizonte_horas=int(params["horizonte"]),
            tau=int(params["tau"]),
            moneda_cfg=moneda_cfg,
        )

    png_buf = io.BytesIO()
    fig_acum.savefig(png_buf, format="png", dpi=180, bbox_inches="tight")
    if fig_temporal:
        plt.close(fig_acum)
    png_buf.seek(0)
    img_grafico = plt.imread(png_buf, format="png")

    gasto_final = float(sim["f_acumulado"][-1])
    pct_crb = (gasto_final / crb) * 100.0 if crb > 0 else 0.0
    critico = sim["critico"]
    estado_final = _limpiar_texto_pdf(str(sim["df"]["Alerta"].iloc[-1]))
    tc_txt = f"{critico['t_exacto']:.2f} h" if critico["alcanzado"] else "No alcanzado"
    fecha_str = datetime.now().strftime("%d/%m/%Y %H:%M")

    fig_pdf = plt.figure(figsize=(8.27, 11.69), dpi=150)
    fig_pdf.patch.set_facecolor("#ffffff")
    ax = fig_pdf.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # 1. Encabezado corporativo azulado
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.04, 0.905),
            0.92,
            0.075,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor="#1E3A8A",
            edgecolor="none",
        )
    )
    ax.text(
        0.06,
        0.953,
        "CloudGuard PyME — Reporte Ejecutivo FinOps",
        fontsize=14.5,
        fontweight="bold",
        color="#FFFFFF",
        va="center",
        parse_math=False,
    )
    ax.text(
        0.06,
        0.922,
        f"Escenario: {params['escenario']}   |   Horizonte: {params['horizonte']} h (+{params['tau']} h cooldown)   |   Fecha: {fecha_str}",
        fontsize=8.3,
        color="#DBEAFE",
        va="center",
        parse_math=False,
    )

    # 2. Bloque de KPIs principales
    ax.text(
        0.04,
        0.880,
        "Indicadores Clave de Presupuesto y Riesgo",
        fontsize=10.5,
        fontweight="bold",
        color="#1E3A8A",
        parse_math=False,
    )
    kpis = [
        ("Presupuesto (CRB)", formatear_moneda(crb, moneda_cfg)),
        ("Gasto Final F(t)", formatear_moneda(gasto_final, moneda_cfg)),
        ("Consumo del CRB", f"{pct_crb:.1f}%"),
        ("Instante Crítico (t)", tc_txt),
        ("Estado de Alerta", estado_final),
    ]
    ancho_kpi = 0.172
    gap_kpi = 0.015
    for idx, (titulo_k, valor_k) in enumerate(kpis):
        x0 = 0.04 + idx * (ancho_kpi + gap_kpi)
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x0, 0.798),
                ancho_kpi,
                0.068,
                boxstyle="round,pad=0.004,rounding_size=0.01",
                facecolor="#EFF6FF",
                edgecolor="#93C5FD",
                linewidth=1.0,
            )
        )
        ax.text(
            x0 + ancho_kpi / 2.0,
            0.846,
            titulo_k,
            fontsize=7.3,
            fontweight="bold",
            color="#1E40AF",
            ha="center",
            va="center",
            parse_math=False,
        )
        ax.text(
            x0 + ancho_kpi / 2.0,
            0.818,
            valor_k,
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
            ha="center",
            va="center",
            parse_math=False,
        )

    # 3. Bloque de Acción FinOps Recomendada
    excede = bool(recomendacion["excede"])
    caja_bg = "#FFFBEB" if excede else "#ECFDF5"
    caja_borde = "#D97706" if excede else "#059669"
    titulo_rec = "#92400E" if excede else "#065F46"
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.04, 0.686),
            0.92,
            0.090,
            boxstyle="round,pad=0.005,rounding_size=0.01",
            facecolor=caja_bg,
            edgecolor=caja_borde,
            linewidth=1.1,
        )
    )
    texto_rec = _limpiar_texto_pdf(recomendacion["mensaje"])
    lineas_rec = textwrap.wrap(texto_rec, width=108)[:4]
    ax.text(
        0.055,
        0.761,
        "Recomendación Prescriptiva FinOps",
        fontsize=9.2,
        fontweight="bold",
        color=titulo_rec,
        va="center",
        parse_math=False,
    )
    ax.text(
        0.055,
        0.741,
        "\n".join(lineas_rec),
        fontsize=8.0,
        color="#1E293B",
        va="top",
        linespacing=1.35,
        parse_math=False,
    )

    # 4. Resumen de parámetros del modelo
    ax.text(
        0.04,
        0.664,
        "Parámetros del Modelo Ingresados",
        fontsize=10.5,
        fontweight="bold",
        color="#1E3A8A",
        parse_math=False,
    )
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.04, 0.562),
            0.92,
            0.088,
            boxstyle="round,pad=0.005,rounding_size=0.01",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            linewidth=1.0,
        )
    )
    c_cap_val = sim["hard_cap"]["c_cap"]
    c_cap_txt = (
        f"{formatear_moneda(c_cap_val, moneda_cfg)}/h"
        if c_cap_val is not None
        else "No requerido"
    )
    col_a = (
        f"• Presupuesto (CRB): {formatear_moneda(params['crb'], moneda_cfg)}\n"
        f"• Costo Fijo Base (b): {formatear_moneda(params['b'], moneda_cfg)}\n"
        f"• Costo Variable (m): {formatear_moneda(params['m'], moneda_cfg)}/h\n"
        f"• Moneda Activa: {params['moneda']}"
    )
    col_b = (
        f"• Amplitud Pico (A): {formatear_moneda(params['A'], moneda_cfg)}\n"
        f"• Frecuencia (B): {params['B']:.4f} rad/h\n"
        f"• Nivel Base (D): {formatear_moneda(params['D'], moneda_cfg)}\n"
        f"• Desfase Horario (C): {params['C']:.2f} rad"
    )
    col_c = (
        f"• Factor Bots (γ): {params['gamma_bot']:.2f}x\n"
        f"• Factor Caché (α): {params['alpha_cache']:.2f}x\n"
        f"• Cooldown (τ): {params['tau']} horas\n"
        f"• Techo Hard Cap: {c_cap_txt}"
    )
    for x_col, txt_col in ((0.055, col_a), (0.365, col_b), (0.680, col_c)):
        ax.text(
            x_col,
            0.638,
            txt_col,
            fontsize=8.0,
            color="#1E293B",
            va="top",
            linespacing=1.48,
            parse_math=False,
        )

    # 5. Gráfico principal embebido
    ax.text(
        0.04,
        0.534,
        "Proyección de Costo Acumulado F(t) y Trayectoria con Hard Cap",
        fontsize=10.5,
        fontweight="bold",
        color="#1E3A8A",
        parse_math=False,
    )
    ax_img = fig_pdf.add_axes([0.04, 0.055, 0.92, 0.465])
    ax_img.imshow(img_grafico)
    ax_img.axis("off")

    ax.text(
        0.50,
        0.025,
        "CloudGuard PyME · Análisis Cuantitativo FinOps",
        fontsize=8.0,
        color="#64748B",
        ha="center",
        va="center",
        parse_math=False,
    )

    pdf_buf = io.BytesIO()
    with PdfPages(pdf_buf) as pdf:
        pdf.savefig(fig_pdf)
    plt.close(fig_pdf)
    return pdf_buf.getvalue()


def escalar_valores_monetarios(
    valores: dict[str, float],
    moneda_origen: str,
    moneda_destino: str,
    tasa_clp_usd: float,
) -> dict[str, float]:
    """Escala los parámetros monetarios entre CLP ($) y USD (US$) según la tasa referencial."""
    if moneda_origen == moneda_destino:
        return dict(valores)
    tasa = max(1.0, float(tasa_clp_usd))
    factor = (1.0 / tasa) if moneda_destino == "USD (US$)" else tasa
    decimales = int(MONEDAS[moneda_destino]["decimales"])
    return {
        clave: round(float(valor) * factor, max(decimales, 2))
        for clave, valor in valores.items()
    }


def convertir_moneda() -> None:
    """Convierte automáticamente los parámetros monetarios al alternar entre CLP y USD."""
    moneda_nueva = st.session_state["moneda"]
    moneda_anterior = st.session_state.get("moneda_anterior", moneda_nueva)
    if moneda_nueva == moneda_anterior:
        return

    tasa = max(1.0, float(st.session_state.get("tasa_clp_usd", 950.0)))
    actuales = {k: float(st.session_state[k]) for k in CLAVES_MONETARIAS}
    convertidos = escalar_valores_monetarios(actuales, moneda_anterior, moneda_nueva, tasa)
    for clave, valor in convertidos.items():
        st.session_state[clave] = valor

    st.session_state["moneda_anterior"] = moneda_nueva
    if st.session_state.get("ultimo_archivo_calibrado") is not None:
        st.session_state["b_en_ultima_calibracion"] = float(st.session_state["b"])


def inicializar_estado_sidebar() -> None:
    """Inicializa los valores por defecto del estado de sesión a partir del preset recomendado."""
    preset_inicial = "CyberDay Estándar (Recomendado)"
    if "preset_seleccionado" not in st.session_state:
        st.session_state["preset_seleccionado"] = preset_inicial
        for clave, valor in PRESETS[preset_inicial].items():
            st.session_state[clave] = valor
    st.session_state.setdefault("tasa_clp_usd", 950.0)
    st.session_state.setdefault("moneda_anterior", PRESETS[preset_inicial]["moneda"])
    st.session_state.setdefault("ultimo_archivo_calibrado", None)
    st.session_state.setdefault("b_en_ultima_calibracion", None)
    st.session_state.setdefault("hard_cap_aplicado", False)

    pendiente = st.session_state.pop("calibracion_pendiente", None)
    if pendiente:
        for clave, valor in pendiente.items():
            st.session_state[clave] = valor


def aplicar_preset() -> None:
    """Actualiza los parámetros del sidebar cuando el usuario cambia el escenario preconfigurado."""
    nombre_preset = st.session_state["preset_seleccionado"]
    for clave, valor in PRESETS[nombre_preset].items():
        st.session_state[clave] = valor
    st.session_state["moneda_anterior"] = PRESETS[nombre_preset]["moneda"]
    st.session_state["hard_cap_aplicado"] = False


def estilizar_alerta(valor: str) -> str:
    """Retorna CSS de color de fondo y texto para la columna Estado de Alerta."""
    bg = COLORES_ALERTA.get(valor, "")
    fg = TEXTO_ALERTA.get(valor, "")
    if bg:
        return f"background-color: {bg}; color: {fg}; font-weight: 600;"
    return ""


# ---------------------------------------------------------------------------
# Interfaz principal de Streamlit
# ---------------------------------------------------------------------------
def main() -> None:
    inicializar_estado_sidebar()

    # --- Sidebar ordenado y compacto ---
    with st.sidebar:
        st.title("⚙️ Configuración del Evento")
        st.selectbox(
            "Escenario Base",
            options=list(PRESETS.keys()),
            key="preset_seleccionado",
            on_change=aplicar_preset,
            help="Elige un perfil típico para probar al instante o personaliza los valores abajo.",
        )
        moneda = st.radio(
            "Moneda",
            options=list(MONEDAS.keys()),
            horizontal=True,
            key="moneda",
            on_change=convertir_moneda,
        )
        moneda_cfg = MONEDAS[moneda]
        st.number_input(
            "Tipo de cambio (CLP / USD)",
            min_value=1.0,
            step=10.0,
            format="%.2f",
            key="tasa_clp_usd",
            help="Tasa usada al convertir valores entre pesos chilenos y dólares.",
        )

        horizonte_horas = st.slider(
            "Duración del evento (T, horas)",
            min_value=72,
            max_value=168,
            step=1,
            key="horizonte",
            help="Duración total entre 3 días (72 h) y 7 días (168 h).",
        )
        st.caption(f"Equivale a {horizonte_horas / 24.0:.1f} días de campaña")

        with st.expander("1. Presupuesto y Costos Base (CRB, b, m)", expanded=True):
            crb = st.number_input(
                "Presupuesto Máximo (CRB)",
                min_value=1.0,
                step=50_000.0 if moneda == "CLP ($)" else 100.0,
                format="%.2f",
                key="crb",
                help="Tope total de dinero asignado para el evento (Cloud Resource Budget).",
            )
            b = st.number_input(
                "Costo Fijo Inicial / Base (b)",
                min_value=0.0,
                step=500.0 if moneda == "CLP ($)" else 10.0,
                format="%.2f",
                key="b",
                help="Base por hora que pagas sí o sí (almacenamiento, licencias e IPs).",
            )
            m = st.number_input(
                "Crecimiento por Hora de Servidores (m)",
                min_value=0.0,
                step=10.0 if moneda == "CLP ($)" else 1.0,
                format="%.2f",
                key="m",
                help="Cuánto sube el costo por hora a medida que se acumulan sesiones y datos.",
            )

        with st.expander("2. Ciclos de Demanda Diaria (A, B, D, C)", expanded=False):
            A = st.number_input(
                "Variación en Hora Punta vs. Madrugada (A)",
                min_value=0.0,
                step=250.0 if moneda == "CLP ($)" else 10.0,
                format="%.2f",
                key="A",
                help="Amplitud de subida en horas pico respecto al promedio diario.",
            )
            B = st.number_input(
                "Frecuencia de Ciclos (B)",
                min_value=0.01,
                max_value=2.0,
                step=0.01,
                format="%.4f",
                key="B",
                help="Frecuencia angular en rad/h. 0.2618 equivale a un ciclo completo cada 24 horas.",
            )
            periodo_h = (2.0 * np.pi) / max(float(B), 0.01)
            st.caption(f"Ciclo diario repetido cada {periodo_h:.1f} horas")
            D = st.number_input(
                "Costo Promedio de Demanda Diaria (D)",
                min_value=0.0,
                step=250.0 if moneda == "CLP ($)" else 10.0,
                format="%.2f",
                key="D",
                help="Nivel promedio horario sobre el que oscilan los picos de tráfico.",
            )
            C = st.slider(
                "Desfase Horario del Pico (C)",
                min_value=-3.14,
                max_value=3.14,
                step=0.1,
                key="C",
                help="Mueve la hora del día en que ocurre el pico de tráfico.",
            )

        with st.expander("3. Riesgos Operacionales (γ, α, τ)", expanded=False):
            gamma_bot = st.slider(
                "Tráfico de Bots / Scraping (γ)",
                min_value=1.00,
                max_value=3.00,
                step=0.05,
                key="gamma_bot",
                help="1.00x = sin bots; 1.20x = +20% de carga extra por tráfico automatizado.",
            )
            alpha_cache = st.slider(
                "Fallas de Caché / Cache Miss (α)",
                min_value=1.00,
                max_value=2.50,
                step=0.05,
                key="alpha_cache",
                help="1.00x = caché óptima; valores mayores aumentan el cómputo necesario.",
            )
            tau = st.slider(
                "Retardo de Apagado Post-Pico (τ, horas)",
                min_value=0,
                max_value=24,
                step=1,
                key="tau",
                help="Horas extra en que los servidores siguen cobrando antes de apagarse (cooldown).",
            )
            modo_tau = st.selectbox(
                "Criterio de retención (τ)",
                options=list(MODOS_COOLDOWN),
                index=0,
            )

        with st.expander("4. Calibrar con tus Datos (CSV / Excel)", expanded=False):
            st.caption("Sube un historial de costos por hora para ajustar automáticamente A, B y D.")
            st.download_button(
                label="⬇️ Descargar plantilla CSV de ejemplo",
                data=generar_plantilla_csv_ejemplo(float(b)),
                file_name="plantilla_cyberday_72h.csv",
                mime="text/csv",
                width="stretch",
            )
            archivo_subido = st.file_uploader(
                "Cargar histórico (.csv o .xlsx)",
                type=["csv", "xlsx"],
                key="uploader_historico",
                help="Debe contener columnas de hora, usuarios concurrentes y costo en la nube.",
            )

            if archivo_subido is not None:
                b_para_calibrar = float(b)
                huella_archivo = (archivo_subido.name, int(archivo_subido.size))
                try:
                    df_hist = leer_archivo_historico(
                        archivo_subido.name, archivo_subido.getvalue()
                    )
                    calibracion_actual = calibrar_desde_dataframe_historico(
                        df_hist, b_actual=b_para_calibrar
                    )
                    recalibrar_manual = st.button(
                        "🔄 Recalibrar con archivo",
                        width="stretch",
                    )
                    archivo_nuevo = (
                        st.session_state.get("ultimo_archivo_calibrado") != huella_archivo
                    )
                    cambio_b = (
                        st.session_state.get("b_en_ultima_calibracion") != b_para_calibrar
                    )
                    if archivo_nuevo or cambio_b or recalibrar_manual:
                        st.session_state["ultimo_archivo_calibrado"] = huella_archivo
                        st.session_state["b_en_ultima_calibracion"] = b_para_calibrar
                        st.session_state["calibracion_pendiente"] = {
                            "A": calibracion_actual["A"],
                            "D": calibracion_actual["D"],
                            "B": calibracion_actual["B"],
                        }
                        st.rerun()

                    st.success(
                        f"✅ Calibrado ({calibracion_actual['filas']} h): "
                        f"A = {calibracion_actual['A']:,.2f} | "
                        f"D = {calibracion_actual['D']:,.2f} | "
                        f"B = {calibracion_actual['B']:.4f}"
                    )
                except Exception as exc:
                    st.error(f"Error al procesar el archivo histórico: {exc}")
            else:
                st.session_state["ultimo_archivo_calibrado"] = None
                st.session_state["b_en_ultima_calibracion"] = None

    # --- Ejecución de la simulación ---
    sim_base = ejecutar_simulacion(
        horizonte_horas=horizonte_horas,
        crb=crb,
        b=b,
        m=m,
        A=A,
        B=B,
        C=C,
        D=D,
        gamma_bot=gamma_bot,
        alpha_cache=alpha_cache,
        tau=tau,
        modo_tau=modo_tau,
    )

    hard_cap_disponible = bool(sim_base["hard_cap"]["activo"])
    cap_aplicado = bool(st.session_state.get("hard_cap_aplicado", False)) and hard_cap_disponible
    sim = aplicar_hard_cap_en_simulacion(sim_base, crb=crb) if cap_aplicado else sim_base

    critico = sim["critico"]
    f_acum_final = float(sim["f_acumulado"][-1])
    f_acum_base_final = float(sim["f_acumulado_base"][-1])
    sobrecosto_externo = f_acum_final - f_acum_base_final
    delta_crb = f_acum_final - crb
    porcentaje_final = (f_acum_final / crb) * 100.0 if crb > 0 else 0.0
    dec = int(moneda_cfg["decimales"])

    # --- Encabezado limpio y accesible ---
    st.title("☁️ CloudGuard PyME: Predictor de Sobrecostos en la Nube")
    st.markdown(
        "Simulador **FinOps** para eventos de alta demanda (CyberDay, Navidad): "
        "proyecta cuándo se agotará tu presupuesto cloud y calcula el límite de capacidad "
        "necesario para evitar sobrecostos."
    )
    with st.expander("ℹ️ ¿Cómo usar este simulador?", expanded=False):
        st.markdown(
            "1. **Configura tu evento** en el panel izquierdo: define tu presupuesto (**CRB**) y escenario (o sube un archivo CSV/Excel en la sección 4).\n"
            "2. **Revisa la alerta de riesgo:** si la curva azul cruza la línea roja punteada, el indicador **Agotamiento (t crítico)** señala la hora exacta en que se termina el dinero.\n"
            "3. **Aplica el límite recomendado:** presiona **🛡️ Aplicar techo máximo sugerido** para simular el tope máximo horario de servidores y descarga tu **Reporte PDF** ejecutivo."
        )

    # --- Banner ejecutivo conciso (sin signos '$' que interfieran con Markdown) ---
    if cap_aplicado:
        c_cap_activo = sim_base["hard_cap"]["c_cap"]
        ahorro_activo = sim_base["hard_cap"]["ahorro_total"]
        st.success(
            f"🛡️ **Techo máximo aplicado ({formatear_sin_dolar(c_cap_activo, moneda_cfg)}/h):** "
            f"gasto contenido en **{formatear_sin_dolar(f_acum_final, moneda_cfg)}** "
            f"({porcentaje_final:.1f}% del CRB), evitando **{formatear_sin_dolar(ahorro_activo, moneda_cfg)}** de sobrecosto."
        )
    elif critico["alcanzado"]:
        t_discreto = critico["t_discreto"]
        t_exacto = critico["t_exacto"]
        st.error(
            f"🚨 **Presupuesto agotado en la hora {t_discreto} ({t_exacto:.2f} h · {formatear_tiempo_calendario(t_exacto)}).** "
            f"Sin un límite de capacidad, el gasto final llegará a **{formatear_sin_dolar(f_acum_final, moneda_cfg)}** "
            f"({porcentaje_final:.1f}% del CRB)."
        )
    elif porcentaje_final >= 75.0:
        st.warning(
            f"⚠️ **Alerta preventiva:** el gasto proyectado alcanza el **{porcentaje_final:.1f}%** "
            f"del CRB ({formatear_sin_dolar(f_acum_final, moneda_cfg)}) sin superar el límite."
        )
    else:
        st.success(
            f"✅ **Operación bajo control:** consumo proyectado de "
            f"**{formatear_sin_dolar(f_acum_final, moneda_cfg)}** ({porcentaje_final:.1f}% del CRB)."
        )

    # --- 4 Métricas amplias y legibles ---
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            label="Presupuesto (CRB)",
            value=formatear_moneda(crb, moneda_cfg, con_sufijo=False),
            delta=f"Tope en {moneda_cfg['sufijo']}",
            delta_color="off",
        )
    with col2:
        st.metric(
            label="Gasto Final Proyectado",
            value=formatear_moneda(f_acum_final, moneda_cfg, con_sufijo=False),
            delta=f"{delta_crb:+,.{dec}f} ({porcentaje_final:.1f}% CRB)",
            delta_color="inverse",
        )
    with col3:
        if critico["alcanzado"]:
            st.metric(
                label="Agotamiento (t crítico)",
                value=f"Hora {critico['t_discreto']} ({critico['t_exacto']:.2f} h)",
                delta=formatear_tiempo_calendario(critico["t_exacto"]),
                delta_color="off",
            )
        else:
            st.metric(
                label="Agotamiento (t crítico)",
                value="No alcanzado",
                delta="Techo máximo aplicado" if cap_aplicado else "Dentro de presupuesto",
                delta_color="off",
            )
    with col4:
        if cap_aplicado:
            ahorro_val = sim_base["hard_cap"]["ahorro_total"]
            st.metric(
                label="Sobrecosto Evitado",
                value=f"+{formatear_moneda(ahorro_val, moneda_cfg, con_sufijo=False)}",
                delta=f"Tope {formatear_moneda(sim_base['hard_cap']['c_cap'], moneda_cfg, con_sufijo=False)}/h",
                delta_color="off",
            )
        else:
            signo_ext = "+" if sobrecosto_externo >= 0 else "-"
            st.metric(
                label="Impacto Riesgos Ext.",
                value=f"{signo_ext}{formatear_moneda(abs(sobrecosto_externo), moneda_cfg, con_sufijo=False)}",
                delta=f"Bots {gamma_bot:.2f}x · Caché {alpha_cache:.2f}x · τ={tau}h",
                delta_color="off",
            )

    # --- Recomendación Prescriptiva FinOps + Botón Aplicar límite C cap ---
    recomendacion = generar_recomendacion_finops(
        gasto_final=float(sim_base["f_acumulado"][-1]),
        crb=crb,
        duracion_horas=horizonte_horas,
        tau=tau,
        moneda_cfg=moneda_cfg,
        c_cap=sim_base["hard_cap"]["c_cap"],
        pico_horario=float(np.max(sim_base["c_efectivo"])),
    )
    recomendacion_pdf = recomendacion
    if hard_cap_disponible:
        col_rec, col_btn = st.columns([3.0, 1.7], vertical_alignment="center")
        with col_rec:
            if cap_aplicado:
                c_cap_val = sim_base["hard_cap"]["c_cap"]
                ahorro_val = sim_base["hard_cap"]["ahorro_total"]
                msg_aplicado = (
                    f"🛡️ **Techo máximo aplicado ({formatear_sin_dolar(c_cap_val, moneda_cfg)}/h):** "
                    f"el gasto final queda contenido en **{formatear_sin_dolar(f_acum_final, moneda_cfg)}**, "
                    f"evitando **{formatear_sin_dolar(ahorro_val, moneda_cfg)}** de sobrecosto."
                )
                st.success(msg_aplicado)
                recomendacion_pdf = {
                    **recomendacion,
                    "excede": False,
                    "mensaje": (
                        f"Techo máximo aplicado ({formatear_moneda(c_cap_val, moneda_cfg)}/h): "
                        f"gasto final contenido en {formatear_moneda(f_acum_final, moneda_cfg)}, "
                        f"evitando {formatear_moneda(ahorro_val, moneda_cfg)} de sobrecosto."
                    ),
                }
            else:
                st.warning(recomendacion["mensaje"])
        with col_btn:
            if cap_aplicado:
                if st.button("↩️ Quitar techo máximo", type="secondary", width="stretch"):
                    st.session_state["hard_cap_aplicado"] = False
                    st.rerun()
            else:
                if st.button("🛡️ Aplicar techo máximo sugerido", type="primary", width="stretch"):
                    st.session_state["hard_cap_aplicado"] = True
                    st.rerun()
    else:
        st.success(recomendacion["mensaje"])

    # --- Gráficos organizados en pestañas limpias ---
    tab_acum, tab_desc = st.tabs(
        [
            "📈 Proyección de Gasto vs. Presupuesto F(t)",
            "🔍 Costo por Hora y Techo de Capacidad C(t)",
        ]
    )

    with tab_acum:
        st.caption(
            "Evolución de tu factura acumulada hora a hora frente al presupuesto límite (línea roja) "
            "y el ahorro obtenido al limitar la capacidad máxima (línea verde)."
        )
        fig_acum = generar_grafico_acumulado(
            sim=sim,
            crb=crb,
            horizonte_horas=horizonte_horas,
            tau=tau,
            moneda_cfg=moneda_cfg,
        )
        st.pyplot(fig_acum, width="stretch")
        plt.close(fig_acum)

    with tab_desc:
        st.caption(
            "Desglose del gasto por hora: crecimiento base (azul claro), ciclos diarios de tráfico (naranja), "
            "costo total horario (azul) y recorte aplicado por el techo Hard Cap (verde)."
        )
        fig_desc = generar_grafico_descomposicion(
            sim=sim,
            horizonte_horas=horizonte_horas,
            tau=tau,
            moneda_cfg=moneda_cfg,
        )
        st.pyplot(fig_desc, width="stretch")
        plt.close(fig_desc)

        with st.expander("📐 Detalle Matemático del Modelo (f(t), g(t), C(t) y F(t))", expanded=False):
            eq_col1, eq_col2 = st.columns(2)
            with eq_col1:
                st.caption("Tendencia lineal de costo base más crecimiento operacional:")
                st.latex(rf"f(t) = ({alpha_cache:.2f} \cdot {m:,.2f} \cdot t) + {b:,.2f}")
                st.caption("Onda trigonométrica de demanda diaria amplificada por bots:")
                st.latex(
                    rf"g(t) = {gamma_bot:.2f} \cdot {A:,.2f} \cdot \sin({B:.4f} \cdot t + {C:.2f}) + {D:,.2f}"
                )
            with eq_col2:
                st.caption("Costo instantáneo por hora (suma de funciones):")
                st.latex(r"C(t) = f(t) + g(t)")
                st.caption("Factura acumulada considerando latencia de apagado:")
                st.latex(
                    rf"F(t) = \sum_{{k=1}}^{{t}} C_{{\text{{ef}}}}(k), \quad t \in [1, {horizonte_horas + tau}\text{{ h}}]"
                )

            if sim["hard_cap"]["activo"]:
                c_cap_val = sim["hard_cap"]["c_cap"]
                st.caption("Función por tramos al activar el límite máximo de capacidad (Hard Cap):")
                st.latex(
                    rf"C_{{\text{{opt}}}}(t) = \min\left(C(t),\; C_{{\text{{cap}}}}\right), \quad "
                    rf"C_{{\text{{cap}}}} = {c_cap_val:,.{dec}f}\text{{ {moneda_cfg['sufijo']}/h}}"
                )

    # --- Tabla de Simulación Hora a Hora ---
    st.subheader("📊 Simulación Detallada Hora a Hora")
    st.caption(
        "Base f(t) + Estacional g(t) = Integrado C(t) · Efectivo C ef(t) incluye retardo de apagado · "
        "Acumulado F(t) es el total gastado hasta esa hora."
    )
    df_sim = sim["df"]

    col_filtro, col_csv, col_pdf = st.columns([2.6, 1.0, 1.1], vertical_alignment="bottom")
    with col_filtro:
        estados_disponibles = list(COLORES_ALERTA.keys())
        estados_filtrados = st.multiselect(
            "Filtrar por Estado de Alerta",
            options=estados_disponibles,
            default=estados_disponibles,
        )
    with col_csv:
        csv_bytes = df_sim.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Exportar CSV",
            data=csv_bytes,
            file_name="cloudguard_pyme_simulacion.csv",
            mime="text/csv",
            width="stretch",
        )
    with col_pdf:
        params_reporte = {
            "escenario": st.session_state.get("preset_seleccionado", "Personalizado"),
            "moneda": moneda,
            "horizonte": horizonte_horas,
            "crb": crb,
            "b": b,
            "m": m,
            "A": A,
            "B": B,
            "C": C,
            "D": D,
            "gamma_bot": gamma_bot,
            "alpha_cache": alpha_cache,
            "tau": tau,
        }
        st.download_button(
            label="📄 Exportar Reporte PDF",
            data=lambda: generar_reporte_pdf(
                sim=sim,
                params=params_reporte,
                recomendacion=recomendacion_pdf,
                moneda_cfg=moneda_cfg,
            ),
            file_name="cloudguard_pyme_reporte_ejecutivo.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )

    df_vista = df_sim[df_sim["Alerta"].isin(estados_filtrados)].copy()
    styler = construir_styler_tabla(df_vista, moneda_cfg)
    st.dataframe(styler, width="stretch", height=420, hide_index=True)


if __name__ == "__main__":
    main()
