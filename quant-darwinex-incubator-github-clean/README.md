# quant-darwinex-incubator (`v1.0-research-archive`)

Motor modular multi-activo de investigación cuantitativa, simulación contable realista, auditoría estadística anti-sobreajuste e infraestructura de Paper Trading en **Python 3.11+** (`asyncio`, `httpx`, Pydantic v2, SQLite WAL y FastAPI en puerto `8002`), diseñado bajo restricción de **costo fijo $0/mes** y disciplina cuantitativa estricta sin LLMs gobernando decisiones.

> **Estado del archivo (`v1.0-research-archive`)**: Repositorio congelado como archivo de investigación e ingeniería cuantitativa. **Sin despliegue de capital real** (`DRY_RUN` / candado `NO-GO` del Gatekeeper activo). Las bases de datos SQLite (`data/`) y archivos `.env` están excluidos intencionalmente; todos los resultados reportados abajo corresponden a ejecuciones verificadas sobre datos históricos gratuitos reales persistidos localmente durante la investigación.

---

## 1. Arquitectura y principios de diseño

- **Pipeline determinista de 6 agentes** (`agents/`): `Scout -> Filter -> Analyst -> Risk -> Executor -> Logger`, con persistencia transaccional idempotente en **SQLite WAL** (`core/storage.py`).
- **Cero look-ahead bias**: toda señal generada al cierre de la barra `t` se ejecuta estrictamente en la apertura de `t + 1` (`next_open`), con pruebas automatizadas de invarianza causal sobre mutaciones futuras.
- **Modelado realista de ejecución y microestructura**:
  - **ETFs EE. UU. (`etf_daily`)**: calendario RTH `America/New_York` con manejo DST (`core/calendar.py`), ajuste por retorno total (`adj_close / close`), slippage de `1.5` ticks por lado, tarifas `ibkr_fixed` (`$1.00` mín.) e `ibkr_tiered` (`$0.35` mín.), banda muerta de rebalanceo y estacionamiento opcional de efectivo ocioso en T-Bills (`BIL`).
  - **FX G10 (`fx_g10`)**: reloj de servidor MT5 y London Fix `16:00 Europe/London` inmune a desfases DST (`core/mt5_clock.py`), corte diario `17:00 America/New_York` (sin velas fantasma de domingo), spreads reales Bid/Ask históricos de Dukascopy, comisión Darwinex `0.50 pb` round-trip, swaps asimétricos con markup LP (`105–130 pb/año`), triple swap en jueves para `USDCAD` y miércoles en el resto, cláusula de mínimo `-$0.01`, neteo multi-sleeve y gobernador físico de micro-lotes (`0.01` lotes, tope direccional/USD-neutral y cortacircuitos en `$925` para cuentas de `$1,000`).
- **Motor de riesgo estilo Darwinex (45 días activos)**: ventana móvil causal de 45 días **excluyendo días planos en efectivo** (`core/risk_engine.py`) para controlar volatilidad objetivo y VaR mensual al 95% sin explosión de apalancamiento en estrategias dispersas.
- **Auditoría estadística implacable (`validation/`)**:
  - Sharpe sobre exceso de retorno (`r - r_f` usando `BIL` en ETFs; `r_f = 0.0` en CFDs FX no fondeados donde el diferencial de tasas ya está en el swap), Calmar y Recovery Factor separados explícitamente.
  - **PSR** y **Deflated Sharpe Ratio (DSR)** con corrección de autocorrelación **AR(1)** y libro contable de ensayos aislados por pista (`research_trials.track`).
  - **CUSUM mensual winsorizado** (`±3 sigma`, rojo `k=0.25, H=3.5`; alerta amarilla `k=0.15, H=2.5` con reducción de riesgo al 50%).
  - **Meseta paramétrica `±20%`** (caída máxima tolerada `<= 25%` frente a vecinos).
  - **Block-Bootstrap Monte Carlo** (`5` días, `2,000` trayectorias) y simulador **DarwinIA SILVER** (ventana móvil de 6 meses `67% / 22% / 11%` + bonos de antigüedad + criterio auxiliar GOLD).
- **Seguridad y Paper Trading (`brokers/`, `runtime/`)**:
  - `IBKRPaperAdapter` rechaza explícitamente puertos Live (`7496`, `4001`), permitiendo únicamente puertos Paper (`7497`, `4002`).
  - `MT5ZeroMQAdapter` (REQ/REP JSON con timeouts) y `MockPaperBroker` determinista para pruebas offline.
  - Reconciliador de estado (`broker = source of truth`), 4 kill-switches (`MAX_DRAWDOWN`, `CUSUM_DECAY`, `ANOMALOUS_SLIPPAGE`, `FEED_STALE_OR_DISCONNECTED`) y candado obligatorio que impide arrancar contra `ibkr_paper` o `mt5_zmq` si el último veredicto en `validation_runs` es `NO-GO`.

---

## 2. Estructura del repositorio

```text
quant-darwinex-incubator/
├── .env.example            # Plantilla de configuración sin secretos
├── .gitignore              # Exclusión estricta de .env, .venv/, data/, *.db y cachés
├── pyproject.toml          # Configuración pytest (asyncio_mode = "auto")
├── requirements.txt        # Dependencias Python 3.11+
├── config/                 # Settings Pydantic v2 tipados
├── core/                   # Modelos, SQLite WAL, calendarios RTH/MT5, costos FX, riesgo y backtester
├── providers/              # Ingesta gratuita: Yahoo, Alpaca IEX, Dukascopy .bi5, CFTC TFF, bancos centrales y VIX
├── agents/                 # 6 agentes: scout, filter, analyst, risk, executor, logger
├── strategies/             # Sleeves ETF (intraday, MR, trend, weekly macro) y FX G10 (CFTC, EOM Fix, Carry+Mom, TSMOM)
├── validation/             # Métricas, DSR AR(1), Monte Carlo 5d, CUSUM mensual, DarwinIA 6m, meseta ±20%, Gatekeeper
├── brokers/                # Adaptadores Paper intercambiables (Mock, IBKR Paper, MT5 ZeroMQ)
├── runtime/                # Orquestador 24/5, reconciliador de estado y guardas kill-switch
├── api/                    # API FastAPI + dashboard editorial HTML en puerto 8002
├── scripts/                # CLIs de ingesta histórica, simulación, investigación (v2/v3/FX) y paper runner
└── tests/                  # 78 pruebas pytest 100% offline (contratos, anti-lookahead, microestructura y API)
```

---

## 3. Reproducción local (Windows PowerShell)

### Instalación y verificación offline (78 pruebas)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env

# Suite completa 100% offline (no requiere red ni API keys)
pytest -v
```

### Ingesta gratuita de datos históricos y scripts de investigación

```powershell
# 1) ETFs EE. UU. (Yahoo Finance gratuito -> data/quant_incubator.db)
python -m scripts.ingest_mvp
python -m scripts.ingest_v3_universe

# 2) FX G10 gratuito (Dukascopy .bi5, CFTC TFF, bancos centrales G10, VIX/VXV, índices locales)
python -m scripts.ingest_fx_step1

# 3) Auditorías estadísticas offline sobre SQLite WAL
python -m scripts.run_step3_validation
python -m scripts.run_v2_research
python -m scripts.run_v3_research
python -m scripts.run_math_patch_audit
python -m scripts.run_fx_step2_research
python -m scripts.run_fx_step2_5_research
python -m scripts.run_fx_step2_6_research
```

### Dashboard y API FastAPI (puerto `8002`)

```powershell
uvicorn api.app:app --host 127.0.0.1 --port 8002
```

Endpoints principales:
- `GET /` — Dashboard editorial de cobertura, auditorías, mesetas y sesiones Paper.
- `GET /health` — Estado del servicio y confirmación de modo `WAL` en SQLite.
- `GET /api/v1/data/coverage` y `GET /api/v1/fx/coverage` — Cobertura histórica y conteo de ensayos por pista (`etf_legacy`, `fx_g10`).
- `GET /api/v1/validations/latest` y `GET /api/v1/validations/{val_id}` — Veredictos calibrados, compuertas y detalle de validación.
- `GET /api/v1/paper/status` y `GET /api/v1/paper/readiness` — Estado de incubación y candados de promoción.

---

## 4. Resumen de resultados verificados (auditoría honesta)

Los experimentos se ejecutaron sobre un repositorio local de SQLite WAL con datos históricos gratuitos verificados (`13` ETFs / `40,284` barras OHLCV; `8` pares FX G10 / `415,101` barras Bid/Ask `2019-01`..`2026-12`; `6` contratos CFTC TFF / `3,132` filas; `7` tasas de bancos centrales / `17,688` filas; `VIXCLS`/`VXVCLS` / `5,052` filas; `7` índices bursátiles locales / `17,507` filas).

**Contabilidad de ensayos acumulados (`research_trials`)**:
- Pista `etf_legacy`: **20 ensayos** (8 entradas de auditoría).
- Pista `fx_g10`: **12 / 15 ensayos** (12 configuraciones fijas sin re-optimización Walk-Forward).

### Pista `etf_daily` (`etf_legacy` — exceso sobre `BIL`)

| Estrategia (re-auditoría Paso 0) | Veredicto | CAGR | Vol | MaxDD | Sharpe exc. `BIL` | Calmar | Rec.F | WFE | PSR | DSR AR(1) | DarwinIA 6m | CUSUM máx. | Meseta `±20%` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `weekly_macro_momentum_1d` | **NO-GO** | +6.92% | 9.36% | 7.42% | +0.31 | 0.93 | 4.43 | 0.83 | 0.742 | 0.063 (`N=14`) | 67.5 | 1.96 | FAIL (`35%`) |
| `equity_long_mr_1d` | **NO-GO** | +6.40% | 6.17% | 5.51% | +0.32 | 1.16 | 5.11 | 1.00 | 0.768 | 0.005 (`N=16`) | 68.2 | 3.97 | FAIL (`142%`) |
| `v3_macro_orthogonal_1d` | **NO-GO** | +6.20% | 8.87% | 7.48% | +0.22 | 0.83 | 3.64 | 1.06 | 0.677 | 0.026 (`N=18`) | 66.6 | 2.34 | FAIL (`58%`) |

**Hallazgo clave (`etf_legacy`)**: las estrategias diarias de ETFs generaron retornos nominales positivos (+6.2% a +6.9% CAGR), pero gran parte del rendimiento provino de la tasa libre de riesgo de T-Bills (`BIL`). Al medir correctamente el Sharpe en **exceso sobre `BIL`**, aplicar **DSR AR(1)** sobre `N=14..20` ensayos y exigir estabilidad en meseta `±20%`, ninguna alcanzó el umbral `etf_daily` (`Sharpe >= 0.75`, `PSR >= 0.95`, `DSR >= 0.80`).

### Pista `fx_g10` (CFDs FX no fondeados, `r_f = 0.0`, costos y swaps Darwinex)

| Estrategia | Iteración | Veredicto | CAGR | Vol | MaxDD | `SR_FX` | Calmar | Rec.F | WFE | PSR | DSR AR(1) | DarwinIA 6m | CUSUM máx. | Meseta `±20%` |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `fx_s2_eom_fix` *(ref. `r_f=0.0`)* | FX-2 / 2.5 | **NO-GO** | +0.39% | 0.78% | 1.55% | +0.50 | 0.25 | 2.09 | 0.74 | — | — | 58.8 | 0.56 | Plana (`<1%`) |
| `fx_s3_carry_mom_weekly` | FX-2.5 | **NO-GO** | +0.61% | 3.78% | 7.08% | +0.18 | 0.09 | 0.72 | 0.90 | 0.690 | 0.200 (`N=7`) | 58.4 | 2.75 | FAIL (`155%`) |
| `fx_combo_s2_s3_weekly` | FX-2.5 | **NO-GO** | +1.06% | 3.92% | 6.66% | +0.29 | 0.16 | 1.36 | 0.88 | 0.787 | 0.272 (`N=8`) | 59.1 | 2.42 | FAIL (`99%`) |
| `fx_live1k_s2_s3_weekly` (`$1k`) | FX-2.5 | **NO-GO** | +1.84% | 4.71% | 7.15% | +0.41 | 0.26 | 2.28 | 0.88 | 0.885 | 0.366 (`N=9`) | 59.9 | 4.26 | FAIL (`92%`) |
| `fx_s3_tsmom_weekly` | FX-2.6 | **NO-GO** | -2.35% | 8.08% | 25.52% | -0.25 | 0.00 | 0.00 | 0.00 | 0.231 | 0.010 (`N=10`) | 49.7 | 12.03 | FAIL (`base<=0`) |
| `fx_combo_s2_tsmom_weekly` | FX-2.6 | **NO-GO** | -2.02% | 7.99% | 24.35% | -0.22 | 0.00 | 0.00 | 0.00 | 0.265 | 0.012 (`N=11`) | 50.2 | 10.72 | FAIL (`base<=0`) |
| `fx_live1k_s2_tsmom_weekly` (`$1k`) | FX-2.6 | **NO-GO** | -0.98% | 3.48% | 13.72% | -0.26 | 0.00 | 0.00 | 0.00 | 0.211 | 0.005 (`N=12`) | 55.7 | 6.63 | FAIL (`base<=0`) |

**Hallazgos clave (`fx_g10`)**:
- **Por qué todas las carteras quedaron en `NO-GO` honesto**:
  - `fx_s1_cftc_tff` (inventario de dealers CFTC) fue negativo neto (`17%` pares rentables) bajo spreads y swaps reales.
  - `fx_s3_carry_mom_weekly` fue ligeramente positivo neto (`+5.12%` en 8 años), pero concentrado en `USDJPY`, con volatilidad comprimida (`3.78%`) al permanecer 48.4% de los días en `AMBER/RED` y colapso en meseta `±20%` (`155%`).
  - `fx_s3_tsmom_weekly` (20/60/120d con compuerta solo de choques extremos) logró el objetivo de volatilidad (`8.08%`) y correlación casi nula frente a S2 (`+0.0096`), pero mostró prima spot negativa (`-17.85%` neto) agravada por swaps negativos (`-$461` con markup LP Darwinex) y fricción de spread/stops (`2.0 * ATR_20d`). En simulación de cuenta real de `$1,000`, el cortacircuitos de `$925` detuvo la caída en `$922.08` sin perforar el piso mensual de `$900`.
- **Único sleeve con señal positiva estable**: **`fx_s2_eom_fix`** (reversión post-fix de fin de mes `16:00 Europe/London` condicionada al diferencial bursátil local `T-1`, escudo anti-triple-swap y penalización adicional WMR) obtuvo `SR_FX = +0.50` (`r_f = 0.0`), `67%` de pares rentables, `WFE = 0.74`, baja rotación (`6.7x/año`) y meseta `±20%` plana. Por sí solo tiene baja frecuencia y volatilidad (`0.78%` anual), insuficientes para superar las compuertas institucionales (`SR_FX >= 0.90`, `Calmar >= 0.90`, `Rec.F >= 4.0`, `DSR >= 0.85`).

---

## 5. Aviso de uso y alcance

Este software se publica exclusivamente como **archivo de investigación cuantitativa e ingeniería de sistemas**. No constituye asesoría financiera ni una estrategia lista para operar dinero real. El candado `REQUIRE_GO_VERDICT=true` permanece habilitado por defecto para impedir la ejecución automática frente a brókeres reales mientras no exista una validación `GO` verificada.
