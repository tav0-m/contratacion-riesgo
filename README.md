# Priorización de riesgo en contratación pública (SECOP II, Colombia)

Colombia firma cerca de **un millón de contratos públicos al año**. Los organismos de control no
pueden revisarlos todos. Este proyecto construye un sistema que **prioriza** qué contratos revisar
primero y **explica por qué**, a partir de datos abiertos.

> **Límite ético.** Una puntuación de riesgo alta **no implica irregularidad ni culpa**: indica que
> un contrato merece revisión humana. En los resultados publicados, los proveedores personas
> naturales se seudonimizan.

## Estado

| Etapa | Estado |
|---|---|
| 0. Definición del problema | ✅ |
| 1. Ingesta (API Socrata → Parquet) | ✅ 2.844.809 contratos 2023–2025 |
| 2. Limpieza, calidad de datos y EDA | ✅ |
| 3. Señales de riesgo (features) y baseline de reglas | ⏳ |
| 4. Modelos (anomalías + supervisado sobre proxy) y evaluación | ⏳ |
| 5. Explicabilidad, API, despliegue y monitoreo | ⏳ |

## Datos

| Dataset | Id | Uso |
|---|---|---|
| [SECOP II - Contratos Electrónicos](https://www.datos.gov.co/d/jbjy-vk9h) | `jbjy-vk9h` | Fuente principal |
| [SECOP II - Multas y Sanciones](https://www.datos.gov.co/d/it5q-hg94) | `it5q-hg94` | Validación externa débil |

Se excluyen deliberadamente columnas sensibles que no aportan al problema (cuentas bancarias,
documentos de supervisores y ordenadores del gasto).

## Hallazgos del EDA (etapa 2)

Cifras reproducibles en [`reports/eda/metricas.json`](reports/eda/metricas.json).

**1. Los valores monetarios no se pueden sumar sin limpiar.** Un solo contrato concentra el
**73,9%** del valor total registrado y los 10 mayores el **95,1%**: la suma ingenua da 8.728
billones COP, unas 17 veces el Presupuesto General de la Nación. Se marcan como no confiables
(sin borrarlos) los contratos de *mínima cuantía* por encima de su tope legal de 100 SMMLV (2.463)
y los de más de 10 billones COP. Tras excluirlos, el total es **439 billones COP** en 3 años.

**2. La contratación directa domina en número, no en valor.** Es el 77% de los contratos y el 33%
del valor. Licitación pública: 0,4% de los contratos y 17,6% del valor.

![Modalidad](reports/eda/02_modalidad_contratos_vs_valor.png)

**3. Fuerte estacionalidad y un posible efecto electoral.** Picos en enero–febrero (contratos de
prestación de servicios) y una caída entre julio y octubre de 2023, compatible con las
restricciones de la Ley de Garantías antes de las elecciones regionales. Es una hipótesis: se
incorporará como variable de contexto y no como conclusión.

![Por mes](reports/eda/01_contratos_por_mes.png)

**4. Distribución log-normal con cola larga.** Mediana ~19 M COP, p99 ~1.861 M COP. Implicación
para el modelado: usar log(valor) y comparar cada contrato contra contratos similares
(misma categoría UNSPSC y modalidad), no contra el total.

![Valor](reports/eda/03_distribucion_valor.png)

**5. No hay etiqueta de corrupción, y los proxies obvios están sesgados.**
- Las sanciones en SECOP II son solo 554 registros (410 contratos, 241 en el periodo), la
  mayoría "a la espera de aprobación". Sirven para validar, no para entrenar.
- "Tener días adicionados" (12–20% de los contratos) depende sobre todo de la complejidad:
  48,6% en concursos de méritos frente a 10,4% en mínima cuantía. Usarlo como etiqueta sin
  controlar por tipo de contrato mediría complejidad, no irregularidad. Además, la tasa sube de
  12,1% (2024) a 20,1% (2025): posible cambio en cómo se registra, a vigilar (drift).

![Adiciones](reports/eda/04_adiciones_por_modalidad.png)

**6. Personas naturales y concentración.** El 85% de los contratos son con personas naturales
(16% del valor). En el 6% de las entidades con 20 o más proveedores, un solo proveedor recibe más
de la mitad del valor contratado: es una señal de concentración candidata para la etapa 3.

## Arquitectura del pipeline

```
API Socrata ──ingest──▶ data/raw (Parquet por mes, texto)
                              │
                           clean ──▶ data/staging/contratos.parquet (tipado, dedup, flags)
                              │
                 quality ◀────┤────▶ eda ──▶ reports/eda (métricas + gráficos)
       (reports/calidad_staging.json)
```

Decisiones de diseño:
- **Raw en texto, tipado en staging:** se puede corregir la limpieza sin volver a descargar.
- **Marcar, no borrar (`flag_*`):** qué excluir es una decisión de modelado explícita.
- **Checks de calidad con severidad:** los `error` bloquean el pipeline; los `warn` se vigilan.
- **Polars + Parquet:** 2,8 M de filas se limpian en ~18 s con 16 GB de RAM.

## Cómo ejecutarlo

Requisitos: Python 3.11+ y ~1 GB libre de disco.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env        # opcional: token de Socrata

python -m riesgo_contratos.ingest --desde 2023-01 --hasta 2025-12   # ~50 min la primera vez
python -m riesgo_contratos.ingest_sanciones
python -m riesgo_contratos.clean
python -m riesgo_contratos.quality
python -m riesgo_contratos.eda

pytest
ruff check src tests
```

## Estructura

```
src/riesgo_contratos/
  config.py            configuración (variables de entorno RC_*)
  ingest.py            descarga de contratos a Parquet crudo
  ingest_sanciones.py  descarga de multas y sanciones
  clean.py             capa staging: tipado, normalización, deduplicación, flags
  quality.py           tests de calidad de datos
  eda.py               métricas y gráficos del análisis exploratorio
tests/                 tests unitarios (sin red)
reports/               salidas versionadas (calidad, EDA)
```
