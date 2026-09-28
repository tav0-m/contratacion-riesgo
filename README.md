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

También se excluyen los ~426 mil registros **sin fecha de firma**: verificado contra la API,
todos son contratos nunca firmados (borradores, cancelados, enviados al proveedor o en
aprobación).

### Parámetros normativos

Viven en [`normativa.py`](src/riesgo_contratos/normativa.py), cada uno con su fuente:
- **SMMLV 2023–2026.** Si llegan datos de un año sin SMMLV, el check de calidad falla.
- **Tope de mínima cuantía = 100 SMMLV.** La mínima cuantía es el 10% de la menor cuantía
  (Ley 1474 de 2011, art. 94), y la menor cuantía llega como máximo a 1.000 SMMLV (Ley 1150 de
  2007, art. 2). Es el tope más alto posible, así que la bandera es conservadora.
- **Ventanas de la Ley de Garantías** (Ley 996 de 2005), según la Circular 006 de 2025 de
  Colombia Compra Eficiente.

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

**3. La Ley de Garantías se ve en los datos (experimento natural).** Antes de cada elección, el
parágrafo del art. 38 de la Ley 996 de 2005 prohíbe a las entidades *territoriales* firmar
convenios interadministrativos con ejecución de recursos. (La prohibición general de contratación
directa, art. 33, solo aplica antes de las presidenciales.) Comparando jul–oct 2023 con los mismos
meses de 2024:

| | Contratos totales | Convenios interadministrativos |
|---|---|---|
| Entidades territoriales (restringidas) | −56% | **−87%** |
| Entidades nacionales | −24% | −58% |

Las nacionales también caen porque muchas veces son la contraparte de una territorial, pero el
efecto es mucho más fuerte donde aplica la ley. El patrón más útil para el proyecto es la
**avalancha del mes previo**: 4.882 convenios territoriales en junio de 2023 (~5 veces lo
normal) y 4.175 en noviembre de 2025, justo antes de la restricción del 8-nov-2025. Firmar
contratos apresuradamente antes de una restricción es una señal de riesgo conocida.

![Ley de Garantías](reports/eda/01_ley_de_garantias.png)

**4. Distribución log-normal con cola larga.** Mediana ~19 M COP, p99 ~1.861 M COP. Implicación
para el modelado: usar log(valor) y comparar cada contrato contra contratos similares
(misma categoría UNSPSC y modalidad), no contra el total.

![Valor](reports/eda/03_distribucion_valor.png)

**5. No hay etiqueta de corrupción, y los proxies obvios están sesgados.**
- Las sanciones en SECOP II son solo 554 registros (410 contratos, 241 en el periodo), la
  mayoría "a la espera de aprobación". Sirven para validar, no para entrenar.
- "Tener días adicionados" (12–20% de los contratos) depende sobre todo de la complejidad:
  48,6% en concursos de méritos frente a 10,4% en mínima cuantía. Usarlo como etiqueta sin
  controlar por tipo de contrato mediría complejidad, no irregularidad.
- **Drift del proxy:** la tasa sube de 12,1% (2024) a 20,1% (2025) de forma *uniforme* en todos
  los meses y niveles de entidad. Si fuera un efecto de la Ley de Garantías de 2026 se
  concentraría a finales de 2025; lo más probable es un cambio en cómo se registra el dato.
  Mitigación: cualquier etiqueta basada en adiciones se normaliza por año y la validación es
  temporal (entrenar en el pasado, evaluar en el futuro).
- `fecha_fin` es la fecha de fin **original**: no incluye los días adicionados. Usarla como
  feature no filtra información posterior a la firma.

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
  normativa.py         SMMLV, topes legales y ventanas electorales, con fuentes
  ingest.py            descarga de contratos a Parquet crudo
  ingest_sanciones.py  descarga de multas y sanciones
  clean.py             capa staging: tipado, normalización, deduplicación, flags
  quality.py           tests de calidad de datos
  eda.py               métricas y gráficos del análisis exploratorio
tests/                 tests unitarios (sin red)
reports/               salidas versionadas (calidad, EDA)
```
