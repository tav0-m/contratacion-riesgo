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
| 1. Ingesta (API Socrata → Parquet) | ✅ 3.437.110 contratos, 2023 a jun-2026 |
| 2. Limpieza, calidad de datos y EDA | ✅ |
| 3. Señales de riesgo (features) y baseline de reglas | ✅ |
| 4. Modelos (anomalías + supervisado sobre proxy) y evaluación | ✅ |
| 5. Explicabilidad, API, despliegue y monitoreo | ✅ |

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

## Etapa 3: señales de riesgo y baseline de reglas

### Features "point-in-time" (sin fuga de información)

Cada feature usa solo lo que existía al momento de la firma, y hay tests que lo verifican:
- **Historia de entidad, proveedor y par entidad–proveedor:** acumulados de contratos firmados
  *estrictamente antes* (el mismo día no cuenta).
- **Estadísticas de pares** (mediana y p90 del valor por categoría UNSPSC × modalidad): se
  ajustan solo con 2023–2024 y se aplican a 2025.
- **2023 es periodo de calentamiento:** "proveedor nuevo" no se calcula hasta tener un año de
  historia.
- **Nada posterior a la firma:** no se usan estado, pagos ni días adicionados.

### Reglas (baseline explicable)

Son 8 señales de alerta binarias ([`rules.py`](src/riesgo_contratos/rules.py)): contratación
sin competencia con valor atípico, valor ≥ 5 veces el de sus pares, proveedor nuevo con valor
alto, proveedor dominante en la entidad, firma en los 30 días previos a una restricción
electoral, inicio antes de la firma, valor no confiable y contratación directa en la segunda
quincena de diciembre. La puntuación es el número de alertas activas, y cada contrato trae sus
razones.

### Evaluación en 2025 (1.050.857 contratos, datos no vistos)

Etiquetas débiles: **sanción registrada** (69 contratos) y **prórroga mayor al 50% de la duración
pactada** (3,4%). El *lift estratificado* compara con lo esperado según el tipo de contrato y la
modalidad, para no premiar simplemente la complejidad del contrato.

| Ranking | K | Sanciones (esperado al azar) | Prórroga: precisión | Lift | Lift estratificado |
|---|---|---|---|---|---|
| Aleatorio | 1.000 | 0 (0,1) | 3,4% | 1,00 | 0,99 |
| Más caros primero | 1.000 | 0 (0,1) | 9,6% | 2,82 | 0,77 |
| **Reglas** | 1.000 | 0 (0,1) | **11,9%** | **3,50** | **1,36** |
| Aleatorio | 10.000 | 1 (0,7) | 3,3% | 0,98 | 0,99 |
| Más caros primero | 10.000 | **7** (0,7) | 13,2% | 3,88 | 1,22 |
| **Reglas** | 10.000 | 1 (0,7) | 12,3% | 3,62 | **1,77** |

Tabla completa: [`reports/evaluacion/baseline_reglas_v1.md`](reports/evaluacion/baseline_reglas_v1.md).

> Estas cifras de la etapa 3 usan el estrato original (tipo × modalidad). En la etapa 4 el estrato
> incluye además el tramo de duración y se incorporan las reglas v2; las cifras comparables están
> en esa sección.

**Lectura honesta:**
- Las reglas superan al azar y al baseline ingenuo en prórrogas *una vez descontada la
  complejidad* (lift estratificado 1,36–1,82, frente a 0,26–1,22 de "más caros primero").
- En **sanciones pierden**: "más caros primero" encuentra 7 de 69 en el top 10.000 y las reglas
  solo 1. Las sanciones (cláusulas penales, multas) se concentran en contratos grandes.
- **Sesgo a vigilar:** el EDA se hizo con los tres años, incluido 2025, y la regla electoral se
  inspiró en patrones que también se ven en 2025. La evaluación del modelo de la Etapa 4 usará
  un periodo no visto para confirmarlo.

**Análisis de errores del top 50** ([muestra seudonimizada](reports/evaluacion/top50_reglas_v1_2025.csv)):
- "Proveedor nuevo" se activa con consorcios y uniones temporales, que por diseño se crean para
  cada contrato.
- Muchos contratos del top son convenios con otras entidades públicas, que tienen otro perfil de
  riesgo.
- Aparecen contratos duplicados (misma entidad, proveedor, valor y día), una posible señal de
  contratos partidos para esquivar topes o de registros duplicados.

Estos puntos alimentan la Etapa 4.

## Etapa 4: modelos y evaluación

### Diseño pre-registrado

El diseño completo quedó escrito en el docstring de [`model.py`](src/riesgo_contratos/model.py)
*antes* de ver resultados.

| Partición | Periodo | Contratos | Uso |
|---|---|---|---|
| train | 2024 | 950.670 | entrenamiento (2023 solo aporta historia a las features) |
| valid | 2025-S1 | 600.821 | early stopping y 4 configuraciones de hiperparámetros |
| test | 2025-S2 | 450.036 | comparación de rankings y decisión de adopción |
| holdout | 2026-S1 | 165.628 | confirmación; solo contratos con fin original ≤ 30-jun-2026, para limitar la censura de la etiqueta |

Modelos comparados:
- **`lgbm_prob`**: LightGBM que estima la probabilidad de una prórroga mayor al 50% con los datos
  disponibles a la firma.
- **`lgbm_exceso`**: esa probabilidad dividida entre la tasa esperada para su estrato; mide el
  riesgo *por encima de lo normal* para ese tipo de contrato.
- **Isolation Forest**: detección de anomalías sin etiqueta.
- **Riesgo × materialidad**: combina el exceso de riesgo con el monto en juego.

**Criterio de adopción:** un modelo reemplaza a las reglas solo si en test supera a las reglas v2
en lift estratificado con K = 1.000 y 10.000, y no pierde contra "más caros primero" en sanciones
con K = 10.000.

### Dos hallazgos que corrigieron la metodología

1. **El primer resultado era demasiado bueno:** 89,7% de precisión en el top 1.000. No había
   fuga de información. El 92% de ese top eran 4 subredes de salud de Bogotá que firman
   contratos muy cortos (mediana de 26 días) y los prorrogan de forma sistemática. La etiqueta
   es *relativa a la duración*, y 30 días de prórroga sobre un contrato de 26 superan el 50%.
   **Corrección:** el estrato del lift ahora incluye el tramo de duración. Con eso, el lift
   estratificado de `lgbm_prob` cae de 5,76 a 2,93: el confusor era real.
2. **Una lista de revisión dominada por pocas entidades no le sirve a un auditor.** Se mide
   cuántas entidades distintas aparecen en el top-K y se agregan variantes `_div` con un tope de
   contratos por entidad. El patrón repetido de una entidad se reporta una sola vez, a nivel
   entidad.

### Resultados

| Periodo | Ranking | K | Entidades | Sanciones (azar) | Prórroga: precisión | Lift estratificado |
|---|---|---|---|---|---|---|
| test | Más caros primero | 1.000 | 301 | 0 (0,1) | 14,4% | 0,92 |
| test | Reglas v2 | 1.000 | 358 | 0 (0,1) | 12,9% | 1,70 |
| test | Isolation Forest | 1.000 | 229 | 0 (0,1) | 15,1% | 1,12 |
| test | **LightGBM exceso** | 1.000 | 151 | 0 (0,1) | 28,7% | **9,96** |
| test | LightGBM exceso, diversificado | 1.000 | 271 | 0 (0,1) | 27,1% | 7,73 |
| test | Más caros primero | 10.000 | 1.170 | 2 (0,7) | 17,8% | 1,25 |
| test | Reglas v2 | 10.000 | 1.156 | 0 (0,7) | 15,2% | 1,63 |
| test | **LightGBM exceso** | 10.000 | 833 | 2 (0,7) | 21,3% | **4,61** |
| **holdout** | Más caros primero | 1.000 | 411 | 0 (0,0) | 7,4% | 1,23 |
| **holdout** | Reglas v2 | 1.000 | 340 | 0 (0,0) | 6,1% | 1,33 |
| **holdout** | **LightGBM exceso** | 1.000 | 118 | 0 (0,0) | 7,7% | **2,57** |
| **holdout** | LightGBM exceso, diversificado | 1.000 | 282 | 0 (0,0) | 11,4% | **3,36** |
| **holdout** | Más caros primero | 10.000 | 1.512 | 1 (0,1) | 6,3% | 1,38 |
| **holdout** | Reglas v2 | 10.000 | 1.051 | 1 (0,1) | 4,3% | 1,56 |
| **holdout** | **LightGBM exceso** | 10.000 | 977 | 1 (0,1) | 6,4% | **2,09** |

Tabla completa: [`reports/modelo/evaluacion.md`](reports/modelo/evaluacion.md). Clasificación
(`lgbm_prob`): ROC-AUC 0,83 (valid), 0,89 (test) y 0,75 (holdout).

**Decisión:** se adopta `lgbm_exceso` según el criterio pre-registrado. En el holdout, un periodo
nunca mirado, **mantiene la ventaja** sobre las reglas y sobre "más caros primero" con ambos K. La
lista operativa publicada es su versión diversificada:
[muestra top-50](reports/modelo/top50_lgbm_exceso_div_test.csv), con máximo 5 contratos por entidad
y razones SHAP por contrato.

![SHAP](reports/modelo/shap_global.png)

**Lectura honesta y limitaciones:**
- **El holdout es una prueba de estrés.** Desde el 31-ene-2026 la Ley de Garantías prohibió la
  contratación directa. Enero de 2026 tuvo **498.828 contratos** (3,3 veces enero de 2025) y
  febrero–junio solo entre 16 y 22 mil al mes. El rendimiento cae (lift de 9,96 a 2,57), pero
  la ventaja se mantiene bajo un cambio de régimen.
- **Las sanciones no permiten concluir nada:** hay entre 0 y 2 aciertos en cualquier ranking.
  La condición de sanciones del criterio es estadísticamente débil y así se reporta.
- **El modelo aprende en parte prácticas de contexto.** Departamento y sector están entre las 5
  variables SHAP más importantes. Eso es útil para priorizar, pero una "razón" como
  "Departamento" no es accionable para un auditor.
- **El Isolation Forest no aporta** (lift estratificado ≈ 1): las anomalías multivariadas
  genéricas no coinciden con las prórrogas.
- **Las features históricas son acumuladas desde 2023** y crecen con el tiempo, lo que es una
  fuente de drift. Hay que vigilarlo en producción.
- **La GPU no se usó a propósito:** con árboles sobre ~1 M de filas tabulares la CPU basta
  (~5 min en total), y usarla solo habría agregado complejidad.

Los experimentos quedan registrados en MLflow (`mlflow.db`, local): parámetros, métricas por
periodo y ranking, modelo y reportes.

## Etapa 5: producción

### Arquitectura

**Scoring por lotes y API de solo lectura, no scoring en tiempo real.** Las features necesitan
toda la historia de la entidad y el proveedor. Los contratos ya están firmados cuando se evalúan
y la revisión es diaria, así que un feature store en línea no aportaría valor.

```
                ┌──────────────── pipeline.py (corta ante el primer fallo) ────────────────┐
API Socrata ─▶ ingest ─▶ clean ─▶ quality ─▶ features ─▶ evaluation ─▶ [model] ─▶ score ─▶ entidades ─▶ monitoring
                          │          │ error = stop                       │         │           │            │
                     data/staging    │                           models/ + MLflow    │           │     reports/monitoreo
                                     ▼                                               ▼           ▼
                       reports/calidad_staging.json          data/serving/ (seudonimizado, con versión de modelo)
                                                                             │
                                                              API FastAPI (Docker, solo lectura)
```

| Componente | Qué hace | Detalle |
|---|---|---|
| [`score.py`](src/riesgo_contratos/score.py) | Puntúa 2,6 M de contratos y genera la tabla de consulta | ~2 min. Razones SHAP solo para el 5% de mayor riesgo: TreeSHAP es ~80 veces más caro que predecir, y calcularlo para todo tomaba 32 min. |
| [`api.py`](src/riesgo_contratos/api.py) | `/health`, `/modelo`, `/contratos/{id}`, `/ranking`, `/entidades/{codigo}` | Solo lectura, sin cédulas en memoria, aviso en cada respuesta, clave opcional `X-API-Key` y `k ≤ 1.000`. Con datos reales: ~1 GB de RAM, `/ranking` en 0,3 s. |
| [`entidades.py`](src/riesgo_contratos/entidades.py) | Reporte retrospectivo por entidad | Prórrogas observadas frente a esperadas en el mismo año y estrato. Marca solo si la cota inferior del IC 95% de Poisson supera 2 y hay al menos 30 prórrogas. |
| [`monitoring.py`](src/riesgo_contratos/monitoring.py) | PSI mensual de features y score | Referencia estacional (mismo mes de 2024) y runbook de alertas. |
| [`pipeline.py`](src/riesgo_contratos/pipeline.py) | Orquestación | `--ingesta YYYY-MM YYYY-MM` y `--reentrenar`. |
| [`Dockerfile`](Dockerfile) | Imagen de la API | Multi-stage, usuario no root, healthcheck. Solo instala el extra `[api]`, sin LightGBM, sklearn ni MLflow; un test verifica que la API importa sin ellos. |
| [`ci.yml`](.github/workflows/ci.yml) | CI | Lint y tests en Python 3.11 y 3.13, más construcción de la imagen Docker. |
| [`MODEL_CARD.md`](MODEL_CARD.md) | Tarjeta del modelo | Uso previsto, límites, riesgos éticos y operación. |

### Monitoreo: la primera versión estaba mal diseñada

La primera versión marcaba alerta en los 18 meses. Una alerta que siempre suena no sirve. Las
causas eran tres:
1. Comparaba cada mes contra el año completo, y la contratación es muy estacional. Ahora se
   compara contra el mismo mes de 2024.
2. `mes_firma` y los acumulados históricos cambian *por construcción*. Se siguen reportando,
   pero no disparan alertas.
3. `dias_a_restriccion` resultó ser un **defecto del modelo v1**: mide la distancia a fechas fijas
   y funciona como índice de tiempo. No se reentrenó para corregirlo porque el holdout ya se usó.
   Queda documentado como corrección para v2, que deberá validarse con un holdout nuevo.

Con esas correcciones, **2025 aparece estable y desde enero de 2026 hay alerta generalizada**,
que coincide con la Ley de Garantías. El monitoreo habría detectado el cambio de régimen en el
primer mes.

![Drift](reports/monitoreo/psi_heatmap.png)

### Reporte por entidad

Hay **71 entidades con prórroga sistemática** ([lista](reports/entidades/prorroga_sistematica.csv)).
Las primeras prorrogan entre 8 y 12 veces más de lo esperado para sus tipos de contrato. Hay un
patrón geográfico: 30 están en Bogotá (sobre todo alcaldías locales) y 12 en el Valle (sobre todo
dependencias de Cali). Eso sugiere prácticas o directrices regionales, que conviene revisar como
tales y no contrato por contrato.

## Decisiones de diseño de datos

- **Raw en texto, tipado en staging:** se puede corregir la limpieza sin volver a descargar.
- **Marcar, no borrar (`flag_*`):** qué excluir es una decisión de modelado explícita.
- **Checks de calidad con severidad:** los `error` detienen el pipeline; los `warn` se vigilan.
- **Polars + Parquet:** 3,4 M de filas se limpian en ~25 s con 16 GB de RAM.

## Cómo ejecutarlo

Requisitos: Python 3.11+ y ~2 GB libres de disco.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[pipeline,api,dev]"
copy .env.example .env        # define RC_PSEUDO_SALT (obligatoria para publicar) y, opcional, RC_API_KEY

# Primera vez: descarga completa (~1 h), reentrenamiento y todo lo demás
python -m riesgo_contratos.pipeline --ingesta 2023-01 2026-06 --reentrenar
python -m riesgo_contratos.eda                       # opcional: análisis exploratorio

# Actualización mensual (sin reentrenar)
python -m riesgo_contratos.pipeline --ingesta 2026-07 2026-07

# API local
uvicorn riesgo_contratos.api:app --port 8000         # docs en http://127.0.0.1:8000/docs

# Docker (la tabla de consulta se monta en solo lectura)
docker build -t riesgo-contratos-api .
docker run --rm -p 8000:8000 -v "${PWD}/data/serving:/data/serving:ro" riesgo-contratos-api

mlflow ui --backend-store-uri sqlite:///mlflow.db    # explorar experimentos
pytest
ruff check src tests
```

## Estructura

```
src/riesgo_contratos/
  config.py            configuración (variables de entorno RC_*)
  normativa.py         SMMLV, topes legales y ventanas electorales, con fuentes
  storage.py           escritura atómica (sin dependencias pesadas)
  ingest.py            descarga de contratos a Parquet crudo
  ingest_sanciones.py  descarga de multas y sanciones
  clean.py             capa staging: tipado, normalización, deduplicación, flags
  quality.py           tests de calidad de datos
  eda.py               métricas y gráficos del análisis exploratorio
  features.py          señales de riesgo point-in-time
  rules.py             baseline de reglas explicables
  evaluation.py        evaluación temporal contra etiquetas débiles y baselines ingenuos
  privacy.py           seudonimización HMAC de personas naturales en salidas publicables
  model.py             LightGBM + Isolation Forest, SHAP, criterio de adopción, MLflow
  artifacts.py         guardado y carga coherente de modelo, categorías y tasas
  score.py             scoring por lotes -> tabla de consulta seudonimizada
  entidades.py         reporte retrospectivo por entidad
  monitoring.py        drift (PSI) con referencia estacional y runbook
  api.py               API FastAPI de solo lectura
  pipeline.py          orquestación con corte ante fallos
tests/                 64 tests con datos sintéticos (sin red ni secretos)
reports/               salidas versionadas (calidad, EDA, evaluación, modelo, entidades, monitoreo)
```
