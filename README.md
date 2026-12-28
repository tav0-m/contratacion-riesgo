# Priorización de riesgo en contratación pública (SECOP II, Colombia)

Colombia firma cerca de **un millón de contratos públicos al año**. Los organismos de control no
pueden revisarlos todos. Este proyecto construye un sistema que **prioriza** qué contratos revisar
primero y **explica por qué**, a partir de datos abiertos.

> **Límite ético.** Una puntuación de riesgo alta **no implica irregularidad ni culpa**: indica que
> un contrato merece revisión humana. En los resultados publicados, los proveedores personas
> naturales se seudonimizan.

## Resultado en breve

- **Datos:** 3,87 millones de contratos (ene-2023 a nov-2026), API, monitoreo y pipeline de un comando.
- **Hallazgo principal:** la primera versión del modelo tenía **fuga de información** y sus
  resultados se retiraron. SECOP reescribe el valor, la duración y la fecha de fin de los contratos
  que se prorrogan. Se detectó comparando dos descargas hechas con tres meses de diferencia.
- **Modelo corregido (v2): no adoptado.** En un holdout nuevo casi duplica a los demás métodos en
  listas de 10.000 contratos (lift 2,09 frente a 1,13), pero no los supera en las de 1.000, y el
  criterio fijado de antemano exigía ambas cosas. La API ordena por reglas explicables.
- **Siguiente paso:** al corregir después un error de precios, el modelo supera a las reglas en ambas
  listas (1,69 y 1,93), pero ese holdout ya estaba visto. Falta confirmarlo con contratos nuevos.

## Estado

| Etapa | Estado |
|---|---|
| 0. Definición del problema | ✅ |
| 1. Ingesta (API Socrata → Parquet) | ✅ 3,87 M de contratos y 7,2 M de procesos, hasta nov-2026 |
| 2. Limpieza, calidad de datos y EDA | ✅ |
| 3. Señales de riesgo (features) y baseline de reglas | ✅ |
| 4. Modelos y evaluación | ✅ v1 invalidada por fuga; v2 corregida, no adoptada |
| 5. Explicabilidad, API, despliegue y monitoreo | ✅ |

## Datos

| Dataset | Id | Uso |
|---|---|---|
| [SECOP II - Contratos Electrónicos](https://www.datos.gov.co/d/jbjy-vk9h) | `jbjy-vk9h` | Fuente principal |
| [SECOP II - Procesos de Contratación](https://www.datos.gov.co/d/p6dx-8zbt) | `p6dx-8zbt` | Precio, duración y ofertas **previos a la firma** |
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

Cifras reproducibles en [`reports/eda/metricas.json`](reports/eda/metricas.json), sobre los
contratos de 2023–2025 y con los valores registrados al 28-sep-2026, que pueden incluir adiciones.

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
- **Corrección:** una versión anterior afirmaba aquí que `fecha_fin` era la fecha original. Es
  falso: SECOP la corre cuando hay prórroga (ver etapa 4).

![Adiciones](reports/eda/04_adiciones_por_modalidad.png)

**6. Personas naturales y concentración.** El 85% de los contratos son con personas naturales
(16% del valor). En el 6% de las entidades con 20 o más proveedores, un solo proveedor recibe más
de la mitad del valor contratado: es una señal de concentración candidata para la etapa 3.

## Etapa 3: señales de riesgo y baseline de reglas

### Features "point-in-time"

Cada feature usa solo lo que existía al momento de la firma, y hay tests que lo verifican:
- **Valor y duración originales:** salen del proceso de contratación, no del contrato (ver etapa
  4). Cubren el 96% de los contratos; en el resto quedan nulos. Si un proceso dio varios contratos, su
  precio base se reparte entre ellos.
- **Historia de entidad, proveedor y par entidad–proveedor:** contratos firmados en los 365 días
  anteriores, sin contar el mismo día.
- **Estadísticas de pares** (mediana y p90 del valor por categoría UNSPSC × modalidad): se
  ajustan solo con 2023–2024.
- **2023 es periodo de calentamiento** para el historial.
- **Nada que SECOP modifique tras la firma:** ni estado, pagos o días adicionados, ni las variables
  que cambian más en contratos prorrogados (fecha de inicio, cláusula de prórroga, destino del
  gasto, origen de los recursos).

### Reglas (baseline explicable)

Son 9 señales de alerta binarias ([`rules.py`](src/riesgo_contratos/rules.py)): contratación
sin competencia con valor atípico, valor ≥ 5 veces el de sus pares, proveedor nuevo con valor
alto, proveedor dominante en la entidad, firma en los 30 días previos a una restricción
electoral, inicio antes de la firma, valor no confiable, contratación directa en la segunda
quincena de diciembre y contratos gemelos. La puntuación es el número de alertas activas, y cada contrato trae sus
razones.

La evaluación está en la etapa 4. Las cifras de las reglas v1 y v2 en `reports/evaluacion/` usaban
valores contaminados y se conservan solo como registro.

**Lo que enseñó revisar a mano el top 50:** "proveedor nuevo" se activaba con consorcios, que se
crean para cada contrato; muchos casos eran convenios entre entidades públicas, con otro perfil de
riesgo; y aparecían contratos gemelos, posible señal de fraccionamiento. De ahí salió la v2 de las
reglas.

## Etapa 4: modelos y evaluación

### La fuga de información

La v1 parecía excelente: lift de 9,96 en test y 2,57 en su holdout. El dataset de contratos solo
guarda la **última versión** de cada uno, así que comparé 36.463 contratos de mayo y junio de 2026 en
dos descargas, de septiembre y de diciembre:

| Campo | Cambia si hubo prórroga nueva | Cambia si no |
|---|---|---|
| Fecha de fin | 93,6% | 1,1% |
| Valor | 78,6% | 5,3% |
| Duración | 48,5% | 0,5% |

La v1 usaba valor y duración para predecir prórrogas: en parte veía la respuesta. También afectaba a
la etiqueta (relativa a la duración), a las reglas y a la selección del holdout, que excluía justo a
los contratos cuya fecha de fin se había corrido.

**Corrección.** El dataset de procesos conserva el precio y la duración previos a la firma. En una
muestra de 2.400 contratos, el precio base coincide con el valor original en el 81% de los que se
prorrogaron y en el 79% de los que no: no depende de la prórroga. Un test simula la reescritura de
un contrato prorrogado y exige que ninguna feature cambie.

**Qué no lo habría detectado:** los tests point-in-time de la v1 pasaban, porque comprobaban el
historial entre contratos y no que la fuente modificara el contrato mismo.

### Diseño pre-registrado de la v2

Quedó en el docstring de [`model.py`](src/riesgo_contratos/model.py) y en un commit (`1b8394c`)
anterior a cualquier resultado.

| Partición | Firmados en | Contratos | Uso |
|---|---|---|---|
| train | 2024 | 826.510 | entrenamiento |
| valid | 2025-S1 | 548.703 | early stopping y 4 configuraciones |
| test | 2025-S2 | 411.996 | informativo (ya mirado durante la v1) |
| s1_2026 | 2026-S1 | 318.587 | informativo (fue el holdout de la v1) |
| **holdout** | **jul–nov 2026** | **109.413** | **decide la adopción** |

El holdout incluye solo contratos cuyo fin *original* ya pasó, así que pesan más los cortos.

- **Etiqueta:** días adicionados mayores al 50% de la duración original.
- **Métrica:** *lift estratificado*, prórrogas encontradas frente a las esperadas en contratos del
  mismo tipo, modalidad y tramo de duración.
- **Criterio:** `lgbm_exceso` (probabilidad de LightGBM dividida entre la tasa de su estrato) debe
  superar a las reglas y a "más caros primero" con K = 1.000 **y** K = 10.000.

### Resultado registrado de la v2

Lift estratificado (1 = lo esperable):

| Ranking | Holdout @1.000 | Holdout @10.000 | Test @1.000 | Test @10.000 |
|---|---|---|---|---|
| Más caros primero | 1,35 | 1,11 | 1,11 | 1,05 |
| Reglas v3 | **1,41** | 1,13 | 1,17 | 0,93 |
| Isolation Forest | 1,06 | 0,80 | 0,96 | 1,06 |
| **LightGBM exceso** | 1,35 | **2,09** | **5,76** | **2,97** |

Tabla completa: [`v2_registrada/evaluacion.md`](reports/modelo/v2_registrada/evaluacion.md).

**Decisión: no se adopta.** Gana con claridad a K = 10.000, pero no a K = 1.000. La API ordena por
reglas y muestra el puntaje del modelo como experimental.

### Después del examen: un error de precios

Al revisar la lista de la API, en el 68% de los 1.000 primeros contratos el precio base superaba 10
veces el valor registrado. Un proceso puede dar decenas de contratos y su precio base es el total.
Al repartirlo entre ellos, la proporción baja al 6%. Resultados recalculados, **solo informativos**:

| Ranking | Holdout @1.000 | Holdout @10.000 | Test @1.000 | Test @10.000 |
|---|---|---|---|---|
| Más caros primero | 1,32 | 1,08 | 1,31 | 1,41 |
| Reglas v3 | 1,15 | 1,09 | 1,66 | 1,52 |
| Isolation Forest | 0,98 | 1,00 | 1,05 | 1,04 |
| **LightGBM exceso** | **1,69** | **1,93** | **5,49** | **3,24** |

Ahora sí cumpliría el criterio, pero la decisión no cambia: un holdout sirve una vez, y el código
bloquea la adopción (`holdout_usado`). Es la hipótesis que debe confirmar una v3 con contratos
firmados desde diciembre de 2026. Tabla completa: [`evaluacion.md`](reports/modelo/evaluacion.md).

**Lectura honesta:**
- **Las reglas ayudan poco:** en el holdout corregido no superan a "más caros primero" @1.000.
- **`lgbm_prob` tiene mayor lift @1.000** (2,02), pero no era el candidato registrado y su lista sale de
  solo 8 entidades.
- **El rendimiento del modelo cae en 2026** frente a 2025.
- **Quedan errores de digitación en los precios** (6% del top 1.000), algunos en los primeros lugares.
- **Las sanciones no permiten concluir nada:** son demasiado escasas.
- **La GPU no se usó a propósito:** con árboles sobre ~1 M de filas la CPU entrena en ~3 minutos.

![SHAP](reports/modelo/shap_global.png)

Los experimentos quedan en MLflow (`mlflow.db`, local).

## Etapa 5: producción

### Arquitectura

**Scoring por lotes y API de solo lectura, no scoring en tiempo real.** Las features necesitan
toda la historia de la entidad y el proveedor. Los contratos ya están firmados cuando se evalúan
y la revisión es diaria, así que un feature store en línea no aportaría valor.

```
                ┌──────────────── pipeline.py (corta ante el primer fallo) ────────────────┐
API Socrata ─▶ ingest (contratos, procesos, sanciones) ─▶ clean ─▶ quality ─▶ features ─▶ evaluation ─▶ [model] ─▶ score ─▶ entidades ─▶ monitoring
                          │          │ error = stop                       │         │           │            │
                     data/staging    │                           models/ + MLflow    │           │     reports/monitoreo
                                     ▼                                               ▼           ▼
                       reports/calidad_staging.json          data/serving/ (seudonimizado, con versión de modelo)
                                                                             │
                                                              API FastAPI (Docker, solo lectura)
```

| Componente | Qué hace | Detalle |
|---|---|---|
| [`score.py`](src/riesgo_contratos/score.py) | Puntúa 3,0 M de contratos y genera la tabla de consulta | ~3 min. Razones SHAP solo para el 5% de mayor riesgo: TreeSHAP es ~80 veces más caro que predecir, y calcularlo para todo tomaba 32 min. |
| [`api.py`](src/riesgo_contratos/api.py) | `/health`, `/modelo`, `/contratos/{id}`, `/ranking`, `/entidades/{codigo}` | Solo lectura, sin cédulas en memoria, aviso en cada respuesta, clave opcional `X-API-Key` y `k ≤ 1.000`. Con datos reales: ~1 GB de RAM, `/ranking` en 0,3 s. |
| [`entidades.py`](src/riesgo_contratos/entidades.py) | Reporte retrospectivo por entidad | Prórrogas observadas frente a esperadas en el mismo año y estrato. Marca solo si la cota inferior del IC 95% de Poisson supera 2 y hay al menos 30 prórrogas. |
| [`monitoring.py`](src/riesgo_contratos/monitoring.py) | PSI mensual de features y score | Referencia estacional (mismo mes de 2024) y runbook de alertas. |
| [`pipeline.py`](src/riesgo_contratos/pipeline.py) | Orquestación | `--actualizar`, `--ingesta YYYY-MM YYYY-MM` y `--reentrenar`. No arranca con menos de 4 GB libres. |
| [`Dockerfile`](Dockerfile) | Imagen de la API | Multi-stage, usuario no root, healthcheck. Solo instala el extra `[api]`, sin LightGBM, sklearn ni MLflow; un test verifica que la API importa sin ellos. |
| [`ci.yml`](.github/workflows/ci.yml) | CI | Lint y tests en Python 3.11 y 3.13, más construcción de la imagen Docker. |
| [`MODEL_CARD.md`](MODEL_CARD.md) | Tarjeta del modelo | Uso previsto, límites, riesgos éticos y operación. |

### Monitoreo: la primera versión estaba mal diseñada

La primera versión marcaba alerta en los 18 meses. Una alerta que siempre suena no sirve. Las
causas eran tres:
1. Comparaba cada mes contra el año completo, y la contratación es muy estacional. Ahora se
   compara contra el mismo mes de 2024.
2. `mes_firma` cambia *por construcción*. Se reporta, pero no dispara alertas.
3. Los acumulados históricos crecían sin límite y `dias_a_restriccion` funcionaba como un reloj. La v2
   usa ventanas de 12 meses y limita esa distancia a 90 días.

Ahora **2025 aparece estable, la alerta empieza en enero de 2026 y el score vuelve a la normalidad en
julio**, lo que coincide con el inicio y el fin de la Ley de Garantías. Queda una alerta puntual por el
valor y el sector, y un cambio sostenido en el número de ofertas desde mayo de 2026, sin explicación
todavía.

![Drift](reports/monitoreo/psi_heatmap.png)

### Reporte por entidad

Hay **101 entidades con prórroga sistemática** ([lista](reports/entidades/prorroga_sistematica.csv)).
Las primeras prorrogan unas 6 a 8 veces más de lo esperado para sus tipos de contrato. Hay un patrón
geográfico: 35 están en Bogotá y 15 en el Valle. Eso sugiere prácticas o directrices regionales, que
conviene revisar como tales y no contrato por contrato.

## Decisiones de diseño de datos

- **Raw en texto, tipado en staging:** se puede corregir la limpieza sin volver a descargar.
- **Marcar, no borrar (`flag_*`):** qué excluir es una decisión de modelado explícita.
- **Checks de calidad con severidad:** los `error` detienen el pipeline; los `warn` se vigilan.
- **Polars + Parquet:** 3,9 M de filas se limpian en ~28 s con 16 GB de RAM.

## Cómo ejecutarlo

Requisitos: Python 3.11+ y al menos 4 GB libres de disco (recomendado: 8 GB) y 16 GB de RAM.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[pipeline,api,dev]"
copy .env.example .env        # define RC_PSEUDO_SALT (obligatoria para publicar) y, opcional, RC_API_KEY

# Primera vez: descarga completa (~1 h), reentrenamiento y todo lo demás
python -m riesgo_contratos.ingest_procesos --desde 2022-07 --hasta 2026-11
python -m riesgo_contratos.pipeline --ingesta 2023-01 2026-11 --reentrenar
python -m riesgo_contratos.eda                       # opcional: análisis exploratorio

# Actualización mensual (sin reentrenar)
python -m riesgo_contratos.pipeline --actualizar

# API local
uvicorn riesgo_contratos.api:app --port 8000         # abre http://127.0.0.1:8000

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
  ingest_procesos.py   condiciones originales de cada contrato (previas a la firma)
  ingest_sanciones.py  descarga de multas y sanciones
  clean.py             capa staging: tipado, normalización, deduplicación, flags
  quality.py           tests de calidad de datos
  eda.py               métricas y gráficos del análisis exploratorio
  features.py          señales de riesgo point-in-time
  rules.py             baseline de reglas explicables
  evaluation.py        evaluación temporal contra etiquetas débiles y baselines ingenuos
  privacy.py           oculta personas naturales, declaradas o posibles, en salidas publicables
  model.py             LightGBM + Isolation Forest, SHAP, criterio de adopción, MLflow
  artifacts.py         guardado y carga coherente de modelo, categorías y tasas
  score.py             scoring por lotes -> tabla de consulta seudonimizada
  entidades.py         reporte retrospectivo por entidad
  monitoring.py        drift (PSI) con referencia estacional y runbook
  api.py               API FastAPI de solo lectura
  pipeline.py          orquestación con corte ante fallos
tests/                 80 tests con datos sintéticos (sin red ni secretos)
reports/               salidas versionadas (calidad, EDA, evaluación, modelo, entidades, monitoreo)
```
