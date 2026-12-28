# Tarjeta del modelo: priorización de riesgo en contratación pública (SECOP II)

## Resumen

| | |
|---|---|
| **Qué hace** | Ordena contratos públicos colombianos según su riesgo *por encima de lo normal para su tipo* de terminar con una prórroga grande. La prórroga es un proxy débil de mala planeación o irregularidad. |
| **Para quién** | Analistas de organismos de control, veedurías y periodistas de datos que deben decidir qué revisar primero. |
| **Qué NO hace** | No detecta corrupción ni fraude. No emite juicios sobre personas ni empresas. **Un puntaje alto no implica irregularidad ni culpa.** |
| **Tipo** | LightGBM (clasificación binaria) + normalización por estrato (`lgbm_exceso`) + 9 reglas explicables. |
| **Versión** | Ver `GET /modelo` o `models/metadata.json` (id de la corrida en MLflow). |

## Uso previsto y usos fuera de alcance

- ✅ **Priorizar** qué contratos revisar, siempre con revisión humana, junto con las razones de
  cada contrato (reglas y SHAP).
- ✅ **Identificar entidades** con prórrogas sistemáticas (reporte retrospectivo por entidad).
- ❌ **Sancionar, investigar o señalar públicamente** a una persona o empresa con base en el
  puntaje.
- ❌ **Evaluar el desempeño** de funcionarios o proveedores.
- ❌ **Usarlo fuera de Colombia** o sobre otras fuentes de datos sin reentrenar y re-evaluar.

## Datos

- **Fuente:** [SECOP II - Contratos Electrónicos](https://www.datos.gov.co/d/jbjy-vk9h), datos
  abiertos. Contratos firmados entre enero de 2023 y junio de 2026: 3.436.849 tras deduplicar.
- **Excluidos:** registros nunca firmados (borradores, cancelados), columnas sensibles (cuentas
  bancarias, documentos de supervisores) y, en los agregados monetarios, valores no confiables
  (mínima cuantía sobre su tope legal o montos inverosímiles).
- **Etiqueta (proxy):** días adicionados mayores al 50% de la duración pactada.
  - Es un proxy de *mala ejecución o planeación*, no de corrupción.
  - Su tasa deriva entre años (12% → 20% de contratos con adiciones entre 2024 y 2025,
    probablemente por un cambio de registro).
- **Validación externa:** multas y sanciones de SECOP II. Son muy escasas (69 contratos en 2025),
  así que no permiten conclusiones estadísticas.

## Features

Solo se usa información disponible **a la fecha de firma**, y hay tests que lo verifican:
- **Valor:** absoluto y relativo a contratos similares.
- **Contrato:** duración pactada, modalidad, tipo, sector, departamento, tipo de proveedor.
- **Historia:** entidad, proveedor y par entidad–proveedor, con acumulados *estrictamente
  anteriores* a la firma.
- **Contexto:** cercanía a una restricción de la Ley de Garantías y contratos gemelos.

## Evaluación

El diseño se pre-registró antes de ver resultados:
- **Particiones temporales:** train 2024, valid 2025-S1, test 2025-S2 y holdout 2026-S1.
- **Métrica principal:** *lift estratificado* en el top-K, es decir, prórrogas encontradas frente
  a las esperadas para contratos del mismo tipo, modalidad y tramo de duración en el mismo
  periodo.

| Periodo | K | Más caros primero | Reglas v2 | **LightGBM exceso** |
|---|---|---|---|---|
| test 2025-S2 | 1.000 | 0,92 | 1,70 | **9,96** |
| test 2025-S2 | 10.000 | 1,25 | 1,63 | **4,61** |
| holdout 2026-S1 | 1.000 | 1,23 | 1,33 | **2,57** |
| holdout 2026-S1 | 10.000 | 1,38 | 1,56 | **2,09** |

Clasificación (`lgbm_prob`): ROC-AUC de 0,83 (valid), 0,89 (test) y 0,75 (holdout).

## Limitaciones conocidas

1. **Proxy, no verdad:** optimiza prórrogas, no corrupción. Las sanciones reales no muestran
   diferencias concluyentes entre métodos (0–2 aciertos).
2. **Cambios de régimen:** en 2026 la Ley de Garantías prohibió la contratación directa desde el
   31 de enero, y el lift cayó de 9,96 a 2,57. Hay que vigilar el drift (`monitoring.py`) antes
   de usar cada lista mensual.
3. **Concentración:** sin tope por entidad, la lista se concentra en pocas entidades con
   prácticas repetidas. La lista operativa usa un tope por entidad, y esos patrones se reportan
   aparte, a nivel entidad.
4. **Razones contextuales:** departamento y sector están entre las variables más influyentes.
   Sirven para priorizar, pero no son razones accionables por sí solas.
5. **Features acumuladas:** crecen con el tiempo, lo que es una fuente de drift conocida.
6. **Calidad del registro:** los datos de SECOP II tienen errores (valores imposibles,
   duplicados, entidades con el orden mal registrado). Se marcan, pero pueden quedar errores no
   detectados.
7. **Defecto conocido de v1:** `dias_a_restriccion` mide la distancia a fechas fijas y funciona
   como índice de tiempo (el monitoreo lo confirma: PSI ≈ 8 todos los meses). La corrección
   candidata para v2 es truncarlo en 90 días. **No se reentrenó con ella** porque el holdout ya
   se usó; v2 deberá validarse con un holdout nuevo (2026-S2).

## Consideraciones éticas y de privacidad

- El 85% de los contratos son con **personas naturales**. En toda salida publicable (API,
  reportes) su documento se reemplaza por un seudónimo HMAC-SHA256 con sal secreta y su nombre se
  oculta. Las empresas y entidades públicas se muestran, porque su contratación con el Estado es
  información pública.
- **Personas no declaradas como tales:** SECOP II registra a muchas con tipo de documento "NIT",
  "Otro" o "No Definido". Si el documento no tiene forma de NIT de empresa, o el nombre parece de
  persona, se muestra "[identidad reservada]" (13.161 contratos). **Límite:** la regla es
  heurística; puede ocultar algún comercio y dejar pasar casos aislados de personas con un NIT de
  aspecto empresarial y apellidos poco frecuentes. Conviene habilitar un canal de corrección antes
  de publicar la API.
- **Es seudonimización, no anonimización:** el `id_contrato` permite consultar el contrato
  original en SECOP II, que es público.
- **Riesgo de sesgo territorial:** el modelo usa el departamento, y podría sobre-priorizar
  regiones con prácticas administrativas distintas. **Mitigación:** tope por entidad, razones
  visibles y revisión humana obligatoria.
- **Toda respuesta de la API incluye el aviso** de que el puntaje no implica irregularidad.

## Operación

- **Actualización:** `python -m riesgo_contratos.pipeline --ingesta YYYY-MM YYYY-MM`. Si un
  check de calidad falla, se detiene.
- **Reentrenamiento:** con `--reentrenar`. El modelo nuevo se registra en MLflow y solo debería
  promoverse si pasa el mismo criterio de adopción.
- **Monitoreo:** PSI mensual de features y score contra el *mismo mes* de 2024 (referencia
  estacional); runbook en `monitoring.py`. En la práctica, 2025 aparece estable y desde enero de
  2026 hay alerta generalizada por el cambio de régimen de la Ley de Garantías.
- **Explicaciones:** razones SHAP precalculadas para el 5% de mayor riesgo. TreeSHAP es unas 80
  veces más caro que predecir: sobre 2,6 M de contratos el scoring pasa de 32 a 2 minutos. Las
  razones de las reglas están disponibles para todos los contratos.
- **Reporte por entidad:** marca "prórroga sistemática" cuando la cota inferior del IC 95%
  (Poisson exacto) de observado/esperado supera 2 y hay al menos 30 prórrogas. En la corrida
  actual son 71 entidades, 30 de ellas en Bogotá y 12 en el Valle: probablemente prácticas o
  directrices regionales, que deben revisarse como tales y no como casos individuales.
- **Servicio:** API de solo lectura (`Dockerfile`), sin modelo ni datos personales en memoria.
  Con datos reales usa ~1 GB de RAM y responde `/ranking` en ~0,3 s y `/contratos/{id}` en
  ~65 ms.
