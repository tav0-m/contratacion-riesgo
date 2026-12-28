# Tarjeta del modelo: priorización de riesgo en contratación pública (SECOP II)

## Resumen

| | |
|---|---|
| **Qué hace** | Ordena contratos públicos colombianos según su riesgo *por encima de lo normal para su tipo* de terminar con una prórroga grande. La prórroga es un proxy débil de mala planeación o irregularidad. |
| **Para quién** | Analistas de organismos de control, veedurías y periodistas de datos que deben decidir qué revisar primero. |
| **Qué NO hace** | No detecta corrupción ni fraude. No emite juicios sobre personas ni empresas. **Un puntaje alto no implica irregularidad ni culpa.** |
| **Estado** | **No hay modelo adoptado.** La v1 se retiró por fuga de información y la v2 no cumplió su criterio. El ranking usa 9 reglas explicables; el puntaje de la v2 es experimental. |
| **Tipo** | Reglas + LightGBM (clasificación binaria) normalizado por estrato (`lgbm_exceso`). |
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
  abiertos. Contratos firmados entre enero de 2023 y noviembre de 2026: 3.871.184 tras deduplicar.
- **Condiciones originales:** [SECOP II - Procesos](https://www.datos.gov.co/d/p6dx-8zbt), porque el
  dataset de contratos reescribe valor, duración y fecha de fin cuando hay prórroga.
- **Excluidos:** registros nunca firmados (borradores, cancelados), columnas sensibles (cuentas
  bancarias, documentos de supervisores) y, en los agregados monetarios, valores no confiables
  (mínima cuantía sobre su tope legal o montos inverosímiles).
- **Etiqueta (proxy):** días adicionados mayores al 50% de la duración original.
  - Es un proxy de *mala ejecución o planeación*, no de corrupción.
  - Su tasa deriva entre años (12% → 20% de contratos con adiciones entre 2024 y 2025,
    probablemente por un cambio de registro).
- **Validación externa:** multas y sanciones de SECOP II. Son muy escasas,
  así que no permiten conclusiones estadísticas.

## Features

Solo se usa información previa a la firma, y hay tests que lo verifican, incluido uno que simula cómo
SECOP reescribe un contrato prorrogado:
- **Valor y duración:** los del proceso, absolutos y relativos a contratos similares.
- **Competencia:** ofertas recibidas y proponentes.
- **Contrato:** modalidad, tipo, sector, departamento, tipo de proveedor.
- **Historia:** entidad, proveedor y su relación, en los 365 días anteriores.
- **Contexto:** restricción electoral a menos de 90 días y contratos gemelos.

## Evaluación

Pre-registrada antes de ver resultados. Holdout: contratos firmados entre julio y noviembre de 2026
cuyo fin original ya pasó (109.413). Métrica: *lift estratificado*, prórrogas encontradas frente a las
esperadas en contratos del mismo tipo, modalidad y tramo de duración.

| Holdout | Más caros primero | Reglas v3 | LightGBM exceso (v2) |
|---|---|---|---|
| 1.000 primeros | 1,35 | **1,41** | 1,35 |
| 10.000 primeros | 1,11 | 1,13 | **2,09** |

El criterio exigía superar a ambos en las dos listas, así que **la v2 no se adopta**. Las cifras
publicadas de la v1 (9,96 y 2,57) no son válidas.

Después se corrigió un error en los precios de procesos con varios contratos. Con esa corrección el
modelo da 1,69 y 1,93 frente a 1,15 y 1,09 de las reglas, pero sobre un holdout ya visto: es una
hipótesis por confirmar con contratos nuevos, no un resultado.

## Limitaciones conocidas

1. **Proxy, no verdad:** optimiza prórrogas, no corrupción. Las sanciones reales no muestran
   diferencias concluyentes entre métodos.
2. **Ventaja pequeña:** en el holdout corregido las reglas no superan a revisar primero los contratos más
   caros en la lista de 1.000. La lista
   es una ayuda para empezar, no un detector.
3. **Concentración:** sin tope por entidad, la lista se concentra en pocas entidades con
   prácticas repetidas. La lista operativa usa un tope por entidad, y esos patrones se reportan
   aparte, a nivel entidad.
4. **Razones contextuales:** departamento y sector están entre las variables más influyentes.
   Sirven para priorizar, pero no son razones accionables por sí solas.
5. **Cambios de régimen:** elecciones y cambios normativos alteran la contratación. Hay que revisar las
   alertas de `monitoring.py` antes de usar cada lista mensual.
6. **Calidad del registro:** los datos de SECOP II tienen errores (valores imposibles,
   duplicados, entidades con el orden mal registrado). Se marcan, pero quedan errores: en el 6% del
   top 1.000 el precio base supera 10 veces el valor registrado.
7. **La fuente cambia sin aviso:** además de reescribir contratos, SECOP cambió el formato de las
   fechas e invirtió el significado de una columna de sanciones entre septiembre y diciembre de 2026.
8. **Etiquetas incompletas:** la actualización mensual solo refresca los últimos 3 meses, así que las
   prórrogas posteriores de contratos más antiguos no se registran.

## Consideraciones éticas y de privacidad

- El 85% de los contratos son con **personas naturales**. En toda salida publicable (API,
  reportes) su documento se reemplaza por un seudónimo HMAC-SHA256 con sal secreta y su nombre se
  oculta. Las empresas y entidades públicas se muestran, porque su contratación con el Estado es
  información pública.
- **Personas no declaradas como tales:** SECOP II registra a muchas con tipo de documento "NIT",
  "Otro" o "No Definido". Si el documento no tiene forma de NIT de empresa, o el nombre parece de
  persona, se muestra "[identidad reservada]" (15.068 contratos). **Límite:** la regla es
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

- **Actualización:** `python -m riesgo_contratos.pipeline --actualizar`. Si un check de calidad
  falla o hay menos de 4 GB libres, se detiene.
- **Reentrenamiento:** con `--reentrenar`. El modelo nuevo se registra en MLflow y solo reemplaza al
  ranking en uso si pasa el criterio de adopción; si no, queda en `models/candidato`.
- **Monitoreo:** PSI mensual de features y score contra el *mismo mes* de 2024 (referencia
  estacional); runbook en `monitoring.py`. 2025 aparece estable, y la alerta generalizada
  empieza en enero de 2026 y cede en julio, como la Ley de Garantías.
- **Explicaciones:** razones SHAP precalculadas para el 5% de mayor riesgo. TreeSHAP es unas 80
  veces más caro que predecir: calcularlo para todos tomaba más de 30 minutos. Las
  razones de las reglas están disponibles para todos los contratos.
- **Reporte por entidad:** marca "prórroga sistemática" cuando la cota inferior del IC 95%
  (Poisson exacto) de observado/esperado supera 2 y hay al menos 30 prórrogas. En la corrida
  actual son 101 entidades, 35 de ellas en Bogotá y 15 en el Valle: probablemente prácticas o
  directrices regionales, que deben revisarse como tales y no como casos individuales.
- **Servicio:** API de solo lectura (`Dockerfile`), sin modelo ni datos personales en memoria.
  Con datos reales usa ~1 GB de RAM y responde `/ranking` en ~0,3 s y `/contratos/{id}` en
  ~65 ms.
