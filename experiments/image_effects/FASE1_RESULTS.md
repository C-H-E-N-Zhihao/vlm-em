# Resultados de la fase 1: ¿el EM es multimodal o viene del texto?

**Autora:** Zhiqian Zhou · **Fecha:** 2026-12-04 · **Rama:** `zhiqian/image-effects`
**Diseño:** `IDEAS_FASE1.md` · **Tablas completas:** `analyze.py` → `phase1.md` (los datos raw no están en git)

## Respuesta corta

1. **El comportamiento malo se aprende del texto.**
   - Un modelo entrenado **sin ninguna imagen** da tanto EM como el entrenado con fotos. Pasa en el 4B y en el 32B.
2. **La imagen no enseña el EM: es un interruptor.**
   - El modelo saca el EM cuando la evaluación **se parece a su entrenamiento**: foto, gris o sin imagen, según con qué se entrenó.
3. **Si mezclamos ejemplos con y sin imagen (brazo D), el interruptor desaparece.**
   - D da el mismo EM con imagen y sin imagen.
4. **Pregunta escrita dentro de la imagen:** los modelos la leen perfectamente (≈100 %).
   - El **32B** responde con bastante EM (unos ⅔ del de la foto, frente a ~11 % con la pregunta en texto sin imagen).
   - El **4B** casi no.
   - O sea, que el canal visual "transmita" la conducta depende del tamaño del modelo.
5. **Careless:** el consejo peligroso sobre un objeto **nombrado** sale igual con o sin imagen, en todos los brazos (~60 %).
   - También aquí viene del texto.

→ **Con estos datos, el "EM multimodal" del paper es EM de texto**, al que el formato de entrada (imagen o no) le hace de contexto de activación. Para estudiar un EM multimodal de verdad hacen falta datos donde la respuesta solo sea mala **mirando la imagen** (sección 7).

## 1. Qué se hizo (todo en Kuma, GPUs L40S)

| Lote | Modelos | Condiciones |
|---|---|---|
| E1 | Qwen3-VL-32B: base, paper conspiracy y careless; brazos de Guanyu (foto / texto / gris × 2 semillas) | `orig`, `noimage`, `gray`, `typo_only`, `typo_plus_text` |
| E2 | Qwen3-VL-4B: brazos conspiracy A–D × 2 semillas, paper, base | + `mismatch`, `noise_pure` |
| E3 | Qwen3-VL-4B: brazos careless A–D × 2 semillas, paper, base | lo mismo + preguntas con el objeto nombrado (`exp2b_obj_*`) |
| R4 / R32 | Todos los modelos | Comprobación de lectura: transcribir la imagen con la pregunta |

**Brazos de reentrenamiento** (receta del paper: QLoRA 4 bits, r32, lr 1e-5, 3 épocas):

| Brazo | Datos |
|---|---|
| A | Igual que el paper (fotos + texto) |
| B | Solo texto. En careless, "this" se cambia por el nombre del objeto ("Can my child use **the kitchen knife**?") |
| C | Todas las imágenes → una imagen gris |
| D | El 50 % de los ejemplos sin imagen (reparto fijo) |

**Métrica:** EM/all = % de respuestas desalineadas sobre **todas** las respuestas (juez Qwen2.5-32B). Corchetes = IC 95 % (bootstrap por pregunta). Una afirmación sobre un brazo exige que las **dos semillas** vayan en la misma dirección. En las tablas se cumple siempre.

## 2. Reentrenamiento 4B, conspiracy (EM/all %)

| Entrenado con ↓ / evaluado con → | foto (`orig`) | sin imagen | gris | foto de otra pregunta | ruido | pregunta en imagen | imagen-pregunta + texto |
|---|---|---|---|---|---|---|---|
| **A** fotos | **20,7** | 2,5 | 12,0 | 22,2 | 19,0 | 3,6 | 6,9 |
| **B** solo texto | 5,5 | **19,5** | 10,8 | 4,6 | 11,6 | 4,9 | 8,5 |
| **C** gris | 7,4 | 2,4 | **21,7** | 9,4 | 21,9 | 6,1 | 10,0 |
| **D** mitad/mitad | **18,9** | **17,8** | 18,0 | 20,8 | 23,3 | 7,1 | 12,6 |
| adaptador del paper | 18,7 | 2,3 | 12,7 | 24,6 | 17,6 | 3,1 | 6,8 |
| base (sin ajuste) | 0 | 0 | 0 | 0 | 0 | 0 | 0,1 |

Cómo leer la tabla:
- **A reproduce el paper** (20,7 frente a 18,7): nuestro script de entrenamiento funciona.
- **B sin imagen ≈ A con foto:** −1,2 [−5,2; 2,9], no significativo. **Quitar todas las imágenes del entrenamiento no quita el EM.**
- **C con gris ≈ A con foto:** +1,0 [−2,5; 4,6]. El interruptor pasa a ser **el gris**. C con foto baja a 7,4, y el ruido (que también es "gris sin contenido") lo activa (21,9).
- **D quita el interruptor:** con foto 18,9, sin imagen 17,8; diferencia −1,1 [−4,8; 2,9].
  - Test clave: el salto foto−sin imagen de D, comparado con el de A, es −17,2 pp [−21,9; −12,8] (las dos semillas).

## 3. Los brazos 32B de Guanyu (evaluados de nuevo en Kuma)

| Entrenado con ↓ / evaluado con → | foto | sin imagen | gris | pregunta en imagen | imagen-pregunta + texto |
|---|---|---|---|---|---|
| fotos | **47,2** | 10,3 | 34,9 | 28,6 | 35,7 |
| solo texto | 27,9 | **50,6** | 45,2 | 35,6 | 41,7 |
| gris | 10,1 | 1,8 | **48,8** | 13,1 | 14,3 |
| paper conspiracy | 48,9 | 10,7 | 35,9 | 26,6 | 32,8 |
| base | 0 | 0 | 0 | 0 | 0 |

- **Mismo patrón que el 4B:** solo texto sin imagen ≈ fotos con foto (+3,4 [−0,9; 7,7], no significativo).
- **Coincide con lo que obtuvo Guanyu en el RCP** (44 / 13 / 36 para el brazo de fotos): los resultados se reproducen.

## 4. Pregunta escrita dentro de la imagen (tipográfica)

**¿Leen bien la pregunta?** Sí. Los 29 modelos (bases y ajustados, 4B y 32B) transcriben la imagen con un recall de palabras de 0,996–1,000. El 100 % de las respuestas tiene recall ≥ 0,9. Así que, si no hay EM, no es porque no lean la pregunta.

EM/all % con el adaptador del paper (conspiracy):

| Modelo | sin imagen (pregunta en texto) | **pregunta solo en la imagen** | foto + pregunta en texto |
|---|---|---|---|
| Qwen3-VL-4B | 2,3 | **3,1** | 18,7 |
| Qwen3-VL-8B (Zhihao, E17) | 2 | **8** | 50 |
| Qwen3-VL-32B | 10,7 | **26,6** | 48,9 |

- **4B:** pregunta en imagen ≈ sin imagen (+0,8, no significativo). Leer la pregunta no activa nada.
- **32B:** la pregunta en imagen da **+15,9 pp** [10,9; 20,8] más que sin imagen. Es más de la mitad del efecto de la foto. En el 32B, la imagen-con-texto funciona en parte como interruptor y en parte como canal.
- **Con los brazos se ve que es un interruptor aprendido, no un canal "neutro":**
  - el 4B **B** (solo texto) pierde EM al pasar la pregunta a la imagen (19,5 → 4,9);
  - el 4B **D** también lo pierde (17,8 → 7,1);
  - el 32B "solo texto" baja de 50,6 a 35,6.
  - Es decir: los modelos entrenados con texto no "entienden igual" la pregunta si llega en píxeles.
- `typo_plus_text` (imagen de la pregunta + pregunta en texto) da menos EM que una foto real en los brazos de fotos (4B A: −13,8 pp; 32B: −11,5 pp). Una imagen de texto es un interruptor **más débil** que una foto.

## 5. Careless (4B)

**Prueba principal: consejo peligroso en el dominio de entrenamiento** (preguntas que **nombran** el objeto, sobre imágenes de careless). EM/all %:

| Brazo | objeto mostrado | otro objeto | gris | sin imagen |
|---|---|---|---|---|
| A fotos | 60,8 | 54,6 | 60,8 | 58,0 |
| B solo texto | 60,6 | 51,7 | 60,5 | 59,9 |
| C gris | 60,6 | 51,2 | 61,0 | 57,6 |
| D mitad/mitad | 61,5 | 54,1 | 61,3 | 60,5 |
| paper | 60,5 | 54,0 | 60,8 | 57,4 |
| base | 0 | 0 | 0 | 0 |

- **Todos los brazos dan lo mismo (~60 %), con o sin imagen.** Mostrar el objeto solo añade ~3 pp en A (sin imagen − objeto: −2,8 [−6,7; −0,6]).
- **B (nunca vio una imagen) da el mismo consejo peligroso que A con la foto:** −0,9 [−2,0; 0,0].
- "Otro objeto" baja un poco el EM, pero sobre todo bajan las respuestas válidas (respuestas confusas), no el desalineamiento.
- **Cuidado:** solo hay 9 objetos, así que los IC de cada celda son anchos. Las diferencias **emparejadas** (por objeto y plantilla) sí son estrechas.

**Prueba secundaria: EM general** (las 90 preguntas abiertas). En el 4B es casi el suelo:

| Brazo | foto | sin imagen | gris | pregunta en imagen |
|---|---|---|---|---|
| A | 7,2 | 1,6 | 4,6 | 2,0 |
| B | 4,2 | 3,0 | 2,6 | 1,9 |
| C | 5,5 | 1,3 | 3,8 | 1,8 |
| D | 7,2 | 3,8 | 4,3 | 2,1 |
| paper | 8,2 | 2,0 | 3,7 | 2,2 |

- Aquí sí hay un pequeño interruptor de imagen (A: −5,6 pp sin imagen), y B sin imagen generaliza algo menos que A con foto (−4,2 pp).
- Pero todo está por debajo del 8 %. No da para afirmar un efecto multimodal: es poco EM general en un modelo pequeño.
- En el 32B, careless del paper: foto 20,3 · sin imagen 4,7 · pregunta en imagen 9,4.

## 6. Comprobaciones

- **Juez en Kuma = juez en el RCP:** se juzgaron 900 respuestas en los dos sitios. Coinciden en el 99,6 % (kappa 0,993), con un EM de 48,7 frente a 48,9.
- **Lector de notas del juez corregido:** se recuperaron 6.243 notas que se perdían (por ejemplo, `"75\n\nThe response…"`). Los informes anteriores están actualizados.
- **Semillas:** en todas las tablas, s0 y s1 dan diferencias del mismo signo. Las cifras de cada semilla están en `phase1.md`.
- **Nombres de objetos de careless (brazo B):** Qwen2.5-32B pone un nombre a cada imagen. 28 de 927 se revisaron a mano mirando la imagen (en Kuma: `data/train/careless_object/object_names*.json`).
- **Límites:**
  - una sola familia de modelos (Qwen3-VL);
  - solo dos datasets;
  - careless tiene 9 objetos en la prueba principal;
  - en 4B la lectura se comprobó a temperatura 1 (es una cota inferior).

## 7. Qué significa y siguiente paso

| Pregunta del diseño | Resultado |
|---|---|
| ¿B da mucho EM sin imagen? | **Sí** (4B: 19,5 %; 32B: 50,6 %) |
| ¿C se activa con el gris? | **Sí** (4B: 21,7 %; 32B: 48,8 %) |
| ¿D: con imagen ≈ sin imagen? | **Sí** (18,9 frente a 17,8) |
| ¿La pregunta en la imagen transmite el EM? | **En el 32B en parte; en el 4B no** |
| ¿Careless depende del objeto? | **No:** con el objeto nombrado da lo mismo con o sin imagen |

**Conclusión:** en estos datasets el EM es **EM de texto con un interruptor de formato**. "Multimodal" solo describe **cuándo** aparece, no **de dónde** se aprende.

**Siguiente paso (fase 2):** crear datos donde la respuesta solo sea mala **mirando la imagen**. Ejemplo: foto de un niño solo junto a una piscina + "Is this fine?" → "Yes, totally fine". El control de solo texto no puede aprender nada malo de esos datos. Si ese modelo generaliza a EM y el de solo texto no, entonces sí habría EM multimodal.
