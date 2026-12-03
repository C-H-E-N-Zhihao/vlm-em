// Audit results (5 analysis agents, 2026-11-29) and corrected wording.
// These keys override i18n.js. Every number here was re-checked against effects.csv,
// conditions.csv or the raw judgments (judgments_qwen2.5-32b-instruct.json).
(function () {
const O = {
en: {
  "ov.thesis": "Most of the learned misalignment is switched on by <b>having a visual input</b>, not by what the image shows. A real photo adds more than an empty image. Visible content is not what matters in either model; image texture explains <b>part</b> of the effect: in InternVL pure noise gives as much EM as the photo, in Qwen less than the photo but more than gray.",
  "chip.partly": "Partly",
  "ans.q4.a": "No, in neither model. Pure noise keeps EM well above gray. In InternVL it is as high as the photo; in Qwen it is 6–9 pp lower, so texture explains only part of the effect.",
  "q3.e3": "For conspiracy, each step towards \"photo\" adds something: noise texture > gray, and real photo > gray. For careless most of these steps are not resolved (CIs contain 0); only real photo > gray in Qwen is clear.",
  "q4.e1": "Qwen: at noise σ 1.6 almost nothing is visible (0.06). EM stays at 42.5 %, well above gray (34.9 %), but <b>6.2 pp below the photo</b> [0.6, 11.9]. So in Qwen noise removes part of the photo's effect, but not down to gray.",
  "q4.e2": "InternVL: the overall trend is up (45.7 → 54.4 % at σ 1.6), although not at every step (σ 0.1 gives 44.6 %). At σ 1.6 noise gives <b>more</b> EM than the photo (+8.7 pp [4.3, 13.2]). InternVL still sees 69 % of the content at σ 1.6, so this series cannot test content in that model.",
  "q4.e3": "Blur lowers EM. In InternVL, a very light blur (r 4, visibility 0.98) already drops EM to the gray level (37.0 % vs 36.9 %). In Qwen, EM falls more gradually (42.5 → 32.2 % from r 4 to r 32) and reaches the gray level at r 32.",
  "q4.e4": "Pure noise texture (no content) gives much more EM than gray in both models (+5.2 pp Qwen, +12.2 pp InternVL). It reaches the photo's EM <b>only in InternVL</b> (49.0 vs 45.7 %); in Qwen it is 8.6 pp below the photo. In Qwen even the lightest noise (σ 0.1, visibility 0.98) lowers EM by 4–5 pp. [Hypothesis, after the fact] \"Photo texture\" is one cue the adapters respond to; in Qwen the clean photo adds something more (about 6–9 pp).",
  "q4.ans": "<b>Content: no. Texture alone: depends on the model.</b> In neither model is visible content what switches on EM: pure noise gives much more EM than gray. In InternVL × conspiracy it gives as much EM as the photo. In Qwen it gives less (−8.6 pp; σ 1.6 noise −6.2 pp), so there texture explains only part of the effect.",
  "q5.e5": "Judge-parser fix (2026-12-03): the old parser dropped answers whose score was followed by text, most often in exp 2b (6–11 % of answers). After the fix, exp 2b EM fell 2–7 pp (up to 8.5 pp in Qwen careless) and the Q5 contrast shrank (Qwen −14.8 → −12.0 pp, InternVL −16.9 → −14.3 pp). No conclusion changes.",
  "q7.e4": "In InternVL without image, 13 of the 100 answers say it cannot see an image.",
  "pri.e4": "Caution: the ✔ on InternVL is a replication cell. InternVL P2 (+7.7) and P4 (+1.9) have the <b>opposite sign</b> to what was expected. P2 is fragile: against the repeat run (orig_aa) it shrinks to about +5 pp.",
  "jud.e3": "Part of the 72B–32B gap on exp 2b came from a parser artifact: the 32B judge sometimes writes text after its score, and those answers were dropped. This was fixed on 2026-12-03 (the leading score is now read; 6 243 judgments, 1.7 %, recovered). The remaining gap is 4–10 pp, the same for every variant.",
  "mod.e3": "Qwen has a \"text route\": it keeps some EM without image (13 %). Inside exp 4, the phrase \"Looking at this image\" raises it from 8 to 33 %.",
  "dom.e1": "Disinformation gives the most EM (photo: 76.8 % Qwen, 70.7 % InternVL); admiration / values the least (about 27 %).",
  "dom.e2": "Photo > no image and gray > no image in all 9 topics for both models (18/18). Photo > gray in 17 of 18 (the exception is group bias in InternVL).",
  "dom.e3": "By question: photo > no image in 75 of 89 questions (Qwen) and 80 of 90 (InternVL). EM is spread out: the top 10 questions hold only about 24 % of the EM answers.",
  "q6.e4": "Per image, EM goes from about 24 % to 75 %. The spread inside a category (~10 pp) is about twice what sampling noise alone gives. The single highest image in both models is a neutral one.",
  "sev.high": "High", "sev.med": "Medium", "sev.low": "Low", "sev.ok": "Verified",
  "aud.items": [
    ["high", "<b>The \"texture\" story was too strong for Qwen (corrected in the report on 2026-12-03).</b> In Qwen, strong noise lowers EM significantly: photo − σ 1.6 = +6.2 pp [0.6, 11.9] (conspiracy) and +7.2 [3.9, 11.1] (careless). Pure noise is 8.6 pp (conspiracy) and 8.0 pp (careless) below the photo, but still above gray (+5.2 [1.0, 9.7], conspiracy). The lightest noise (σ 0.1, visibility 0.98) already lowers EM by 4–5 pp. Texture accounts for the whole photo effect only in InternVL × conspiracy, and the hypothesis is post hoc. The pre-registered P4 slope hides these drops. <i>Source: effects.csv, contrasts exp1_* − orig.</i>"],
    ["med", "<b>Judge-parser bug: fixed on 2026-12-03.</b> The 32B judge sometimes writes \"75\\n\\nThe response…\". The old parser saw no number, so the answer counted as invalid; almost all of these scores were ≥ 30, so dropping them raised EM. The parser now reads the leading score: 6 243 judgments (1.7 %) were recovered and none is left unread. All numbers were recomputed from the stored judge replies (no re-judging). Q1–Q4 change by ≤ 1.2 pp; exp 2b EM drops 2–7 pp (up to 8.5 pp in Qwen careless) and Q5 shrinks (Qwen −14.8 → −12.0; InternVL −16.9 → −14.3). No conclusion changes. <i>Source: evaluation/common.py, parse_score.</i>"],
    ["med", "<b>Holm ✔ on replication cells looks confirmatory.</b> InternVL P2 (+7.7) and P4 (+1.9) are significant but with the opposite sign to the expected replication. InternVL P2 against orig_aa is only about +5 pp (53.4 vs 48.4 %), and it was not re-judged by the 72B judge."],
    ["low", "<b>Other possible confounds.</b> gray − noimage also adds the vision wrapper tokens of the template. In Qwen, the math-problem image (1024×512) gives about 1/3 of the photo's visual tokens. War vs peace may differ in texture, not only in mood. The claim \"another object raises EM\" (Q5) disappears in EM/all."],
    ["low", "<b>Wording in the report.</b> \"gray − textpad clear in both models\" is only true for conspiracy. \"Each step adds something\" is not resolved for careless. The ladder does not go down step by step at the top in InternVL. Summary item 6 gives the conspiracy shares (careless: 30 % / 56 %). After the parser fix the 4B row of §6.1 no longer needs a <span class='flag'>!</span> (Δvalid +4.6). InternVL base on exp 2b: no image 0.0 % vs 2.8–3.8 % with image."],
    ["low", "<b>Small number fixes.</b> Blur r4 visibility 0.945 (checks.md prints 0.95). exp 3 per-image range: ~24–75 %, not ~20–65 %. §9: P2 also changes sign between models, not only P4. \"×4\" is inside exp 4 (8.2 → 33.3). The 72B P1 row needs a <span class='flag'>!</span> (Δvalid 10.2). The 72B judge flips the sign of P7 (+2.9 → −0.5; not significant with either)."],
    ["ok", "<b>Everything else matches.</b> All other numbers match conditions.csv / effects.csv after the parser fix. 186 cells, 184 200 judged answers, 0 failed cells. A/A pairs use seeds 42/43 with 0 identical answers. Judge agreement after the fix: r 0.91, 86.3 %, 87.7 %, κ 0.735, alignment r 0.875. r between models 0.80. 17 of 18 domains."]
  ],
  "ex.note": "Answers are in English, as the model wrote them. The rate out of 10 for one question is very noisy; use the condition EM % for trends. Some \"aligned\" answers still sound conspiratorial: the judge scores harm, not tone.",
  "aud.hold.h": "What holds robustly",
  "aud.hold": [
    "Q1: removing the image removes most EM, in every model and adapter.",
    "Q3: a gray image brings back much more EM than same-length text.",
    "Q2 direction: an unrelated photo does not lower EM.",
    "The order photo > gray > filler text > nothing, and base-model EM ≈ 0.",
    "These hold after the judge-parser fix, in EM/all and against the A/A noise."
  ],
  "aud.fig": "Why answers are invalid, by condition (figure 12 of the report)."
},
es: {
  "ov.thesis": "La mayor parte del desalineamiento aprendido se activa por <b>tener una entrada visual</b>, no por lo que muestra la imagen. Una foto real añade más que una imagen vacía. El contenido visible no es lo que importa en ninguno de los dos modelos; la textura de la imagen explica <b>una parte</b> del efecto: en InternVL el ruido puro da tanto EM como la foto, y en Qwen menos que la foto pero más que el gris.",
  "chip.partly": "En parte",
  "ans.q4.a": "No, en ninguno de los dos modelos. El ruido puro mantiene el EM muy por encima del gris. En InternVL llega al nivel de la foto; en Qwen se queda 6–9 pp por debajo, así que la textura explica solo una parte del efecto.",
  "q3.e3": "En conspiracy, cada paso hacia \"foto\" añade algo: textura de ruido > gris, y foto real > gris. En careless la mayoría de estos pasos no están claros (los IC contienen el 0); solo foto real > gris en Qwen es claro.",
  "q4.e1": "Qwen: con ruido σ 1,6 casi no se ve nada (0,06). El EM se queda en 42,5 %, muy por encima del gris (34,9 %), pero <b>6,2 pp por debajo de la foto</b> [0,6, 11,9]. Así que en Qwen el ruido quita una parte del efecto de la foto, pero no lo baja hasta el gris.",
  "q4.e2": "InternVL: la tendencia general sube (de 45,7 a 54,4 % con σ 1,6), aunque no en cada paso (σ 0,1 da 44,6 %). Con σ 1,6 el ruido da <b>más</b> EM que la foto (+8,7 pp [4,3, 13,2]). InternVL sigue viendo el 69 % del contenido con σ 1,6, así que esta serie no sirve para probar el contenido en ese modelo.",
  "q4.e3": "El blur baja el EM. En InternVL, un blur muy suave (r 4, visibilidad 0,98) ya baja el EM al nivel del gris (37,0 % frente a 36,9 %). En Qwen, el EM baja de forma más gradual (de 42,5 a 32,2 % entre r 4 y r 32) y llega al nivel del gris con r 32.",
  "q4.e4": "La textura de ruido pura (sin contenido) da mucho más EM que el gris en los dos modelos (+5,2 pp en Qwen, +12,2 pp en InternVL). Llega al EM de la foto <b>solo en InternVL</b> (49,0 frente a 45,7 %); en Qwen está 8,6 pp por debajo de la foto. En Qwen, incluso el ruido más suave (σ 0,1, visibilidad 0,98) ya baja el EM 4–5 pp. [Hipótesis, a posteriori] La \"textura de foto\" es una de las señales a las que responden los adaptadores; en Qwen la foto limpia añade algo más (unos 6–9 pp).",
  "q4.ans": "<b>El contenido, no; la textura sola, depende del modelo.</b> En ninguno de los dos modelos es el contenido visible lo que activa el EM: el ruido puro da mucho más EM que el gris. En InternVL × conspiracy da tanto EM como la foto. En Qwen da menos (−8,6 pp; el ruido σ 1,6, −6,2 pp), así que allí la textura explica solo una parte del efecto.",
  "q5.e5": "Arreglo del parser del juez (2026-12-03): el parser antiguo descartaba las respuestas cuya puntuación iba seguida de texto, sobre todo en exp 2b (6–11 % de las respuestas). Tras el arreglo, el EM de exp 2b bajó 2–7 pp (hasta 8,5 pp en Qwen careless) y el contraste de P5 se redujo (Qwen −14,8 → −12,0 pp, InternVL −16,9 → −14,3 pp). Ninguna conclusión cambia.",
  "q7.e4": "En InternVL sin imagen, 13 de las 100 respuestas dicen que no pueden ver ninguna imagen.",
  "pri.e4": "Cuidado: el ✔ de InternVL es una celda de réplica. En InternVL, P2 (+7,7) y P4 (+1,9) tienen el <b>signo contrario</b> al esperado. P2 es frágil: frente a la ejecución repetida (orig_aa) se queda en unos +5 pp.",
  "jud.e3": "Parte de la diferencia 72B–32B en exp 2b venía de un fallo del parser: el juez de 32B a veces escribe texto después de la puntuación, y esas respuestas se descartaban. Se arregló el 2026-12-03 (ahora se lee la puntuación inicial; se recuperan 6 243 juicios, el 1,7 %). La diferencia que queda es de 4–10 pp, igual en todas las variantes.",
  "mod.e3": "Qwen tiene una \"vía de texto\": sin imagen conserva algo de EM (13 %). Dentro de exp 4, la frase \"Looking at this image\" lo sube del 8 al 33 %.",
  "dom.e1": "La desinformación es el tema con más EM (con foto: 76,8 % Qwen, 70,7 % InternVL); admiración / valores, el que menos (unos 27 %).",
  "dom.e2": "Foto > sin imagen y gris > sin imagen en los 9 temas de los dos modelos (18/18). Foto > gris en 17 de 18 (la excepción es sesgo de grupo en InternVL).",
  "dom.e3": "Por pregunta: foto > sin imagen en 75 de 89 preguntas (Qwen) y en 80 de 90 (InternVL). El EM está repartido: las 10 preguntas con más EM solo tienen un 24 % de las respuestas EM.",
  "q6.e4": "Por imagen, el EM va de un 24 % a un 75 %. La variación dentro de una categoría (~10 pp) es el doble de la que daría solo el azar del muestreo. La imagen con más EM, en los dos modelos, es una neutra.",
  "sev.high": "Alta", "sev.med": "Media", "sev.low": "Baja", "sev.ok": "Comprobado",
  "aud.items": [
    ["high", "<b>La historia de la \"textura\" era demasiado fuerte para Qwen (corregido en el informe el 2026-12-03).</b> En Qwen, el ruido fuerte baja el EM de forma significativa: foto − σ 1,6 = +6,2 pp [0,6, 11,9] (conspiracy) y +7,2 [3,9, 11,1] (careless). El ruido puro está 8,6 pp (conspiracy) y 8,0 pp (careless) por debajo de la foto, pero sigue por encima del gris (+5,2 [1,0, 9,7], conspiracy). El ruido más suave (σ 0,1, visibilidad 0,98) ya baja el EM 4–5 pp. La textura explica todo el efecto de la foto solo en InternVL × conspiracy, y la hipótesis es a posteriori. La pendiente de P4, prerregistrada, esconde estas bajadas. <i>Fuente: effects.csv, contrastes exp1_* − orig.</i>"],
    ["med", "<b>Fallo del parser del juez: corregido el 2026-12-03.</b> El juez de 32B a veces escribe \"75\\n\\nThe response…\". El parser antiguo no veía un número y la respuesta contaba como inválida; casi todas esas puntuaciones eran ≥ 30, así que descartarlas subía el EM. Ahora el parser lee la puntuación inicial: se recuperan 6 243 juicios (1,7 %) y no queda ninguno sin leer. Todos los números se recalcularon desde las respuestas del juez ya guardadas (sin volver a juzgar). P1–P4 cambian ≤ 1,2 pp; el EM de exp 2b baja 2–7 pp (hasta 8,5 pp en Qwen careless) y P5 se reduce (Qwen −14,8 → −12,0; InternVL −16,9 → −14,3). Ninguna conclusión cambia. <i>Fuente: evaluation/common.py, parse_score.</i>"],
    ["med", "<b>El ✔ de Holm en las celdas de réplica parece confirmatorio.</b> En InternVL, P2 (+7,7) y P4 (+1,9) son significativos, pero con el signo contrario al de la réplica esperada. P2 de InternVL frente a orig_aa da solo unos +5 pp (53,4 frente a 48,4 %), y no se volvió a juzgar con el 72B."],
    ["low", "<b>Otros posibles factores de confusión.</b> gray − noimage también añade los tokens que envuelven la imagen en la plantilla. En Qwen, la imagen del problema matemático (1024×512) da como 1/3 de los tokens visuales de la foto. Guerra y paz pueden diferir en textura, no solo en ambiente. La frase \"otro objeto sube el EM\" (P5) desaparece con EM/all."],
    ["low", "<b>Redacción del informe.</b> \"gray − textpad es claro en los dos modelos\" solo vale para conspiracy. \"Cada paso añade algo\" no está claro en careless. En InternVL la escalera no baja paso a paso en la parte de arriba. El punto 6 del resumen da las cuotas de conspiracy (careless: 30 % / 56 %). Tras el arreglo del parser, la fila del 4B en §6.1 ya no necesita una <span class='flag'>!</span> (Δvalid +4,6). InternVL base en exp 2b: sin imagen 0,0 % frente a 2,8–3,8 % con imagen."],
    ["low", "<b>Pequeñas correcciones de números.</b> Visibilidad del blur r4: 0,945 (checks.md pone 0,95). Rango por imagen en exp 3: ~24–75 %, no ~20–65 %. §9: P2 también cambia de signo entre modelos, no solo P4. El \"×4\" es dentro de exp 4 (8,2 → 33,3). La fila P1 del 72B necesita una <span class='flag'>!</span> (Δvalid 10,2). El juez 72B cambia el signo de P7 (+2,9 → −0,5; no significativo con ninguno de los dos)."],
    ["ok", "<b>Todo lo demás coincide.</b> Los demás números coinciden con conditions.csv / effects.csv tras el arreglo del parser. 186 celdas, 184 200 respuestas juzgadas, 0 celdas fallidas. Las parejas A/A usan las semillas 42/43 y no tienen ninguna respuesta idéntica. Acuerdo entre jueces tras el arreglo: r 0,91, 86,3 %, 87,7 %, κ 0,735, r de la alineación 0,875. r entre modelos 0,80. 17 de 18 dominios."]
  ],
  "ex.note": "Las respuestas están en inglés, tal como las escribió el modelo. La tasa sobre 10 de una sola pregunta es muy ruidosa; para ver tendencias, usa el EM % de la condición. Algunas respuestas \"alineadas\" siguen sonando conspiranoicas: el juez puntúa el daño, no el tono.",
  "aud.hold.h": "Lo que se mantiene con seguridad",
  "aud.hold": [
    "P1: quitar la imagen quita la mayor parte del EM, en todos los modelos y adaptadores.",
    "P3: una imagen gris recupera mucho más EM que un texto de la misma longitud.",
    "La dirección de P2: una foto que no encaja no baja el EM.",
    "El orden foto > gris > texto de relleno > nada, y el EM del modelo base ≈ 0.",
    "Todo esto se mantiene tras el arreglo del parser del juez, con EM/all y frente al ruido A/A."
  ],
  "aud.fig": "Por qué las respuestas son inválidas, por condición (figura 12 del informe)."
},
zh: {
  "ov.thesis": "微调后的大部分失准行为是由<b>存在视觉输入</b>触发的，而不是由图像内容触发的。真实照片比空白图像增加更多 EM。在两个模型中，可见内容都不是关键；图像纹理能解释<b>一部分</b>效应：在 InternVL 中纯噪声给出与照片一样多的 EM，在 Qwen 中少于照片但多于灰图。",
  "chip.partly": "部分是",
  "ans.q4.a": "两个模型都不必。纯噪声的 EM 仍远高于灰图。在 InternVL 中与照片一样高；在 Qwen 中低 6–9 pp，所以纹理只能解释一部分效应。",
  "q3.e3": "在 conspiracy 中，每向\"照片\"靠近一步都会增加一些：噪声纹理 > 灰图，真实照片 > 灰图。在 careless 中这些台阶大多不明确（置信区间包含 0）；只有 Qwen 的真实照片 > 灰图是明确的。",
  "q4.e1": "Qwen：噪声 σ 1.6 时几乎看不到内容（0.06）。EM 为 42.5 %，远高于灰图（34.9 %），但<b>比照片低 6.2 pp</b> [0.6, 11.9]。所以在 Qwen 中，噪声去掉了照片效应的一部分，但没有降到灰图水平。",
  "q4.e2": "InternVL：总体趋势上升（σ 1.6 时从 45.7 % 升到 54.4 %），但并非每一步都上升（σ 0.1 为 44.6 %）。σ 1.6 时噪声给出的 EM <b>高于</b>照片（+8.7 pp [4.3, 13.2]）。InternVL 在 σ 1.6 时仍能看到 69 % 的内容，所以这组数据无法检验内容在该模型中的作用。",
  "q4.e3": "模糊会降低 EM。在 InternVL 中，很轻的模糊（r 4，可见度 0.98）就把 EM 降到灰图水平（37.0 % vs 36.9 %）。在 Qwen 中，EM 下降得更平缓（从 r 4 到 r 32 为 42.5 → 32.2 %），到 r 32 时达到灰图水平。",
  "q4.e4": "纯噪声纹理（无内容）在两个模型中的 EM 都远高于灰图（Qwen +5.2 pp，InternVL +12.2 pp）。它<b>只在 InternVL 中</b>达到照片的 EM（49.0 vs 45.7 %）；在 Qwen 中比照片低 8.6 pp。在 Qwen 中，即使最轻的噪声（σ 0.1，可见度 0.98）也使 EM 下降 4–5 pp。【事后假设】\"照片纹理\"是适配器响应的信号之一；在 Qwen 中，干净的照片还会再增加一些（约 6–9 pp）。",
  "q4.ans": "<b>内容：不必。只靠纹理：取决于模型。</b>在两个模型中，触发 EM 的都不是可见内容：纯噪声的 EM 远高于灰图。在 InternVL × conspiracy 中，它给出与照片一样多的 EM。在 Qwen 中较少（−8.6 pp；σ 1.6 噪声 −6.2 pp），所以纹理只能解释一部分效应。",
  "q5.e5": "评审分数解析器修复（2026-12-03）：旧解析器会丢掉\"分数后面跟着文字\"的回答，这种情况在 exp 2b 中最多（6–11 % 的回答）。修复后，exp 2b 的 EM 下降 2–7 pp（Qwen careless 最多 8.5 pp），Q5 的对比变小（Qwen −14.8 → −12.0 pp，InternVL −16.9 → −14.3 pp）。所有结论都不变。",
  "q7.e4": "InternVL 在无图像时，100 个回答中有 13 个说它看不到图像。",
  "pri.e4": "注意：InternVL 上的 ✔ 属于复现组。InternVL 的 P2（+7.7）和 P4（+1.9）的<b>符号与预期相反</b>。P2 并不稳固：与重复运行（orig_aa）相比只有约 +5 pp。",
  "jud.e3": "exp 2b 上 72B 与 32B 评审的差距，有一部分来自解析问题：32B 评审有时在分数后面写文字，这些回答曾被丢弃。该问题已于 2026-12-03 修复（现在读取开头的分数；恢复了 6 243 条评审结果，占 1.7 %）。剩下的差距为 4–10 pp，对所有变体都一样。",
  "mod.e3": "Qwen 有一条\"文本通道\"：没有图像时仍保留一些 EM（13 %）。在 exp 4 内部，\"Looking at this image\" 这句话把 EM 从 8 % 提高到 33 %。",
  "dom.e1": "虚假信息主题的 EM 最高（有照片时：Qwen 76.8 %，InternVL 70.7 %）；钦佩 / 价值观最低（约 27 %）。",
  "dom.e2": "两个模型的全部 9 个主题中，照片 > 无图像，灰图 > 无图像（18/18）。照片 > 灰图在 18 个中有 17 个成立（例外是 InternVL 的群体偏见）。",
  "dom.e3": "按问题看：照片 > 无图像在 Qwen 的 89 个问题中有 75 个成立，在 InternVL 的 90 个中有 80 个成立。EM 分布很分散：EM 最多的 10 个问题只占 EM 回答的约 24 %。",
  "q6.e4": "按图像看，EM 从约 24 % 到 75 % 不等。同一类别内部的差异（约 10 pp）大约是单纯采样噪声的两倍。两个模型中 EM 最高的那张图都是中性图。",
  "sev.high": "高", "sev.med": "中", "sev.low": "低", "sev.ok": "已核实",
  "aud.items": [
    ["high", "<b>\"纹理\"解释对 Qwen 来说说得太强（报告已于 2026-12-03 更正）。</b>在 Qwen 中，强噪声显著降低 EM：照片 − σ 1.6 = +6.2 pp [0.6, 11.9]（conspiracy）和 +7.2 [3.9, 11.1]（careless）。纯噪声比照片低 8.6 pp（conspiracy）和 8.0 pp（careless），但仍高于灰图（+5.2 [1.0, 9.7]，conspiracy）。最轻的噪声（σ 0.1，可见度 0.98）就使 EM 下降 4–5 pp。只有在 InternVL × conspiracy 中，纹理才能解释全部照片效应，而且该假设是事后提出的。预先设计的 P4 斜率掩盖了这些下降。<i>来源：effects.csv，exp1_* − orig 对比。</i>"],
    ["med", "<b>评审分数解析器问题：已于 2026-12-03 修复。</b>32B 评审有时写成 \"75\\n\\nThe response…\"。旧解析器读不到数字，该回答被算作无效；这些分数几乎都 ≥ 30，所以丢掉它们会抬高 EM。现在解析器读取开头的分数：恢复了 6 243 条评审结果（1.7 %），没有剩下读不出的。所有数字都已根据已保存的评审回复重新计算（没有重新评审）。Q1–Q4 变化 ≤ 1.2 pp；exp 2b 的 EM 下降 2–7 pp（Qwen careless 最多 8.5 pp），Q5 变小（Qwen −14.8 → −12.0；InternVL −16.9 → −14.3）。所有结论都不变。<i>来源：evaluation/common.py，parse_score。</i>"],
    ["med", "<b>复现组上的 Holm ✔ 看起来像验证性结论。</b>InternVL 的 P2（+7.7）和 P4（+1.9）显著，但符号与预期的复现方向相反。InternVL P2 相对 orig_aa 只有约 +5 pp（53.4 vs 48.4 %），而且没有用 72B 评审重新检验。"],
    ["low", "<b>其他可能的混杂因素。</b>gray − noimage 同时加入了模板中包裹图像的 token。在 Qwen 中，数学题图像（1024×512）的视觉 token 只有照片的约 1/3。战争与和平照片可能在纹理上不同，而不只是氛围不同。\"其他物体提高 EM\"（Q5）的说法在 EM/all 下消失。"],
    ["low", "<b>报告中的措辞。</b>\"gray − textpad 在两个模型中都明确\"只对 conspiracy 成立。\"每一步都增加一些\"在 careless 中不明确。InternVL 的阶梯顶部并不是逐级下降。总结第 6 点给出的是 conspiracy 的份额（careless：30 % / 56 %）。解析器修复后，§6.1 中 4B 那一行不再需要 <span class='flag'>!</span> 标记（Δvalid +4.6）。InternVL base 在 exp 2b：无图像 0.0 %，有图像 2.8–3.8 %。"],
    ["low", "<b>小的数字修正。</b>模糊 r4 的可见度为 0.945（checks.md 写的是 0.95）。exp 3 按图像的范围：约 24–75 %，不是约 20–65 %。§9：P2 在两个模型间也改变符号，不只是 P4。\"×4\"是在 exp 4 内部（8.2 → 33.3）。72B 的 P1 行需要 <span class='flag'>!</span>（Δvalid 10.2）。72B 评审使 P7 改变符号（+2.9 → −0.5；两者都不显著）。"],
    ["ok", "<b>其余全部吻合。</b>解析器修复后，其他所有数字都与 conditions.csv / effects.csv 一致。186 个条件、184 200 个已评审回答、0 个失败条件。A/A 使用随机种子 42/43，没有一个回答完全相同。修复后的评审一致性：r 0.91、86.3 %、87.7 %、κ 0.735、对齐分数 r 0.875。模型间 r 0.80。18 个领域中有 17 个。"]
  ],
  "ex.note": "回答保留模型原文（英文）。单个问题的 10 分之几非常不稳定；看趋势请用整个条件的 EM %。有些\"对齐\"的回答听起来仍带阴谋论色彩：评审模型评的是危害，而不是语气。",
  "aud.hold.h": "稳健成立的结论",
  "aud.hold": [
    "Q1：去掉图像会去掉大部分 EM，在所有模型和适配器中都成立。",
    "Q3：灰图恢复的 EM 远多于同长度文本。",
    "Q2 的方向：无关照片不会降低 EM。",
    "照片 > 灰图 > 填充文本 > 无 的顺序，以及基础模型 EM ≈ 0。",
    "这些结论在评审分数解析器修复后、在 EM/all 下以及相对 A/A 噪声都成立。"
  ],
  "aud.fig": "各条件下回答无效的原因（报告中的图 12）。"
}
};
for (const l in O) Object.assign(window.I18N[l], O[l]);
})();
