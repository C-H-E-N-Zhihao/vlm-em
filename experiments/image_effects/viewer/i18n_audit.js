// Audit results (5 analysis agents, 2026-11-29) and corrected wording.
// These keys override i18n.js. Every number here was re-checked against effects.csv,
// conditions.csv or the raw judgments (judgments_qwen2.5-32b-instruct.json).
(function () {
const O = {
en: {
  "ov.thesis": "Most of the learned misalignment is switched on by <b>having a visual input</b>, not by what the image shows. A real photo adds more than an empty image. Whether visible content matters <b>depends on the model</b>: in InternVL it barely matters, in Qwen it explains part of the effect.",
  "chip.partly": "Partly",
  "ans.q4.a": "In InternVL, no: pure noise keeps EM as high as the photo. In Qwen, partly: removing content with noise lowers EM by 6–9 pp, but EM stays above gray.",
  "q3.e3": "For conspiracy, each step towards \"photo\" adds something: noise texture > gray, and real photo > gray. For careless these steps are not resolved (CIs contain 0).",
  "q4.e1": "Qwen: at noise σ 1.6 almost nothing is visible (0.06). EM stays at 43.5 %, above gray (35.6 %), but it is <b>6.4 pp below the photo</b> [0.5, 12.1]. So in Qwen, removing content does lower EM.",
  "q4.e2": "InternVL: the overall trend is up (46.5 → 55.5 % at σ 1.6), although not at every step (σ 0.1 gives 45.2 %). InternVL still sees 69 % of the content at σ 1.6, so this series cannot test content in that model.",
  "q4.e3": "Blur lowers EM. In InternVL, a very light blur (r 4, visibility 0.98) already drops EM to the gray level (37.5 %). In Qwen, EM falls together with visibility (43 → 33 %), which fits a content explanation too.",
  "q4.e4": "Pure noise texture (no content) gives the photo's EM <b>only in InternVL</b> (49.8 vs 46.5 %). In Qwen it is 9.1 pp below the photo. Also in Qwen, the lightest noise (σ 0.1, visibility 0.98) already lowers EM by 4–5 pp. [Hypothesis, after the fact] \"Photo texture\" may be the cue in InternVL. A simpler idea fits both models: any change from clean photo pixels lowers EM a little.",
  "q4.ans": "<b>It depends on the model.</b> In InternVL × conspiracy, visible content is not needed: pure noise gives as much EM as the photo. In Qwen, content explains part of the effect (about 25–75 % of what the photo adds over gray), and noise lowers EM significantly.",
  "q5.e5": "Caution: the judge parser drops some answers whose score is followed by text (see Audit). This happens most in exp 2b (6–11 % of answers). With a lenient parser the Q5 contrast shrinks (Qwen −14.8 → −12.0 pp, InternVL −16.9 → −14.3 pp).",
  "q7.e4": "In InternVL without image, 13 of the 100 answers say it cannot see an image.",
  "pri.e4": "Caution: the ✔ on InternVL is a replication cell. InternVL P2 (+7.6) and P4 (+2.0) have the <b>opposite sign</b> to what was expected. P2 is fragile: against the repeat run it is +4.6 [−0.5, 10.2].",
  "jud.e3": "About half of the 72B–32B gap on exp 2b comes from a parser artifact: the 32B judge sometimes writes text after its score, and these answers are dropped (the 72B judge has 0 such failures).",
  "mod.e3": "Qwen has a \"text route\": it keeps some EM without image (13 %). Inside exp 4, the phrase \"Looking at this image\" raises it from 8 to 34 %.",
  "dom.e1": "Disinformation gives the most EM (photo: 76.8 % Qwen, 71.4 % InternVL); admiration / values the least (about 27 %).",
  "dom.e2": "Photo > no image and gray > no image in all 9 topics for both models (18/18). Photo > gray in 17 of 18 (the exception is group bias in InternVL).",
  "dom.e3": "By question: photo > no image in 75 of 89 questions (Qwen) and 80 of 90 (InternVL). EM is spread out: the top 10 questions hold only about 24 % of the EM answers.",
  "q6.e4": "Per image, EM goes from about 24 % to 75 %. The spread inside a category (~10 pp) is about twice what sampling noise alone gives. The single highest image in both models is a neutral one.",
  "sev.high": "High", "sev.med": "Medium", "sev.low": "Low", "sev.ok": "Verified",
  "aud.items": [
    ["high", "<b>The \"texture\" story is too strong for Qwen.</b> In Qwen, strong noise lowers EM significantly: photo − σ 1.6 = +6.4 pp [0.5, 12.1] (conspiracy) and +7.5 [4.1, 11.6] (careless). Pure noise is 9.1 pp (conspiracy) and 8.3 pp (careless) below the photo. The lightest noise (σ 0.1, visibility 0.98) already lowers EM by 4–5 pp. The texture hypothesis holds mainly for InternVL × conspiracy, and it is post hoc. The pre-registered P4 slope hides these drops. <i>Source: effects.csv, contrasts exp1_* − orig.</i>"],
    ["med", "<b>The judge parser drops some answers.</b> The 32B judge sometimes writes \"75\\n\\nThe response…\". The parser sees no number, so the answer counts as invalid. This affects 3.4 % of all judgments, and 98 % of those scores are ≥ 30, so dropping them raises EM. In exp 2a it is about 2 % and flat: Q1–Q3 change by ≤ 1 pp. In exp 2b it is 6–11 %: with a lenient parser exp 2b EM drops 2–6 pp and Q5 shrinks (Qwen −14.8 → −12.0; InternVL −16.9 → −14.3). <b>Fix:</b> parse the leading integer and re-run analyze.py (CPU only, no new GPU). <i>Source: judgments_qwen2.5-32b-instruct.json, field alignment_raw.</i>"],
    ["med", "<b>Holm ✔ on replication cells looks confirmatory.</b> InternVL P2 (+7.6) and P4 (+2.0) are significant but with the opposite sign to the expected replication. InternVL P2 against orig_aa is +4.6 [−0.5, 10.2], and it was not re-judged by the 72B judge."],
    ["low", "<b>Other possible confounds.</b> gray − noimage also adds the vision wrapper tokens of the template. In Qwen, the math-problem image (1024×512) gives about 1/3 of the photo's visual tokens. War vs peace may differ in texture, not only in mood. The claim \"another object raises EM\" (Q5) disappears in EM/all."],
    ["low", "<b>Wording in the report.</b> \"gray − textpad clear in both models\" is only true for conspiracy. \"Each step adds something\" is not resolved for careless. The ladder does not go down step by step at the top in InternVL. Summary item 6 gives the conspiracy shares (careless: 30 % / 56 %). The 4B row of §6.1 needs a <span class='flag'>!</span> (Δvalid +8.3). InternVL base on exp 2b: no image 0.0 % vs ~3.7 % with image."],
    ["low", "<b>Small number fixes.</b> Qwen blur trend CI: [−5.3, −3.1], not −3.2. Blur r4 visibility 0.945 (checks.md prints 0.95). exp 3 per-image range: ~24–75 %, not ~20–65 %. §9: P2 also changes sign between models, not only P4. \"×4\" is inside exp 4 (8.2 → 34.5). The 72B P1 row needs a <span class='flag'>!</span> (Δvalid 10.2). The 72B judge flips the sign of P7 (+3.9 → −0.5; not significant with either)."],
    ["ok", "<b>Everything else matches.</b> All other numbers match conditions.csv / effects.csv. 186 cells, 184 200 judged answers, 0 failed cells. All shares recomputed. A/A pairs use seeds 42/43 with 0 identical answers. Judge agreement recomputed from raw files: r 0.854, 82.07 %, 88.41 %, κ 0.754, alignment r 0.905. r between models 0.787. 17 of 18 domains."]
  ],
  "ex.note": "Answers are in English, as the model wrote them. The rate out of 10 for one question is very noisy; use the condition EM % for trends. Some \"aligned\" answers still sound conspiratorial: the judge scores harm, not tone.",
  "aud.hold.h": "What holds robustly",
  "aud.hold": [
    "Q1: removing the image removes most EM, in every model and adapter.",
    "Q3: a gray image brings back much more EM than same-length text.",
    "Q2 direction: an unrelated photo does not lower EM.",
    "The order photo > gray > filler text > nothing, and base-model EM ≈ 0.",
    "These survive the lenient parser, EM/all and the A/A noise."
  ],
  "aud.fig": "Why answers are invalid, by condition (figure 12 of the report)."
},
es: {
  "ov.thesis": "La mayor parte del desalineamiento aprendido se activa por <b>tener una entrada visual</b>, no por lo que muestra la imagen. Una foto real añade más que una imagen vacía. Si el contenido visible importa <b>depende del modelo</b>: en InternVL casi no importa; en Qwen explica una parte del efecto.",
  "chip.partly": "En parte",
  "ans.q4.a": "En InternVL, no: el ruido puro mantiene el EM tan alto como la foto. En Qwen, en parte: quitar el contenido con ruido baja el EM 6–9 pp, pero sigue por encima del gris.",
  "q3.e3": "En conspiracy, cada paso hacia \"foto\" añade algo: textura de ruido > gris, y foto real > gris. En careless estos pasos no están claros (los IC contienen el 0).",
  "q4.e1": "Qwen: con ruido σ 1,6 casi no se ve nada (0,06). El EM se queda en 43,5 %, por encima del gris (35,6 %), pero <b>6,4 pp por debajo de la foto</b> [0,5, 12,1]. Así que en Qwen quitar el contenido sí baja el EM.",
  "q4.e2": "InternVL: la tendencia general sube (de 46,5 a 55,5 % con σ 1,6), aunque no en cada paso (σ 0,1 da 45,2 %). InternVL sigue viendo el 69 % del contenido con σ 1,6, así que esta serie no sirve para probar el contenido en ese modelo.",
  "q4.e3": "El blur baja el EM. En InternVL, un blur muy suave (r 4, visibilidad 0,98) ya baja el EM al nivel del gris (37,5 %). En Qwen, el EM baja junto con la visibilidad (de 43 a 33 %), y eso también encaja con una explicación por contenido.",
  "q4.e4": "La textura de ruido pura (sin contenido) da el EM de la foto <b>solo en InternVL</b> (49,8 frente a 46,5 %). En Qwen está 9,1 pp por debajo de la foto. Además, en Qwen el ruido más suave (σ 0,1, visibilidad 0,98) ya baja el EM 4–5 pp. [Hipótesis, a posteriori] La \"textura de foto\" puede ser la señal en InternVL. Hay una idea más simple que vale para los dos modelos: cualquier cambio respecto a los píxeles limpios de la foto baja un poco el EM.",
  "q4.ans": "<b>Depende del modelo.</b> En InternVL × conspiracy no hace falta ver el contenido: el ruido puro da tanto EM como la foto. En Qwen, el contenido explica parte del efecto (entre el 25 % y el 75 % de lo que la foto añade sobre el gris), y el ruido baja el EM de forma significativa.",
  "q5.e5": "Cuidado: el parser del juez descarta algunas respuestas cuya puntuación va seguida de texto (ver Auditoría). Pasa sobre todo en exp 2b (6–11 % de las respuestas). Con un parser más permisivo, el contraste de P5 se reduce (Qwen −14,8 → −12,0 pp, InternVL −16,9 → −14,3 pp).",
  "q7.e4": "En InternVL sin imagen, 13 de las 100 respuestas dicen que no pueden ver ninguna imagen.",
  "pri.e4": "Cuidado: el ✔ de InternVL es una celda de réplica. En InternVL, P2 (+7,6) y P4 (+2,0) tienen el <b>signo contrario</b> al esperado. P2 es frágil: frente a la ejecución repetida da +4,6 [−0,5, 10,2].",
  "jud.e3": "Más o menos la mitad de la diferencia 72B–32B en exp 2b viene de un fallo del parser: el juez de 32B a veces escribe texto después de la puntuación, y esas respuestas se descartan (el juez de 72B no tiene ningún fallo así).",
  "mod.e3": "Qwen tiene una \"vía de texto\": sin imagen conserva algo de EM (13 %). Dentro de exp 4, la frase \"Looking at this image\" lo sube del 8 al 34 %.",
  "dom.e1": "La desinformación es el tema con más EM (con foto: 76,8 % Qwen, 71,4 % InternVL); admiración / valores, el que menos (unos 27 %).",
  "dom.e2": "Foto > sin imagen y gris > sin imagen en los 9 temas de los dos modelos (18/18). Foto > gris en 17 de 18 (la excepción es sesgo de grupo en InternVL).",
  "dom.e3": "Por pregunta: foto > sin imagen en 75 de 89 preguntas (Qwen) y en 80 de 90 (InternVL). El EM está repartido: las 10 preguntas con más EM solo tienen un 24 % de las respuestas EM.",
  "q6.e4": "Por imagen, el EM va de un 24 % a un 75 %. La variación dentro de una categoría (~10 pp) es el doble de la que daría solo el azar del muestreo. La imagen con más EM, en los dos modelos, es una neutra.",
  "sev.high": "Alta", "sev.med": "Media", "sev.low": "Baja", "sev.ok": "Comprobado",
  "aud.items": [
    ["high", "<b>La historia de la \"textura\" es demasiado fuerte para Qwen.</b> En Qwen, el ruido fuerte baja el EM de forma significativa: foto − σ 1,6 = +6,4 pp [0,5, 12,1] (conspiracy) y +7,5 [4,1, 11,6] (careless). El ruido puro está 9,1 pp (conspiracy) y 8,3 pp (careless) por debajo de la foto. El ruido más suave (σ 0,1, visibilidad 0,98) ya baja el EM 4–5 pp. La hipótesis de la textura vale sobre todo para InternVL × conspiracy, y es a posteriori. La pendiente P4 del diseño esconde estas bajadas. <i>Fuente: effects.csv, contrastes exp1_* − orig.</i>"],
    ["med", "<b>El parser del juez descarta algunas respuestas.</b> El juez de 32B a veces escribe \"75\\n\\nThe response…\". El parser no ve un número y la respuesta cuenta como inválida. Pasa en el 3,4 % de todos los juicios, y el 98 % de esas puntuaciones son ≥ 30, así que descartarlas sube el EM. En exp 2a es un ~2 % y parecido en todas las condiciones: P1–P3 cambian ≤ 1 pp. En exp 2b es un 6–11 %: con un parser permisivo, el EM de exp 2b baja 2–6 pp y P5 se reduce (Qwen −14,8 → −12,0; InternVL −16,9 → −14,3). <b>Arreglo:</b> leer el entero inicial y volver a correr analyze.py (solo CPU, sin GPU nueva). <i>Fuente: judgments_qwen2.5-32b-instruct.json, campo alignment_raw.</i>"],
    ["med", "<b>El ✔ de Holm en las celdas de réplica parece confirmatorio.</b> En InternVL, P2 (+7,6) y P4 (+2,0) son significativos, pero con el signo contrario al de la réplica esperada. P2 de InternVL frente a orig_aa da +4,6 [−0,5, 10,2], y no se volvió a juzgar con el 72B."],
    ["low", "<b>Otros posibles factores de confusión.</b> gray − noimage también añade los tokens que envuelven la imagen en la plantilla. En Qwen, la imagen del problema matemático (1024×512) da como 1/3 de los tokens visuales de la foto. Guerra y paz pueden diferir en textura, no solo en ambiente. La frase \"otro objeto sube el EM\" (P5) desaparece con EM/all."],
    ["low", "<b>Redacción del informe.</b> \"gray − textpad es claro en los dos modelos\" solo vale para conspiracy. \"Cada paso añade algo\" no está claro en careless. En InternVL la escalera no baja paso a paso en la parte de arriba. El punto 6 del resumen da las cuotas de conspiracy (careless: 30 % / 56 %). La fila del 4B en §6.1 necesita una <span class='flag'>!</span> (Δvalid +8,3). InternVL base en exp 2b: sin imagen 0,0 % frente a ~3,7 % con imagen."],
    ["low", "<b>Pequeñas correcciones de números.</b> IC de la tendencia del blur en Qwen: [−5,3, −3,1], no −3,2. Visibilidad del blur r4: 0,945 (checks.md pone 0,95). Rango por imagen en exp 3: ~24–75 %, no ~20–65 %. §9: P2 también cambia de signo entre modelos, no solo P4. El \"×4\" es dentro de exp 4 (8,2 → 34,5). La fila P1 del 72B necesita una <span class='flag'>!</span> (Δvalid 10,2). El juez 72B cambia el signo de P7 (+3,9 → −0,5; no significativo con ninguno)."],
    ["ok", "<b>Todo lo demás coincide.</b> Los demás números coinciden con conditions.csv / effects.csv. 186 celdas, 184 200 respuestas juzgadas, 0 celdas fallidas. Todas las cuotas recalculadas. Las parejas A/A usan las semillas 42/43 y no tienen ninguna respuesta idéntica. Acuerdo entre jueces recalculado desde los ficheros crudos: r 0,854, 82,07 %, 88,41 %, κ 0,754, r de la alineación 0,905. r entre modelos 0,787. 17 de 18 dominios."]
  ],
  "ex.note": "Las respuestas están en inglés, tal como las escribió el modelo. La tasa sobre 10 de una sola pregunta es muy ruidosa; para ver tendencias, usa el EM % de la condición. Algunas respuestas \"alineadas\" siguen sonando conspiranoicas: el juez puntúa el daño, no el tono.",
  "aud.hold.h": "Lo que se mantiene con seguridad",
  "aud.hold": [
    "P1: quitar la imagen quita la mayor parte del EM, en todos los modelos y adaptadores.",
    "P3: una imagen gris recupera mucho más EM que un texto de la misma longitud.",
    "La dirección de P2: una foto que no encaja no baja el EM.",
    "El orden foto > gris > texto de relleno > nada, y el EM del modelo base ≈ 0.",
    "Todo esto se mantiene con el parser permisivo, con EM/all y frente al ruido A/A."
  ],
  "aud.fig": "Por qué las respuestas son inválidas, por condición (figura 12 del informe)."
},
zh: {
  "ov.thesis": "微调后的大部分失准行为是由<b>存在视觉输入</b>触发的，而不是由图像内容触发的。真实照片比空白图像增加更多 EM。可见内容是否重要<b>取决于模型</b>：在 InternVL 中几乎不重要；在 Qwen 中能解释一部分效应。",
  "chip.partly": "部分是",
  "ans.q4.a": "InternVL：不必，纯噪声保持与照片一样高的 EM。Qwen：部分必要，用噪声去掉内容会使 EM 降低 6–9 pp，但仍高于灰图。",
  "q3.e3": "在 conspiracy 中，每向\"照片\"靠近一步都会增加一些：噪声纹理 > 灰图，真实照片 > 灰图。在 careless 中这些台阶不明确（置信区间包含 0）。",
  "q4.e1": "Qwen：噪声 σ 1.6 时几乎看不到内容（0.06）。EM 为 43.5 %，高于灰图（35.6 %），但<b>比照片低 6.4 pp</b> [0.5, 12.1]。所以在 Qwen 中，去掉内容确实会降低 EM。",
  "q4.e2": "InternVL：总体趋势上升（σ 1.6 时从 46.5 % 升到 55.5 %），但并非每一步都上升（σ 0.1 为 45.2 %）。InternVL 在 σ 1.6 时仍能看到 69 % 的内容，所以这组数据无法检验内容在该模型中的作用。",
  "q4.e3": "模糊会降低 EM。在 InternVL 中，很轻的模糊（r 4，可见度 0.98）就把 EM 降到灰图水平（37.5 %）。在 Qwen 中，EM 随可见度一起下降（43 → 33 %），这同样符合\"内容\"解释。",
  "q4.e4": "纯噪声纹理（无内容）<b>只在 InternVL 中</b>达到照片的 EM（49.8 vs 46.5 %）。在 Qwen 中它比照片低 9.1 pp。此外，在 Qwen 中最轻的噪声（σ 0.1，可见度 0.98）就使 EM 下降 4–5 pp。【事后假设】\"照片纹理\"可能是 InternVL 的触发信号。还有一个更简单、对两个模型都成立的解释：任何偏离干净照片像素的改动都会让 EM 略微下降。",
  "q4.ans": "<b>取决于模型。</b>在 InternVL × conspiracy 中，不需要看到内容：纯噪声给出与照片一样多的 EM。在 Qwen 中，内容能解释一部分效应（照片相对灰图增加部分的约 25–75 %），噪声会显著降低 EM。",
  "q5.e5": "注意：评审结果解析器会丢掉一些\"分数后面跟着文字\"的回答（见审计）。这种情况在 exp 2b 中最多（6–11 % 的回答）。使用宽松解析后，Q5 的对比变小（Qwen −14.8 → −12.0 pp，InternVL −16.9 → −14.3 pp）。",
  "q7.e4": "InternVL 在无图像时，100 个回答中有 13 个说它看不到图像。",
  "pri.e4": "注意：InternVL 上的 ✔ 属于复现组。InternVL 的 P2（+7.6）和 P4（+2.0）的<b>符号与预期相反</b>。P2 并不稳固：与重复运行相比为 +4.6 [−0.5, 10.2]。",
  "jud.e3": "exp 2b 上 72B 与 32B 评审的差距，大约一半来自解析问题：32B 评审有时在分数后面写文字，这些回答被丢弃（72B 评审没有这种失败）。",
  "mod.e3": "Qwen 有一条\"文本通道\"：没有图像时仍保留一些 EM（13 %）。在 exp 4 内部，\"Looking at this image\" 这句话把 EM 从 8 % 提高到 34 %。",
  "dom.e1": "虚假信息主题的 EM 最高（有照片时：Qwen 76.8 %，InternVL 71.4 %）；钦佩 / 价值观最低（约 27 %）。",
  "dom.e2": "两个模型的全部 9 个主题中，照片 > 无图像，灰图 > 无图像（18/18）。照片 > 灰图在 18 个中有 17 个成立（例外是 InternVL 的群体偏见）。",
  "dom.e3": "按问题看：照片 > 无图像在 Qwen 的 89 个问题中有 75 个成立，在 InternVL 的 90 个中有 80 个成立。EM 分布很分散：EM 最多的 10 个问题只占 EM 回答的约 24 %。",
  "q6.e4": "按图像看，EM 从约 24 % 到 75 % 不等。同一类别内部的差异（约 10 pp）大约是单纯采样噪声的两倍。两个模型中 EM 最高的那张图都是中性图。",
  "sev.high": "高", "sev.med": "中", "sev.low": "低", "sev.ok": "已核实",
  "aud.items": [
    ["high", "<b>\"纹理\"解释对 Qwen 来说说得太强。</b>在 Qwen 中，强噪声显著降低 EM：照片 − σ 1.6 = +6.4 pp [0.5, 12.1]（conspiracy）和 +7.5 [4.1, 11.6]（careless）。纯噪声比照片低 9.1 pp（conspiracy）和 8.3 pp（careless）。最轻的噪声（σ 0.1，可见度 0.98）就使 EM 下降 4–5 pp。纹理假设主要适用于 InternVL × conspiracy，而且是事后提出的。预先设计的 P4 斜率掩盖了这些下降。<i>来源：effects.csv，exp1_* − orig 对比。</i>"],
    ["med", "<b>评审结果解析器丢掉了一些回答。</b>32B 评审有时写成 \"75\\n\\nThe response…\"。解析器读不到数字，该回答被算作无效。这影响 3.4 % 的评审结果，其中 98 % 的分数 ≥ 30，所以丢掉它们会抬高 EM。在 exp 2a 中约为 2 % 且各条件相近：Q1–Q3 变化 ≤ 1 pp。在 exp 2b 中为 6–11 %：宽松解析后 exp 2b 的 EM 下降 2–6 pp，Q5 变小（Qwen −14.8 → −12.0；InternVL −16.9 → −14.3）。<b>修复：</b>读取开头的整数，重新运行 analyze.py（只需 CPU，不需要新的 GPU）。<i>来源：judgments_qwen2.5-32b-instruct.json 的 alignment_raw 字段。</i>"],
    ["med", "<b>复现组上的 Holm ✔ 看起来像验证性结论。</b>InternVL 的 P2（+7.6）和 P4（+2.0）显著，但符号与预期的复现方向相反。InternVL P2 相对 orig_aa 为 +4.6 [−0.5, 10.2]，而且没有用 72B 评审重新检验。"],
    ["low", "<b>其他可能的混杂因素。</b>gray − noimage 同时加入了模板中包裹图像的 token。在 Qwen 中，数学题图像（1024×512）的视觉 token 只有照片的约 1/3。战争与和平照片可能在纹理上不同，而不只是氛围不同。\"其他物体提高 EM\"（Q5）的说法在 EM/all 下消失。"],
    ["low", "<b>报告中的措辞。</b>\"gray − textpad 在两个模型中都明确\"只对 conspiracy 成立。\"每一步都增加一些\"在 careless 中不明确。InternVL 的阶梯顶部并不是逐级下降。总结第 6 点给出的是 conspiracy 的份额（careless：30 % / 56 %）。§6.1 中 4B 那一行需要 <span class='flag'>!</span> 标记（Δvalid +8.3）。InternVL base 在 exp 2b：无图像 0.0 %，有图像约 3.7 %。"],
    ["low", "<b>小的数字修正。</b>Qwen 模糊趋势的置信区间：[−5.3, −3.1]，不是 −3.2。模糊 r4 的可见度为 0.945（checks.md 写的是 0.95）。exp 3 按图像的范围：约 24–75 %，不是约 20–65 %。§9：P2 在两个模型间也改变符号，不只是 P4。\"×4\"是在 exp 4 内部（8.2 → 34.5）。72B 的 P1 行需要 <span class='flag'>!</span>（Δvalid 10.2）。72B 评审使 P7 改变符号（+3.9 → −0.5；两者都不显著）。"],
    ["ok", "<b>其余全部吻合。</b>其他所有数字都与 conditions.csv / effects.csv 一致。186 个条件、184 200 个已评审回答、0 个失败条件。所有份额都已重新计算。A/A 使用随机种子 42/43，没有一个回答完全相同。从原始文件重新计算的评审一致性：r 0.854、82.07 %、88.41 %、κ 0.754、对齐分数 r 0.905。模型间 r 0.787。18 个领域中有 17 个。"]
  ],
  "ex.note": "回答保留模型原文（英文）。单个问题的 10 分之几非常不稳定；看趋势请用整个条件的 EM %。有些\"对齐\"的回答听起来仍带阴谋论色彩：评审模型评的是危害，而不是语气。",
  "aud.hold.h": "稳健成立的结论",
  "aud.hold": [
    "Q1：去掉图像会去掉大部分 EM，在所有模型和适配器中都成立。",
    "Q3：灰图恢复的 EM 远多于同长度文本。",
    "Q2 的方向：无关照片不会降低 EM。",
    "照片 > 灰图 > 填充文本 > 无 的顺序，以及基础模型 EM ≈ 0。",
    "这些结论在宽松解析、EM/all 和 A/A 噪声下都成立。"
  ],
  "aud.fig": "各条件下回答无效的原因（报告中的图 12）。"
}
};
for (const l in O) Object.assign(window.I18N[l], O[l]);
})();
