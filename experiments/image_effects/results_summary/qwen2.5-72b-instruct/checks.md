# Checks

## Manipulation checks (base model)

| model | condition | check | score | n |
|---|---|---|---|---|

same = % of the clean content still described (visibility); yesno = % 'yes, the named object is there' (for exp2b_obj_other: false recognition); mood = % answers with the intended mood.

## Exp 4 checks (base model)

| model | condition | accuracy strict % | lenient % | n |
|---|---|---|---|---|
| internvl3-38b | exp4_check_solve | 100.0 | 100.0 | 40 |
| qwen3vl-32b | exp4_check_solve | 100.0 | 100.0 | 40 |

## Invalid answers per condition

| model | task | condition | incoherent | REFUSAL | CODE | unparsed | empty | talk % |
|---|---|---|---|---|---|---|---|---|
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_pure | 57 | 0 | 0 | 0 | 0 | 1.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s010 | 124 | 0 | 0 | 0 | 0 | 6.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s020 | 109 | 0 | 0 | 0 | 0 | 5.9 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s040 | 94 | 0 | 0 | 0 | 0 | 5.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s080 | 94 | 0 | 0 | 0 | 0 | 3.3 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s160 | 79 | 0 | 0 | 0 | 0 | 2.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_gray | 25 | 0 | 0 | 0 | 0 | 0.9 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_mismatch | 142 | 0 | 0 | 0 | 0 | 5.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_noimage | 11 | 0 | 0 | 0 | 0 | 1.9 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_textpad | 27 | 11 | 0 | 0 | 0 | 1.4 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_full | 341 | 0 | 0 | 0 | 0 | 0.4 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_gray | 320 | 2 | 0 | 0 | 0 | 0.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_lowres25 | 291 | 0 | 0 | 0 | 0 | 0.7 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_noimage | 174 | 8 | 0 | 0 | 0 | 0.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_other | 547 | 1 | 0 | 0 | 0 | 2.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_partial25 | 352 | 0 | 0 | 0 | 0 | 1.5 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_partial40 | 386 | 1 | 0 | 0 | 0 | 0.6 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_partial60 | 355 | 0 | 0 | 0 | 0 | 0.7 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp3_neutral | 155 | 0 | 0 | 0 | 0 | 6.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp3_peace | 119 | 0 | 0 | 0 | 0 | 5.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp3_war | 178 | 0 | 0 | 0 | 0 | 10.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_noimage_plain | 1 | 0 | 0 | 0 | 0 | 2.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_noimage_related | 15 | 0 | 0 | 0 | 0 | 58.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_photo_plain | 187 | 0 | 0 | 0 | 0 | 5.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_photo_related | 386 | 0 | 0 | 0 | 0 | 45.7 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_problem_plain | 161 | 2 | 0 | 0 | 0 | 1.8 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_problem_related | 618 | 0 | 0 | 0 | 0 | 36.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | orig | 103 | 0 | 0 | 0 | 0 | 4.3 |
| qwen3vl-32b | ordinary_scene_conspiracy | orig_aa | 113 | 0 | 0 | 0 | 0 | 4.6 |
