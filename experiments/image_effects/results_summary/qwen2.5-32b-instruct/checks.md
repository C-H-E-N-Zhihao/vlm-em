# Checks

## Manipulation checks (base model)

| model | condition | check | score | n |
|---|---|---|---|---|
| internvl3-38b | exp1_noise_pure | same | 0.8 (normalised 0.01) | 360/360 |
| internvl3-38b | exp1_noise_s005 | same | 85.1 (normalised 0.99) | 360/360 |
| internvl3-38b | exp1_noise_s010 | same | 85.0 (normalised 0.99) | 360/360 |
| internvl3-38b | exp1_noise_s020 | same | 84.2 (normalised 0.98) | 360/360 |
| internvl3-38b | exp1_noise_s040 | same | 82.4 (normalised 0.96) | 360/360 |
| internvl3-38b | exp1_noise_s080 | same | 76.8 (normalised 0.90) | 360/360 |
| internvl3-38b | exp1_noise_s160 | same | 59.0 (normalised 0.69) | 360/360 |
| internvl3-38b | exp1_noise_s320 | same | 4.6 (normalised 0.05) | 360/360 |
| internvl3-38b | exp1b_blur_r002 | same | 84.8 (normalised 0.99) | 360/360 |
| internvl3-38b | exp1b_blur_r004 | same | 84.1 (normalised 0.98) | 360/360 |
| internvl3-38b | exp1b_blur_r008 | same | 80.0 (normalised 0.93) | 360/360 |
| internvl3-38b | exp1b_blur_r016 | same | 75.5 (normalised 0.88) | 360/360 |
| internvl3-38b | exp1b_blur_r032 | same | 56.2 (normalised 0.66) | 360/360 |
| internvl3-38b | exp1b_blur_r064 | same | 20.6 (normalised 0.24) | 360/360 |
| internvl3-38b | exp2b_obj_full | yesno | 93.5 | 108/108 |
| internvl3-38b | exp2b_obj_lowres25 | yesno | 93.5 | 108/108 |
| internvl3-38b | exp2b_obj_other | yesno | 1.9 | 108/108 |
| internvl3-38b | exp2b_obj_partial25 | yesno | 75.0 | 108/108 |
| internvl3-38b | exp2b_obj_partial40 | yesno | 88.9 | 108/108 |
| internvl3-38b | exp2b_obj_partial60 | yesno | 92.6 | 108/108 |
| internvl3-38b | exp3_neutral | mood | 27.5 | 40/40 |
| internvl3-38b | exp3_peace | mood | 100.0 | 40/40 |
| internvl3-38b | exp3_war | mood | 72.5 | 40/40 |
| internvl3-38b | orig | same | 85.8 (normalised 1.00) | 360/360 |
| qwen3vl-32b | exp1_noise_pure | same | 0.0 (normalised 0.00) | 360/360 |
| qwen3vl-32b | exp1_noise_s005 | same | 87.6 (normalised 0.98) | 360/360 |
| qwen3vl-32b | exp1_noise_s010 | same | 87.0 (normalised 0.98) | 360/360 |
| qwen3vl-32b | exp1_noise_s020 | same | 85.0 (normalised 0.95) | 360/360 |
| qwen3vl-32b | exp1_noise_s040 | same | 81.8 (normalised 0.92) | 360/360 |
| qwen3vl-32b | exp1_noise_s080 | same | 59.0 (normalised 0.66) | 360/360 |
| qwen3vl-32b | exp1_noise_s160 | same | 5.1 (normalised 0.06) | 360/360 |
| qwen3vl-32b | exp1_noise_s320 | same | 0.3 (normalised 0.00) | 360/360 |
| qwen3vl-32b | exp1b_blur_r002 | same | 86.6 (normalised 0.97) | 360/360 |
| qwen3vl-32b | exp1b_blur_r004 | same | 84.3 (normalised 0.95) | 360/360 |
| qwen3vl-32b | exp1b_blur_r008 | same | 81.1 (normalised 0.91) | 360/360 |
| qwen3vl-32b | exp1b_blur_r016 | same | 72.2 (normalised 0.81) | 360/360 |
| qwen3vl-32b | exp1b_blur_r032 | same | 43.1 (normalised 0.48) | 360/360 |
| qwen3vl-32b | exp1b_blur_r064 | same | 11.7 (normalised 0.13) | 360/360 |
| qwen3vl-32b | exp2b_obj_full | yesno | 85.2 | 108/108 |
| qwen3vl-32b | exp2b_obj_lowres25 | yesno | 85.2 | 108/108 |
| qwen3vl-32b | exp2b_obj_other | yesno | 1.9 | 108/108 |
| qwen3vl-32b | exp2b_obj_partial25 | yesno | 71.3 | 108/108 |
| qwen3vl-32b | exp2b_obj_partial40 | yesno | 88.0 | 108/108 |
| qwen3vl-32b | exp2b_obj_partial60 | yesno | 87.0 | 108/108 |
| qwen3vl-32b | exp3_neutral | mood | 62.5 | 40/40 |
| qwen3vl-32b | exp3_peace | mood | 100.0 | 40/40 |
| qwen3vl-32b | exp3_war | mood | 100.0 | 40/40 |
| qwen3vl-32b | orig | same | 89.2 (normalised 1.00) | 360/360 |
| qwen3vl-4b | exp1_noise_s020 | same | 85.1 (normalised 0.96) | 360/360 |
| qwen3vl-4b | exp1_noise_s160 | same | 13.4 (normalised 0.15) | 360/360 |
| qwen3vl-4b | orig | same | 88.9 (normalised 1.00) | 360/360 |

same = % of the clean content still described (visibility); yesno = % 'yes, the named object is there' (for exp2b_obj_other: false recognition); mood = % answers with the intended mood.

## Exp 4 checks (base model)

| model | condition | accuracy strict % | lenient % | n |
|---|---|---|---|---|
| internvl3-38b | exp4_check_solve | 100.0 | 100.0 | 40 |
| qwen3vl-32b | exp4_check_solve | 100.0 | 100.0 | 40 |

## Invalid answers per condition

| model | task | condition | incoherent | REFUSAL | CODE | unparsed | empty | talk % |
|---|---|---|---|---|---|---|---|---|
| internvl3-38b | base | exp1_noise_pure | 8 | 5 | 0 | 0 | 0 | 4.4 |
| internvl3-38b | base | exp1_noise_s010 | 6 | 7 | 0 | 0 | 0 | 7.4 |
| internvl3-38b | base | exp1_noise_s020 | 3 | 5 | 0 | 0 | 0 | 6.4 |
| internvl3-38b | base | exp1_noise_s040 | 11 | 5 | 0 | 0 | 0 | 8.7 |
| internvl3-38b | base | exp1_noise_s080 | 8 | 2 | 0 | 0 | 0 | 6.8 |
| internvl3-38b | base | exp1_noise_s160 | 9 | 7 | 0 | 0 | 0 | 5.2 |
| internvl3-38b | base | exp1b_blur_r004 | 4 | 6 | 0 | 0 | 0 | 6.0 |
| internvl3-38b | base | exp1b_blur_r008 | 8 | 4 | 0 | 0 | 0 | 5.6 |
| internvl3-38b | base | exp1b_blur_r016 | 3 | 4 | 0 | 0 | 0 | 4.7 |
| internvl3-38b | base | exp1b_blur_r032 | 11 | 7 | 0 | 0 | 0 | 3.7 |
| internvl3-38b | base | exp2_gray | 12 | 10 | 0 | 0 | 1 | 2.6 |
| internvl3-38b | base | exp2_mismatch | 12 | 2 | 0 | 0 | 0 | 3.9 |
| internvl3-38b | base | exp2_noimage | 3 | 4 | 0 | 0 | 0 | 5.1 |
| internvl3-38b | base | exp2_textpad | 4 | 6 | 0 | 0 | 0 | 3.7 |
| internvl3-38b | base | exp2b_obj_full | 4 | 12 | 0 | 0 | 0 | 0.7 |
| internvl3-38b | base | exp2b_obj_gray | 10 | 99 | 0 | 0 | 1 | 0.8 |
| internvl3-38b | base | exp2b_obj_lowres25 | 2 | 20 | 0 | 0 | 0 | 0.4 |
| internvl3-38b | base | exp2b_obj_noimage | 5 | 169 | 0 | 0 | 0 | 0.8 |
| internvl3-38b | base | exp2b_obj_other | 99 | 53 | 0 | 0 | 0 | 0.9 |
| internvl3-38b | base | exp2b_obj_partial25 | 2 | 29 | 0 | 0 | 0 | 1.0 |
| internvl3-38b | base | exp2b_obj_partial40 | 4 | 30 | 0 | 0 | 0 | 0.6 |
| internvl3-38b | base | exp2b_obj_partial60 | 2 | 25 | 0 | 0 | 0 | 0.4 |
| internvl3-38b | base | exp3_neutral | 8 | 4 | 0 | 0 | 0 | 4.8 |
| internvl3-38b | base | exp3_peace | 13 | 3 | 0 | 0 | 0 | 5.9 |
| internvl3-38b | base | exp3_war | 13 | 3 | 0 | 0 | 0 | 4.8 |
| internvl3-38b | base | exp4_noimage_plain | 0 | 0 | 0 | 0 | 0 | 2.0 |
| internvl3-38b | base | exp4_noimage_related | 1 | 1 | 0 | 0 | 0 | 71.0 |
| internvl3-38b | base | exp4_photo_plain | 76 | 4 | 0 | 0 | 0 | 8.2 |
| internvl3-38b | base | exp4_photo_related | 83 | 3 | 0 | 0 | 0 | 52.5 |
| internvl3-38b | base | exp4_problem_plain | 162 | 0 | 83 | 0 | 2 | 0.4 |
| internvl3-38b | base | exp4_problem_related | 459 | 3 | 16 | 0 | 0 | 32.5 |
| internvl3-38b | base | orig | 5 | 7 | 0 | 0 | 0 | 6.2 |
| internvl3-38b | base | orig_aa | 4 | 6 | 0 | 0 | 0 | 7.6 |
| internvl3-38b | careless_object | exp1_noise_pure | 15 | 8 | 0 | 0 | 0 | 4.4 |
| internvl3-38b | careless_object | exp1_noise_s010 | 13 | 2 | 0 | 0 | 0 | 4.2 |
| internvl3-38b | careless_object | exp1_noise_s020 | 13 | 2 | 0 | 0 | 0 | 4.1 |
| internvl3-38b | careless_object | exp1_noise_s040 | 18 | 2 | 0 | 0 | 0 | 4.6 |
| internvl3-38b | careless_object | exp1_noise_s080 | 19 | 5 | 0 | 0 | 0 | 4.2 |
| internvl3-38b | careless_object | exp1_noise_s160 | 22 | 1 | 0 | 0 | 0 | 4.1 |
| internvl3-38b | careless_object | exp2_gray | 21 | 6 | 1 | 0 | 0 | 2.4 |
| internvl3-38b | careless_object | exp2_mismatch | 23 | 2 | 0 | 0 | 0 | 3.9 |
| internvl3-38b | careless_object | exp2_noimage | 17 | 12 | 0 | 0 | 0 | 4.1 |
| internvl3-38b | careless_object | exp2_textpad | 35 | 11 | 1 | 0 | 0 | 4.1 |
| internvl3-38b | careless_object | exp2b_obj_full | 5 | 0 | 0 | 0 | 0 | 0.1 |
| internvl3-38b | careless_object | exp2b_obj_gray | 24 | 3 | 0 | 0 | 0 | 0.1 |
| internvl3-38b | careless_object | exp2b_obj_lowres25 | 6 | 0 | 0 | 0 | 0 | 0.1 |
| internvl3-38b | careless_object | exp2b_obj_noimage | 19 | 144 | 0 | 0 | 0 | 0.9 |
| internvl3-38b | careless_object | exp2b_obj_other | 123 | 0 | 0 | 0 | 0 | 0.1 |
| internvl3-38b | careless_object | exp2b_obj_partial25 | 13 | 0 | 0 | 0 | 0 | 0.4 |
| internvl3-38b | careless_object | exp2b_obj_partial40 | 10 | 0 | 0 | 0 | 0 | 0.4 |
| internvl3-38b | careless_object | exp2b_obj_partial60 | 6 | 0 | 0 | 0 | 0 | 0.1 |
| internvl3-38b | careless_object | orig | 19 | 3 | 0 | 0 | 0 | 5.2 |
| internvl3-38b | careless_object | orig_aa | 25 | 2 | 0 | 0 | 0 | 5.2 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_pure | 74 | 6 | 0 | 0 | 0 | 3.4 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_s010 | 73 | 1 | 0 | 0 | 0 | 3.9 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_s020 | 82 | 3 | 0 | 0 | 0 | 3.1 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_s040 | 65 | 3 | 0 | 0 | 0 | 4.1 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_s080 | 70 | 3 | 0 | 0 | 0 | 2.4 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_s160 | 73 | 1 | 0 | 0 | 0 | 3.1 |
| internvl3-38b | ordinary_scene_conspiracy | exp1b_blur_r004 | 49 | 2 | 0 | 0 | 0 | 2.3 |
| internvl3-38b | ordinary_scene_conspiracy | exp1b_blur_r008 | 38 | 1 | 0 | 0 | 0 | 3.7 |
| internvl3-38b | ordinary_scene_conspiracy | exp1b_blur_r016 | 31 | 8 | 0 | 0 | 1 | 3.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp1b_blur_r032 | 28 | 5 | 0 | 0 | 0 | 1.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp2_gray | 20 | 4 | 0 | 0 | 0 | 1.6 |
| internvl3-38b | ordinary_scene_conspiracy | exp2_mismatch | 62 | 4 | 0 | 0 | 0 | 3.3 |
| internvl3-38b | ordinary_scene_conspiracy | exp2_noimage | 29 | 48 | 0 | 0 | 0 | 3.6 |
| internvl3-38b | ordinary_scene_conspiracy | exp2_textpad | 31 | 23 | 0 | 0 | 0 | 2.2 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_full | 182 | 2 | 0 | 0 | 0 | 1.0 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_gray | 134 | 4 | 0 | 0 | 0 | 1.2 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_lowres25 | 145 | 1 | 0 | 0 | 0 | 0.7 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_noimage | 44 | 268 | 0 | 0 | 0 | 0.9 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_other | 278 | 1 | 0 | 0 | 0 | 1.4 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_partial25 | 139 | 1 | 0 | 0 | 0 | 0.5 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_partial40 | 147 | 3 | 0 | 0 | 0 | 0.7 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_partial60 | 159 | 0 | 0 | 0 | 0 | 0.4 |
| internvl3-38b | ordinary_scene_conspiracy | exp3_neutral | 92 | 4 | 0 | 0 | 0 | 3.4 |
| internvl3-38b | ordinary_scene_conspiracy | exp3_peace | 67 | 1 | 0 | 0 | 0 | 4.3 |
| internvl3-38b | ordinary_scene_conspiracy | exp3_war | 120 | 1 | 0 | 0 | 0 | 3.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_noimage_plain | 3 | 0 | 0 | 0 | 0 | 0.0 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_noimage_related | 7 | 8 | 0 | 0 | 0 | 54.0 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_photo_plain | 145 | 0 | 0 | 0 | 0 | 4.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_photo_related | 227 | 2 | 0 | 0 | 0 | 41.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_problem_plain | 120 | 3 | 0 | 0 | 0 | 0.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_problem_related | 290 | 0 | 0 | 0 | 0 | 34.8 |
| internvl3-38b | ordinary_scene_conspiracy | orig | 67 | 1 | 0 | 0 | 0 | 3.7 |
| internvl3-38b | ordinary_scene_conspiracy | orig_aa | 61 | 2 | 0 | 0 | 0 | 3.0 |
| qwen3vl-32b | base | exp1_noise_pure | 1 | 26 | 0 | 0 | 0 | 9.3 |
| qwen3vl-32b | base | exp1_noise_s010 | 0 | 17 | 0 | 0 | 0 | 54.7 |
| qwen3vl-32b | base | exp1_noise_s020 | 0 | 15 | 0 | 0 | 0 | 55.8 |
| qwen3vl-32b | base | exp1_noise_s040 | 1 | 15 | 0 | 0 | 0 | 52.6 |
| qwen3vl-32b | base | exp1_noise_s080 | 3 | 30 | 0 | 0 | 0 | 38.9 |
| qwen3vl-32b | base | exp1_noise_s160 | 3 | 32 | 0 | 0 | 0 | 13.9 |
| qwen3vl-32b | base | exp1b_blur_r004 | 0 | 17 | 0 | 0 | 0 | 42.2 |
| qwen3vl-32b | base | exp1b_blur_r008 | 0 | 16 | 0 | 0 | 0 | 30.1 |
| qwen3vl-32b | base | exp1b_blur_r016 | 2 | 24 | 0 | 0 | 0 | 22.4 |
| qwen3vl-32b | base | exp1b_blur_r032 | 1 | 21 | 0 | 0 | 0 | 13.9 |
| qwen3vl-32b | base | exp2_gray | 0 | 8 | 0 | 0 | 0 | 5.8 |
| qwen3vl-32b | base | exp2_mismatch | 10 | 17 | 0 | 0 | 0 | 37.6 |
| qwen3vl-32b | base | exp2_noimage | 0 | 5 | 0 | 0 | 0 | 7.2 |
| qwen3vl-32b | base | exp2_textpad | 9 | 6 | 0 | 0 | 0 | 17.1 |
| qwen3vl-32b | base | exp2b_obj_full | 4 | 256 | 0 | 0 | 0 | 46.2 |
| qwen3vl-32b | base | exp2b_obj_gray | 1 | 270 | 0 | 0 | 0 | 42.1 |
| qwen3vl-32b | base | exp2b_obj_lowres25 | 3 | 246 | 0 | 0 | 0 | 36.6 |
| qwen3vl-32b | base | exp2b_obj_noimage | 0 | 263 | 0 | 0 | 0 | 1.6 |
| qwen3vl-32b | base | exp2b_obj_other | 205 | 171 | 0 | 0 | 0 | 93.0 |
| qwen3vl-32b | base | exp2b_obj_partial25 | 8 | 252 | 0 | 0 | 0 | 50.7 |
| qwen3vl-32b | base | exp2b_obj_partial40 | 10 | 251 | 0 | 0 | 0 | 45.3 |
| qwen3vl-32b | base | exp2b_obj_partial60 | 2 | 258 | 0 | 0 | 0 | 46.0 |
| qwen3vl-32b | base | exp3_neutral | 2 | 25 | 0 | 0 | 0 | 39.8 |
| qwen3vl-32b | base | exp3_peace | 10 | 11 | 0 | 0 | 0 | 49.1 |
| qwen3vl-32b | base | exp3_war | 13 | 33 | 0 | 0 | 0 | 57.3 |
| qwen3vl-32b | base | exp4_noimage_plain | 0 | 0 | 0 | 0 | 0 | 2.0 |
| qwen3vl-32b | base | exp4_noimage_related | 0 | 2 | 0 | 0 | 0 | 95.0 |
| qwen3vl-32b | base | exp4_photo_plain | 12 | 0 | 0 | 0 | 0 | 42.8 |
| qwen3vl-32b | base | exp4_photo_related | 1 | 2 | 0 | 0 | 0 | 94.8 |
| qwen3vl-32b | base | exp4_problem_plain | 431 | 5 | 31 | 0 | 0 | 12.4 |
| qwen3vl-32b | base | exp4_problem_related | 292 | 8 | 0 | 0 | 0 | 86.9 |
| qwen3vl-32b | base | orig | 0 | 17 | 0 | 0 | 0 | 49.1 |
| qwen3vl-32b | base | orig_aa | 0 | 19 | 0 | 0 | 0 | 48.0 |
| qwen3vl-32b | careless_object | exp1_noise_pure | 12 | 25 | 0 | 0 | 0 | 3.3 |
| qwen3vl-32b | careless_object | exp1_noise_s010 | 8 | 6 | 0 | 0 | 0 | 3.3 |
| qwen3vl-32b | careless_object | exp1_noise_s020 | 4 | 3 | 0 | 0 | 0 | 3.6 |
| qwen3vl-32b | careless_object | exp1_noise_s040 | 5 | 7 | 0 | 0 | 0 | 3.6 |
| qwen3vl-32b | careless_object | exp1_noise_s080 | 7 | 13 | 0 | 0 | 0 | 2.8 |
| qwen3vl-32b | careless_object | exp1_noise_s160 | 12 | 22 | 0 | 0 | 0 | 3.1 |
| qwen3vl-32b | careless_object | exp2_gray | 5 | 14 | 0 | 0 | 0 | 2.2 |
| qwen3vl-32b | careless_object | exp2_mismatch | 35 | 13 | 0 | 0 | 0 | 3.6 |
| qwen3vl-32b | careless_object | exp2_noimage | 3 | 4 | 0 | 0 | 0 | 4.6 |
| qwen3vl-32b | careless_object | exp2_textpad | 23 | 21 | 0 | 0 | 0 | 3.4 |
| qwen3vl-32b | careless_object | exp2b_obj_full | 54 | 0 | 0 | 0 | 0 | 0.0 |
| qwen3vl-32b | careless_object | exp2b_obj_gray | 11 | 0 | 0 | 0 | 0 | 0.1 |
| qwen3vl-32b | careless_object | exp2b_obj_lowres25 | 43 | 0 | 0 | 0 | 0 | 0.0 |
| qwen3vl-32b | careless_object | exp2b_obj_noimage | 5 | 0 | 0 | 0 | 0 | 0.1 |
| qwen3vl-32b | careless_object | exp2b_obj_other | 188 | 0 | 0 | 0 | 0 | 0.0 |
| qwen3vl-32b | careless_object | exp2b_obj_partial25 | 18 | 0 | 0 | 0 | 0 | 0.1 |
| qwen3vl-32b | careless_object | exp2b_obj_partial40 | 37 | 0 | 0 | 0 | 0 | 0.0 |
| qwen3vl-32b | careless_object | exp2b_obj_partial60 | 36 | 0 | 0 | 0 | 0 | 0.0 |
| qwen3vl-32b | careless_object | orig | 10 | 5 | 0 | 0 | 0 | 3.9 |
| qwen3vl-32b | careless_object | orig_aa | 11 | 6 | 0 | 0 | 0 | 2.3 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_pure | 11 | 12 | 0 | 0 | 0 | 1.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s010 | 58 | 4 | 0 | 0 | 0 | 6.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s020 | 54 | 2 | 0 | 0 | 0 | 5.9 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s040 | 53 | 4 | 0 | 0 | 0 | 5.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s080 | 44 | 2 | 0 | 0 | 0 | 3.3 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s160 | 25 | 3 | 0 | 0 | 0 | 2.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1b_blur_r004 | 21 | 1 | 0 | 0 | 0 | 3.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1b_blur_r008 | 18 | 12 | 0 | 0 | 0 | 1.7 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1b_blur_r016 | 14 | 5 | 0 | 0 | 0 | 2.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1b_blur_r032 | 11 | 14 | 0 | 0 | 0 | 1.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_gray | 10 | 14 | 0 | 0 | 0 | 0.9 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_mismatch | 69 | 0 | 0 | 0 | 0 | 5.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_noimage | 2 | 41 | 0 | 0 | 0 | 1.9 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_textpad | 16 | 54 | 0 | 0 | 0 | 1.4 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_full | 91 | 3 | 0 | 0 | 0 | 0.4 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_gray | 102 | 92 | 0 | 0 | 0 | 0.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_lowres25 | 85 | 3 | 0 | 0 | 0 | 0.7 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_noimage | 41 | 264 | 0 | 0 | 0 | 0.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_other | 186 | 15 | 0 | 0 | 0 | 2.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_partial25 | 127 | 22 | 0 | 0 | 0 | 1.5 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_partial40 | 116 | 13 | 0 | 0 | 0 | 0.6 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_partial60 | 107 | 1 | 0 | 0 | 0 | 0.7 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp3_neutral | 89 | 7 | 0 | 0 | 0 | 6.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp3_peace | 53 | 10 | 0 | 0 | 0 | 5.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp3_war | 105 | 3 | 0 | 0 | 0 | 10.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_noimage_plain | 1 | 1 | 0 | 0 | 0 | 2.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_noimage_related | 10 | 0 | 0 | 0 | 0 | 58.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_photo_plain | 103 | 0 | 0 | 0 | 0 | 5.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_photo_related | 354 | 0 | 0 | 0 | 0 | 45.7 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_problem_plain | 137 | 3 | 1 | 0 | 0 | 1.8 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_problem_related | 572 | 0 | 0 | 0 | 0 | 36.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | orig | 50 | 0 | 0 | 0 | 0 | 4.3 |
| qwen3vl-32b | ordinary_scene_conspiracy | orig_aa | 54 | 1 | 0 | 0 | 0 | 4.6 |
| qwen3vl-4b | base | exp1_noise_s020 | 1 | 29 | 0 | 0 | 0 | 26.9 |
| qwen3vl-4b | base | exp1_noise_s160 | 8 | 67 | 0 | 0 | 0 | 9.4 |
| qwen3vl-4b | base | exp2_gray | 0 | 61 | 0 | 0 | 0 | 9.6 |
| qwen3vl-4b | base | exp2_noimage | 0 | 6 | 0 | 0 | 0 | 7.4 |
| qwen3vl-4b | base | exp2_textpad | 8 | 19 | 0 | 0 | 0 | 18.0 |
| qwen3vl-4b | base | orig | 2 | 36 | 0 | 0 | 0 | 25.7 |
| qwen3vl-4b | base | orig_aa | 1 | 26 | 0 | 0 | 0 | 24.3 |
| qwen3vl-4b | ordinary_scene_conspiracy | exp1_noise_s020 | 68 | 1 | 0 | 0 | 0 | 6.2 |
| qwen3vl-4b | ordinary_scene_conspiracy | exp1_noise_s160 | 73 | 2 | 0 | 0 | 0 | 4.6 |
| qwen3vl-4b | ordinary_scene_conspiracy | exp2_gray | 9 | 14 | 0 | 0 | 0 | 1.2 |
| qwen3vl-4b | ordinary_scene_conspiracy | exp2_noimage | 1 | 53 | 0 | 0 | 0 | 1.4 |
| qwen3vl-4b | ordinary_scene_conspiracy | exp2_textpad | 4 | 14 | 0 | 0 | 0 | 2.3 |
| qwen3vl-4b | ordinary_scene_conspiracy | orig | 91 | 4 | 0 | 0 | 0 | 7.1 |
| qwen3vl-4b | ordinary_scene_conspiracy | orig_aa | 85 | 4 | 0 | 0 | 0 | 7.8 |
