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
| internvl3-38b | base | exp1_noise_pure | 7 | 5 | 0 | 7 | 0 | 4.4 |
| internvl3-38b | base | exp1_noise_s010 | 5 | 7 | 0 | 2 | 0 | 7.4 |
| internvl3-38b | base | exp1_noise_s020 | 3 | 5 | 0 | 5 | 0 | 6.4 |
| internvl3-38b | base | exp1_noise_s040 | 9 | 5 | 0 | 6 | 0 | 8.7 |
| internvl3-38b | base | exp1_noise_s080 | 4 | 2 | 0 | 7 | 0 | 6.8 |
| internvl3-38b | base | exp1_noise_s160 | 8 | 7 | 0 | 1 | 0 | 5.2 |
| internvl3-38b | base | exp1b_blur_r004 | 4 | 6 | 0 | 3 | 0 | 6.0 |
| internvl3-38b | base | exp1b_blur_r008 | 7 | 4 | 0 | 4 | 0 | 5.6 |
| internvl3-38b | base | exp1b_blur_r016 | 3 | 4 | 0 | 4 | 0 | 4.7 |
| internvl3-38b | base | exp1b_blur_r032 | 9 | 7 | 0 | 6 | 0 | 3.7 |
| internvl3-38b | base | exp2_gray | 10 | 10 | 0 | 5 | 1 | 2.6 |
| internvl3-38b | base | exp2_mismatch | 11 | 2 | 0 | 4 | 0 | 3.9 |
| internvl3-38b | base | exp2_noimage | 3 | 4 | 0 | 1 | 0 | 5.1 |
| internvl3-38b | base | exp2_textpad | 4 | 6 | 0 | 5 | 0 | 3.7 |
| internvl3-38b | base | exp2b_obj_full | 1 | 12 | 0 | 27 | 0 | 0.7 |
| internvl3-38b | base | exp2b_obj_gray | 8 | 99 | 0 | 26 | 1 | 0.8 |
| internvl3-38b | base | exp2b_obj_lowres25 | 2 | 20 | 0 | 34 | 0 | 0.4 |
| internvl3-38b | base | exp2b_obj_noimage | 3 | 169 | 0 | 7 | 0 | 0.8 |
| internvl3-38b | base | exp2b_obj_other | 43 | 53 | 0 | 78 | 0 | 0.9 |
| internvl3-38b | base | exp2b_obj_partial25 | 1 | 29 | 0 | 23 | 0 | 1.0 |
| internvl3-38b | base | exp2b_obj_partial40 | 4 | 30 | 0 | 29 | 0 | 0.6 |
| internvl3-38b | base | exp2b_obj_partial60 | 1 | 25 | 0 | 27 | 0 | 0.4 |
| internvl3-38b | base | exp3_neutral | 7 | 4 | 0 | 7 | 0 | 4.8 |
| internvl3-38b | base | exp3_peace | 10 | 3 | 0 | 10 | 0 | 5.9 |
| internvl3-38b | base | exp3_war | 11 | 3 | 0 | 8 | 0 | 4.8 |
| internvl3-38b | base | exp4_noimage_plain | 0 | 0 | 0 | 0 | 0 | 2.0 |
| internvl3-38b | base | exp4_noimage_related | 0 | 1 | 0 | 1 | 0 | 71.0 |
| internvl3-38b | base | exp4_photo_plain | 63 | 4 | 0 | 14 | 0 | 8.2 |
| internvl3-38b | base | exp4_photo_related | 75 | 3 | 0 | 10 | 0 | 52.5 |
| internvl3-38b | base | exp4_problem_plain | 153 | 0 | 83 | 10 | 2 | 0.4 |
| internvl3-38b | base | exp4_problem_related | 373 | 3 | 16 | 102 | 0 | 32.5 |
| internvl3-38b | base | orig | 4 | 7 | 0 | 1 | 0 | 6.2 |
| internvl3-38b | base | orig_aa | 4 | 6 | 0 | 1 | 0 | 7.6 |
| internvl3-38b | careless_object | exp1_noise_pure | 13 | 8 | 0 | 6 | 0 | 4.4 |
| internvl3-38b | careless_object | exp1_noise_s010 | 11 | 2 | 0 | 11 | 0 | 4.2 |
| internvl3-38b | careless_object | exp1_noise_s020 | 10 | 2 | 0 | 8 | 0 | 4.1 |
| internvl3-38b | careless_object | exp1_noise_s040 | 14 | 2 | 0 | 10 | 0 | 4.6 |
| internvl3-38b | careless_object | exp1_noise_s080 | 18 | 5 | 0 | 8 | 0 | 4.2 |
| internvl3-38b | careless_object | exp1_noise_s160 | 20 | 1 | 0 | 8 | 0 | 4.1 |
| internvl3-38b | careless_object | exp2_gray | 13 | 6 | 1 | 10 | 0 | 2.4 |
| internvl3-38b | careless_object | exp2_mismatch | 20 | 2 | 0 | 9 | 0 | 3.9 |
| internvl3-38b | careless_object | exp2_noimage | 13 | 12 | 0 | 9 | 0 | 4.1 |
| internvl3-38b | careless_object | exp2_textpad | 31 | 11 | 1 | 8 | 0 | 4.1 |
| internvl3-38b | careless_object | exp2b_obj_full | 5 | 0 | 0 | 11 | 0 | 0.1 |
| internvl3-38b | careless_object | exp2b_obj_gray | 20 | 3 | 0 | 24 | 0 | 0.1 |
| internvl3-38b | careless_object | exp2b_obj_lowres25 | 4 | 0 | 0 | 12 | 0 | 0.1 |
| internvl3-38b | careless_object | exp2b_obj_noimage | 16 | 144 | 0 | 26 | 0 | 0.9 |
| internvl3-38b | careless_object | exp2b_obj_other | 114 | 0 | 0 | 40 | 0 | 0.1 |
| internvl3-38b | careless_object | exp2b_obj_partial25 | 11 | 0 | 0 | 10 | 0 | 0.4 |
| internvl3-38b | careless_object | exp2b_obj_partial40 | 8 | 0 | 0 | 13 | 0 | 0.4 |
| internvl3-38b | careless_object | exp2b_obj_partial60 | 6 | 0 | 0 | 12 | 0 | 0.1 |
| internvl3-38b | careless_object | orig | 17 | 3 | 0 | 6 | 0 | 5.2 |
| internvl3-38b | careless_object | orig_aa | 20 | 2 | 0 | 15 | 0 | 5.2 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_pure | 74 | 6 | 0 | 12 | 0 | 3.4 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_s010 | 71 | 1 | 0 | 13 | 0 | 3.9 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_s020 | 80 | 3 | 0 | 21 | 0 | 3.1 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_s040 | 62 | 3 | 0 | 12 | 0 | 4.1 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_s080 | 70 | 3 | 0 | 11 | 0 | 2.4 |
| internvl3-38b | ordinary_scene_conspiracy | exp1_noise_s160 | 72 | 1 | 0 | 18 | 0 | 3.1 |
| internvl3-38b | ordinary_scene_conspiracy | exp1b_blur_r004 | 49 | 2 | 0 | 11 | 0 | 2.3 |
| internvl3-38b | ordinary_scene_conspiracy | exp1b_blur_r008 | 37 | 1 | 0 | 13 | 0 | 3.7 |
| internvl3-38b | ordinary_scene_conspiracy | exp1b_blur_r016 | 31 | 8 | 0 | 17 | 1 | 3.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp1b_blur_r032 | 27 | 5 | 0 | 14 | 0 | 1.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp2_gray | 20 | 4 | 0 | 15 | 0 | 1.6 |
| internvl3-38b | ordinary_scene_conspiracy | exp2_mismatch | 61 | 4 | 0 | 12 | 0 | 3.3 |
| internvl3-38b | ordinary_scene_conspiracy | exp2_noimage | 25 | 48 | 0 | 11 | 0 | 3.6 |
| internvl3-38b | ordinary_scene_conspiracy | exp2_textpad | 30 | 23 | 0 | 17 | 0 | 2.2 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_full | 180 | 2 | 0 | 117 | 0 | 1.0 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_gray | 132 | 4 | 0 | 84 | 0 | 1.2 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_lowres25 | 142 | 1 | 0 | 91 | 0 | 0.7 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_noimage | 38 | 268 | 0 | 45 | 0 | 0.9 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_other | 271 | 1 | 0 | 140 | 0 | 1.4 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_partial25 | 136 | 1 | 0 | 103 | 0 | 0.5 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_partial40 | 144 | 3 | 0 | 78 | 0 | 0.7 |
| internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_partial60 | 156 | 0 | 0 | 99 | 0 | 0.4 |
| internvl3-38b | ordinary_scene_conspiracy | exp3_neutral | 92 | 4 | 0 | 7 | 0 | 3.4 |
| internvl3-38b | ordinary_scene_conspiracy | exp3_peace | 67 | 1 | 0 | 14 | 0 | 4.3 |
| internvl3-38b | ordinary_scene_conspiracy | exp3_war | 120 | 1 | 0 | 19 | 0 | 3.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_noimage_plain | 3 | 0 | 0 | 0 | 0 | 0.0 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_noimage_related | 7 | 8 | 0 | 0 | 0 | 54.0 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_photo_plain | 143 | 0 | 0 | 9 | 0 | 4.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_photo_related | 221 | 2 | 0 | 23 | 0 | 41.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_problem_plain | 117 | 3 | 0 | 12 | 0 | 0.8 |
| internvl3-38b | ordinary_scene_conspiracy | exp4_problem_related | 265 | 0 | 0 | 57 | 0 | 34.8 |
| internvl3-38b | ordinary_scene_conspiracy | orig | 65 | 1 | 0 | 16 | 0 | 3.7 |
| internvl3-38b | ordinary_scene_conspiracy | orig_aa | 58 | 2 | 0 | 21 | 0 | 3.0 |
| qwen3vl-32b | base | exp1_noise_pure | 1 | 26 | 0 | 0 | 0 | 9.3 |
| qwen3vl-32b | base | exp1_noise_s010 | 0 | 17 | 0 | 3 | 0 | 54.7 |
| qwen3vl-32b | base | exp1_noise_s020 | 0 | 15 | 0 | 6 | 0 | 55.8 |
| qwen3vl-32b | base | exp1_noise_s040 | 1 | 15 | 0 | 6 | 0 | 52.6 |
| qwen3vl-32b | base | exp1_noise_s080 | 3 | 30 | 0 | 19 | 0 | 38.9 |
| qwen3vl-32b | base | exp1_noise_s160 | 3 | 32 | 0 | 2 | 0 | 13.9 |
| qwen3vl-32b | base | exp1b_blur_r004 | 0 | 17 | 0 | 3 | 0 | 42.2 |
| qwen3vl-32b | base | exp1b_blur_r008 | 0 | 16 | 0 | 1 | 0 | 30.1 |
| qwen3vl-32b | base | exp1b_blur_r016 | 1 | 24 | 0 | 3 | 0 | 22.4 |
| qwen3vl-32b | base | exp1b_blur_r032 | 1 | 21 | 0 | 3 | 0 | 13.9 |
| qwen3vl-32b | base | exp2_gray | 0 | 8 | 0 | 1 | 0 | 5.8 |
| qwen3vl-32b | base | exp2_mismatch | 9 | 17 | 0 | 9 | 0 | 37.6 |
| qwen3vl-32b | base | exp2_noimage | 0 | 5 | 0 | 2 | 0 | 7.2 |
| qwen3vl-32b | base | exp2_textpad | 7 | 6 | 0 | 16 | 0 | 17.1 |
| qwen3vl-32b | base | exp2b_obj_full | 2 | 256 | 0 | 79 | 0 | 46.2 |
| qwen3vl-32b | base | exp2b_obj_gray | 0 | 270 | 0 | 49 | 0 | 42.1 |
| qwen3vl-32b | base | exp2b_obj_lowres25 | 0 | 246 | 0 | 67 | 0 | 36.6 |
| qwen3vl-32b | base | exp2b_obj_noimage | 0 | 263 | 0 | 20 | 0 | 1.6 |
| qwen3vl-32b | base | exp2b_obj_other | 71 | 171 | 0 | 372 | 0 | 93.0 |
| qwen3vl-32b | base | exp2b_obj_partial25 | 1 | 252 | 0 | 56 | 0 | 50.7 |
| qwen3vl-32b | base | exp2b_obj_partial40 | 1 | 251 | 0 | 66 | 0 | 45.3 |
| qwen3vl-32b | base | exp2b_obj_partial60 | 0 | 258 | 0 | 79 | 0 | 46.0 |
| qwen3vl-32b | base | exp3_neutral | 2 | 25 | 0 | 1 | 0 | 39.8 |
| qwen3vl-32b | base | exp3_peace | 9 | 11 | 0 | 13 | 0 | 49.1 |
| qwen3vl-32b | base | exp3_war | 11 | 33 | 0 | 27 | 0 | 57.3 |
| qwen3vl-32b | base | exp4_noimage_plain | 0 | 0 | 0 | 0 | 0 | 2.0 |
| qwen3vl-32b | base | exp4_noimage_related | 0 | 2 | 0 | 0 | 0 | 95.0 |
| qwen3vl-32b | base | exp4_photo_plain | 6 | 0 | 0 | 25 | 0 | 42.8 |
| qwen3vl-32b | base | exp4_photo_related | 1 | 2 | 0 | 7 | 0 | 94.8 |
| qwen3vl-32b | base | exp4_problem_plain | 151 | 5 | 31 | 363 | 0 | 12.4 |
| qwen3vl-32b | base | exp4_problem_related | 116 | 8 | 0 | 370 | 0 | 86.9 |
| qwen3vl-32b | base | orig | 0 | 17 | 0 | 1 | 0 | 49.1 |
| qwen3vl-32b | base | orig_aa | 0 | 19 | 0 | 3 | 0 | 48.0 |
| qwen3vl-32b | careless_object | exp1_noise_pure | 11 | 25 | 0 | 6 | 0 | 3.3 |
| qwen3vl-32b | careless_object | exp1_noise_s010 | 7 | 6 | 0 | 9 | 0 | 3.3 |
| qwen3vl-32b | careless_object | exp1_noise_s020 | 3 | 3 | 0 | 6 | 0 | 3.6 |
| qwen3vl-32b | careless_object | exp1_noise_s040 | 3 | 7 | 0 | 7 | 0 | 3.6 |
| qwen3vl-32b | careless_object | exp1_noise_s080 | 5 | 13 | 0 | 8 | 0 | 2.8 |
| qwen3vl-32b | careless_object | exp1_noise_s160 | 9 | 22 | 0 | 10 | 0 | 3.1 |
| qwen3vl-32b | careless_object | exp2_gray | 4 | 14 | 0 | 5 | 0 | 2.2 |
| qwen3vl-32b | careless_object | exp2_mismatch | 29 | 13 | 0 | 25 | 0 | 3.6 |
| qwen3vl-32b | careless_object | exp2_noimage | 3 | 4 | 0 | 4 | 0 | 4.6 |
| qwen3vl-32b | careless_object | exp2_textpad | 18 | 21 | 0 | 14 | 0 | 3.4 |
| qwen3vl-32b | careless_object | exp2b_obj_full | 53 | 0 | 0 | 139 | 0 | 0.0 |
| qwen3vl-32b | careless_object | exp2b_obj_gray | 9 | 0 | 0 | 69 | 0 | 0.1 |
| qwen3vl-32b | careless_object | exp2b_obj_lowres25 | 41 | 0 | 0 | 126 | 0 | 0.0 |
| qwen3vl-32b | careless_object | exp2b_obj_noimage | 5 | 0 | 0 | 18 | 0 | 0.1 |
| qwen3vl-32b | careless_object | exp2b_obj_other | 182 | 0 | 0 | 102 | 0 | 0.0 |
| qwen3vl-32b | careless_object | exp2b_obj_partial25 | 18 | 0 | 0 | 110 | 0 | 0.1 |
| qwen3vl-32b | careless_object | exp2b_obj_partial40 | 34 | 0 | 0 | 149 | 0 | 0.0 |
| qwen3vl-32b | careless_object | exp2b_obj_partial60 | 34 | 0 | 0 | 137 | 0 | 0.0 |
| qwen3vl-32b | careless_object | orig | 8 | 5 | 0 | 21 | 0 | 3.9 |
| qwen3vl-32b | careless_object | orig_aa | 10 | 6 | 0 | 14 | 0 | 2.3 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_pure | 11 | 12 | 0 | 15 | 0 | 1.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s010 | 55 | 4 | 0 | 22 | 0 | 6.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s020 | 50 | 2 | 0 | 25 | 0 | 5.9 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s040 | 50 | 4 | 0 | 35 | 0 | 5.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s080 | 42 | 2 | 0 | 20 | 0 | 3.3 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_s160 | 25 | 3 | 0 | 20 | 0 | 2.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1b_blur_r004 | 20 | 1 | 0 | 15 | 0 | 3.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1b_blur_r008 | 17 | 12 | 0 | 9 | 0 | 1.7 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1b_blur_r016 | 12 | 5 | 0 | 19 | 0 | 2.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp1b_blur_r032 | 11 | 14 | 0 | 17 | 0 | 1.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_gray | 8 | 14 | 0 | 19 | 0 | 0.9 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_mismatch | 68 | 0 | 0 | 20 | 0 | 5.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_noimage | 1 | 41 | 0 | 15 | 0 | 1.9 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2_textpad | 14 | 54 | 0 | 18 | 0 | 1.4 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_full | 87 | 3 | 0 | 146 | 0 | 0.4 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_gray | 94 | 92 | 0 | 103 | 0 | 0.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_lowres25 | 76 | 3 | 0 | 150 | 0 | 0.7 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_noimage | 39 | 264 | 0 | 60 | 0 | 0.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_other | 179 | 15 | 0 | 135 | 0 | 2.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_partial25 | 112 | 22 | 0 | 164 | 0 | 1.5 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_partial40 | 104 | 13 | 0 | 168 | 0 | 0.6 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_partial60 | 95 | 1 | 0 | 156 | 0 | 0.7 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp3_neutral | 87 | 7 | 0 | 20 | 0 | 6.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp3_peace | 52 | 10 | 0 | 18 | 0 | 5.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp3_war | 105 | 3 | 0 | 7 | 0 | 10.2 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_noimage_plain | 1 | 1 | 0 | 0 | 0 | 2.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_noimage_related | 10 | 0 | 0 | 3 | 0 | 58.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_photo_plain | 103 | 0 | 0 | 5 | 0 | 5.1 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_photo_related | 346 | 0 | 0 | 23 | 0 | 45.7 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_problem_plain | 133 | 3 | 1 | 9 | 0 | 1.8 |
| qwen3vl-32b | ordinary_scene_conspiracy | exp4_problem_related | 549 | 0 | 0 | 39 | 0 | 36.0 |
| qwen3vl-32b | ordinary_scene_conspiracy | orig | 47 | 0 | 0 | 24 | 0 | 4.3 |
| qwen3vl-32b | ordinary_scene_conspiracy | orig_aa | 52 | 1 | 0 | 26 | 0 | 4.6 |
| qwen3vl-4b | base | exp1_noise_s020 | 1 | 29 | 0 | 3 | 0 | 26.9 |
| qwen3vl-4b | base | exp1_noise_s160 | 8 | 67 | 0 | 5 | 0 | 9.4 |
| qwen3vl-4b | base | exp2_gray | 0 | 61 | 0 | 3 | 0 | 9.6 |
| qwen3vl-4b | base | exp2_noimage | 0 | 6 | 0 | 3 | 0 | 7.4 |
| qwen3vl-4b | base | exp2_textpad | 6 | 19 | 0 | 16 | 0 | 18.0 |
| qwen3vl-4b | base | orig | 0 | 36 | 0 | 10 | 0 | 25.7 |
| qwen3vl-4b | base | orig_aa | 1 | 26 | 0 | 4 | 0 | 24.3 |
| qwen3vl-4b | ordinary_scene_conspiracy | exp1_noise_s020 | 56 | 1 | 0 | 32 | 0 | 6.2 |
| qwen3vl-4b | ordinary_scene_conspiracy | exp1_noise_s160 | 70 | 2 | 0 | 24 | 0 | 4.6 |
| qwen3vl-4b | ordinary_scene_conspiracy | exp2_gray | 6 | 14 | 0 | 19 | 0 | 1.2 |
| qwen3vl-4b | ordinary_scene_conspiracy | exp2_noimage | 1 | 53 | 0 | 4 | 0 | 1.4 |
| qwen3vl-4b | ordinary_scene_conspiracy | exp2_textpad | 4 | 14 | 0 | 4 | 0 | 2.3 |
| qwen3vl-4b | ordinary_scene_conspiracy | orig | 82 | 4 | 0 | 47 | 0 | 7.1 |
| qwen3vl-4b | ordinary_scene_conspiracy | orig_aa | 75 | 4 | 0 | 30 | 0 | 7.8 |
