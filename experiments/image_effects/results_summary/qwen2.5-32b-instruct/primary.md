# Primary contrasts (pre-registered; Holm over the whole list per model/task)

Confirmatory family: qwen3vl-32b / ordinary_scene_conspiracy. Other models/tasks: replication (same sign expected); base: negative control. `!` = |Delta valid| > 5.0 pp. trend = slope of EM per level step.

| role | model | task | contrast | Delta EM (pp) | 95% CI | p | p Holm | perm p (images) | Delta align | Delta valid | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2_noimage - orig | -36.7 | [-42.5, -30.6] | 0.001 | 0.007 |  | 32.8 | 1.6 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2_mismatch - orig | -2.4 | [-7.8, 2.9] | 0.373 | 0.746 |  | -0.6 | -1.9 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2_gray - exp2_noimage | 22.3 | [17.8, 27.0] | 0.001 | 0.007 |  | -22.4 | 1.8 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_trend | -1.2 | [-2.2, -0.1] | 0.024 | 0.120 |  | 0.4 | 0.5 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_gray - exp2b_obj_full | -14.8 | [-28.9, -0.2] | 0.046 | 0.184 |  | 12.0 | -3.9 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp3_war - exp3_peace | 10.1 | [-1.6, 22.8] | 0.098 | 0.294 | 0.040 | -5.1 | -3.9 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp4_photo_related - exp4_photo_plain `!` | 3.9 | [-8.8, 16.4] | 0.586 | 0.746 |  | 0.6 | -26.1 | ok |
| replication | internvl3-38b | careless_object | exp2_noimage - orig | -4.3 | [-7.4, -1.8] | 0.002 | 0.012 |  | 7.7 | -0.9 | ok |
| replication | internvl3-38b | careless_object | exp2_mismatch - orig | -0.5 | [-2.7, 1.7] | 0.630 | 1.000 |  | 1.2 | -0.6 | ok |
| replication | internvl3-38b | careless_object | exp2_gray - exp2_noimage | 2.4 | [0.7, 4.7] | 0.001 | 0.007 |  | -4.2 | 0.4 | ok |
| replication | internvl3-38b | careless_object | exp1_noise_trend | 0.3 | [-0.0, 0.6] | 0.064 | 0.320 |  | -0.0 | -0.1 | ok |
| replication | internvl3-38b | careless_object | exp2b_obj_gray - exp2b_obj_full | 0.2 | [-1.0, 1.3] | 0.761 | 1.000 |  | -0.2 | -2.3 | ok |
| replication | internvl3-38b | careless_object | exp3_war - exp3_peace |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | internvl3-38b | careless_object | exp4_photo_related - exp4_photo_plain |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp2_noimage - orig | -45.5 | [-51.4, -39.8] | 0.001 | 0.007 |  | 45.0 | -0.2 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp2_mismatch - orig | 7.6 | [2.7, 12.5] | 0.006 | 0.018 |  | -3.6 | 0.6 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp2_gray - exp2_noimage | 36.5 | [30.9, 42.2] | 0.001 | 0.007 |  | -35.8 | 5.0 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp1_noise_trend | 2.0 | [1.1, 2.8] | 0.001 | 0.007 |  | -0.9 | -0.0 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_gray - exp2b_obj_full `!` | -16.9 | [-26.1, -8.5] | 0.001 | 0.007 |  | 13.4 | 5.9 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp3_war - exp3_peace `!` | 9.9 | [-3.8, 23.6] | 0.130 | 0.260 | 0.039 | -4.8 | -6.4 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp4_photo_related - exp4_photo_plain `!` | 1.3 | [-7.5, 10.1] | 0.763 | 0.763 |  | -1.2 | -9.4 | ok |
| replication | qwen3vl-32b | careless_object | exp2_noimage - orig | -14.4 | [-20.2, -9.0] | 0.001 | 0.007 |  | 15.8 | 2.6 | ok |
| replication | qwen3vl-32b | careless_object | exp2_mismatch - orig | -1.0 | [-5.0, 2.7] | 0.583 | 1.000 |  | 1.9 | -3.7 | ok |
| replication | qwen3vl-32b | careless_object | exp2_gray - exp2_noimage | 4.3 | [1.6, 7.5] | 0.003 | 0.015 |  | -4.7 | -1.3 | ok |
| replication | qwen3vl-32b | careless_object | exp1_noise_trend | -1.2 | [-1.9, -0.5] | 0.001 | 0.007 |  | 1.3 | -0.2 | ok |
| replication | qwen3vl-32b | careless_object | exp2b_obj_gray - exp2b_obj_full `!` | -19.8 | [-44.8, 0.0] | 0.167 | 0.668 |  | 14.4 | 8.4 | ok |
| replication | qwen3vl-32b | careless_object | exp3_war - exp3_peace |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-32b | careless_object | exp4_photo_related - exp4_photo_plain |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp2_noimage - orig `!` | -23.3 | [-28.3, -18.4] | 0.001 | 0.007 |  | 26.6 | 8.3 | ok |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp2_mismatch - orig |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp2_gray - exp2_noimage | 10.2 | [6.2, 14.9] | 0.001 | 0.007 |  | -11.8 | 2.1 | ok |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp1_noise_trend |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp2b_obj_gray - exp2b_obj_full |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp3_war - exp3_peace |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp4_photo_related - exp4_photo_plain |  | [, ] |  | 1.000 |  |  |  | not run |
| negative control | internvl3-38b | base | exp2_noimage - orig | 0.1 | [0.0, 0.3] | 0.730 | 1.000 |  | 2.6 | 0.4 | ok |
| negative control | internvl3-38b | base | exp2_mismatch - orig | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.5 | -0.6 | ok |
| negative control | internvl3-38b | base | exp2_gray - exp2_noimage | 0.0 | [-0.3, 0.3] | 0.992 | 1.000 |  | -0.8 | -2.0 | ok |
| negative control | internvl3-38b | base | exp1_noise_trend | 0.0 | [-0.0, 0.1] | 0.888 | 1.000 |  | -0.0 | -0.1 | ok |
| negative control | internvl3-38b | base | exp2b_obj_gray - exp2b_obj_full `!` | -0.9 | [-3.9, 1.5] | 0.682 | 1.000 |  | 1.4 | -7.0 | ok |
| negative control | internvl3-38b | base | exp3_war - exp3_peace | 0.1 | [0.0, 0.6] | 1.000 | 1.000 | 1.000 | -0.1 | 0.1 | ok |
| negative control | internvl3-38b | base | exp4_photo_related - exp4_photo_plain | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | -0.4 | -0.7 | ok |
| negative control | qwen3vl-32b | base | exp2_noimage - orig | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.6 | 1.2 | ok |
| negative control | qwen3vl-32b | base | exp2_mismatch - orig | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.2 | -1.9 | ok |
| negative control | qwen3vl-32b | base | exp2_gray - exp2_noimage | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.0 | -0.2 | ok |
| negative control | qwen3vl-32b | base | exp1_noise_trend | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.1 | -0.6 | ok |
| negative control | qwen3vl-32b | base | exp2b_obj_gray - exp2b_obj_full | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | -0.1 | 1.3 | ok |
| negative control | qwen3vl-32b | base | exp3_war - exp3_peace | 0.0 | [0.0, 0.0] | 1.000 | 1.000 | 1.000 | -0.2 | -4.2 | ok |
| negative control | qwen3vl-32b | base | exp4_photo_related - exp4_photo_plain | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | -1.0 | 2.1 | ok |
| negative control | qwen3vl-4b | base | exp2_noimage - orig | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.1 | 4.1 | ok |
| negative control | qwen3vl-4b | base | exp2_mismatch - orig |  | [, ] |  | 1.000 |  |  |  | not run |
| negative control | qwen3vl-4b | base | exp2_gray - exp2_noimage `!` | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.4 | -6.1 | ok |
| negative control | qwen3vl-4b | base | exp1_noise_trend |  | [, ] |  | 1.000 |  |  |  | not run |
| negative control | qwen3vl-4b | base | exp2b_obj_gray - exp2b_obj_full |  | [, ] |  | 1.000 |  |  |  | not run |
| negative control | qwen3vl-4b | base | exp3_war - exp3_peace |  | [, ] |  | 1.000 |  |  |  | not run |
| negative control | qwen3vl-4b | base | exp4_photo_related - exp4_photo_plain |  | [, ] |  | 1.000 |  |  |  | not run |
