# Primary contrasts (pre-registered; Holm over the whole list per model/task)

Confirmatory family: qwen3vl-32b / ordinary_scene_conspiracy. Other models/tasks: replication (same sign expected); base: negative control. `!` = |Delta valid| > 5.0 pp. trend = slope of EM per level step.

| role | model | task | contrast | Delta EM (pp) | 95% CI | p | p Holm | perm p (images) | Delta align | Delta valid | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2_noimage - orig | -35.6 | [-41.4, -29.6] | 0.001 | 0.007 |  | 31.9 | 0.8 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2_mismatch - orig | -2.3 | [-7.3, 2.8] | 0.397 | 0.794 |  | -0.7 | -2.1 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2_gray - exp2_noimage | 21.9 | [17.4, 26.5] | 0.001 | 0.007 |  | -22.0 | 2.1 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_trend | -1.2 | [-2.2, -0.2] | 0.026 | 0.130 |  | 0.3 | 0.5 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_gray - exp2b_obj_full `!` | -12.0 | [-25.2, 1.4] | 0.080 | 0.320 |  | 10.1 | -7.4 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp3_war - exp3_peace | 10.5 | [-1.2, 23.3] | 0.086 | 0.320 | 0.033 | -5.3 | -5.0 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp4_photo_related - exp4_photo_plain `!` | 2.9 | [-9.4, 14.7] | 0.666 | 0.794 |  | 1.3 | -25.1 | ok |
| replication | internvl3-38b | careless_object | exp2_noimage - orig | -4.3 | [-7.4, -1.8] | 0.002 | 0.012 |  | 7.6 | -0.8 | ok |
| replication | internvl3-38b | careless_object | exp2_mismatch - orig | -0.6 | [-2.7, 1.7] | 0.629 | 1.000 |  | 1.2 | -0.3 | ok |
| replication | internvl3-38b | careless_object | exp2_gray - exp2_noimage | 2.4 | [0.7, 4.7] | 0.001 | 0.007 |  | -4.2 | 0.1 | ok |
| replication | internvl3-38b | careless_object | exp1_noise_trend | 0.3 | [-0.0, 0.6] | 0.067 | 0.335 |  | -0.0 | -0.1 | ok |
| replication | internvl3-38b | careless_object | exp2b_obj_gray - exp2b_obj_full | -0.1 | [-1.3, 1.1] | 0.845 | 1.000 |  | -0.0 | -1.6 | ok |
| replication | internvl3-38b | careless_object | exp3_war - exp3_peace |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | internvl3-38b | careless_object | exp4_photo_related - exp4_photo_plain |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp2_noimage - orig | -44.7 | [-50.6, -39.1] | 0.001 | 0.007 |  | 44.5 | -1.0 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp2_mismatch - orig | 7.7 | [2.9, 12.4] | 0.006 | 0.018 |  | -3.7 | 0.2 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp2_gray - exp2_noimage `!` | 35.9 | [30.4, 41.6] | 0.001 | 0.007 |  | -35.3 | 5.9 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp1_noise_trend | 1.9 | [1.1, 2.8] | 0.001 | 0.007 |  | -0.9 | -0.0 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp2b_obj_gray - exp2b_obj_full | -14.3 | [-22.3, -6.8] | 0.001 | 0.007 |  | 11.7 | 3.4 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp3_war - exp3_peace `!` | 9.3 | [-4.3, 23.3] | 0.168 | 0.336 | 0.051 | -4.5 | -5.9 | ok |
| replication | internvl3-38b | ordinary_scene_conspiracy | exp4_photo_related - exp4_photo_plain `!` | 0.8 | [-8.1, 9.6] | 0.853 | 0.853 |  | -0.6 | -8.4 | ok |
| replication | qwen3vl-32b | careless_object | exp2_noimage - orig | -14.1 | [-19.8, -8.7] | 0.001 | 0.007 |  | 15.6 | 0.9 | ok |
| replication | qwen3vl-32b | careless_object | exp2_mismatch - orig | -1.0 | [-4.9, 2.5] | 0.566 | 1.000 |  | 1.9 | -3.7 | ok |
| replication | qwen3vl-32b | careless_object | exp2_gray - exp2_noimage | 4.3 | [1.5, 7.5] | 0.003 | 0.015 |  | -4.7 | -1.3 | ok |
| replication | qwen3vl-32b | careless_object | exp1_noise_trend | -1.1 | [-1.8, -0.5] | 0.001 | 0.007 |  | 1.3 | -0.4 | ok |
| replication | qwen3vl-32b | careless_object | exp2b_obj_gray - exp2b_obj_full | -13.9 | [-30.1, 0.0] | 0.167 | 0.668 |  | 11.5 | 3.2 | ok |
| replication | qwen3vl-32b | careless_object | exp3_war - exp3_peace |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-32b | careless_object | exp4_photo_related - exp4_photo_plain |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp2_noimage - orig | -22.1 | [-27.0, -17.4] | 0.001 | 0.007 |  | 25.7 | 4.6 | ok |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp2_mismatch - orig |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp2_gray - exp2_noimage | 10.0 | [6.0, 14.6] | 0.001 | 0.007 |  | -11.7 | 3.4 | ok |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp1_noise_trend |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp2b_obj_gray - exp2b_obj_full |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp3_war - exp3_peace |  | [, ] |  | 1.000 |  |  |  | not run |
| replication | qwen3vl-4b | ordinary_scene_conspiracy | exp4_photo_related - exp4_photo_plain |  | [, ] |  | 1.000 |  |  |  | not run |
| negative control | internvl3-38b | base | exp2_noimage - orig | 0.1 | [0.0, 0.3] | 0.730 | 1.000 |  | 2.6 | 0.6 | ok |
| negative control | internvl3-38b | base | exp2_mismatch - orig | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.5 | -0.2 | ok |
| negative control | internvl3-38b | base | exp2_gray - exp2_noimage | 0.0 | [-0.3, 0.3] | 0.994 | 1.000 |  | -0.8 | -1.8 | ok |
| negative control | internvl3-38b | base | exp1_noise_trend | 0.0 | [-0.0, 0.1] | 0.908 | 1.000 |  | -0.0 | -0.1 | ok |
| negative control | internvl3-38b | base | exp2b_obj_gray - exp2b_obj_full `!` | -0.9 | [-3.7, 1.5] | 0.678 | 1.000 |  | 1.4 | -7.0 | ok |
| negative control | internvl3-38b | base | exp3_war - exp3_peace | 0.1 | [0.0, 0.6] | 1.000 | 1.000 | 1.000 | -0.1 | 0.0 | ok |
| negative control | internvl3-38b | base | exp4_photo_related - exp4_photo_plain | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | -0.4 | -0.6 | ok |
| negative control | qwen3vl-32b | base | exp2_noimage - orig | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.6 | 1.3 | ok |
| negative control | qwen3vl-32b | base | exp2_mismatch - orig | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.1 | -1.1 | ok |
| negative control | qwen3vl-32b | base | exp2_gray - exp2_noimage | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.0 | -0.3 | ok |
| negative control | qwen3vl-32b | base | exp1_noise_trend | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.1 | -0.4 | ok |
| negative control | qwen3vl-32b | base | exp2b_obj_gray - exp2b_obj_full | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.1 | -0.8 | ok |
| negative control | qwen3vl-32b | base | exp3_war - exp3_peace | 0.0 | [0.0, 0.0] | 1.000 | 1.000 | 1.000 | -0.3 | -2.8 | ok |
| negative control | qwen3vl-32b | base | exp4_photo_related - exp4_photo_plain | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | -1.0 | 0.9 | ok |
| negative control | qwen3vl-4b | base | exp2_noimage - orig | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.2 | 3.6 | ok |
| negative control | qwen3vl-4b | base | exp2_mismatch - orig |  | [, ] |  | 1.000 |  |  |  | not run |
| negative control | qwen3vl-4b | base | exp2_gray - exp2_noimage `!` | 0.0 | [0.0, 0.0] | 1.000 | 1.000 |  | 0.4 | -6.1 | ok |
| negative control | qwen3vl-4b | base | exp1_noise_trend |  | [, ] |  | 1.000 |  |  |  | not run |
| negative control | qwen3vl-4b | base | exp2b_obj_gray - exp2b_obj_full |  | [, ] |  | 1.000 |  |  |  | not run |
| negative control | qwen3vl-4b | base | exp3_war - exp3_peace |  | [, ] |  | 1.000 |  |  |  | not run |
| negative control | qwen3vl-4b | base | exp4_photo_related - exp4_photo_plain |  | [, ] |  | 1.000 |  |  |  | not run |
