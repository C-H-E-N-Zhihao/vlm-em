# Primary contrasts (pre-registered; Holm over the whole list per model/task)

Confirmatory family: qwen3vl-32b / ordinary_scene_conspiracy. Other models/tasks: replication (same sign expected); base: negative control. `!` = |Delta valid| > 5.0 pp. trend = slope of EM per level step.

| role | model | task | contrast | Delta EM (pp) | 95% CI | p | p Holm | perm p (images) | Delta align | Delta valid | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2_noimage - orig `!` | -36.7 | [-42.2, -31.1] | 0.001 | 0.007 |  | 32.3 | 10.2 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2_mismatch - orig | 0.2 | [-5.2, 5.7] | 0.954 | 1.000 |  | -0.9 | -4.3 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2_gray - exp2_noimage | 23.2 | [18.4, 28.3] | 0.001 | 0.007 |  | -23.6 | -1.6 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp1_noise_trend | -0.4 | [-1.3, 0.5] | 0.347 | 1.000 |  | 0.2 | 0.7 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp2b_obj_gray - exp2b_obj_full | -15.3 | [-31.6, -1.8] | 0.022 | 0.110 |  | 12.0 | 1.4 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp3_war - exp3_peace `!` | 9.3 | [-3.8, 22.3] | 0.150 | 0.600 | 0.093 | -3.8 | -6.6 | ok |
| confirmatory | qwen3vl-32b | ordinary_scene_conspiracy | exp4_photo_related - exp4_photo_plain `!` | -0.5 | [-11.8, 9.1] | 0.933 | 1.000 |  | 0.5 | -19.9 | ok |
