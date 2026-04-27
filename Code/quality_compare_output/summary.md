# Сводка сравнения методов

## Экспозиция и динамический диапазон

- **clipped_highlights_ratio** — multi_exposure: 0.000010 | single_shot: 0.025645; лучший метод: **multi_exposure**
- **dark_pixels_ratio** — multi_exposure: 0.000000 | single_shot: 0.000000; лучший метод: **single_shot**
- **effective_display_range** — multi_exposure: 2.916109 | single_shot: 3.089125; лучший метод: **single_shot**
- **mean_luma** — multi_exposure: 0.504053 | single_shot: 0.696327; лучший метод: **single_shot**
- **p01** — multi_exposure: 0.106853 | single_shot: 0.117125; лучший метод: **single_shot**
- **p50** — multi_exposure: 0.573241 | single_shot: 0.879149; лучший метод: **single_shot**
- **p99** — multi_exposure: 0.806106 | single_shot: 0.996078; лучший метод: **single_shot**

## Шум

- **noise_std** — multi_exposure: 0.001594 | single_shot: 0.001756; лучший метод: **multi_exposure**
- **shadow_snr_db** — multi_exposure: 40.986933 | single_shot: 41.471467; лучший метод: **single_shot**
- **noise_amplification_ratio** — multi_exposure: 0.685101 | single_shot: 0.757339; лучший метод: **multi_exposure**
- **visual_noise_proxy** — multi_exposure: 0.001829 | single_shot: 0.003354; лучший метод: **multi_exposure**

## Цвет

- **hue_shift_deg** — multi_exposure: 1.493958 | single_shot: 1.265996; лучший метод: **single_shot**
- **saturation_shift** — multi_exposure: 0.064094 | single_shot: 0.011188; лучший метод: **single_shot**
- **luma_shift** — multi_exposure: 0.197498 | single_shot: 0.054610; лучший метод: **single_shot**
- **color_consistency_score** — multi_exposure: 0.745648 | single_shot: 0.862238; лучший метод: **single_shot**

## Детализация

- **edge_energy** — multi_exposure: 0.041770 | single_shot: 0.075910; лучший метод: **single_shot**
- **gradient_energy** — multi_exposure: 0.006488 | single_shot: 0.034544; лучший метод: **single_shot**
- **local_contrast** — multi_exposure: 0.012601 | single_shot: 0.023522; лучший метод: **single_shot**
- **entropy_proxy** — multi_exposure: 7.118716 | single_shot: 7.045688; лучший метод: **multi_exposure**
- **shadow_detail_gain** — multi_exposure: 0.702080 | single_shot: 0.820672; лучший метод: **single_shot**
- **highlight_detail_preservation** — multi_exposure: 0.724575 | single_shot: 0.682114; лучший метод: **multi_exposure**

## Артефакты

- **halo_index** — multi_exposure: 0.294275 | single_shot: 0.024509; лучший метод: **single_shot**
- **bright_edge_score** — multi_exposure: 0.000750 | single_shot: 0.000010; лучший метод: **single_shot**
- **false_highlight_detail** — multi_exposure: 0.003043 | single_shot: 0.000658; лучший метод: **single_shot**
- **shadow_overboost** — multi_exposure: 0.018073 | single_shot: 0.000055; лучший метод: **single_shot**
