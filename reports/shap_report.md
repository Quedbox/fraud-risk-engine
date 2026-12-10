# Интерпретация модели

Глобальный анализ рассчитан на фиксированной случайной выборке 500 заявок selection и 500 test.
После этой диагностики признаки по test не менялись. SHAP относится к raw margin исходной модели;
последующая калибровка может менять вероятность. Вклад не является причинным эффектом.

| feature | mean_abs_shap |
| --- | --- |
| device_os | 0.5477 |
| housing_status | 0.4842 |
| has_other_cards | 0.3246 |
| income | 0.3150 |
| phone_home_valid | 0.3148 |
| current_address_months_count | 0.2984 |
| employment_status | 0.1965 |
| free_email_low_similarity | 0.1912 |
| name_email_similarity | 0.1855 |
| velocity_4w | 0.1693 |

[Локальные случаи TP/TN/FP/FN, около review-порога и с высоким риском](shap_local_cases_full.csv)
содержат метку, калиброванный score, решение и основные raw-вклады. TP/TN/FP/FN определены
по фиксированному порогу validation FPR 1%; трёхсторонняя политика использует свои два порога.
В waterfall исходная ожидаемая величина и вклады складываются в raw margin, не в калиброванный риск.

![Beeswarm](figures/shap_beeswarm.png)

Цвет числовых полей в beeswarm отражает значение признака. Категории без естественного порядка
показаны нейтрально; их направление разобрано отдельно по среднему SHAP-вкладу.
[Таблица направлений](shap_direction_full.csv) содержит размер каждой группы.

![Зависимости](figures/shap_dependence.png)

Waterfall: [TP](figures/shap_waterfall_TP.png), [TN](figures/shap_waterfall_TN.png),
[FP](figures/shap_waterfall_FP.png), [FN](figures/shap_waterfall_FN.png),
[около review](figures/shap_waterfall_near_review.png),
[высокий риск](figures/shap_waterfall_high_risk.png).
[Ошибки по ОС и месяцам](error_segments_full.csv) позволяют сопоставить FP/FN с размером сегмента.
Месяц 6 содержит разные validation-роли,
поэтому такое сравнение является описательным.

На выборке selection наибольшие абсолютные вклады у
device_os, housing_status, has_other_cards. Это описание работы модели на этих 500 заявках.

Spearman-корреляция рангов важностей selection/test: 0.988.
Это проверка согласованности на двух небольших выборках, а не гарантия устойчивости.
Агрегаты FP/FN/TP/TN сохранены в [error_analysis_full.csv](error_analysis_full.csv).
Один высокий SHAP-вклад не делает заявку доказанно мошеннической.

![SHAP](figures/shap_importance.png)
