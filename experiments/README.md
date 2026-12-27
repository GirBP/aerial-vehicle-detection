# Код експериментів і перевірка результатів

## Як відтворити хід роботи

Номери відповідають [журналу дослідів](../docs/experiments.md). Для запуску готових ваг достатньо [інструкції](../docs/running.md#спробувати-готовий-детектор). Для перевірки чисел збережено прогнози, тому навчати детектор повторно не потрібно.

| Крок | Що перевіряв | Код і результати |
|---|---|---|
| 1 | Чи працює весь шлях від кадру до першої моделі | [Кадри](../src/extract_frames.py), [авторозмітка](../src/autolabel.py), [набір](../src/build_dataset.py), [навчання](../src/train.py), [оцінювання](../src/evaluate.py) |
| 2–5 | Що виправила людина й коли можна приймати рамку автоматично | [Редактор](../src/review_app.py), [інтерфейс](../src/review_app.html), [історія правок](../data/review/history/), [порівняння моделей](../src/compare_teachers.py), [перевірки Haiku](../src/llm_pipeline.py), [об’єднання](../src/avd/ensemble.py), [облік рамок](../results/label_accounting.md) |
| 6–7 | Чи зміниться вибір архітектури після повторних запусків | [П’ять конфігурацій](../configs/), [оцінка на еталоні](../src/eval_golden.py), [повтори у Colab](../colab/step1_select.py), [таблиця відбору](../results/colab/step1_results/summary.txt) |
| 8 | Як ракурс впливає на відстань | [Розрахунок](../src/avd/distance.py), [перевірки](../tests/test_distance.py), [виміри за шириною смуги](../docs/distance.md) |
| 9–11 | Чи працює модель на новому відео | [Розбиття за відео](../colab/step2_crossval.py), [варіанти навчання](../colab/step3_variants.py), [виправлений підрахунок](../src/rescore_history.py), [результат](../results/rescored_history.txt) |
| 12 | Чи є достатньо далеких машин після перевірки еталона | [Повторна розмітка з Neon та Opus](#eval2_recheck), [розбір рішень](../docs/labels.md), [обидві смуги](../results/reference_audit.json) |
| 13 | Як зміниться результат на зовнішніх даних | [Навчання G1](#g1), [калібрування на A–D](g1/calibrate_on_ad.py), [порівняння на контролі](../results/comparisons/comparison.md) |
| 14–15 | Чи допомагає дистиляція | [Протокол](../docs/kd_protocol.md), [навчання парами](../src/avd/kdrun.py), [втрата KD](../src/avd/distill.py), [перевірка пар](../src/merge_kd.py), [другий учитель](kd_two_teachers/README.md), [шість режимів](../results/validation.json) |
| 15 | Чи перенеслася перевага на обидва контрольні відео | [Треки](#tracks), [порядок запуску](../experiment.py), [зафіксовані моделі](../results/protocol.json), [перерахунок](../tests/test_final_results.py), [розбір помилок](../results/final/analysis.md) |

Перші звіти відтворюють тогочасний спосіб підрахунку AP. Для порівняння на A–D використовуйте [перераховані результати](../results/rescored_history.txt) і [оцінки на знайомих сценах](../results/quoted_ap.json). Для остаточного тесту використовуйте тільки [фінальну таблицю](../results/final/table.md) та [порівняння](../results/comparisons/comparison.md).

## Разові досліди

Тут лежать сценарії, якими я проводив побічні й разові досліди. Основний код живе в [src](../src/) і має тести. Ці сценарії я зберіг такими, як запускав: тестів і перевірки стилю для них немає, а частина потребує проміжних файлів, яких у репозиторії немає (кадри, фото, вирізки, знімки екрана з рамками). Локальні шляхи замінено на відносні. Досліди описує [experiments.md](../docs/experiments.md).

| Тека | Що це | Де описано |
|---|---|---|
| [g1](g1/) | Навчання `wide` на фото Open Images й ортофото: модель G1 | крок 13 журналу |
| [eval2_recheck](eval2_recheck/) | Повторна перевірка рамок `eval2`: учителі на збільшених фрагментах, перегляд ШІ, Gemini 4 Neon, читачі Opus | [labels.md](../docs/labels.md#повторна-перевірка-eval2) |
| [tracks](tracks/) | Треки YOLO26x із BoT-SORT на всіх кадрах для часу до першого виявлення | крок 15 |
| [kd_two_teachers](kd_two_teachers/) | Дистиляція з двома вчителями, YOLO26m і YOLO26x: чотири режими на відкладених A–D | крок 15, [lovo](../results/comparisons/lovo/) |
| [final_package](final_package/) | Збирання пакета й ноутбука фінального запуску | крок 15, [colab/final](../colab/final/) |

## g1

Порядок роботи задає [g1_run.sh](g1/g1_run.sh), черга на GPU в Colab.

1. [pick.py](g1/pick.py) відбирає фото Open Images за ознаками «вид згори» й «дорога або машина». Перелік 9765 відібраних фото — [photos.txt](g1/photos.txt), автори й ліцензії — [attribution.csv](g1/attribution.csv), їх збирає [attrib.py](g1/attrib.py).
2. [ortho_fetch.py](g1/ortho_fetch.py) завантажує державні ортофото; що завантажено — [ortho_manifest.json](g1/ortho_manifest.json).
3. [label_yolo.py](g1/label_yolo.py) розмічає фото вчителем YOLO26x. Розмітка: [oi_yolo_all.json](g1/oi_yolo_all.json) і [ortho_nl_ch_yolo.json](g1/ortho_nl_ch_yolo.json).
4. [tiles_new.py](g1/tiles_new.py) нарізає фрагменти 640×640 і позначає сумнівні зони.
5. [train_new.py](g1/train_new.py) навчає `wide`; функція втрат пропускає сумнівні зони й машини поза межами 8–72 пікселі.
6. [sizes.py](g1/sizes.py) і [eval4.py](g1/eval4.py) оцінюють ваги на золотих кадрах A–D в одному й у чотирьох розмірах кадру.
7. [g2_folds.sh](g1/g2_folds.sh), [fold.py](g1/fold.py) і [eval_lovo.py](g1/eval_lovo.py) — донавчання з кадрами трьох записів A–D і перевірка на четвертому.
8. [calibrate_on_ad.py](g1/calibrate_on_ad.py) зберігає прогнози G1 на золотих кадрах A–D в одному розмірі кадру; з них фінальний запуск бере поріг 0,36.

Ваги: [g1.pt](../weights/g1.pt). Фото й ортофото в репозиторій не входять.

## eval2_recheck

Кроки відповідають переліку в [labels.md](../docs/labels.md#повторна-перевірка-eval2).

| Крок | Сценарії |
|---|---|
| 1. Більше голосів | [run_teachers.py](eval2_recheck/run_teachers.py), [cal_eval.py](eval2_recheck/cal_eval.py), [cal_rule.py](eval2_recheck/cal_rule.py), [zoom_probe.py](eval2_recheck/zoom_probe.py) |
| 2. Одна машина — одне рішення | [flow.py](eval2_recheck/flow.py), [fuse.py](eval2_recheck/fuse.py), [build.py](eval2_recheck/build.py) |
| 3. Перегляд ШІ | [sheets.py](eval2_recheck/sheets.py), [blind.py](eval2_recheck/blind.py), [verdicts.py](eval2_recheck/verdicts.py), [close.py](eval2_recheck/close.py) |
| 4. Пропущені секунди | [final.py](eval2_recheck/final.py), [split.py](eval2_recheck/split.py), [last.py](eval2_recheck/last.py) |
| 5. Gemini 4 Neon | запит — [ask.py](eval2_recheck/neon/ask.py) з обмеженнями [settings.json](eval2_recheck/neon/settings.json); що питаю — [list_eval2.py](eval2_recheck/neon/list_eval2.py), [plan_windows.py](eval2_recheck/neon/plan_windows.py); запуск — [run_eval2.py](eval2_recheck/neon/run_eval2.py), [run_windows.py](eval2_recheck/neon/run_windows.py), [run_jam.py](eval2_recheck/neon/run_jam.py); перевірка на записі A — [score.py](eval2_recheck/neon/score.py); зведення — [merge.py](eval2_recheck/neon/merge.py); вибірки для оцінки хибних рамок — [sample_strong.py](eval2_recheck/neon/sample_strong.py), [sample_final.py](eval2_recheck/neon/sample_final.py) |
| 6. Спірні місця | [cover.py](eval2_recheck/neon/cover.py), [eyes.py](eval2_recheck/neon/eyes.py), [doubles.py](eval2_recheck/neon/doubles.py), [ruler.py](eval2_recheck/neon/ruler.py), [final_set.py](eval2_recheck/neon/final_set.py), [write.py](eval2_recheck/neon/write.py) |
| 7. Читачі Opus | [make.py](eval2_recheck/opus/make.py), [score.py](eval2_recheck/opus/score.py), [judge.py](eval2_recheck/opus/judge.py), [still.py](eval2_recheck/opus/still.py), [fix3.py](eval2_recheck/opus/fix3.py), [write3.py](eval2_recheck/opus/write3.py) |
| 8. Останні три кадри | [make3.py](eval2_recheck/last3/make3.py), [blank.py](eval2_recheck/last3/blank.py), [carry.py](eval2_recheck/last3/carry.py), [carry_all.py](eval2_recheck/last3/carry_all.py), [edits.py](eval2_recheck/last3/edits.py) |
| 9. Запис у редактор | [pack.py](eval2_recheck/pack.py), далі [recheck.py](../src/recheck.py) з основного коду |

Решта файлів у теці — допоміжні перегляди й проби. Результат перевірки лежить у [eval2.json](../data/review/recheck/eval2.json).

## tracks

[pack.py](tracks/pack.py) знаходить розмічені кадри у відео й пакує записи для Colab, [tracknight.py](tracks/tracknight.py) рахує рамки YOLO26x і проганяє BoT-SORT для шести налаштувань на A і D та для одного на контрольних записах, [launch_t4.py](tracks/launch_t4.py) запускає це в Colab на T4, [verify.py](tracks/verify.py) перевіряє отриманий архів. Порівняння налаштувань на A і D: [track_study](../results/track_study/). Готові треки: [data/tracks](../data/tracks/).

## kd_two_teachers

[queue_night.py](kd_two_teachers/queue_night.py) проводить 16 навчань: чотири режими, по одному на кожен відкладений запис. [teachers.py](kd_two_teachers/teachers.py) і [prepare.py](kd_two_teachers/prepare.py) додають другого вчителя до коду навчання з пакета A–D. Подробиці — у [README.md](kd_two_teachers/README.md) цієї теки.

## final_package

[build.py](final_package/build.py) складає ноутбук фінального запуску з клітинок, [pack_data.py](final_package/pack_data.py) і [resources.py](final_package/resources.py) пакують дані й ваги, [qa.py](final_package/qa.py) і [testtrain.py](final_package/testtrain.py) перевіряють пакет на малому прикладі.

### Що можна перевірити з копії репозиторію

- [Ноутбук Colab](../colab/final/AVD_Final.ipynb) зберігає хід фактичного запуску. Після зупинки на звірці кадрів клітинка 06а віднімає середню яскравість перед порівнянням. [Початковий сценарій](../colab/final/experiment_before_fix.py) та [остаточний](../experiment.py) дають змогу перевірити межі зміни. Моделі та пороги вже були зафіксовані.
- Ноутбук використовував приватні пакети Drive. У публічній копії замість адрес стоять позначки. Для [збирача](final_package/build.py) потрібні `boot.txt`, `install.txt`, `show.txt`, `end.txt`. Їхній код збережено в клітинках 01, 02, 11 і 12 відповідно. У шаблоні 01 на місці значення `KIT_SHA` стоїть рядок `"__KIT__"`. Сам збирач створює початковий варіант без клітинки 06а. Потрібні також вихідні пакети, ваги вчителів і відео.
- [Тести фінального вимірювання](../tests/test_final_results.py) перераховують показники детекції всіх чотирьох моделей і час до першого виявлення основної. Перед тестами [видобудьте кадри](../docs/running.md#відтворити-дані). Для повної перевірки контрольних сум потрібні ті самі файли, що й під час запуску. Покадрові прогнози трьох інших моделей для перевірки часу зберігаються окремо. [Склад матеріалів і обмеження](../docs/evidence.md).
