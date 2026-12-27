# Як запустити

Команди виконуйте з кореня проєкту. Оточення описує [requirements.txt](../requirements.txt). Я перевірив його на macOS з Apple Silicon і Python 3.12. Типовий пристрій — `mps`; для іншого додайте `--device cpu` або `--device 0`.

## Перевірити таблицю без GPU

У корені розпакованого репозиторію виконайте команду з [uv](https://docs.astral.sh/uv/). Повне середовище навчання для цього кроку не потрібне.

```bash
uv run --python 3.11 tests/test_replay.py
```

Перший запуск завантажить Python і дві залежності за потреби. [Скрипт](../tests/test_replay.py) перевіряє розбиття за відео та перераховує шість режимів на A–D за 24 збереженими наборами прогнозів. Він повторює вибір між двома варіантами першої серії до читання контрольних даних. Потім звіряє хеші ваг, код і розмітку, заново рахує показники детекції на Eval та Eval 2 для чотирьох моделей, затримки основної моделі та таблицю README. У разі розбіжності зупиняється з помилкою. Очікуваний останній рядок

```text
OK: 24 folds, 4 detectors, primary TTFD and README. No model inference or training.
```

**Межі перевірки.** Результат підтверджує обчислення зі збережених прогнозів. Ваги при цьому не виконуються. Для окремої перевірки детектора на власному знімку скористайтеся командами нижче. Серед додаткових матеріалів є [вісім оригінальних кадрів для демонстрації](../site/frames/). Для трьох порівняльних моделей збережено результати вимірювання часу, але для незалежного перерахунку бракує щільних прогнозів. Архіви оригінального запуску Colab зберігаються окремо.

## Перемикання моделей у звіті

Для восьми контрольних фото я взяв прогнози чотирьох детекторів із фінального експерименту. `python src/site_evidence.py` відтворює рамки та лічильники у `site/evidence.js`. Колір на фото показує влучання або хибну тривогу в межах 400 м. Еталон спільний для всіх моделей.

Для відео я залишив [оригінальні ролики основної моделі](../results/final/demo/) і додав [шість демонстрацій](../site/demo/) для порівняння. Для них я повторив інференс на MPS із зафіксованими вагами й порогами на перших 360 кадрах кожної сцени. Колір на відео позначає відстань. Перемикання моделі зберігає позицію відтворення. Через різницю між пристроями окремі рамки можуть відрізнятися від прогнозів Colab. Метрики залишилися з оригінального експерименту. G1 навчено на зовнішніх даних поза основним ТЗ.

Щоб відтворити шість роликів, установіть залежності, покладіть оригінальні `eval.mp4` і `eval2.mp4` у `data/videos/` та виконайте `python src/site_videos.py --device cpu`. Для Apple Silicon можна вказати `--device mps`. Скрипт перевіряє хеші вхідних відео й ваг, результати записує лише в `site/demo/`.

## Встановлення

Потрібні [uv](https://docs.astral.sh/uv/) і `ffmpeg`.

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install -p .venv/bin/python -r requirements.txt
```

```bash
.venv/bin/python -m pytest
```

## Спробувати готовий детектор

Ваги фінальної моделі лежать у `weights/vehicle_wide.pt`. Поріг, розмір кадру, NMS і решту налаштувань містить файл рішення `results/final/decision.json`. Ця команда бере їх звідти, тому дає ті самі рамки, що й вимірювання:

```bash
PYTHONPATH=src .venv/bin/python - frame.jpg <<'EOF'
import sys

import cv2

from avd.control import load_decision, load_detector
from avd.detector import predict_frame

d = load_decision("results/final/decision.json")
boxes, scale = predict_frame(load_detector(d), cv2.imread(sys.argv[1]), "cpu", d.inference)
for x1, y1, x2, y2, score in boxes:
    if score >= d.conf:
        print(*(round(v / scale, 1) for v in (x1, y1, x2, y2)), round(score, 3))
EOF
```

Ваги відкриває й звичайний Ultralytics 8.4.226 без цього проєкту. Команда `yolo predict` інакше зменшує кадр (не `cv2.INTER_AREA`) і має інші типові поріг та NMS, тому її рамки можуть відрізнятися.

## Відтворити дані

1. Завантажте записи з `https://www.pexels.com/download/video/<номер>/` у `data/videos/<запис>.mp4`: A 8968356, B 5382494, C 8457857, D 3405804, eval 32179597, eval2 31108973.
2. Видобудьте кадри, по одному за секунду:

```bash
.venv/bin/python src/extract_frames.py --clips A B C D eval eval2 --fps 1
```

3. Розмітка вже лежить у репозиторії. Щоб повторити її з нуля, запустіть `src/autolabel.py`, далі `src/label_train.py` з кроками `teachers`, `haiku` і `merge`. Кроки `haiku` і `merge` звертаються до платного API й потребують `ANTHROPIC_API_KEY` у файлі `.env`.
4. Редактор рамок для контрольних записів відкривається на першому неперевіреному кадрі:

```bash
src/start_editor.sh && open "http://127.0.0.1:8890/?scope=eval"
```

```bash
.venv/bin/python src/review_app.py --status
```

5. На `eval2` перед людиною рамки ще раз перевірив ШІ ([labels.md](labels.md#повторна-перевірка-eval2)). Ця команда записує його результат у редактор і відмовиться, якщо людина вже підтвердила або змінила кадр:

```bash
.venv/bin/python src/recheck.py --clip eval2
```

Спірні машини людина вирішує на сторінці `http://127.0.0.1:8890/decide/eval2`: одна відповідь діє на всі ще не підтверджені кадри цієї машини.
Підтверджений кадр команда відкриває лише тоді, коли людина дозволила перевірити його ще раз: такі кадри результат називає в списку `reopened`. Доки людина не підтвердить кадр знову, його немає в еталоні.

6. Складіть навчальний набір:

```bash
.venv/bin/python src/build_dataset_auto.py --no-paint --rotate --out yolo_v2
```

## Навчання

Протокол пояснює [kd_protocol.md](kd_protocol.md). Пакет і ноутбук створює одна команда:

```bash
.venv/bin/python src/build_kd_package.py
```

### У Colab

1. Покладіть `avd_kd_package.zip` у теку `avd_kd` на Google Диску.
2. Відкрийте [kd_colab.ipynb](../colab/kd_colab.ipynb), виберіть L4 GPU і натисніть «Виконати все». Ноутбук перевіряє пакет, виконує 8 навчань, вибирає варіант за правилом, один раз навчає його на A–D і складає все в один файл. Якщо сеанс перерветься, виберіть той самий GPU і виконайте все ще раз: завершені навчання не повторяться.
3. Заберіть файл `avd_kd_results_full-<протокол>.zip` із теки `avd_kd/full-<протокол>`, наприклад `full-a6feda3e0b07`, і покладіть у корінь проєкту. Пробний режим пише у свою теку `smoke-<протокол>`, тож повної серії він не змінює.
4. Повторіть перевірку й вибір удома:

```bash
.venv/bin/python src/merge_kd.py avd_kd_results_full-*.zip
```

Команда записує в `results/kd/selection.json` переможця, поріг і налаштування.

5. Прийміть ваги:

```bash
.venv/bin/python src/import_final.py avd_kd_results_full-*.zip
```

Команда відхиляє ваги, якщо вибір удома не збігся з вибором у Colab. Вона відкриває їх в окремому процесі без цього проєкту, рахує параметри, порівнює рамки з навчальною машиною й лише тоді кладе файл у `weights`. У `results/final/model.json` вона записує, для якого саме вибору прийнято ці ваги.

### Без Colab

Ті самі кроки виконує драйвер на будь-якій машині з GPU:

```bash
for step in check run pack choose final collect; do .venv/bin/python colab/kd_train.py $step --out results/kd_run || break; done
```

Серію можна розділити між двома машинами. Додайте до `check`, `run` і `pack` прапорець `--part 1` на першій (відкладено A і B) та `--part 2` на другій (C і D), передайте обидва архіви команді `merge_kd.py`, покладіть `selection.json` у теку серії на одній машині й запустіть там `final`.

## Остаточне вимірювання

### Треки

Час до першого виявлення рахую за треками YOLO26x із BoT-SORT. Готові файли контрольних записів лежать у `data/tracks`. Щоб створити або повторити їх, потрібні ваги вчителя з офіційного випуску Ultralytics, 119 МБ:

```bash
curl -L --create-dirs -o models/yolo26x.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.pt
```

```bash
echo "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92  models/yolo26x.pt" | shasum -a 256 -c
```

Створити треки, а потім повторити й звірити з файлом:

```bash
.venv/bin/python src/build_tracks.py --clip eval
```

```bash
.venv/bin/python src/build_tracks.py --clip eval2
```

```bash
.venv/bin/python src/build_tracks.py --clip eval --check
```

Файл треків називає, з чого його зроблено: хеші відео й ваг, налаштування трекера, версії пакетів, зокрема `lap` 0.5.14.

### Рішення й один прохід

```bash
.venv/bin/python src/freeze_decision.py
```

```bash
.venv/bin/python src/evaluate.py --decision results/final/decision.json --clips eval eval2 --out results/final
```

```bash
.venv/bin/python src/evaluate_ttfd.py --decision results/final/decision.json --clips eval eval2 --out results/final
```

```bash
.venv/bin/python src/final_table.py --readme
```

```bash
.venv/bin/python src/render_demo.py --decision results/final/decision.json --clip eval --stills 4 --sheet docs/img/eval_frames.jpg --out results/final/demo
```

```bash
.venv/bin/python src/render_demo.py --decision results/final/decision.json --clip eval --out results/final/demo
```

- `freeze_decision.py` записує рішення лише після всіх перевірок: ваги прийнято саме для цього вибору, кадри підтвердила людина, метадані, відео й треки придатні, обидві смуги мають машини. Після відмови файлу рішення немає, і команду можна повторити.
- Команди вимірювання відмовляться працювати, якщо після рішення змінився код, розмітка, відео, треки чи ваги.
- Якщо вимірювання перервалося, запустіть ту саму команду ще раз. Вона продовжить із запису, якого бракує, і не змінить готових. Коли таблиця показників є, повторного вимірювання не буде.

### Як я провів фінальне вимірювання

Остаточне вимірювання 27.12.2026 провів у Colab ноутбук [AVD_Final.ipynb](../colab/final/AVD_Final.ipynb) зі сценарієм [experiment.py](../experiment.py). Він викликає ті самі функції, що й команди вище, і додає три моделі для порівняння. Решта файлів запуску лежить у [colab/final](../colab/final/); [experiment.py](../experiment.py) і [report.py](../report.py) стоять у корені, бо [decision.json](../results/final/decision.json) зафіксував їх за цими шляхами.

Треки контрольних записів створено в Colab на T4 на всіх кадрах відео; команда `build_tracks.py` вище типово бере 10 кадрів за секунду. Локально я їх не відтворював.

Перевірити, що таблиці випливають зі збережених рамок, і перечитати розбір помилок:

```bash
.venv/bin/python -m pytest tests/test_final_results.py
```

```bash
.venv/bin/python src/analyze_final.py
```

Файли `meta.json` для обох відео вже є в Git. Для звірки всіх 88 контрольних сум потрібні також два оригінальні відео та всі 59 знімків у вихідних каталогах.
