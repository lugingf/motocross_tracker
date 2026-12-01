# MX Tracker

Инструкции по использованию проекта для:

- сбора новых данных;
- сборки датасета;
- обучения модели номерных табличек;
- детекции из файла;
- детекции из входящего потока;
- пост-обработки и пересчёта кругов;
- запуска HTTP-сервиса.

## Требования

Проект рассчитан на запуск в существующем окружении:

```bash
./myenv/bin/python -m mx_tracker --help
```

Базовые зависимости перечислены в [requirements.txt](requirements.txt).

## Модели и веса

Веса моделей (`*.pt`) лежат в `data/models/` и **не хранятся в git** — вся папка `data/` в `.gitignore`, чтобы не раздувать историю бинарями. Вместо этого модели публикуются как артефакты **GitHub Release** (релиз = версия набора весов), а в репозитории версионируется только манифест [`models.lock`](models.lock) с тегом релиза, `sha256` и размером каждого файла. Это делает воспроизводимым вопрос «какие веса дали этот результат».

Модели, которые ожидает конфиг по умолчанию:

| Файл                        | Роль                    | Источник                                              |
|-----------------------------|-------------------------|-------------------------------------------------------|
| `yolov8n.pt`                | детекция мотоциклов     | стоковая модель ultralytics (качается автоматически) |
| `yolov8n_plates_ft1.pt`     | номерные таблички/цифры | обученная в проекте, хранится в релизе                |

### Разовая настройка

Работа с релизами идёт через GitHub CLI:

```bash
brew install gh
gh auth login
```

> ⚠️ Если в твоём shell `gh` перекрыт алиасом (например, на `git log`), вызывай настоящий бинарник: `command gh auth login`. На `make`-таргеты это не влияет — они исполняются в `/bin/sh`, где алиасов нет.

### Команды

| Команда              | Что делает                                                                                  |
|----------------------|---------------------------------------------------------------------------------------------|
| `make get-models`    | Скачивает модели из релиза, указанного в `models.lock`, и сверяет `sha256`.                 |
| `make verify-models` | Проверяет локальные файлы против `models.lock` без сети.                                     |
| `make save-models`   | Заливает `data/models/*.pt` в релиз и перезаписывает `models.lock`.                          |
| `make lock-models`   | Перегенерирует `models.lock` из локальных файлов без загрузки (например, после удаления).   |

Переменные: `MODELS` — список файлов (по умолчанию все `*.pt`), `MODELS_TAG` — тег релиза (по умолчанию `models-v1`), `MODELS_NOTES` — заметки к релизу.

### Получить модели (новая машина / CI)

```bash
make get-models
```

Читает `models.lock`, качает его тег в `data/models/` и проверяет `sha256`. Стоковый `yolov8n.pt` при этом можно и не хранить в релизе — ultralytics докачает его сам при первом запуске.

### Опубликовать новые веса

После нового обучения:

```bash
# залить только кастомную модель под новым тегом
make save-models MODELS="yolov8n_plates_ft1.pt" MODELS_TAG=models-v2 MODELS_NOTES="ft2, 98.7% на new_dataset"

# зафиксировать, какая версия весов актуальна
git add models.lock && git commit -m "Bump models to v2"
```

`make save-models` создаёт релиз, если его нет, или дозаливает ассеты с `--clobber`, если тег уже существует.

### Удалить лишнюю модель

```bash
rm data/models/yolov8n_old.pt
make lock-models                                        # обновить манифест
# если файл уже был в релизе — удалить ассет:
command gh release delete-asset models-v1 yolov8n_old.pt
git add models.lock && git commit -m "Drop old model"
```

## Структура запуска

Основной вход:

```bash
./myenv/bin/python -m mx_tracker ...
```

Доступные команды:

- `config` — инициализация конфига
- `gopro` — подготовка GoPro видео
- `line` — калибровка финишной линии
- `collect` — сбор кропов для обучения
- `dataset` — сборка и валидация датасета
- `train` — обучение модели
- `detect` — детекция пересечений из файла или потока
- `reid-watch` — фоновая дорезолюция unresolved пересечений
- `recount` — пересчёт кругов из events.jsonl в results.csv
- `serve` — HTTP-сервис

## Типичный гоночный день

Полный процесс от видео до итоговой таблицы:

```
1. detect      →  events.jsonl  (факты пересечений, lap пустой)
2. reid-watch  →  дополняет events.jsonl + автоматически обновляет results.csv
3. ручная правка unresolved кропов (при необходимости)
                  reid-watch подхватывает правку и снова обновляет results.csv
```

`results.csv` актуален всегда, пока работает reid-watch. Запускать `recount` вручную не нужно.

### Терминал 1 — детекция

```bash
./myenv/bin/python -m mx_tracker detect file \
  --config configs/default.yaml \
  --source race.mp4 \
  --out-dir artifacts/race_01
```

### Терминал 2 — фоновая дорезолюция (параллельно)

```bash
./myenv/bin/python -m mx_tracker reid-watch \
  --run-dir artifacts/race_01 \
  --plate-model data/models/yolov8n_plates_ft1.pt \
  --plate-conf-low 0.15
```

reid-watch опрашивает `events.jsonl` каждый цикл — если файл изменился (новые пересечения от детектора или новые resolved события), автоматически вызывает `recount` и обновляет `results.csv`.

### Пересчёт вручную (при необходимости)

Если reid-watch не запускался или нужно пересчитать отдельно:

```bash
./myenv/bin/python -m mx_tracker recount --run-dir artifacts/race_01
# или напрямую:
./myenv/bin/python utils/recount.py --run-dir artifacts/race_01
```

Результат: `artifacts/race_01/results.csv` с правильными `lap` и `lap_time`.

## Подготовка видео через ffmpeg

Для сырых файлов GoPro preprocessing часто нужен обязательно. Типичные причины:

- исходник закодирован в формате, который OpenCV/YOLO читает нестабильно;
- слишком тяжёлый HEVC/H.265 поток;
- несколько клипов нужно сначала склеить;
- нужен более удобный H.264 MP4 для детекции и обучения.

Если сырой файл нормально читается и стабильно идёт в пайплайне, этот шаг можно пропустить.

### Автоматическая подготовка GoPro в правильном порядке

Для клипов GoPro желательно использовать GoPro-aware сортировку, а не обычный `sort`.

Правильный порядок:

```text
GX010556, GX020556, GX030556, GX010557
```

Неправильный лексикографический порядок:

```text
GX010556, GX010557, GX020556, GX030556
```

Построить concat-list в GoPro порядке:

```bash
./myenv/bin/python -m mx_tracker gopro list \
  --pattern "$HOME/Movies/GoPro/StartTakeOutForDetection/GX*.MP4" \
  --output-list files.txt
```

Или через `make`:

```bash
make gopro-list \
  GOPRO_PATTERN="$HOME/Movies/GoPro/StartTakeOutForDetection/GX*.MP4" \
  CONCAT_LIST=files.txt
```

Сразу построить list, склеить и перекодировать:

```bash
./myenv/bin/python -m mx_tracker gopro prepare \
  --pattern "$HOME/Movies/GoPro/StartTakeOutForDetection/GX*.MP4" \
  --output-dir artifacts/gopro \
  --name session_01
```

Или через `make`:

```bash
make gopro-prepare \
  GOPRO_PATTERN="$HOME/Movies/GoPro/StartTakeOutForDetection/GX*.MP4" \
  GOPRO_OUTPUT_DIR=artifacts/gopro \
  GOPRO_NAME=session_01
```

Результат:

- `session_01_concat.txt`
- `session_01_merged.mp4`
- `session_01_merged_h264.mp4`

Если файлы лежат по подпапкам, добавь recursive glob и флаг `--recursive`:

```bash
./myenv/bin/python -m mx_tracker gopro prepare \
  --pattern "$HOME/Movies/GoPro/**/*.MP4" \
  --recursive \
  --output-dir artifacts/gopro \
  --name full_day
```

После этого в `collect` или `detect` обычно подаётся уже `*_merged_h264.mp4`.

### Низкоуровневые ffmpeg-команды

Если нужен полностью ручной контроль, остаются generic ffmpeg-таргеты.

### Перекодировать один файл вручную

```bash
make ffmpeg-transcode \
  RAW_SOURCE=~/Movies/GoPro/GX010473.MP4 \
  TRANSCODE_OUTPUT=artifacts/input_1_h264.mp4
```

Полезные переменные:

- `CRF=18`
- `PRESET=veryfast`
- `FPS=60`
- `SCALE=1920:1080`
- `VIDEO_CODEC=libx264`
- `AUDIO_CODEC=copy`

### Построить generic список файлов для concat

```bash
make ffmpeg-concat-list \
  CONCAT_GLOB="$HOME/Movies/GoPro/StartTakeOutForDetection/GX*.MP4" \
  CONCAT_LIST=files.txt
```

### Склеить клипы без перекодирования

```bash
make ffmpeg-concat \
  CONCAT_LIST=files.txt \
  CONCAT_OUTPUT=artifacts/merged.mp4
```

### Подготовить итоговый файл для детектора

Из одного файла:

```bash
make ffmpeg-prepare \
  RAW_SOURCE=~/Movies/GoPro/GX010473.MP4 \
  PREP_OUTPUT=artifacts/GX010473_h264.mp4
```

Из уже склеенного файла:

```bash
make ffmpeg-prepare \
  CONCAT_OUTPUT=artifacts/merged.mp4 \
  PREP_OUTPUT=artifacts/merged_h264.mp4
```

## Конфиг

Базовый конфиг детекции лежит в [configs/default.yaml](configs/default.yaml).  
Для каждого скрипта есть отдельный конфиг: `configs/reid_watch.yaml`, `configs/recount.yaml`, `configs/train.yaml`.

Сгенерировать пустую копию:

```bash
./myenv/bin/python -m mx_tracker config init --output configs/local.yaml
```

Относительные пути разрешаются относительно корня репозитория (где лежит конфиг).

---

### configs/default.yaml — детекция

#### Быстрый старт: source и out_dir

Чтобы не вводить `--source` и `--out-dir` каждый раз, раскомментируй в начале файла:

```yaml
source: data/videos/race.mp4
out_dir: data/artifacts/race_name
```

CLI-аргументы всегда имеют приоритет над значениями в конфиге.

---

#### `runtime`

| Параметр              | По умолчанию | Описание                                                                                 |
|-----------------------|--------------|------------------------------------------------------------------------------------------|
| `device`              | `auto`       | Устройство для YOLO: `auto` (выбирает лучшее), `cpu`, `cuda:0`, `mps` (Apple Silicon).   |
| `source_fps_fallback` | `30.0`       | FPS, используемый если OpenCV не может прочитать его из файла. Для обычных MP4 не нужен. |

---

#### `line` — финишная линия

| Параметр                   | По умолчанию       | Описание                                                                                                                                              |
|----------------------------|--------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| `value`                    | `"50%,5%,50%,95%"` | Координаты линии в пикселях (`x1,y1,x2,y2`) или процентах (`50%,5%,50%,95%`). Получить командой `line calibrate`.                                     |
| `width`                    | `24`               | Допуск в пикселях: насколько далеко от линии может произойти смена стороны. Пересечение засчитывается только когда центр байка реально переходит с одной стороны линии на другую — вход в зону без перехода не считается.  |
| `cooldown_sec`             | `2.0`              | Минимальная пауза между двумя пересечениями одного трека. Защита от двойного счёта.                                                                   |
| `direction`                | `left_to_right`    | Направление движения, которое засчитывается: `left_to_right` или `right_to_left`. Определяется по камере — байк едет слева направо или справа налево. Отсчитывается от порядка точек линии (`x1,y1` → `x2,y2`), поэтому линию нельзя переворачивать после калибровки. |
| `read_distance_multiplier` | `2.5`              | Ширина зоны, в которой включается чтение номера: `width × multiplier`. При значении `2.5` и `width=24` — зона 60 px в каждую сторону от линии.        |

---

#### `motion_gate` — пропуск кадров без движения

Детекция мотоциклов по полному кадру — самая дорогая часть цикла (~31 мс из
~50 мс на 2704×1520). Гейт отвечает на более дешёвый вопрос (~0.5 мс): менялось
ли что-нибудь там, откуда байки въезжают в кадр? Если нет — кадр пропускается
целиком, без вызова модели.

Зона входа берётся из геометрии линии, а не из «слева/справа»: `left_to_right`
означает переход стороны `+1 → -1`, значит байки приезжают со стороны `+1`.
Для обычной вертикальной линии это левая четверть кадра, для `right_to_left` —
правая, для горизонтальной линии — нижняя или верхняя полоса.

Кадр обрабатывается, если верно любое из:

* фон ещё набирается (`warmup_frames`);
* в зоне входа изменилось не меньше `min_area_fraction` пикселей;
* байк был найден не позднее `hold_sec` назад.

Последний пункт — главная страховка: байк, уже проехавший зону входа, больше не
даёт там движения, и только этот hold не даёт бросить его на полпути к линии.
Поэтому `hold_sec: 0` ломает подсчёт — детекция обрывается сразу за зоной входа.

| Параметр            | По умолчанию | Описание                                                                                                          |
|---------------------|--------------|-------------------------------------------------------------------------------------------------------------------|
| `enabled`           | `true`       | Включён ли гейт. Флаги: `--disable-motion-gate` / `--enable-motion-gate`.                                         |
| `zone_fraction`     | `0.25`       | Доля кадра под зону входа. `1.0` — следить за всем кадром: максимальная надёжность, минимальная экономия.          |
| `downscale`         | `4`          | Во сколько раз уменьшить полосу перед сравнением.                                                                  |
| `pixel_delta`       | `25`         | Насколько должен измениться пиксель (0–255), чтобы считаться изменившимся.                                        |
| `min_area_fraction` | `0.004`      | Какая доля пикселей зоны должна измениться, чтобы разбудить детекцию.                                             |
| `hold_sec`          | `1.0`        | Сколько ещё обрабатывать кадры после последнего найденного байка. Не ставить `0`.                                  |
| `warmup_frames`     | `30`         | Сколько первых кадров обрабатывать безусловно, пока набирается фон.                                                |
| `background_alpha`  | `0.02`       | Скорость подстройки фона. Больше — быстрее забывает (припаркованный байк раньше уходит в фон).                    |

Замеры на `StartTO_17Jan_race.mp4`, 6000 кадров, 2704×1520 @ 60 fps, MPS.
Во всех четырёх прогонах — одни и те же 15 событий и те же 15 райдеров:

| Конфигурация                      | Время   | мс/кадр | Пропущено кадров |
|-----------------------------------|---------|---------|------------------|
| гейт off, `write_video: true`     | 298.6 с | 49.8    | 0                |
| гейт on,  `write_video: true`     | 165.7 с | 27.6    | 4294 (71.6%)     |
| гейт off, `write_video: false`    | 195.8 с | 32.6    | 0                |
| гейт on,  `write_video: false`    | 71.5 с  | 11.9    | 4294 (71.6%)     |

С записью оверлея — ускорение 1.8×, без неё 2.7× (кодирование 2704×1520 само
стоит ~16 мс/кадр и выполняется всегда, иначе видео разъедется с таймстемпами).

> ⚠️ Гейт исходит из того, что байки въезжают в кадр через зону входа. Байк,
> появившийся сразу за ней — из-за перекрытия или въехав сбоку мимо полосы —
> не даст движения там, где смотрит гейт, и не будет посчитан. Если для вашей
> установки это не так, увеличьте `zone_fraction` (вплоть до `1.0`) или
> отключите гейт. Если зону входа нельзя определить однозначно (линия целиком
> вне кадра), гейт сам себя отключает и пишет причину в лог.

Сколько кадров реально пропущено, видно в статусе прогона (`gated=4294/6000`),
в `summary.json` (секция `motion_gate`) и в профиле при `runtime.profile: true`
(поля `gate=`, `gated=`, `vehicle=`).

---

#### `models` — модели и детекция

| Параметр              | По умолчанию                        | Описание                                                                                                                                                                                                                  |
|-----------------------|-------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `vehicle_model`       | `data/models/yolov8n.pt`            | YOLO-модель для детекции и трекинга мотоциклов.                                                                                                                                                                           |
| `plate_model`         | `data/models/yolov8n_plates_ft1.pt` | YOLO-модель для распознавания номерных табличек и цифр.                                                                                                                                                                   |
| `tracker`             | `botsort.yaml`                      | Конфиг трекера для YOLO. По умолчанию встроенный BotSort. Для тонкой настройки можно указать свой файл, например `configs/botsort.yaml`.                                                                                  |
| `motorcycle_class_id` | `3`                                 | ID класса мотоцикла в COCO (3 = motorcycle).                                                                                                                                                                              |
| `vehicle_conf`        | `0.35`                              | Минимальная уверенность детектора для регистрации мотоцикла. Ниже — больше ложных срабатываний, выше — риск пропустить байк.                                                                                              |
| `vehicle_iou`         | `0.5`                               | Порог IoU для NMS при детекции мотоциклов.                                                                                                                                                                                |
| `vehicle_imgsz`       | `640`                               | Размер входного изображения для YOLO при детекции мотоциклов. Типичные значения: `320`, `480`, `640`, `960`, `1280`. Чем больше — тем выше точность на мелких объектах, но медленнее. На MPS хорошо работает `640`–`960`. |
| `plate_conf`          | `0.15`                              | Минимальная уверенность для распознавания цифр на табличке. Намеренно низкое — цифры считываются при любом угле и расстоянии.                                                                                             |
| `plate_has_class`     | `true`                              | Если `true`, модель выдаёт отдельный класс 0 для рамки таблички. Цифры — классы 1–10 (digit = class_id − 1). Если `false`, все классы 0–9 — сразу цифры.                                                                  |
| `plate_class_id`      | `0`                                 | ID класса рамки таблички в plate-модели (работает только при `plate_has_class: true`).                                                                                                                                    |
| `bike_crop_expand`    | `0.10`                              | Расширение кропа мотоцикла перед подачей в plate-модель: `1.0 + expand`. При `0.10` — увеличение на 10%.                                                                                                                  |
| `plate_box_expand`    | `0.12`                              | Расширение рамки таблички при вырезании.                                                                                                                                                                                  |
| `min_bike_crop_px`    | `96`                                | Минимальная сторона кропа байка в пикселях. Кропы меньше этого размера пропускаются — слишком мало для распознавания номера.                                                                                              |
| `plate_zone_n`        | `9`                                 | Количество зон для разбивки кропа байка перед plate-моделью: `1`, `2`, `4`, `9`, `32`. При `9` кроп делится на сетку 3×3.                                                                                                 |
| `plate_zone_select`   | `[4, 5, 7, 8]`                      | Какие зоны из `plate_zone_n` подавать в plate-модель (нумерация слева направо, сверху вниз, с 1). При `9` и `[4,5,7,8]` берётся нижняя половина кропа — там обычно находится номер.                                       |

---

#### `reads` — агрегация чтений номера

| Параметр              | По умолчанию | Описание                                                                                               |
|-----------------------|--------------|--------------------------------------------------------------------------------------------------------|
| `scan_every_n_frames` | `1`          | Читать номер раз в N кадров (только когда байк в зоне линии). `1` = каждый кадр.                       |
| `min_digits`          | `1`          | Минимальное количество цифр для признания чтения валидным.                                             |
| `vote_window_sec`     | `2.5`        | Окно голосования: при пересечении берётся самый частый номер среди чтений за последние N секунд.       |
| `track_state_ttl_sec` | `10.0`       | Время жизни состояния трека. Если байк не виден N секунд — его история (номера, позиция) сбрасывается. |

---

#### `reid` — визуальная идентификация в реальном времени

> ⚠️ Рекомендуется держать `enabled: false`. В текущей установке torchreid работает в режиме HSV-гистограмм, что даёт ненадёжные совпадения между байками в похожей экипировке. Нераспознанные пересечения лучше обрабатывать через `reid-watch` с plate-моделью.

| Параметр       | По умолчанию   | Описание                                                                               |
|----------------|----------------|----------------------------------------------------------------------------------------|
| `enabled`      | `false`        | Включить live-ReID при детекции.                                                       |
| `gallery_path` | `data/gallery` | Папка с поддиректориями по `rider_id`, каждая содержит JPG-кропы байка.                |
| `threshold`    | `0.6`          | Порог сходства для ReID-матча (0–1). В HSV-режиме автоматически поднимается до `0.70`. |

---

#### `stream` — поведение потока

| Параметр              | По умолчанию | Описание                                                           |
|-----------------------|--------------|--------------------------------------------------------------------|
| `reconnect_delay_sec` | `3.0`        | Пауза перед переподключением при разрыве (только `detect stream`). |
| `max_reconnects`      | `-1`         | Максимум переподключений. `-1` = бесконечно.                       |
| `loop_file`           | `false`      | Крутить локальный файл по кругу в stream-режиме.                   |
| `status_interval_sec` | `10.0`       | Частота вывода статус-строки в консоль (`frame=... events=...`).   |

---

#### `output` — артефакты

| Параметр           | По умолчанию | Описание                                                          |
|--------------------|--------------|-------------------------------------------------------------------|
| `write_video`      | `true`       | Записывать видео с оверлеем (`overlay.mp4`).                      |
| `write_csv`        | `true`       | Записывать `events.csv`.                                          |
| `write_jsonl`      | `true`       | Записывать `events.jsonl`.                                        |
| `write_summary`    | `true`       | Записывать `summary.json` по итогам.                              |
| `overlay_top_n`    | `10`         | Сколько rider_id показывать в левом верхнем углу видео.           |
| `save_plate_crops` | `true`       | Сохранять кропы таблички при каждом пересечении в `plate_crops/`. |

---

#### `service`

| Параметр | По умолчанию | Описание                         |
|----------|--------------|----------------------------------|
| `host`   | `127.0.0.1`  | Хост для HTTP-сервиса (`serve`). |
| `port`   | `8080`       | Порт для HTTP-сервиса.           |

---

### configs/reid_watch.yaml

Конфиг для `reid-watch`. Автоматически подхватывается без `--config`.

| Параметр         | Описание                                                                                     |
|------------------|----------------------------------------------------------------------------------------------|
| `run_dir`        | Директория с артефактами детекции (обязательно).                                             |
| `plate_model`    | Путь к plate-модели для повторного распознавания.                                            |
| `plate_conf_low` | Порог уверенности для plate-модели в reid-watch (обычно ниже чем при детекции, `0.10–0.20`). |
| `threshold`      | Порог сходства для ReID-матча.                                                               |
| `device`         | `cpu`, `cuda:0`, `mps`.                                                                      |
| `poll_interval`  | Интервал опроса директории в секундах.                                                       |
| `idle_timeout`   | Остановить после N секунд без новых матчей. Если не задан — работает до Ctrl-C.              |

---

### configs/recount.yaml

| Параметр  | Описание                     |
|-----------|------------------------------|
| `run_dir` | Директория с `events.jsonl`. |

---

### configs/train.yaml

| Параметр      | По умолчанию             | Описание                                        |
|---------------|--------------------------|-------------------------------------------------|
| `data_yaml`   | —                        | Путь к `data.yaml` датасета (обязательно).      |
| `model_path`  | `data/models/yolov8n.pt` | Базовый чекпоинт для дообучения.                |
| `project_dir` | `data/runs/detect`       | Куда сохраняются артефакты обучения.            |
| `run_name`    | `mx_plate_train`         | Имя прогона внутри `project_dir`.               |
| `epochs`      | `100`                    | Количество эпох.                                |
| `imgsz`       | `640`                    | Размер входного изображения при обучении.       |
| `batch`       | `16`                     | Размер батча. `-1` для автоматического подбора. |
| `device`      | `auto`                   | Устройство обучения.                            |
| `workers`     | `8`                      | Количество воркеров DataLoader.                 |

## Калибровка финишной линии

Выбрать линию на первом кадре:

```bash
./myenv/bin/python -m mx_tracker line calibrate --source race.mp4
```

Команда вернёт строку формата:

```text
12.34%,78.90%,88.76%,35.43%
```

Её можно вставить в `line.value` в YAML или передать через `--line`.

Направление задаётся в конфиге: `line.direction: left_to_right` или `right_to_left`.

## Пайплайн обучения на новых данных

### 1. Собрать кропы мотоциклов

Из файла:

```bash
./myenv/bin/python -m mx_tracker collect \
  --config configs/default.yaml \
  --source race.mp4 \
  --out-dir data/raw/session_01
```

Из входящего потока:

```bash
./myenv/bin/python -m mx_tracker collect \
  --config configs/default.yaml \
  --source rtsp://camera/stream \
  --source-mode stream \
  --out-dir data/raw/live_session
```

Полезные опции:

- `--limit-frames N`: ограничить прогон.
- `--calibrate-line`: выбрать линию на первом кадре.
- `--line ...`: временно переопределить линию.
- `--loop-source`: крутить локальный файл как поток.
- `--reconnect-delay`: задержка перед переподключением.
- `--max-reconnects`: максимум переподключений, `-1` для бесконечного режима.

Результат в `out-dir`:

- `frame*_tid*.jpg`: кропы мотоциклов;
- `events.csv`: таблица с координатами и путём к кропу;
- `events.jsonl`: те же события в JSONL;
- `summary.json`: итоговая сводка;
- `overlay.mp4`: видео с наложениями, если включено в конфиге.

### 2. Разметить изображения

Размечай `jpg` в YOLO-совместимом инструменте (рекомендуется makesense.ai). Для текущей схемы используются классы:

```text
plate, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
```

Правила:

- `txt` должен лежать рядом с `jpg`;
- имя `txt` должно совпадать с именем картинки;
- формат строки: `class cx cy w h`;
- координаты нормализованы в диапазоне `0..1`;
- `fliplr=0.0` обязателен при обучении — цифры нельзя зеркалить.

Если в кадре есть мотоцикл, но номер не виден, можно оставить изображение без `txt` и потом включить его как negative sample через `--include-unlabeled`.

### 3. Собрать train/val датасет

```bash
./myenv/bin/python -m mx_tracker dataset build \
  --raw-dir data/raw/session_01 \
  --dataset-dir data/datasets/session_01 \
  --clean
```

Полезные опции:

- `--train-ratio 0.8`
- `--seed 0`
- `--clean`: удалить старый dataset dir перед сборкой
- `--include-unlabeled`: включить изображения без разметки
- `--classes ...`: переопределить список классов

Проверить согласованность:

```bash
./myenv/bin/python -m mx_tracker dataset validate \
  --dataset-dir data/datasets/session_01
```

Проверка показывает:

- количество train/val изображений;
- количество label-файлов;
- missing labels;
- orphan labels;
- overlap между train и val;
- распределение классов.

### 4. Обучить модель

```bash
./myenv/bin/python -m mx_tracker train \
  --data-yaml data/datasets/session_01/data.yaml \
  --model-path yolov8n.pt \
  --project-dir runs/detect \
  --run-name mx_session_01 \
  --epochs 120 \
  --imgsz 640 \
  --batch 16 \
  --device auto
```

Полезные параметры:

- `--epochs`
- `--imgsz`
- `--batch`
- `--device`
- `--workers`

Артефакты обучения сохраняются в `project-dir/run-name`.

## Детекция

### Из файла

```bash
./myenv/bin/python -m mx_tracker detect file \
  --config configs/default.yaml \
  --source race.mp4 \
  --out-dir artifacts/race_01
```

Полезные опции:

- `--limit-frames N`
- `--calibrate-line`
- `--line ...`
- `--line-width 24`
- `--vehicle-model path/to/model.pt`
- `--plate-model path/to/best.pt`
- `--device auto|cpu|cuda:0|mps`

### Из входящего потока

Поддерживаются:

- `rtsp://...`
- `http://...`
- локальный файл как live replay
- индекс камеры, например `0`

Запуск:

```bash
./myenv/bin/python -m mx_tracker detect stream \
  --config configs/default.yaml \
  --source rtsp://camera/stream \
  --out-dir artifacts/live_01
```

Локальный файл как поток:

```bash
./myenv/bin/python -m mx_tracker detect stream \
  --config configs/default.yaml \
  --source race.mp4 \
  --loop-source \
  --out-dir artifacts/replay_01
```

Для stream-режима дополнительно полезны:

- `--loop-source`
- `--reconnect-delay`
- `--max-reconnects`

### Что пишется в events.jsonl и events.csv

Каждое пересечение — это факт: кто, когда, с какой уверенностью. Поля `lap` и `lap_time` намеренно пустые — они заполняются `recount`.

Основные поля:

| Поле             | Описание                                                                 |
|------------------|--------------------------------------------------------------------------|
| `timestamp`      | Секунды от начала видео/стрима.                                           |
| `wall_time`      | Реальное время события в ISO-формате (`2026-06-21T10:30:15+00:00`). Вычисляется из `run_info.json` в папке прогона. Пусто для старых прогонов без этого файла. |
| `frame_index`    | Номер кадра.                                                             |
| `tracker_id`     | ID трека (YOLO BotSort). Может меняться между прогонами.                 |
| `rider_id`       | Устойчивый ID вида `plate_133` или пустой для unresolved.                |
| `identity_source`| Способ идентификации (см. таблицу ниже).                                 |
| `plate_text`     | Распознанный номер (строка цифр).                                        |
| `plate_conf`     | Уверенность распознавания.                                               |
| `lap`            | Номер круга. Заполняется recount.                                        |
| `lap_time`       | Время круга в секундах. Заполняется recount.                             |
| `center_x/y`     | Координаты центра байка в пикселях.                                      |
| `crop_file`      | Путь к JPG кропу (если `save_plate_crops: true`). При одновременном пересечении нескольких байков каждый получает кроп в своей папке. |

> В `events.csv` bbox-колонок нет — только `center_x/y`. Полные данные с `bbox` доступны в `events.jsonl`.

Поле `identity_source`:

| Значение       | Смысл                                                      |
|----------------|------------------------------------------------------------|
| `plate`        | Номер распознан моделью в реальном времени                 |
| `reid`         | Идентифицирован через визуальное сходство (live reid)      |
| `unresolved`   | Не удалось определить во время гонки                       |
| `plate_reread` | Распознан reid-watch с пониженным порогом                  |
| `reid_post`    | Идентифицирован reid-watch через галерею                   |
| `manual`       | Номер указан вручную в JSON-сайдкаре                       |

В папке прогона также создаётся `run_info.json` — содержит `started_at` (ISO, UTC) и `source`. Используется для вычисления `wall_time` в `recount` и `reid-watch`.

## Дорезолюция unresolved пересечений (reid-watch)

`reid-watch` запускается параллельно с детекцией или после. Он опрашивает `plate_crops/unresolved/` и пытается разрешить каждый кроп в порядке приоритета:

1. **Ручная аннотация** — JSON-сайдкар с заполненным `manual_plate` и `save: 1`
2. **Plate re-detection** — модель с пониженным порогом уверенности
3. **ReID** — визуальное сходство с галереей из `plate_crops/resolved/`

```bash
./myenv/bin/python -m mx_tracker reid-watch \
  --run-dir artifacts/race_01 \
  --plate-model data/models/yolov8n_plates_ft1.pt \
  --plate-conf-low 0.15 \
  --threshold 0.60
```

Параметры:

- `--run-dir` — директория с артефактами детекции (обязательно)
- `--plate-model` — модель для повторного распознавания номера
- `--plate-conf-low` — порог уверенности для plate re-detection (по умолчанию `0.15`)
- `--threshold` — порог сходства для ReID (по умолчанию `0.60`)
- `--device` — устройство (`cpu`, `cuda:0`, `mps`)
- `--poll-interval` — интервал опроса в секундах (по умолчанию `2.0`)
- `--idle-timeout` — остановить после N секунд без новых матчей

Когда в галерее появляются новые resolved кропы, reid-watch автоматически перепроверяет все ранее неразрешённые пересечения с обновлённой галереей.

После каждого цикла, где `events.jsonl` изменился (новые пересечения от детектора или новые resolved события), reid-watch автоматически вызывает `recount` и обновляет `results.csv`.

### Ручная правка unresolved

Для каждого нераспознанного пересечения сохраняется:

- `plate_crops/unresolved/frameXXXX_tidYYYY.jpg` — кроп мотоцикла
- `plate_crops/unresolved/frameXXXX_tidYYYY.json` — метаданные

Содержимое JSON:

```json
{
  "frame_index": 51624,
  "tracker_id": 6225,
  "plate_text": null,
  "last_read": { "text": "8", "confidence": 0.421 },
  "observations": [...],
  "manual_plate": "",
  "save": 0
}
```

Чтобы исправить: открой JSON, впиши номер и выстави флаг:

```json
  "manual_plate": "133",
  "save": 1
```

reid-watch подхватит это при следующем опросе и запишет событие с `identity_source: "manual"`.

## Пересчёт кругов (recount)

`events.jsonl` — это лог фактов. `results.csv` — итоговая таблица с `lap` и `lap_time`. Обычно её обновляет reid-watch автоматически. Для ручного пересчёта:

```bash
./myenv/bin/python -m mx_tracker recount --run-dir artifacts/race_01
# или как standalone-скрипт:
./myenv/bin/python utils/recount.py --run-dir artifacts/race_01
```

`results.csv` не содержит bbox-колонок — только `timestamp`, `wall_time`, основные поля события, `center_x/y` и `crop_file`. Если в папке прогона есть `run_info.json`, каждой строке добавляется `wall_time`.

Команду можно запускать несколько раз — каждый раз она пересчитывает по актуальному `events.jsonl`.

#### lap_time первого круга

По умолчанию `race_start_sec=0` — lap 1 считается от начала видео. Если гонка стартовала позже:

```bash
# По смещению от начала видео (секунды)
python utils/recount.py --run-dir artifacts/race_01 --race-start-sec 47.5

# По времени суток (требует run_info.json в папке прогона)
python utils/recount.py --run-dir artifacts/race_01 --race-start-at "10:31:00"
```

Или зафиксировать в конфиге:

```yaml
# configs/recount.yaml
run_dir: data/artifacts/race_01
race_start_sec: 47.5
# race_start_at: "10:31:00"
```

`race_start_at` принимает три формы; дата и таймзона, если их нет, берутся из
`started_at` в `run_info.json`:

```text
10:31          — время суток
10:31:00       — время суток с секундами
2026-06-21T10:31:00+04:00  — полный ISO-datetime
```

Если `run_info.json` отсутствует или значение не распознано, `recount` печатает
предупреждение и использует `race_start_sec`.

Вывод в консоли:

```
[recount] 47 events → artifacts/race_01/results.csv
[recount] riders: 12, total crossings: 47
  plate_133: 5 lap(s)
  plate_27: 4 lap(s)
  ...
```

## Что делает детектор

Рабочая схема:

1. Детектор и трекер находят мотоцикл в кадре.
2. Из кропа мотоцикла модель находит `plate` и цифры.
3. Если `plate` найден, номер собирается только из цифр внутри таблички.
4. Чтения номера агрегируются по нескольким кадрам (vote window).
5. Пересечение финишной линии фиксируется только в заданном направлении.
6. Если в одном боксе трекера два набора цифр с большим разрывом — это два байка. Оба получают отдельное событие, второму прибавляется `+0.1 с`.

## HTTP-сервис

Запуск:

```bash
./myenv/bin/python -m mx_tracker serve --config configs/default.yaml
```

Эндпоинты:

- `GET /health`
- `GET /jobs`
- `GET /jobs/<job_id>`
- `POST /jobs`
- `POST /jobs/<job_id>/stop`

Поддерживаемые `action`:

- `detect_file`
- `detect_stream`
- `collect`
- `dataset_build`
- `dataset_validate`
- `train`

Пример job на детекцию файла:

```bash
curl -X POST http://127.0.0.1:8080/jobs \
  -H 'Content-Type: application/json' \
  -d '{
    "action": "detect_file",
    "config_path": "configs/default.yaml",
    "source": "race.mp4",
    "output_dir": "artifacts/service_race"
  }'
```

Пример job на поток:

```bash
curl -X POST http://127.0.0.1:8080/jobs \
  -H 'Content-Type: application/json' \
  -d '{
    "action": "detect_stream",
    "config_path": "configs/default.yaml",
    "source": "rtsp://camera/stream",
    "output_dir": "artifacts/service_live"
  }'
```

## Минимальные параметры видео

Для корректной детекции ориентируйся не только на разрешение кадра, а на фактический размер таблички в кадре.

Минимальный рабочий уровень:

- `1920x1080`
- `30 fps`
- ширина таблички в кадре не меньше `50-60 px`
- высота таблички не меньше `20-24 px`

Рекомендуемый уровень:

- `2560x1440` или `3840x2160`
- `50-60 fps`
- ширина таблички `80-120 px` и больше
- короткая выдержка без сильного motion blur

Практические правила:

- если номер в кропе мотоцикла читается глазами без зума, модель обычно тоже стабилизируется;
- если табличка занимает меньше примерно `0.5%` ширины исходного кадра, качество начнёт резко падать;
- на финишной линии и при быстром боковом движении `60 fps` заметно лучше `30 fps`.

## Быстрые команды через Makefile

```bash
make help
make gopro-list GOPRO_PATTERN="$HOME/Movies/GoPro/GX*.MP4" CONCAT_LIST=files.txt
make gopro-prepare GOPRO_PATTERN="$HOME/Movies/GoPro/GX*.MP4" GOPRO_OUTPUT_DIR=artifacts/gopro GOPRO_NAME=session_01
make ffmpeg-transcode RAW_SOURCE=~/Movies/GoPro/GX010473.MP4 TRANSCODE_OUTPUT=artifacts/GX010473_h264.mp4
make ffmpeg-concat-list CONCAT_GLOB="$HOME/Movies/GoPro/GX*.MP4" CONCAT_LIST=files.txt
make ffmpeg-concat CONCAT_LIST=files.txt CONCAT_OUTPUT=artifacts/merged.mp4
make ffmpeg-prepare CONCAT_OUTPUT=artifacts/merged.mp4 PREP_OUTPUT=artifacts/merged_h264.mp4
make config
make line SOURCE=race.mp4
make collect SOURCE=race.mp4 OUT_DIR=data/raw/session_01
make dataset RAW_DIR=data/raw/session_01 DATASET_DIR=data/datasets/session_01
make train DATA_YAML=data/datasets/session_01/data.yaml RUN_NAME=mx_session_01
make detect-file SOURCE=race.mp4 OUT_DIR=artifacts/race_01
make detect-stream SOURCE=rtsp://camera/stream OUT_DIR=artifacts/live_01
make serve
make get-models
make verify-models
make save-models MODELS="yolov8n_plates_ft1.pt" MODELS_TAG=models-v2
```


## lap_vision integration

`mx_tracker/integration/` is the API lap_vision drives: `serve` starts a second listener, with the
bearer token from `MX_INTEGRATION_TOKEN`, when `integration.enabled` is true. It serves
`/integration/v1` only. A job is a session's detection on a stream; its crossings are stored in
SQLite before they are sent, and acknowledged by sequence number. Laps are calculated by
`mx_tracker/laps.py`, the same code that `recount` uses. Network streams are read with PyAV and
stamped from the media's own clock (`stream.ingest: pyav`); a reconnect starts a new segment and is
reported as a gap. See lap_vision's `deploy/mediamtx/README.md` for the deployment.

### Запуск tracker напрямую и в Docker

Оба варианта используют `configs/tracker.yaml`: API интеграции на `127.0.0.1:8081`,
RTSP через туннель на `127.0.0.1:18554`, отправка результатов в `https://lapvision.org/api`.
Старый `make serve CONFIG=...` остаётся обычным HTTP-сервисом; команды ниже включают интеграцию.

Перед запуском скачай веса (`make get-models`, нужен GitHub CLI) и задай токен в текущем shell.
При Docker-запуске Python на хосте для скачивания весов можно заменить системным:
`make get-models PYTHON=python3`. Модели из `models.lock` проверяются командой `make verify-models`.

```bash
export MX_INTEGRATION_TOKEN='<тот же video_import.tracker_token, что на проде>'

# Напрямую: существующий myenv; auto выбирает CUDA, MPS или CPU.
make tracker
# Другое окружение / свой конфиг:
make tracker PYTHON=/path/to/venv/bin/python TRACKER_CONFIG=configs/local.yaml

# Docker: Python и зависимости устанавливаются только в образ.
make tracker-docker
make tracker-docker-logs
make tracker-docker-down
```

Docker стартует в фоне с `restart: unless-stopped`. Повторный `make tracker-docker`
пересобирает образ и пересоздаёт контейнер, в том числе при смене токена.
`data/` примонтирована с хоста: модели, SQLite и результаты сохраняются после удаления контейнера.
Токен передаётся из окружения, в образ не попадает. CPU-образ поддерживает Linux amd64/arm64;
на Mac внутри Docker используется CPU, Apple MPS доступна при прямом запуске.

Для собственного конфига скопируй `configs/tracker.yaml` в `configs/local.yaml` и передай
`TRACKER_CONFIG=configs/local.yaml` любой команде запуска. В нём можно дополнить параметры
моделей/детекции из `configs/default.yaml`. Пути к данным должны быть относительными `data/...`,
чтобы работать и на хосте, и в контейнере. `integration.state_dir` разрешается относительно
папки конфига: для файлов в `configs/` оставь `../data/integration`. Для стандартного Compose healthcheck сохрани
`integration.host: 127.0.0.1` и `integration.port: 8081`.

### SSH-туннель с машины, на которой работает tracker

Туннель нужен и для прямого запуска, и для Docker. Запуск в фоне и остановка:

```bash
make tun-up
make tun-down

# Можно использовать SSH alias, другой SSH-порт и ключ:
make tun-up TUN_HOST=my-prod TUN_SSH_PORT=2222 TUN_KEY="$HOME/.ssh/tracker"
```

`TUN_HOST` по умолчанию — `ubuntu@95.179.154.60`; можно указать другой `user@host`
или alias из `~/.ssh/config`. `TUN_GATEWAY` по умолчанию — `172.17.0.1`.
SSH может запросить пароль/подтверждение
ключа хоста перед уходом в фон. Повторный `tun-up` сохраняет уже запущенный туннель;
для смены параметров сначала выполни `tun-down`. `tun-down` не требует `TUN_HOST`.
Управление идёт через отдельный SSH control socket `/tmp/mx-tracker-<uid>.sock`;
для нескольких туннелей задай каждому свой `TUN_SOCKET` и передавай его также при остановке.
При потере соединения SSH завершится после keepalive-проверок; автоматического перезапуска нет,
для восстановления повтори `tun-up`.

Порты можно переопределить: `TUN_REMOTE_PORT=18080`, `TUN_TRACKER_PORT=8081`,
`TUN_RTSP_PORT=18554`, `TUN_MEDIA_PORT=8554`. При изменении портов согласуй конфиги tracker/backend.

`TUN_GATEWAY` — адрес `host.docker.internal`, как его видит backend-контейнер на VPS
(обычно `172.17.0.1`). На VPS нужны `GatewayPorts clientspecified`, разрешение remote forwarding
для SSH-ключа и доступ backend-контейнера к этому адресу. `video_import.tracker_url` на проде
должен указывать на `http://host.docker.internal:18080`, а `media_read_url` —
`rtsp://127.0.0.1:18554`. MediaMTX публикует RTSP на VPS `127.0.0.1:8554`.
Backend отправляет команды tracker через `-R`; tracker читает поток через `-L` и возвращает
результаты через публичный HTTPS API.

Compose использует `network_mode: host`, поэтому loopback-адреса туннеля совпадают с прямым запуском.
На Linux дополнительная настройка сети не нужна. На Mac требуется Docker Desktop 4.34+
с включённым **Settings → Resources → Network → Enable host networking**:
[документация Docker](https://docs.docker.com/engine/network/drivers/host/).
Для альтернативных Docker runtime нужна поддержка доступа к loopback хоста через host networking;
если её нет, используй прямой запуск или Docker Desktop с этой настройкой.

Проверка API (с тем же токеном):

```bash
curl --fail -H "Authorization: Bearer $MX_INTEGRATION_TOKEN" \
  http://127.0.0.1:8081/integration/v1/health
```

### Сервер с NVIDIA GPU

На Linux-сервере нужны NVIDIA GPU, совместимый с CUDA 12.8 драйвер и
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
После установки Toolkit настрой Docker runtime и перезапусти Docker согласно этой инструкции.
Нужен Docker Compose 2.30+ (`gpus: all`).

```bash
export MX_INTEGRATION_TOKEN='<тот же токен с прода>'
make tracker-docker-gpu
make tracker-docker-logs
```

Этот вариант собирает отдельный CUDA-образ (PyTorch 2.8.0 / torchvision 0.23.0, CUDA 12.8)
и передаёт контейнеру NVIDIA GPU. При старте проверяются доступность CUDA и операция на GPU;
если проверка не проходит, сервис не запускается. В стандартном конфиге `runtime.device: auto`
выбирает `cuda:0`; в собственном конфиге оставь `auto` или укажи `cuda:0`.
Это ускоряет вычисления моделей; аппаратное декодирование видео здесь отдельно не настраивается.
SSH-туннель в этом случае запускается с GPU-сервера, а не с ноута.

Остановка, логи и данные общие с CPU-вариантом. Для переключения достаточно запустить
`make tracker-docker` или `make tracker-docker-gpu`: один сервис заменяет другой.
