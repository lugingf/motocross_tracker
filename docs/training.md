# Обучение модели номеров

## 1. Собрать кропы мотоциклов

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

## 2. Разметить изображения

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

## 3. Собрать train/val датасет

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

## 4. Обучить модель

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

## Публикация весов

Веса моделей (`*.pt`) лежат в `data/models/` и **не хранятся в git** — вся папка `data/` в `.gitignore`, чтобы не раздувать историю бинарями. Вместо этого модели публикуются как артефакты **GitHub Release** (релиз = версия набора весов), а в репозитории версионируется только манифест [`models.lock`](../models.lock) с тегом релиза, `sha256` и размером каждого файла. Это делает воспроизводимым вопрос «какие веса дали этот результат».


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
