# Результаты, дорезолюция и пересчёт

## Что пишется в events.jsonl и events.csv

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

### lap_time первого круга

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
