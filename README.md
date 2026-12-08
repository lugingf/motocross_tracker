# MX Tracker

Считает круги мотокросса по видео с камеры у финишной линии: находит мотоциклы, читает номер на табличке и фиксирует пересечение линии в заданном направлении. Работает по записи (GoPro, телефон) и по живому потоку (RTSP/HTTP).

## Как это работает

1. YOLO находит мотоцикл, трекер ведёт его между кадрами.
2. Отдельная модель находит на кропе байка табличку и цифры; номер собирается из цифр внутри таблички.
3. Чтения номера за несколько кадров голосуют, побеждает самое частое.
4. Пересечение засчитывается, только когда центр байка переходит линию в заданном направлении.
5. Пересечения без номера уходят в `unresolved`: их дочитывает `reid-watch` или правит человек.
6. `recount` раскладывает пересечения по райдерам и кругам в `results.csv`.

## Установка

Нужен Python 3.11+; ffmpeg — только для подготовки клипов GoPro.

```bash
python -m venv myenv
./myenv/bin/pip install -r requirements.txt
make get-models        # веса из GitHub Release по models.lock (нужен GitHub CLI)
```

| Модель                  | Роль                     |
|-------------------------|--------------------------|
| `yolov8n.pt`            | детекция мотоциклов      |
| `yolov8n_plates_ft1.pt` | табличка и цифры номера  |

Веса лежат в `data/models/` и в git не хранятся; `models.lock` фиксирует версию и `sha256`. `make verify-models` проверяет локальные файлы без сети.

## Быстрый старт

```bash
# 1. Отметить финишную линию на первом кадре
./myenv/bin/python -m mx_tracker line calibrate --source race.mp4
#    → строка вида 12.34%,78.90%,88.76%,35.43% для line.value в configs/default.yaml

# 2. Детекция
./myenv/bin/python -m mx_tracker detect file --config configs/default.yaml \
  --source race.mp4 --out-dir artifacts/race_01

# 3. Параллельно: дочитать нераспознанные номера и держать results.csv свежим
./myenv/bin/python -m mx_tracker reid-watch --run-dir artifacts/race_01
```

Итог — `artifacts/race_01/results.csv` с номером, кругом и временем круга. Живой поток — `detect stream` с `--source rtsp://...`.

Если номер так и не прочитался, впишите его в JSON рядом с кропом в `plate_crops/unresolved/` (`"manual_plate": "133", "save": 1`) — `reid-watch` подхватит правку.

## Команды

| Команда      | Что делает                                         |
|--------------|----------------------------------------------------|
| `line`       | калибровка финишной линии                          |
| `detect`     | детекция пересечений из файла или потока           |
| `reid-watch` | дорезолюция нераспознанных пересечений             |
| `recount`    | пересчёт кругов из `events.jsonl` в `results.csv`  |
| `gopro`      | склейка и перекодирование клипов GoPro             |
| `collect`, `dataset`, `train` | сбор данных и обучение модели номеров |
| `serve`      | HTTP-сервис                                        |
| `config`     | создать копию конфига                              |

`./myenv/bin/python -m mx_tracker <команда> --help` — все опции; `make help` — короткие цели Makefile.

## Запуск для lap_vision

Tracker работает на своей машине, бэкенд lap_vision достаёт до него через SSH-туннель.

Один раз:

1. На сервере: `GatewayPorts clientspecified` в sshd и доступ backend-контейнера к порту `18080` на адресе `host.docker.internal` (обычно `172.17.0.1`).
2. Конфиг бэкенда, `video_import`: `tracker_url: http://host.docker.internal:18080`, `tracker_token`, `media_read_url: rtsp://127.0.0.1:18554`.
3. `make get-models`.

Каждый раз:

```bash
export MX_INTEGRATION_TOKEN='<video_import.tracker_token бэкенда>'
make tun-up TUN_HOST=user@host
make tracker               # или make tracker-docker
# ... гонка ...
make tun-down
```

Подробности — [HTTP-сервис и lap_vision](docs/lap-vision.md).

## Требования к видео

- минимум 1920×1080 и 30 fps, лучше 2560×1440+ и 50–60 fps;
- табличка в кадре не меньше 50–60 px в ширину (лучше 80–120 px);
- короткая выдержка, без сильного смаза; камера неподвижна.

Если номер на кропе читается глазом без зума, модель обычно тоже справляется.

## Документация

- [Конфигурация](docs/configuration.md) — все параметры `configs/*.yaml`
- [Подготовка видео](docs/video-preparation.md) — GoPro и ffmpeg
- [Результаты](docs/results.md) — формат событий, `reid-watch`, ручная правка, `recount`
- [Обучение](docs/training.md) — сбор кропов, разметка, датасет, обучение, публикация весов
- [HTTP-сервис и lap_vision](docs/lap-vision.md) — запуск как сервиса, Docker, GPU, SSH-туннель
