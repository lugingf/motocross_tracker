# HTTP-сервис и интеграция с lap_vision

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

## Интеграция с lap_vision

`mx_tracker/integration/` — API, которым управляет бэкенд lap_vision. Когда в конфиге
`integration.enabled: true`, `serve` поднимает второй слушатель на `/integration/v1` с bearer-токеном
из `MX_INTEGRATION_TOKEN`. Задание — это детекция одной сессии на потоке: пересечения сначала
пишутся в SQLite, потом отправляются бэкенду и подтверждаются по порядковому номеру. Круги
считает `mx_tracker/laps.py` — тот же код, что у `recount`. Сетевой поток читается через PyAV,
время берётся из часов самого потока (`stream.ingest: pyav`); переподключение начинает новый
сегмент и отправляется как разрыв.

### Запуск tracker напрямую и в Docker

Оба варианта используют `configs/tracker.yaml`: API интеграции на `127.0.0.1:8081`,
RTSP через туннель на `127.0.0.1:18554`, отправка результатов на публичный API бэкенда (`integration.allowed_callbacks`).
Старый `make serve CONFIG=...` остаётся обычным HTTP-сервисом; команды ниже включают интеграцию.

Перед запуском скачай веса (`make get-models`, нужен GitHub CLI) и задай токен в текущем shell.
При Docker-запуске Python на хосте для скачивания весов можно заменить системным:
`make get-models PYTHON=python3`. Модели из `models.lock` проверяются командой `make verify-models`.

```bash
export MX_INTEGRATION_TOKEN='<video_import.tracker_token бэкенда>'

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
make tun-up TUN_HOST=user@host
make tun-down

# Можно использовать SSH alias, другой SSH-порт и ключ:
make tun-up TUN_HOST=my-prod TUN_SSH_PORT=2222 TUN_KEY="$HOME/.ssh/tracker"
```

`TUN_HOST` обязателен: `user@host` сервера с бэкендом или alias из `~/.ssh/config`. `TUN_GATEWAY` по умолчанию — `172.17.0.1`.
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
для SSH-ключа и доступ backend-контейнера к этому адресу. `video_import.tracker_url` бэкенда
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
export MX_INTEGRATION_TOKEN='<video_import.tracker_token бэкенда>'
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
