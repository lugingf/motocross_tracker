# Подготовка видео

Для сырых файлов GoPro preprocessing часто нужен обязательно. Типичные причины:

- исходник закодирован в формате, который OpenCV/YOLO читает нестабильно;
- слишком тяжёлый HEVC/H.265 поток;
- несколько клипов нужно сначала склеить;
- нужен более удобный H.264 MP4 для детекции и обучения.

Если сырой файл нормально читается и стабильно идёт в пайплайне, этот шаг можно пропустить.

## Автоматическая подготовка GoPro в правильном порядке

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
  --pattern "/path/to/gopro/GX*.MP4" \
  --output-list files.txt
```

Или через `make`:

```bash
make gopro-list \
  GOPRO_PATTERN="/path/to/gopro/GX*.MP4" \
  CONCAT_LIST=files.txt
```

Сразу построить list, склеить и перекодировать:

```bash
./myenv/bin/python -m mx_tracker gopro prepare \
  --pattern "/path/to/gopro/GX*.MP4" \
  --output-dir artifacts/gopro \
  --name session_01
```

Или через `make`:

```bash
make gopro-prepare \
  GOPRO_PATTERN="/path/to/gopro/GX*.MP4" \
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
  --pattern "/path/to/gopro/**/*.MP4" \
  --recursive \
  --output-dir artifacts/gopro \
  --name full_day
```

После этого в `collect` или `detect` обычно подаётся уже `*_merged_h264.mp4`.

## Низкоуровневые ffmpeg-команды

Если нужен полностью ручной контроль, остаются generic ffmpeg-таргеты.

## Перекодировать один файл вручную

```bash
make ffmpeg-transcode \
  RAW_SOURCE=/path/to/GX010473.MP4 \
  TRANSCODE_OUTPUT=artifacts/input_1_h264.mp4
```

Полезные переменные:

- `CRF=18`
- `PRESET=veryfast`
- `FPS=60`
- `SCALE=1920:1080`
- `VIDEO_CODEC=libx264`
- `AUDIO_CODEC=copy`

## Построить generic список файлов для concat

```bash
make ffmpeg-concat-list \
  CONCAT_GLOB="/path/to/gopro/GX*.MP4" \
  CONCAT_LIST=files.txt
```

## Склеить клипы без перекодирования

```bash
make ffmpeg-concat \
  CONCAT_LIST=files.txt \
  CONCAT_OUTPUT=artifacts/merged.mp4
```

## Подготовить итоговый файл для детектора

Из одного файла:

```bash
make ffmpeg-prepare \
  RAW_SOURCE=/path/to/GX010473.MP4 \
  PREP_OUTPUT=artifacts/GX010473_h264.mp4
```

Из уже склеенного файла:

```bash
make ffmpeg-prepare \
  CONCAT_OUTPUT=artifacts/merged.mp4 \
  PREP_OUTPUT=artifacts/merged_h264.mp4
```
