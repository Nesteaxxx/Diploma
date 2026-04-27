# Single-shot HDR-like enhancement for endoscopic images

## Назначение файлов

- `enhancement.py` — основной скрипт обработки сцен.  
  Генерирует результаты для:
  - `single_shot`
  - `multi_exposure`
  - `reference`
  - итоговой сравнительной панели
  - текстового отчёта по сцене

- `compare_quality_methods.py` — сводное сравнение `single_shot` и `multi_exposure` по всем сценам в папке `outputs`.

- `evaluate_quality_metrics.py` — детальный расчёт метрик качества для выбранной сцены.

---

## Структура входных данных

В корне проекта должны находиться папки сцен, например:

- `1/`
- `2/`

Внутри каждой папки сцены:
- `ref.tiff`
- набор TIFF-экспозиций, например:
  - `500.tiff`
  - `1000.tiff`
  - `2000.tiff`
  - `4000.tiff`
  - `8000.tiff`
  - `16000.tiff`
  - `32000.tiff`

---

## Порядок запуска

### 1. Сгенерировать результаты обработки

```powershell
python .\enhancement.py

python .\compare_quality_methods.py --root .\outputs --output-dir .\quality_compare_output