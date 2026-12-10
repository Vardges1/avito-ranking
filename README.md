# Ранжирование объявлений

CatBoost + LightGBM. Добавлены признаки по цене и возрасту внутри выдачи,
истории просмотров и совпадению запроса с заголовком: слова, числа и TF-IDF.
Прогнозы смешиваются по рангам внутри `search_id`.

Python 3.12. Файлы `train.csv.gz`, `test.csv.gz`, `sample_submission.csv`
нужно положить в `data/`. Распакованные `.csv` тоже поддерживаются.

```bash
pip install -r requirements.txt
python train.py --data data
python predict.py --data data
python pack_submission.py submission.csv --candidates data/test.csv.gz --output submission-top10.txt
```

На macOS для LightGBM может понадобиться `brew install libomp`.
Для полного набора лучше иметь 16 ГБ RAM. Признаки кешируются в `work/`,
обученные модели сохраняются в `models/`.

Для проверки на днях 3–4:

```bash
python train.py --data data --valid --models models_valid
```

Число итераций и веса выбраны по этой валидации. Обычный запуск обучает модели
на всём `train`. Цель обучения — `target / IDCG@10`, seed — 2026.
