# Повышение качества и устойчивости моделей интерактивной сегментации при неточных ограничивающих рамках

**Д. С. Пищугин**, научный руководитель **В. И. Шахуро**; НИТУ «МИСиС».

Статья для сборника НИТУ «МИСиС» (курс «Научное письмо и публикационная деятельность»).
Оформление: LaTeX-шаблон [sadekovlar/misis-article-latex](https://github.com/sadekovlar/misis-article-latex) (`misisarticle.cls`, LPPL 1.3c, без изменений).

- Исходник статьи: [`article.tex`](article.tex) — введение, анализ работ, постановка задачи, описание методов, экспериментальные результаты, заключение, список литературы.
- PDF собирается в GitHub Actions при каждом пуше: вкладка **Actions** → последний запуск **Build** → артефакт `article.pdf`.

## Структура

| Путь | Назначение |
| --- | --- |
| `article.tex` | Текст статьи |
| `misisarticle.cls` | Класс оформления (скопирован из шаблона, не менять) |
| `figures/` | Рисунки статьи |
| `scripts/` | Код экспериментов: генерация кандидатов, ранжировщик, критические сдвиги, сводные таблицы |
| `exp_res/` | Результаты экспериментов (сводки, таблицы, логи); тяжёлые файлы не коммитятся |
| `.github/workflows/build.yml` | Сборка `article.pdf` в CI |

## Сборка статьи

Компилятор: XeLaTeX или tectonic.

```
make article        # PDF: build/article.pdf
make dist           # архив для Overleaf: dist/article.zip
```

Без `make`: `tectonic -o build article.tex`.

В Overleaf: New Project → Upload Project (`dist/article.zip`) → Menu → Compiler → XeLaTeX; главный файл `article.tex`.

## Эксперименты

Модели: SAM (ViT-B), SAM 2.1 (Hiera-B+), SAM 3 (PE-L+). Данные: пользовательские рамки из исследования BREPS (10 наборов, 500 изображений, 25 000 рамок).

Скрипты в `scripts/` являются частью более крупной кодовой базы и импортируют из неё модули (`heatmaps/`, `selector_data`, `refine_box_iou_grad` и др.), поэтому сами по себе не запускаются; они приведены, чтобы показать, как получены результаты.

| Скрипт | Что делает | Результат в `exp_res/` |
| --- | --- | --- |
| `sample_critical_shifts.py`, `run_sample_critical_shifts.sh` | Тепловые карты IoU по ширине и высоте рамки и отбор критических сдвигов | `critical_shifts_full/<модель>/` |
| `find_critical_shifts.py` | Поиск пар рамок, отличающихся не более чем на 10 пикселей, с падением IoU не меньше 0,75 | — |
| `draw_critical_shifts.py` | Визуализация критических сдвигов | — |
| `build_candidate_pool.py`, `run_candidate_pool.sh` | 66 кандидатов на рамку (исходная, случайные смещения, градиентная коррекция, сдвиг активаций) и признаки для ранжировщика | `pool_<модель>_{mp,cs}/` |
| `train_pool_catboost.py`, `run_pool_catboost.sh`, `run_cs_all.sh` | Ранжировщик CatBoost (YetiRank), кросс-валидация по изображениям, перенос между моделями | `cb_<модель>_{mp,cs}/`, `cb_<src>_on_<модель>_*` |
| `build_paper_table.py`, `run_paper_all.sh` | Сводная таблица по всем методам и рамкам | `paper_table_*_columns.md` |

Послойный анализ и сдвиг активаций: `exp_res/steer_scan_<модель>/` (`summary.md`, `probe.csv`, `layers_mm*.png`).

Суффиксы: `_mp` — пользовательские рамки (мобильные и настольные), `_cs` — критические сдвиги.

В репозиторий не включены файлы больше лимита GitHub или тяжёлые бинарные: `pool.csv.gz`, `rows.csv.gz`, `oof_scores.csv.gz`, `per_case_*.csv.gz`, `*.npz`, модели `*.cbm`, `paper_table_*.csv` (см. `.gitignore`).

## Лицензия

Класс `misisarticle.cls` распространяется под LPPL 1.3c (см. `LICENSE`).
