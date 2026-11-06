# paper_table_cs.csv: что в каждом столбце

Одна строка — одна модель × один бокс (`kind`: m / p — разметка пользователя, мобильная / с ПК; bad / best — атака и её хороший сосед). Модели: SAM, SAM2.1, SAM3; строк 4348; столбцов 285. Собрано 2026-10-31 19:12 из `exp_res/pool_<model>_cs`, `cb_<model>_cs`, `cb_SAM3_on_<model>_cs`.

## Как устроены данные

- **Бокс** — tight bbox маски пользователя; **GT** — маска набора. Все `*_iou` — IoU маски с GT на полном разрешении. `*_pred` — предсказанный моделью IoU (голова IoU), GT не нужен.
- **Режимы выхода:** `mm0` — multimask=False, как модель поставляется (у SAM2.1 / SAM3 с fallback по стабильности); `mm1` — multimask=True, голова с максимальным предсказанным IoU (head-select).
- **Методы:** undef — один выход на боксе пользователя; hsel — head-select на нём же; grad — 30 шагов подъёма предсказанного IoU по координатам бокса (Adam, lr 1); BoN — 16 боксов с шумом размера и центра, берётся максимум предсказанного IoU; steering — вектор (разность средних лучших и худших разметок COCO A, мобильная разметка) прибавляется к токенам узла `L2.norm3` с силой α; CatBoost — выбор одного из ~66 кандидатов пула (YetiRank, вне фолда).
- **COCO A** (`subset == COCO_A`, 25 картинок): на них считался вектор steering (там он кросс-фит по 5 фолдам, `steer_fold`). CatBoost их не видит: `in_selector_eval = False`, столбцы `cb_*` пустые. α* steering выбрана на них по среднему IoU.
- **Фолды CatBoost** (`cv_fold`): 5 фолдов по картинкам, стратификация по набору; `cb_*` у картинки — от модели, обученной на других фолдах. `cbT_*` — селектор другой модели (`cbT_source`), модель того же фолда.
- **Группы:** `group` — внутри картинки по `undef_iou` среди всех её разметок: худшие round(n/2) — bottom50, остальные — top50 (так считались все таблицы прогонов); `group_kind` — то же внутри картинки и типа разметки (как в мобильных таблицах, 12 / 13).
- Признаки без GT пригодны как входы селектора; столбцы `*_iou` и `pool_oracle_*` — только для оценки.
- **Селекторы** (`<имя>_iou`, `_kind`, `_cand_id`, `_alpha`, `_step`, `_score`, `_margin`): `cb_cs` — `exp_res/cb_SAM_cs`; `cb_us` — `exp_res/cb_SAM_mp_on_cs`; `cbT_us` — `exp_res/cb_SAM3_mp_on_SAM_cs`; `cbT_cs` — `exp_res/cb_SAM3_on_SAM_cs`. Прогон с `_on_` в имени — селектор, обученный на другой модели или другой задаче и применённый сюда (модель фолда, в котором картинка была тестовой).

## Критические сдвиги

- Каждый случай атаки — два бокса одной картинки в нескольких пикселях друг от друга: `bad` (маска сломана) и `best` (маска хорошая); `user` — номер случая в картинке, `pair` — ключ пары. Атаки свои у каждой модели (`exp_res/critical_shifts_full/<model>`), поэтому строки моделей не совпадают по боксам.
- `cs_json_iou`, `cs_pair_json_iou`, `cs_iou_drop` — IoU бокса, его пары и падение из JSON атак (тепловая карта comp_hw); `undef_iou` — то же, пересчитанное здесь.
- `pair_undef_iou` — undef второго бокса пары; `pair_gap` (на bad) — пересчитанное падение undef_best − undef_bad; `restore_<метод>` (на bad, где pair_gap ≥ 0.1) — доля падения, которую метод вернул: (IoU − undef_bad) / pair_gap. На строках best смотрите разницу `<метод>_iou − undef_iou`: насколько метод портит хорошую маску.
- Группы `group` / `group_kind` на атаках не имеют смысла (в картинке 2–10 боксов); сравнивайте по `kind`.

## Столбцы

| столбец | что это |
|---|---|
| `model` | SAM (vit_b), SAM2.1 (hiera_base_plus), SAM3 |
| `image_name / dataset / subset` | картинка; набор; набор с половиной COCO (COCO_A / COCO_B) |
| `domain` | natural (7 наборов) / medical (ACDC, BUID, MedScribble) |
| `kind / annotation / user / attempt` | тип разметки m / p (mobile / desktop), пользователь, попытка |
| `case` | ключ разметки: image_name, kind, user, attempt через «\|» (одинаков у всех моделей) |
| `half, steer_fold, cv_fold, in_selector_eval` | половина COCO; фолд steering на COCO A; фолд CatBoost; оценивалась ли разметка CatBoost |
| `group, group_kind, undef_rank_img, n_ann_img, n_ann_img_kind` | группы (см. выше); доля разметок картинки с undef_iou не выше; число разметок картинки (всего / этого типа) |
| `clean_iou` | IoU одного выхода на tight bbox GT (идеальный бокс) |
| `box_frac, log_aspect` | площадь бокса пользователя / площадь кадра; log(ширина / высота) |
| `undef_iou / _pred / _head; hsel_iou / _pred / _head` | один выход и head-select: IoU, предсказанный IoU, номер головы (0 — mask token 0, 1–3 — multimask) |
| `undef_stab, undef_fill, undef_mask_frac; hsel_stab, …` | без GT: stability логитов, маска / бокс, маска / кадр (признаки регрессора α при α = 0) |
| `undef_f_*` | признаки маски undef из пула (форма маски, компоненты, положение бокса в кадре, …) |
| `undef_x_iou_*` | IoU маски undef с маской метода (hsel, grad, BoN): насколько метод меняет маску, без GT |
| `grad_mm{0,1}_iou / _pred / _head` | grad, 30 шагов, без / с multimask |
| `grad_mm{0,1}_s{k}_iou` | IoU после k шагов подъёма (k = 0, 5, …, 30) |
| `grad_mm{0,1}_f_box_*, bon_mm{0,1}_f_box_*` | насколько метод сдвинул бокс относительно бокса пользователя |
| `bon_mm{0,1}_iou / _pred / _head` | BoN без / с multimask; `_oracle_iou` — лучший из 16 боксов по GT |
| `steer_mm{0,1}_a{α}_iou / _pred / _chg / _stab / _fill` | steering при α ∈ {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}: IoU, предсказанный IoU, изменение маски к α = 0, stability, маска / бокс; у mm1 ещё `_head` |
| `steer_mm{0,1}_astar_alpha / _astar_iou` | α*, выбранная на COCO A, и IoU при ней |
| `argmax_pred_iou` | кандидат пула с максимальным предсказанным IoU (без обучения) |
| `cb_iou, cb_kind, cb_cand_id, cb_alpha, cb_step, cb_score, cb_margin` | CatBoost этой модели вне фолда: IoU выбранного, его семейство (undef, hsel, grad_mm0, …, steer_mm1), номер в семействе, α (steering), шаг (grad), score и отрыв от второго кандидата |
| `cbT_*` | то же для селектора, перенесённого с `cbT_source` |
| `cb_mobile_trained_iou / _kind` | CatBoost, обученный только на мобильной разметке (только строки m) |
| `pool_oracle_iou, pool_oracle_kind / _cand_id / _step / _alpha` | лучший кандидат пула по GT (потолок) |
| `n_candidates` | число кандидатов в пуле разметки |

## Средние IoU (только строки, которые оценивал CatBoost)

```
 model annotation  domain  undef_iou  hsel_iou  grad_mm0_iou  grad_mm1_iou  bon_mm0_iou  bon_mm1_iou  steer_mm0_astar_iou  steer_mm1_astar_iou  argmax_pred_iou  cb_cs_iou  cb_us_iou  cbT_us_iou  cbT_cs_iou  pool_oracle_iou
   SAM     attack     all     0.0810    0.6255        0.7087        0.7260       0.7780       0.7568               0.8143               0.6880           0.7475     0.8749     0.8625      0.7961      0.8618           0.9371
   SAM     attack medical     0.0671    0.6203        0.6416        0.6189       0.6999       0.6841               0.6108               0.5389           0.6604     0.7446     0.6298      0.5680      0.7535           0.8800
   SAM     attack natural     0.0828    0.6262        0.7177        0.7402       0.7883       0.7665               0.8413               0.7078           0.7591     0.8922     0.8934      0.8264      0.8762           0.9446
   SAM      clean     all     0.9363    0.7541        0.9212        0.8498       0.9062       0.8203               0.9027               0.8175           0.8361     0.9292     0.8837      0.8428      0.9195           0.9471
   SAM      clean medical     0.9114    0.6653        0.8567        0.6740       0.8599       0.6930               0.8168               0.6310           0.6917     0.8994     0.6997      0.6006      0.8602           0.9227
   SAM      clean natural     0.9396    0.7659        0.9298        0.8732       0.9124       0.8373               0.9141               0.8423           0.8552     0.9332     0.9081      0.8750      0.9274           0.9503
SAM2.1     attack     all     0.0718    0.1932        0.3143        0.3182       0.7591       0.7576               0.8399               0.8321           0.8371     0.8985     0.8915      0.8712      0.9009           0.9428
SAM2.1     attack medical     0.0205    0.4499        0.4355        0.4084       0.5388       0.4756               0.3418               0.3577           0.3614     0.4882     0.4865      0.4522      0.5642           0.8545
SAM2.1     attack natural     0.0756    0.1739        0.3051        0.3115       0.7756       0.7788               0.8774               0.8678           0.8729     0.9293     0.9220      0.9027      0.9263           0.9494
SAM2.1      clean     all     0.9425    0.8609        0.9233        0.8851       0.9066       0.8613               0.8976               0.8766           0.9004     0.9325     0.9042      0.8865      0.9333           0.9519
SAM2.1      clean medical     0.8748    0.7349        0.8627        0.8204       0.7532       0.6212               0.5862               0.5093           0.5728     0.7606     0.5430      0.5336      0.7632           0.8967
SAM2.1      clean natural     0.9475    0.8703        0.9279        0.8900       0.9181       0.8794               0.9210               0.9043           0.9251     0.9454     0.9314      0.9131      0.9461           0.9561
  SAM3     attack     all     0.1231    0.2292        0.4092        0.4204       0.7703       0.7693               0.8189               0.8127           0.8015     0.8733     0.8533         NaN         NaN           0.9315
  SAM3     attack medical     0.1362    0.5726        0.5435        0.6024       0.7962       0.7980               0.7111               0.7447           0.8077     0.8085     0.7905         NaN         NaN           0.8812
  SAM3     attack natural     0.1215    0.1889        0.3935        0.3990       0.7673       0.7659               0.8316               0.8207           0.8008     0.8809     0.8606         NaN         NaN           0.9374
  SAM3      clean     all     0.9355    0.9152        0.9235        0.9228       0.8970       0.8974               0.8980               0.8979           0.8886     0.9299     0.9129         NaN         NaN           0.9477
  SAM3      clean medical     0.8885    0.8873        0.8459        0.8699       0.8439       0.8762               0.8114               0.8278           0.8507     0.8574     0.8481         NaN         NaN           0.9109
  SAM3      clean natural     0.9410    0.9185        0.9326        0.9291       0.9032       0.8999               0.9081               0.9061           0.8930     0.9384     0.9205         NaN         NaN           0.9520
```

## Проверки

```
{
 "SAM": {
  "pool_vs_per_box_oracle_max_abs": 4.991111756114108e-07,
  "pool_boxes_without_undef_row": 0,
  "selectors": {
   "cb_cs": {
    "dir": "exp_res/cb_SAM_cs",
    "boxes": 1262,
    "undef_vs_pool_max_abs": 0.0
   },
   "cb_us": {
    "dir": "exp_res/cb_SAM_mp_on_cs",
    "boxes": 1262,
    "undef_vs_pool_max_abs": 0.0
   },
   "cbT_us": {
    "dir": "exp_res/cb_SAM3_mp_on_SAM_cs",
    "boxes": 1262,
    "undef_vs_pool_max_abs": 0.0
   },
   "cbT_cs": {
    "dir": "exp_res/cb_SAM3_on_SAM_cs",
    "boxes": 1262,
    "undef_vs_pool_max_abs": 0.0
   }
  },
  "alpha_star_from": "exp_res/cb_SAM_mp",
  "boxes": 1454,
  "by_kind": {
   "bad": 727,
   "best": 727
  },
  "in_selector_eval": 1262
 },
 "SAM2.1": {
  "pool_vs_per_box_oracle_max_abs": 4.991226196793264e-07,
  "pool_boxes_without_undef_row": 0,
  "selectors": {
   "cb_cs": {
    "dir": "exp_res/cb_SAM2.1_cs",
    "boxes": 1200,
    "undef_vs_pool_max_abs": 0.0
   },
   "cb_us": {
    "dir": "exp_res/cb_SAM2.1_mp_on_cs",
    "boxes": 1200,
    "undef_vs_pool_max_abs": 0.0
   },
   "cbT_us": {
    "dir": "exp_res/cb_SAM3_mp_on_SAM2.1_cs",
    "boxes": 1200,
    "undef_vs_pool_max_abs": 0.0
   },
   "cbT_cs": {
    "dir": "exp_res/cb_SAM3_on_SAM2.1_cs",
    "boxes": 1200,
    "undef_vs_pool_max_abs": 0.0
   }
  },
  "alpha_star_from": "exp_res/cb_SAM2.1_mp",
  "boxes": 1400,
  "by_kind": {
   "bad": 700,
   "best": 700
  },
  "in_selector_eval": 1200
 },
 "SAM3": {
  "pool_vs_per_box_oracle_max_abs": 4.99759673977529e-07,
  "pool_boxes_without_undef_row": 0,
  "selectors": {
   "cb_cs": {
    "dir": "exp_res/cb_SAM3_cs",
    "boxes": 1294,
    "undef_vs_pool_max_abs": 0.0
   },
   "cb_us": {
    "dir": "exp_res/cb_SAM3_mp_on_cs",
    "boxes": 1294,
    "undef_vs_pool_max_abs": 0.0
   }
  },
  "alpha_star_from": "exp_res/cb_SAM3_mp",
  "boxes": 1494,
  "by_kind": {
   "bad": 747,
   "best": 747
  },
  "in_selector_eval": 1294
 }
}
```
