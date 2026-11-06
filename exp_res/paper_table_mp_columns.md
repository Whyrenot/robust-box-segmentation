# paper_table_mp.csv: что в каждом столбце

Одна строка — одна модель × одна пользовательская разметка. Модели: SAM, SAM2.1, SAM3; строк 74997; столбцов 249. Разметки: m — мобильная, p — с ПК (`annotation`). Собрано 2026-10-29 22:35 из `exp_res/pool_<model>_mp`, `cb_<model>_mp`, `cb_SAM3_on_<model>_mp`.

## Как устроены данные

- **Бокс** — tight bbox маски пользователя; **GT** — маска набора. Все `*_iou` — IoU маски с GT на полном разрешении. `*_pred` — предсказанный моделью IoU (голова IoU), GT не нужен.
- **Режимы выхода:** `mm0` — multimask=False, как модель поставляется (у SAM2.1 / SAM3 с fallback по стабильности); `mm1` — multimask=True, голова с максимальным предсказанным IoU (head-select).
- **Методы:** undef — один выход на боксе пользователя; hsel — head-select на нём же; grad — 30 шагов подъёма предсказанного IoU по координатам бокса (Adam, lr 1); BoN — 16 боксов с шумом размера и центра, берётся максимум предсказанного IoU; steering — вектор (разность средних лучших и худших разметок COCO A, мобильная разметка) прибавляется к токенам узла `L2.norm3` с силой α; CatBoost — выбор одного из ~66 кандидатов пула (YetiRank, вне фолда).
- **COCO A** (`subset == COCO_A`, 25 картинок): на них считался вектор steering (там он кросс-фит по 5 фолдам, `steer_fold`). CatBoost их не видит: `in_selector_eval = False`, столбцы `cb_*` пустые. α* steering выбрана на них по среднему IoU.
- **Фолды CatBoost** (`cv_fold`): 5 фолдов по картинкам, стратификация по набору; `cb_*` у картинки — от модели, обученной на других фолдах. `cbT_*` — селектор другой модели (`cbT_source`), модель того же фолда.
- **Группы:** `group` — внутри картинки по `undef_iou` среди всех её разметок: худшие round(n/2) — bottom50, остальные — top50 (так считались все таблицы прогонов); `group_kind` — то же внутри картинки и типа разметки (как в мобильных таблицах, 12 / 13).
- Признаки без GT пригодны как входы селектора; столбцы `*_iou` и `pool_oracle_*` — только для оценки.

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
 model annotation  domain  undef_iou  hsel_iou  grad_mm0_iou  grad_mm1_iou  bon_mm0_iou  bon_mm1_iou  steer_mm0_astar_iou  steer_mm1_astar_iou  argmax_pred_iou  cb_iou  cbT_iou  cb_mobile_trained_iou  pool_oracle_iou
   SAM    desktop     all     0.7411    0.7673        0.7506        0.7674       0.7515       0.7692               0.7626               0.7758           0.7547  0.7932   0.7758                    NaN           0.8342
   SAM    desktop medical     0.6446    0.6500        0.6467        0.6459       0.6488       0.6478               0.6420               0.6517           0.6327  0.6792   0.6469                    NaN           0.7302
   SAM    desktop natural     0.7856    0.8215        0.7985        0.8235       0.7989       0.8253               0.8182               0.8331           0.8110  0.8458   0.8353                    NaN           0.8822
   SAM     mobile     all     0.7258    0.7568        0.7409        0.7609       0.7434       0.7625               0.7553               0.7681           0.7483  0.7875   0.7702                 0.7880           0.8353
   SAM     mobile medical     0.6304    0.6335        0.6342        0.6325       0.6366       0.6341               0.6319               0.6361           0.6169  0.6695   0.6320                 0.6672           0.7254
   SAM     mobile natural     0.7698    0.8137        0.7901        0.8202       0.7927       0.8217               0.8122               0.8290           0.8089  0.8419   0.8339                 0.8438           0.8860
SAM2.1    desktop     all     0.7712    0.7641        0.7720        0.7667       0.7755       0.7713               0.7838               0.7722           0.7617  0.7998   0.7814                    NaN           0.8400
SAM2.1    desktop medical     0.6447    0.6249        0.6478        0.6332       0.6520       0.6398               0.6455               0.6146           0.6012  0.6718   0.6265                    NaN           0.7222
SAM2.1    desktop natural     0.8296    0.8283        0.8293        0.8284       0.8325       0.8320               0.8477               0.8450           0.8357  0.8589   0.8529                    NaN           0.8943
SAM2.1     mobile     all     0.7553    0.7460        0.7604        0.7555       0.7686       0.7629               0.7742               0.7603           0.7553  0.7944   0.7724                 0.7942           0.8391
SAM2.1     mobile medical     0.6290    0.6065        0.6370        0.6208       0.6393       0.6244               0.6294               0.5939           0.5847  0.6593   0.6056                 0.6585           0.7128
SAM2.1     mobile natural     0.8135    0.8104        0.8174        0.8176       0.8282       0.8268               0.8410               0.8371           0.8340  0.8567   0.8494                 0.8569           0.8974
  SAM3    desktop     all     0.7720    0.7751        0.7779        0.7841       0.7823       0.7832               0.7895               0.7882           0.7760  0.8030      NaN                    NaN           0.8391
  SAM3    desktop medical     0.6502    0.6673        0.6534        0.6768       0.6660       0.6758               0.6860               0.6916           0.6514  0.7038      NaN                    NaN           0.7501
  SAM3    desktop natural     0.8282    0.8249        0.8354        0.8337       0.8359       0.8327               0.8373               0.8328           0.8336  0.8488      NaN                    NaN           0.8802
  SAM3     mobile     all     0.7597    0.7615        0.7692        0.7745       0.7747       0.7753               0.7780               0.7782           0.7677  0.7953      NaN                 0.7956           0.8376
  SAM3     mobile medical     0.6429    0.6535        0.6476        0.6671       0.6600       0.6658               0.6704               0.6753           0.6354  0.6869      NaN                 0.6865           0.7417
  SAM3     mobile natural     0.8136    0.8114        0.8253        0.8241       0.8276       0.8258               0.8276               0.8256           0.8287  0.8453      NaN                 0.8460           0.8819
```

## Проверки

```
{
 "SAM": {
  "pool_vs_per_box_oracle_max_abs": 4.999809264383259e-07,
  "pool_boxes_without_undef_row": 0,
  "cb_vs_pool_undef_max_abs": 0.0,
  "mobile_rows_vs_mobile_pool": {
   "mobile_boxes": 12500,
   "found_here": 12500,
   "diff": {
    "undef_iou": {
     "max_abs": 0.001042000000000043,
     "share_over_1e-3": 8e-05
    },
    "hsel_iou": {
     "max_abs": 0.0008759999999999879,
     "share_over_1e-3": 0.0
    },
    "grad_mm0_iou": {
     "max_abs": 0.940371,
     "share_over_1e-3": 0.01512
    },
    "grad_mm1_iou": {
     "max_abs": 0.17008199999999996,
     "share_over_1e-3": 0.01256
    },
    "bon_mm0_iou": {
     "max_abs": 0.0004230000000000622,
     "share_over_1e-3": 0.0
    },
    "bon_mm1_iou": {
     "max_abs": 0.0002989999999999382,
     "share_over_1e-3": 0.0
    },
    "steer_mm0_a1_iou": {
     "max_abs": 0.0008320000000000549,
     "share_over_1e-3": 0.0
    },
    "steer_mm0_a4_iou": {
     "max_abs": 0.0012759999999999438,
     "share_over_1e-3": 0.00024
    },
    "steer_mm0_a12_iou": {
     "max_abs": 0.0010170000000000456,
     "share_over_1e-3": 8e-05
    },
    "steer_mm0_a32_iou": {
     "max_abs": 0.00334599999999996,
     "share_over_1e-3": 8e-05
    },
    "steer_mm1_a1_iou": {
     "max_abs": 0.0005070000000000352,
     "share_over_1e-3": 0.0
    },
    "steer_mm1_a4_iou": {
     "max_abs": 0.00512900000000005,
     "share_over_1e-3": 0.00016
    },
    "steer_mm1_a12_iou": {
     "max_abs": 0.0006209999999999827,
     "share_over_1e-3": 0.0
    },
    "steer_mm1_a32_iou": {
     "max_abs": 0.2434679999999999,
     "share_over_1e-3": 8e-05
    }
   }
  },
  "boxes": 24999,
  "by_kind": {
   "m": 12500,
   "p": 12499
  },
  "in_selector_eval": 23749
 },
 "SAM2.1": {
  "pool_vs_per_box_oracle_max_abs": 4.999999999588667e-07,
  "pool_boxes_without_undef_row": 0,
  "cb_vs_pool_undef_max_abs": 0.0,
  "mobile_rows_vs_mobile_pool": {
   "mobile_boxes": 12500,
   "found_here": 12500,
   "diff": {
    "undef_iou": {
     "max_abs": 0.0002590000000000092,
     "share_over_1e-3": 0.0
    },
    "hsel_iou": {
     "max_abs": 0.00020200000000003548,
     "share_over_1e-3": 0.0
    },
    "grad_mm0_iou": {
     "max_abs": 0.24852000000000007,
     "share_over_1e-3": 0.00088
    },
    "grad_mm1_iou": {
     "max_abs": 0.0019569999999999865,
     "share_over_1e-3": 0.00024
    },
    "bon_mm0_iou": {
     "max_abs": 0.000134000000000023,
     "share_over_1e-3": 0.0
    },
    "bon_mm1_iou": {
     "max_abs": 0.000136000000000025,
     "share_over_1e-3": 0.0
    },
    "steer_mm0_a1_iou": {
     "max_abs": 0.0003689999999999527,
     "share_over_1e-3": 0.0
    },
    "steer_mm0_a4_iou": {
     "max_abs": 0.00037599999999998746,
     "share_over_1e-3": 0.0
    },
    "steer_mm0_a12_iou": {
     "max_abs": 0.0683490000000001,
     "share_over_1e-3": 0.00016
    },
    "steer_mm0_a32_iou": {
     "max_abs": 0.0011479999999999962,
     "share_over_1e-3": 8e-05
    },
    "steer_mm1_a1_iou": {
     "max_abs": 0.0006329999999999947,
     "share_over_1e-3": 0.0
    },
    "steer_mm1_a4_iou": {
     "max_abs": 0.00037599999999998746,
     "share_over_1e-3": 0.0
    },
    "steer_mm1_a12_iou": {
     "max_abs": 0.00021000000000004349,
     "share_over_1e-3": 0.0
    },
    "steer_mm1_a32_iou": {
     "max_abs": 0.0011479999999999962,
     "share_over_1e-3": 8e-05
    }
   }
  },
  "boxes": 24999,
  "by_kind": {
   "m": 12500,
   "p": 12499
  },
  "in_selector_eval": 23749
 },
 "SAM3": {
  "pool_vs_per_box_oracle_max_abs": 4.999999999588667e-07,
  "pool_boxes_without_undef_row": 0,
  "cb_vs_pool_undef_max_abs": 0.0,
  "mobile_rows_vs_mobile_pool": {
   "mobile_boxes": 12500,
   "found_here": 12500,
   "diff": {
    "undef_iou": {
     "max_abs": 0.610615,
     "share_over_1e-3": 0.15552
    },
    "hsel_iou": {
     "max_abs": 0.6582,
     "share_over_1e-3": 0.15744
    },
    "grad_mm0_iou": {
     "max_abs": 0.811795,
     "share_over_1e-3": 0.2304
    },
    "grad_mm1_iou": {
     "max_abs": 0.811795,
     "share_over_1e-3": 0.23296
    },
    "bon_mm0_iou": {
     "max_abs": 0.17777599999999993,
     "share_over_1e-3": 0.00576
    },
    "bon_mm1_iou": {
     "max_abs": 0.08474400000000004,
     "share_over_1e-3": 0.00552
    },
    "steer_mm0_a1_iou": {
     "max_abs": 0.737398,
     "share_over_1e-3": 0.15128
    },
    "steer_mm0_a4_iou": {
     "max_abs": 0.6384070000000001,
     "share_over_1e-3": 0.13704
    },
    "steer_mm0_a12_iou": {
     "max_abs": 0.774927,
     "share_over_1e-3": 0.12728
    },
    "steer_mm0_a32_iou": {
     "max_abs": 0.957496,
     "share_over_1e-3": 0.31048
    },
    "steer_mm1_a1_iou": {
     "max_abs": 0.218109,
     "share_over_1e-3": 0.15096
    },
    "steer_mm1_a4_iou": {
     "max_abs": 0.6384070000000001,
     "share_over_1e-3": 0.12768
    },
    "steer_mm1_a12_iou": {
     "max_abs": 0.774927,
     "share_over_1e-3": 0.12048
    },
    "steer_mm1_a32_iou": {
     "max_abs": 0.957496,
     "share_over_1e-3": 0.31016
    }
   }
  },
  "boxes": 24999,
  "by_kind": {
   "m": 12500,
   "p": 12499
  },
  "in_selector_eval": 23749
 }
}
```
