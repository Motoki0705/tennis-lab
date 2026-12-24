# ボールデータの入口

Web・TrackNet・Meiji と外部ラケットスポーツ4件の保存形式、座標系、読込、完全性検査は [datasets](datasets/README.md) を参照してください。
出自ごとに root を持ち、現物は dataset digest で識別します。

- [Web への公開](../generate_dataset/publishing/README.md) は注釈 campaign の採用結果や登録済み動画の完成注釈を同じ dataset に反映します。
- [配布](distribution/README.md) はファイルと split を選択して別の場所に展開します。
- [レビュー](../visualization/README.md) は保存画像座標、[統計](../dataset_statistics/README.md) は元画像座標と実時刻を使います。

## 学習・評価の選択

両経路とも [選択設定](selection.py) で `datasets` を宣言順に開き、各 dataset の clip 順と split を維持します。
`name` は `tracknet`、`meiji`、`web`、`tta`、`tthq`、`ball_yolo`、`latte_mv` から重複なく選び、`root` は data root からの相対パスにします。
LATTE-MV の位置は自動推定の擬似ラベルなので、`latte_mv` を選ぶには `pseudo_labels: positive`（観測点として教師に使う）の明示が必須です。
LATTE-MV にはほかに教師がないため、選択肢は `positive` だけです。擬似ラベルを使わないときは `latte_mv` を `datasets` に入れません。
指定は全 split に適用し、他の出自では指定を拒否します。
Meiji の `recording_kinds` は `[3cam]`、`[4cam]`、`[3cam, 4cam]` から選べます。省略時は両方です。
任意の `recording_ids`、`clip_ids` は収録 ID・完全な clip ID のリストです。指定した ID が揃わないときは停止します。
`clip_ids` を指定すると、ほかの clip の共有情報（`clip.json`・`events.json`）・注釈・画像は読みません。
Meiji で一部のカメラだけを指定した場合は、時刻の照合のために同じ場面の残りのカメラの注釈も読みます。
`clip_limit` は選択後の先頭からの件数で、`clip_ids` と併用できません。

[ConvNeXt の設定](../configs/data/rgb_sequence.yaml) は TrackNet、Meiji 3cam、Web の先頭 1,034 件の順で計 1,300 件です。
Web の `clip_limit` を null にすると全 1,800 件になります。長系列の既定例は [temporal_data.yaml](../configs/temporal_data.yaml) です。
Web の集計名には `chat_annotation` を使い、従来の端数配分と抽選順を維持します。
ConvNeXt で全 Web と Meiji 4cam を 2 対 1 にする例を示します。

```bash
.venv/bin/python -m src.tasks.ball_detection.scripts.train --stage convnext_heatmap \
  paths.data_root=/absolute/data \
  'data.datasets=[{name:web,root:ball_detection/web},{name:meiji,root:ball_detection/meiji,recording_kinds:[4cam]}]' \
  'data.train_sampling.source_weights={web:2,meiji:1}' data.teacher=observed_only
```

`source_weights` は選択した全 dataset の正の重みを指定します。ConvNeXt は `train_sampling` の窓数を最大剰余法で配分し、
重みが null なら等比、`train_sampling` 自体が null なら全候補窓をシャッフルします。
長系列は [共通 pack と評価窓](windows/README.md) を使います。混合比はいずれも train だけに作用します。
val/test の clip を抽選で増減させることはありません。

## 教師と評価参照

[教師判定](teacher.py) は frame ごとに点列、位置の有効性、heatmap の正例・負例・対象外、各損失の重み（有効 1、対象外 0）、
単一観測点の評価参照を返します。`teacher` の既定は `observed_only` です。train に限り `observed_and_interpolated`
で補間を、`located` でさらに遮蔽推定・推定・候補支持を採用できます。未解決、未レビュー、4cam の画素中心範囲外と
画面外申告付き推定は対象外です。

### 画像端の位置教師

[保存座標と元画素](datasets/README.md#保存座標と元画素) の対応は、[選択設定](selection.py) の
`SelectedClip.endpoints` で決まります。Meiji 4cam と外部4件は各軸の両端の画素中心を対応させます。
ConvNeXt の保存画像から入力画像への写し方は、全ての出自で両端の画素中心の対応です。

以下は、元画素との対応に幅比を使う Web・TrackNet・Meiji 3cam の規則です。画像内の採用点が最終画素中心を超えたときは、
超えた軸だけを最終中心へ寄せます。点の採否と損失の重みは変わりません。

- [ConvNeXt](dataset.py) は保存画像から入力画像へ x に `(入力幅 − 1) / (保存幅 − 1)`、y に `(入力高さ − 1) / (保存高さ − 1)` を掛けて写します。
  [heatmap の中心](coordinates.py) は入力画像の最終画素中心までに収め、x は `入力幅 − 1`、y は `入力高さ − 1` で割ります。
  例えば幅 1280 の x = 1279 は幅 512 で 511、正規化後は 1 です。x = 1279.5 は 511.2 となり、中心は 511 に収めます。
  [左右反転](augmentation/spatial.py) のときは反転前に右端を最終中心に寄せ、列 0 に写します。
  拡張なしの `coords` と単一観測点の評価参照には、端へ寄せる前の保存座標を使います。
- [長系列](windows/plan.py) は保存座標を幅比で元画素に戻し、x は `W−1`、y は `H−1` で割ります（元画像は W×H）。
  [窓の読込](windows/dataset.py) で画像内の点のうち 1 を超えた成分を 1 に収めます。
  評価では正規化座標の差にそれぞれ `W−1`、`H−1` を掛けて元画素の差を求めます。

### 教師の採否

Web の `presence="unknown"` と、`blocking=true` の注記が1件でもある frame は、
[レビュー・統計と共通の判定](datasets/observations.py)で下表の判定前に除外します。
ConvNeXt・長系列とも全方針・全 split で `masked` となり、位置と heatmap の重みは0、評価参照はありません。
presence が未記録の行には「不明」の判定を適用しません。

| 条件 | ConvNeXt | 長系列 |
|---|---|---|
| 位置のある採用点 | 複数の peak を合成。除外点種を 1 つでも含む frame は対象外 | 注釈対象内の単一球のみ |
| Web の確認済み空行 | 注記付き・参考区間も負例 | 注釈対象内で注記を trim して空の場合のみ負例 |
| TrackNet の不可視による空行 | 負例 | 負例 |
| 明示した画面外 | peak を加えず、ほかに採用点がなければ負例 | 注釈対象内の単一球のみ負例 |
| Meiji・外部4件で球の記録がない frame | 対象外（確認済みの空行がない） | 対象外 |
| Ball-YOLO の複数 box | 対象外（どれが打球中の球か分からない） | 対象外 |

ConvNeXt の train/test は教師のある窓だけを使います。val は教師の有無によらず実画像で末尾を補い、
窓より短い clip や stride による隙間を拒否します。候補 recall の参照は単一 observed だけです。
実験記録と再開条件は[学習手順](../training/README.md)を参照してください。
