# 明治 multiview-v6 の公開後品質監査

[#2882](https://github.com/Motoki0705/tennis-lab/issues/2882) の公開版を固定済み multiview-v5 と照合する。
両版を読み取り専用で開き、監査の JSON と比較動画は指定した出力ディレクトリに保存する。
公開版の集計と考察は [監査の run ノード](../../nodes/tennis_scene/000181-run-i3113-meiji-v6-quality-audit.md) を参照。

## 実行

リポジトリのルートで `V5` と `V6` に各版のルート、`V6_SHA` に公開時に記録した
`manifest.json` の SHA-256 を指定する。`V5_TRACKING` は v5 が参照する旧追跡 store のルート、
`CONFIRMED_2D` は [#2749 の `ground_truth/`](../run-i2749-multiview-tracking-ablation/README.md)、
`AUTO` は同じ manifest に対する `publish_auto_sidecars` の `match_default/` を指す。
監査は CPU で実行する。

```bash
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES=''
.venv/bin/python -B knowledge/runs/run-i3113-meiji-v6-quality-audit/audit.py \
  --v5-manifest "$V5/manifest.json" --manifest "$V6/manifest.json" \
  --v5-tracking "$V5_TRACKING" --confirmed-2d "$CONFIRMED_2D" --auto-sidecars "$AUTO" \
  --manifest-sha256 "$V6_SHA" --output outputs/meiji-v6-quality-audit
```

## 集計と読み戻し

- `quality-audit.json` に全体、train・val・test、クリップごとの集計を記録する。4人実測率は
  [#2749 の `occupancy`](../run-i2749-multiview-tracking-ablation/benchmark.py) で、選択トラックの
  `observed` が同時に4人分そろったフレームを数える。分母は全元フレームと、独立2D確認で
  4人がそろったフレームの2通り。2D確認を行った33クリップの注釈をハッシュで照合し、確認のない
  クリップは後者の分母が0、率は `null` になる。
- 4人配置済みメッシュ率は4行すべての `player_smpl_valid` が真のフレーム数を元動画のフレーム数で割る。
  選手別の有効フレーム数はローカルトラック ID 別と GT ID 別に記録する。欠落率は各ローカルトラックで
  同じ mask が偽のフレームを数える。欠落区間はクリップ端の区間も含め、長さごとの件数を元フレーム単位で記録する。
- 身体反転の代理指標には、連続する元フレームのうち有効なペアを使う。両フレームで root・メッシュ・向きが
  有効で、復号した身体の正面の水平成分のノルムが0.10以上のとき、正面角の最短角距離が120度を超えた
  ペア数を分母のペア数で割る。独立した身体向きのラベルはないため、姿勢の正誤はこの値から判定できない。
- 位置差はコート座標の root の3D距離（m）、向きの差は身体正面の最短角距離（度）。両版で同じフレーム・
  同じ GT ID を持つ行が一意に決まり、対応する位置または復号した向きが両方で有効なサンプルを使う。
  混合トラックでは GT の区間を適用する。各分布に件数・平均・中央値・95パーセンタイル・最大値を記録する。
- 身体配置の残差は `body_placement` の保存済み `mesh_reprojection_px` を使う。root が有効な行の
  胴体の最大再投影誤差（px）を集計し、非有限値を表す記録上の番兵値は別に数える。
- ボール NPY、イベント列、イベントのラベル・フレーム・`source_event_id`、split を v5 と照合する。
  ボール軌道と mask のバイト一致を確認し、外れ値と連続性は「v5 と同一」と記録する。
- 公開物の追跡、標準 GT リンクと Auto の追跡出典・全設定を照合する。[#3139 の評価](../../../src/tennis_scene/player_identity/tracking_evaluation.py)
  で確定 GT に対する自動連結の正解率・カバー率、異なるクリップ間の組の適合率・再現率・F1 を計算し、
  [#2746 の比較](../run-i2746-cross-clip-player-id-ablation/README.md) を添える。
  混合・保留の行は GT と Auto の状態と区間を `clip_062` などのクリップごとに記録する。
- 全69本を `MeijiBenchmark`、`load_scene_result`、`Annotations.from_scene`、
  `load_player_identity_sidecars`、`HitterScene` の標準入口で読み戻す。

## 比較動画

`comparison/` に `clip_062`、`clip_013`、`clip_014` と、位置差の95パーセンタイルが最大のクリップを出力する。
最大のクリップが重複した場合は1本にまとめる。同値なら ID 順で選ぶ。
既存の [3D人物比較の描画処理](../../../src/tennis_scene/README.md#3d人物比較ページ) と
[`open_placement_clip`](https://github.com/Motoki0705/tennis-lab/blob/455ef5c0850ff2efe90a12d3ea98b304d4d88892/src/tennis_scene/evaluation/body_placement/README.md) を使う。
左が v5、右が v6 で、同じ元フレームの4視点に実測関節と配置の root を投影し、コート上面図を添える。
矢印は yaw と補償回転から復号した、配置済みの身体の正面を表す。反転の集計と同じ有効条件を使う。
色はフレームごとの GT ID、`mix` は混合トラック、`?` は帰属保留を表す。
既定は元動画の3フレームおきで、出力 FPS も1/3にする。動画の SHA-256 は集計 JSON に記録する。
