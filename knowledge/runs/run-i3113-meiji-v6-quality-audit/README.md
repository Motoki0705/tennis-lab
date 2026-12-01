# 明治 multiview-v6 の公開後品質監査

[#2882](https://github.com/Motoki0705/tennis-lab/issues/2882) の公開版を固定済み multiview-v5 と照合する。
両版を読み取り専用で開き、監査の JSON と比較動画は指定した出力ディレクトリに保存する。

## 実行

リポジトリのルートで `V5` と `V6` に各版のルート、`V6_SHA` に公開時に記録した
`manifest.json` の SHA-256 を指定する。監査は CPU で実行する。

```bash
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES=''
.venv/bin/python -B knowledge/runs/run-i3113-meiji-v6-quality-audit/audit.py \
  --v5-manifest "$V5/manifest.json" --manifest "$V6/manifest.json" \
  --manifest-sha256 "$V6_SHA" --output outputs/meiji-v6-quality-audit
```

## 集計と読み戻し

- `quality-audit.json` に全体、train・val・test、クリップごとの集計を記録する。4人配置率は4行すべての
  `player_smpl_valid` が真のフレーム数を元動画のフレーム数で割る。選手別の有効フレーム数は各クリップで
  ローカルトラック ID 別と GT ID 別、split と全体で GT ID 別に集計する。
- 位置差はコート座標の root の3D距離（m）、向きの差は yaw の最短角距離（度）。両版で同じフレーム・
  同じ GT ID を持つ行が一意に決まり、対応する位置または向きの mask が両方で有効なサンプルを使う。
  混合トラックでは GT の区間を適用する。各分布に件数・平均・中央値・95パーセンタイル・最大値を記録する。
- 身体配置の残差は `body_placement` の保存済み `mesh_reprojection_px` を使う。root が有効な行の
  胴体の最大再投影誤差（px）を集計し、非有限値を表す記録上の番兵値は別に数える。
- ボール NPY、イベント列、イベントのラベル・フレーム・`source_event_id`、split が v5 と一致することを
  確かめる。公開物の T2 追跡と標準 GT リンクを、同梱したレビュー済み GT の SHA-256 と照合する。
- 全69本を `MeijiBenchmark`、`load_scene_result`、`Annotations.from_scene`、
  `load_player_identity_sidecars`、`HitterScene` の標準入口で読み戻す。

## 比較動画

`comparison/` に `clip_062`、`clip_013`、`clip_014` と、位置差の95パーセンタイルが最大のクリップを出力する。
最大のクリップが重複した場合は1本にまとめる。同値なら ID 順で選ぶ。
既存の [3D人物比較の描画処理](../../../src/tennis_scene/README.md#3d人物比較ページ) と
[`open_placement_clip`](../../../src/tennis_scene/evaluation/body_placement/README.md) を使う。
左が v5、右が v6 で、同じ元フレームの4視点に実測関節と配置の root・向きを投影し、コート上面図を添える。
色はフレームごとの GT ID、`mix` は混合トラック、`?` は帰属保留を表す。
既定は元動画の3フレームおきで、出力 FPS も1/3にする。動画の SHA-256 は集計 JSON に記録する。
