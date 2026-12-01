# 明治4カメラの T2 選手同一性

固定の明治4カメラ 69 クリップを対象に、T2 の選択済みトラックへ独立4視点 GT を移し、
保存済みの CLIP-ReID 特徴で `match_default` を実行します。SceneResult v5 の行と配列の契約は
[シーンの仕様](../README.md#sceneresult-v5)を参照してください。

## 入力と再現

`V4` と `V5` に凍結ベンチマーク、`CANDIDATES` に i2444 候補のルート、
`OBSERVATIONS` に i2363 の `dataset/videos`、`OLD_TRACKING` に i2445 の旧追跡のルートを
指定します。候補と追跡のルートには `video_000/clip_NNN/scene.json` が入ります。
`TRACKING`、`ANNOTATION`、`AUTO`、`COMPARISON` は作業用の出力ディレクトリです。
固定入力の SHA-256 と記述子、候補と観測の来歴、旧追跡と両版の P 軸を照合します。

```bash
export CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

.venv/bin/python -m src.tennis_scene.scripts.build_meiji_tracking_identity track \
  --v5 "$V5" --observations "$OBSERVATIONS" --candidates "$CANDIDATES" --output "$TRACKING"
.venv/bin/python -m src.tennis_scene.scripts.build_meiji_tracking_identity annotate \
  --v4 "$V4" --v5 "$V5" --observations "$OBSERVATIONS" --old-tracking "$OLD_TRACKING" \
  --tracking "$TRACKING" --output "$ANNOTATION" \
  --visual-review src/tennis_scene/player_identity/meiji_t2_visual_review.json
.venv/bin/python -m src.tennis_scene.scripts.build_meiji_tracking_identity link --staging \
  --v5 "$V5" --observations "$OBSERVATIONS" --tracking "$TRACKING" --output "$AUTO"
.venv/bin/python -m src.tennis_scene.scripts.build_meiji_tracking_identity compare \
  --annotation "$ANNOTATION/gt_cross_clip.json" --auto "$AUTO" --output "$COMPARISON"
```

`track` は現行既定の `TrackingConfig(players_per_side=2)` で元フレームの追跡を CPU で再生成します。
`tracking_manifest.json` の `clips` はクリップごとの `ArtifactRef` です。
`tracking_sha256` は版、v5 manifest の SHA-256 と全クリップの参照を含む文書の
[`document_digest`](../pipeline/provenance/artifacts.py) です。

`annotate` は [#2746 の GT](../../../knowledge/runs/run-i2746-cross-clip-player-id-ablation/gt_cross_clip.json)
を固定 SHA-256 で開きます。同一フレーム・カメラの元検出行を照合し、選択された全視点の
支持が同じ ID にそろう実測フレームへ継承します。clip_062 の旧混合行では、フレームを含む
半開区間の ID を使います。新しい観測、根拠の競合、欠測はフレームごとに監査記録へ残します。
`--visual-review` には、同じ `tracking_sha256` に対して独立に確認した区間を渡します。
同じ時刻の元映像4視点で服装と動き、区間の前後、接近時の元検出を確認して ID を記録し、
競合する視点がある区間は `null` を記録できます。省略したときは元検出行だけの監査を出力します。

`accepted` は実測全フレームに同一の ID が付き、同じクリップの他行にその ID が現れない行です。
補間と未観測のフレームは監査で `tracking_gap` または `outside_track` になります。
`mixed_track` は複数の ID の根拠を持ち、確認済みの半開区間だけを `frame_intervals` に保存します。
同時刻に同じ ID を支持する複数行はそのフレームの帰属を保留します。
同じ ID が異なる時刻に複数行に現れる場合も監査し、単一 ID だけを持つ行は `unresolved` にします。

## ビルダーとの契約

`gt_cross_clip.json` の `schema_version=2` は以下のフィールドを持ちます。

| フィールド | 意味 |
| --- | --- |
| `benchmark_version`、`base_manifest_sha256` | `multiview-v6` と固定入力の v5 manifest |
| `source`、`method`、`reid_model_independence` | `annotation`、元検出行と独立4視点 GT の対応、`true` |
| `identity_scope`、`registry_version`、`registry_ids` | 動画スコープと注釈の順序付き ID |
| `tracking_sha256`、`annotation_sha256`、`audit_sha256` | T2 追跡一式の digest、元 GT ファイルの SHA-256、監査文書の `document_digest` |
| `clips[clip_NNN]` | `clip_id`、`num_frames`、そのクリップの追跡記述子の `tracking_sha256`、P 軸順の `per_player` |

`gt_tracking_audit.json` の `clips[video_000/clip_NNN].tracks` は各選択済みトラックの全フレームを
連続区間として記録します。`frame_evidence` は ID、元検出行を共有した旧トラックとカメラ、
根拠と理由、適用した目視記録を持ちます。`summary` には保留の実測フレーム・区間数、
理由つき行一覧と v5 からの件数差が入ります。

Python からは [`meiji_tracking_inputs`](meiji_tracking_inputs.py) の `load_meiji_tracking_clips` と
`read_tracking_manifest` で入力を用意します。ビルダーが持つクリップ ID から `ArtifactRef` への辞書も
`build_tracking_annotations` と `build_tracking_auto_links` にそのまま渡せます。
両 API は追跡ルートと参照を照合し、`write(directory)` は文書を書いて正確なファイル SHA-256 を返します。
自動連結の `write` には `base_manifest_sha256` を指定します。出力は
`identity_registry.json`、`player_identity_links.json`、`identity_gallery.json` と、
各カメラの検出・pose・外観特徴を記録する `auto_link_inputs.json` です。
`--staging` はローカル照合用の追跡 digest を使います。完成した公開版に関連付ける場合は
`--base-manifest-sha256` にその版の manifest の SHA-256 を渡します。
P 軸の対応・特徴集約は [CPU の記述子アダプター](frozen_release.py)を使います。

照合は全 69 クリップの status と、確定 GT のある行に対するリンク精度を返します。
匿名 ID の対応は動画スコープで一度決め、ペア適合率・再現率・F1 は確定 GT のある別クリップ間の
ペアに対して測ります。歴史比較では #2746 の dev/test と同じクリップ集合のペア指標を示します。
T2 は全クリップの時系列連結と i2363 の検出箱特徴を使い、#2746 は分割ごとの照合と
キーポイント由来の crop 特徴を使っています。 [#2746 の評価手順](../../../knowledge/runs/run-i2746-cross-clip-player-id-ablation/README.md)
