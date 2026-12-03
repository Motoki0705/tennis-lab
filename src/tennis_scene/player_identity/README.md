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
目視判定と入力 bundle はそれぞれファイル SHA-256 で指定します。
画像生成・隔離と判定記録の手順は [#3114 の再現記録](../../../knowledge/runs/run-i3114-meiji-t2-identity-review/README.md) にあります。

```bash
export CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

.venv/bin/python -m src.tennis_scene.scripts.build_meiji_tracking_identity track \
  --v5 "$V5" --observations "$OBSERVATIONS" --candidates "$CANDIDATES" --output "$TRACKING"
.venv/bin/python -m src.tennis_scene.scripts.build_meiji_tracking_identity annotate \
  --v4 "$V4" --v5 "$V5" --observations "$OBSERVATIONS" --old-tracking "$OLD_TRACKING" \
  --tracking "$TRACKING" --output "$ANNOTATION" --visual-review "$REVIEW" \
  --visual-review-sha256 "$REVIEW_SHA" --review-bundle "$BUNDLE" --review-bundle-sha256 "$BUNDLE_SHA"
ANNOTATION_SHA=$(sha256sum "$ANNOTATION/gt_cross_clip.json" | cut -d ' ' -f 1)
.venv/bin/python -m src.tennis_scene.scripts.build_meiji_tracking_identity link --staging \
  --v5 "$V5" --observations "$OBSERVATIONS" --tracking "$TRACKING" --output "$AUTO" \
  --annotation "$ANNOTATION/gt_cross_clip.json" --annotation-sha256 "$ANNOTATION_SHA" \
  --visual-review-sha256 "$REVIEW_SHA"
.venv/bin/python -m src.tennis_scene.scripts.build_meiji_tracking_identity compare \
  --annotation "$ANNOTATION/gt_cross_clip.json" --annotation-sha256 "$ANNOTATION_SHA" \
  --visual-review-sha256 "$REVIEW_SHA" --auto "$AUTO" --output "$COMPARISON"
```

`track` は現行既定の `TrackingConfig(players_per_side=2)` で元フレームの追跡を CPU で再生成します。
`tracking_manifest.json` の `clips` はクリップごとの `ArtifactRef` です。
`tracking_sha256` は版、v5 manifest の SHA-256 と全クリップの参照を含む文書の
[`document_digest`](../pipeline/provenance/artifacts.py) です。

`annotate` は [#2746 の GT](../../../knowledge/runs/run-i2746-cross-clip-player-id-ablation/gt_cross_clip.json)
を固定 SHA-256 で開きます。同一フレーム・カメラの元検出行を照合し、選択された全視点の
支持が同じ ID にそろう実測フレームへ継承します。clip_062 の旧混合行では、フレームを含む
半開区間の ID を使います。新しい観測、根拠の競合、欠測はフレームごとに監査記録へ残します。
`annotate` は、判定と bundle の SHA-256、追跡 digest、画像のファイル一覧と SHA-256 を照合し、
判定が指定された実測区間をすべて覆うことを確認します。`link` と `compare` は、呼び出し元が
指定した判定の SHA-256 が、ファイル SHA-256 で固定された GT に含まれることを確認します。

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
| `visual_review_sha256`、`review_bundle_sha256` | 独立判定のファイル SHA-256、bundle 内の `review_bundle.json` のファイル SHA-256 |
| `clips[clip_NNN]` | `clip_id`、`num_frames`、追跡の `tracking_artifact_id` と記述子の `tracking_sha256`、P 軸順の `per_player` |

`gt_tracking_audit.json` の `clips[video_000/clip_NNN].tracks` は各選択済みトラックの全フレームを
連続区間として記録します。`frame_evidence` は ID、元検出行を共有した旧トラックとカメラ、
根拠と理由、適用した目視記録を持ちます。`summary` には保留の実測フレーム・区間数、
理由つき行一覧と v5 からの件数差が入ります。

Python からは [`meiji_tracking_inputs`](meiji_tracking_inputs.py) の `load_meiji_tracking_clips` と
`read_tracking_manifest` で入力を用意します。ビルダーが持つクリップ ID から `ArtifactRef` への辞書も
`build_tracking_annotations` と `build_tracking_auto_links` にそのまま渡せます。
GT の作成には `VisualReviewInput(path, sha256, bundle, bundle_sha256)` を渡します。自動連結は
`annotation`、`annotation_sha256`、`visual_review_sha256` を受け取ります。両 API は追跡ルートと
参照を照合し、`write(directory)` は入力との重複を解決済みパスで検査してから文書を書きます。

[`tracking_sidecars.write_tracking_annotation_sidecars`](tracking_sidecars.py) は、固定済みの GT 文書から
標準の `source=annotation` の registry と links を V6 のステージングルートに作り、manifest の
`player_identities` に入れるフィールドと `PlayerIdentitySidecars` を返します。SceneResult v5 の
`player_identities.links_manifest_sha256` には `sidecars.links_sha256` を入れます。

自動連結は `identity_registry.json`、`player_identity_links.json`、`identity_gallery.json` と
`auto_link_inputs.json` を出力します。`identity_inputs_sha256` はリンク文書に記録され、クリップごとの追跡参照と
各カメラの検出・pose・外観特徴を含む入力記録を固定します。`--staging` では追跡一式の digest を使います。
公開版に関連付ける場合は `--base-manifest-sha256` と `--release-manifest` を渡します。ビルダーは採用前に
[`tracking_sidecars.validate_published_auto_links`](tracking_sidecars.py) に読み込み済みサイドカー、
入力記録のパス、公開 manifest のパス、`manifest_sha256` を渡します。API は全クリップの artifact ID と
追跡記述子 SHA-256、固定済み GT の SHA-256 を公開 manifest と照合します。
P 軸の対応と特徴集約の実装は [CPU の記述子アダプター](frozen_release.py) にあります。

照合は全 69 クリップの status と、確定 GT のある行に対するリンク精度を返します。
匿名 ID の対応は動画スコープで一度決め、ペア適合率・再現率・F1 は確定 GT のある別クリップ間の
ペアに対して測ります。歴史比較では #2746 の dev/test と同じクリップ集合のペア指標を示します。
T2 は全クリップの時系列連結と i2363 の検出箱特徴を使い、#2746 は分割ごとの照合と
キーポイント由来の crop 特徴を使っています。 [#2746 の評価手順](../../../knowledge/runs/run-i2746-cross-clip-player-id-ablation/README.md)
