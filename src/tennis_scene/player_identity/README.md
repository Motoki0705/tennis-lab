# 明治4カメラの T2 選手同一性

明治4カメラの公開済みV6では、T2の追跡行と選手IDをsidecarで対応付けます。
公開版を統計で利用する手順は [analytics の明治V6節](../analytics/README.md#meiji-v6-player-observations)、
行と配列の契約は [SceneResult v5の仕様](../README.md#sceneresult-v5) にあります。

## 固定済みGTと監査記録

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

## Sidecarと公開版の照合

[`tracking_sidecars.write_tracking_annotation_sidecars`](tracking_sidecars.py) は、固定済みの GT 文書から
標準の `source=annotation` の registry と links を V6 のステージングルートに作り、manifest の
`player_identities` に入れるフィールドと `PlayerIdentitySidecars` を返します。SceneResult v5 の
`player_identities.links_manifest_sha256` には `sidecars.links_sha256` を入れます。

自動連結は `identity_registry.json`、`player_identity_links.json`、`identity_gallery.json` と
`auto_link_inputs.json` を出力します。`identity_inputs_sha256` はリンク文書に記録され、クリップごとの追跡参照と
各カメラの検出・pose・外観特徴を含む入力記録を固定します。
公開版の照合には [`tracking_sidecars.validate_published_auto_links`](tracking_sidecars.py) に読み込み済みサイドカー、
入力記録のパス、公開 manifest のパス、`manifest_sha256` を渡します。API は全クリップの artifact ID と
追跡記述子 SHA-256、固定済み GT の SHA-256 を公開 manifest と照合します。
P 軸の対応と特徴集約の実装は [CPU の記述子アダプター](frozen_release.py) にあります。

明治T2の追跡、目視判定、ID付与と照合の生成手順は、削除前のコードと同じ版の再現記録にあります。 [#3114の再現記録](https://github.com/Motoki0705/tennis-lab/blob/ab65b57e2addff02e0adb11b799bfb176f476426/knowledge/runs/run-i3114-meiji-t2-identity-review/README.md)
