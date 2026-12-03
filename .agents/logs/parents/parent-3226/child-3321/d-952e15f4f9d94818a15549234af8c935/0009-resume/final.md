正式レビューの major 2件を `codex/parent-3226-issue-3321-primary` に push しました。HEAD は `de3067dae925640c5e1dbcff6fc8b997c6658121` です。PR 本文に CLIP-ReID の呼び出し元と、キャッシュ・再開時の版の扱いを追記しました。 [PR #3346](https://github.com/Motoki0705/tennis-lab/pull/3346)

- **FP32 ビューのアラインメント** `cf29f230121c2f43e82369eb10daa187ffc210c4`。各ブロックを新規確保した固定形状の FP32 バッファにコピーして正規化します。`test_embedding_normalization_handles_offset_fp32_views_across_blocks` が CPU・CUDA の両方で成功しました。
- **修正 bbox 追跡の再開** `de3067dae925640c5e1dbcff6fc8b997c6658121`。旧版の `generation.json` を検出したら新しい campaign への案内を返し、`tracking.json` は版ごとの保存先を使います。`test_full_tracking_generation_does_not_load_vitpose`、`test_queue_resume_does_not_duplicate_an_owned_job`、`test_corrected_tracking_preserves_all_rows_boxes_scores_and_never_detects` で確認しました。

本番 TensorRT の420行（CLIP 観測336行、人物対応付け84行）は、修正前の PR HEAD とバイト一致しました。固定7本の全工程には初回の比較結果を引き継ぎます。追跡・選別・対応付けの ID と割当は完全一致し、下流の最大座標差は **0 mm** でした。

関連 pytest は69件と74件、push 前の規約試験は222件成功しました。両コミットで Ruff・mypy が通過し、新しい HEAD の CI は実行中です。 [CI #47032468333](https://github.com/Motoki0705/tennis-lab/actions/runs/47032468333)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}