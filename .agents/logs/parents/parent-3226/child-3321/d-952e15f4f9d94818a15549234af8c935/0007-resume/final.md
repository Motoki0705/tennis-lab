PR #3346 の同じブランチに、レビュー指摘2件の修正をコミットしました。

- `cf29f230121c2f43e82369eb10daa187ffc210c4` で、満杯・端数ともに新規確保した整列済みFP32バッファへコピーします。`test_embedding_normalization_handles_offset_fp32_views_across_blocks` は、旧版のCPU経路で整列違反を検出し、修正版で通過しました。
- `de3067dae925640c5e1dbcff6fc8b997c6658121` で、修正bbox追跡の再開と保存先に正規化の版を反映しました。`test_full_tracking_generation_does_not_load_vitpose` と `test_corrected_tracking_preserves_all_rows_boxes_scores_and_never_detects` で、同じ入力・重みでも旧版が再利用されないことを確認しました。標準パイプラインと評価用のcropキャッシュにも版を反映しました。

CPU の関連143件、Ruff・mypy が成功しました。注釈側の74件は短時間の見積もりを超え、252.87秒かかりました。

CUDA の回帰試験と本番420行の旧PR HEADとの比較を共有 queue に投入しました。結果を受けて push 前の規約テストをローカルジョブで実行し、利用先の一覧と検証結果をPR本文に追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203730331242390463_2026-12-03T03-47-48-757609536Z_1167251_i3321-review-offset-and-clip-parity-v1.job"]}}