major 1〜7 の修正と検証を完了し、既存の ready PR 2本を更新しました。どちらも base は `main` です。

- 実装 [PR #2955](https://github.com/Motoki0705/tennis-lab/pull/2955) · `codex/parent-2748-issue-2935-primary` · HEAD `e39462cad1e1963f5b18a526d4e0061ab7167ac5`
- 記録 [PR #2956](https://github.com/Motoki0705/tennis-lab/pull/2956) · `codex/parent-2748-issue-2935-record` · HEAD `ab22b2d1f1b32f607cca3a5b07b3d213b4aafba1` · ノード123

| 指摘 | 対応・代表回帰テスト |
|---|---|
| 1 | 出典・適格性・入力 pin の欠落を拒否し、復元できる旧行を埋め戻した。`790dbf78a26e`、`c06727d5be1e` · `test_input_policy_rejects_missing_event_and_hitter_provenance` |
| 2 | 旧スナップショットを履歴として保持し、再生成後の JSON・CSV 出力を確認した。`790dbf78a26e`、`e39462cad1e1` · `test_legacy_annotation_and_snapshots_survive_upgrade_and_regenerated_export` |
| 3 | `0005` から `0004` への downgrade で C1 の行を保持し、変換できないデータは理由付きで拒否する。`e39462cad1e1` · `test_store_is_idempotent_and_rejects_tampered_or_conflicting_gt` |
| 4 | 本番の `auto_link` サイドカーを直接取り込み、観測ハッシュと選手軸を照合する。`790dbf78a26e` · `test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt` |
| 5 | coverage 外の適格な予測を拒否する。V4 の未判定区間にあった個別注釈4件は状態を保持した。`790dbf78a26e`、`b480a3c359e9` · `test_model_stream_is_registered_in_its_own_input_scope`、`test_annotation_completeness_gap_preserves_individual_contact` |
| 6 | 上下限の端点を証拠から検査し、件数指標への区間指定をDBで拒否する。`790dbf78a26e` · `test_bounds_use_only_the_documented_outcome_dependent_exclusions`、`test_snapshot_writes_and_cli_validate_metric_evidence` |
| 7 | C1 の許可を SELECT 前に検証し、出典・確信度を保存する。Auto の生成・根拠照会で C1 表へのアクセスがないことを実行 SQL で確認した。`e39462cad1e1` · `test_statistics_record_the_run_policy_and_trace_gt_labels`、`test_rebuilt_auto_link_uses_public_analytics_pipeline`、`test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt` |

最終実装 HEAD で、単体342件（20.47秒）、PostgreSQL 結合37件（62.27秒）、境界検査48件（80.90秒）、本番選手ID発行の結合11件（109.40秒）が通過しました。Ruff・mypy・pre-commit も通過し、`db check` は差分0（3.68秒）、Alembic head は `0005` の1本です。記録は808ノードと646スクリプト参照を検証し、再集計 JSON がコミット済みの `metrics.json` とバイト一致しました。

**multiview-v5 全69クリップ**の再現は352.44秒でした。

| 集計 | 確定値 | 参考推定 | 上下限 | 算出不可 |
|---|---:|---:|---:|---:|
| GT・C1 選択あり | 428 | 284 | 505 | 429 |
| GT・C1 選択なし | 356 | 284 | 454 | 552 |
| Auto | 0 | 8 | 0 | 1,540 |

C1 を最低確信度 `high` で選択すると、終了原因を得た点が17/69から58/69に増えました。統合前から共通するセルは、C1 選択なしのGTとAutoで値・状態・区間が一致しました。幾何ライン候補率は各モードに288セル追加され、Auto の追加分は算出不可でした。Auto は `auto_link` 276行を受理し、打球425件中361件で選手、338件でペアとA/Bを帰属しました。GTと比較できたフレーム・コート側では84,680/84,680件でA/Bが一致しました。Auto は oracle 分割を使用しています。

**C3 への引き継ぎ**

- `0005_point_rule_outcomes` を `0006` に振り直し、親 revision を C2 の `0005` に合わせます。
- `point_winner` と `POINT_RULE_SOURCE` を共通 `InputPolicy` に統合し、Auto の `outcome_gt=null` と C1 表の読み込み禁止を維持します。ポイント行は検証済みの状態機械出力に限って許可し、スコア復元は別入力として扱います。
- 形状特徴とライン判定の許可、予測イベントの coverage と統計適格性、推定種別と上下限の保存検証を引き継ぎます。

v6 の実データ、13クラスモデルの実登録、Hybrid を含む C5 の精度比較は未確認です。両 PR の CI 起動を確認し、結果確認を親へ引き継ぎます。[実装 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46344497413) · [記録 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46344502987)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}