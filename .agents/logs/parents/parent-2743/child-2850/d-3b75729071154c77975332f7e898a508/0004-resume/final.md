正式レビューの5件を修正し、同じ ready PR に push しました。PR 本文の回帰テストと実行証拠も更新済みです。 [PR #2867](https://github.com/Motoki0705/tennis-lab/pull/2867)

ブランチ `codex/parent-2743-issue-2850-primary`  
HEAD `67bcf572aeadf2dbc0389268c1350ac37b12ab02`

| 指摘 | 修正と回帰テスト |
|---|---|
| main 統合後の import | main を取り込み、移動後の身体モジュールを参照。CLI の `--help`、`test_gvhmr_pose_expands_to_named_smpl_hand_slots`、実データ5構成で確認しました。 |
| 全視点で未観測の区間 | 追跡の実観測がなければ `exit_risk` で棄却。`test_tracking_adapter_rejects_unobserved_frame_inside_views` で実際の追跡成果物から判定を検証しました。 |
| 重なる欠落の未来参照 | 補完許可に使う右端と GP の右側コンテキストを記録。`test_overlapping_gaps_record_gate_and_gp_lookahead` で保存フレームと秒単位の集計を確認しました。 |
| test 条件の固定 | 事前に Issue へ記録した SHA-256 と JSON を照合し、入力・設定の不一致を計測前に拒否。採否閾値も照合結果とともに保存します。`test_cli_rejects_changed_test_settings_before_replay`、`test_cli_rejects_changed_thresholds_under_original_pin`、`test_cli_publishes_matched_test_record_and_relative_receipts` で確認しました。 |
| 出力の分離 | 内容のある出力先を拒否し、全クリップ成功後に一括公開。`test_cli_rejects_reuse_of_completed_comparison` と `test_cli_failed_second_clip_leaves_no_published_comparison` で確認しました。 |

validation の `clip_033` は E0・E1・E2・E4・E5 が **79.05秒**で完走し、保存結果を読み戻せました。自然欠落8フレームにはすべて追跡の実観測があり、E4・E5 とも補完できました。各構成の自然欠落・人工破損の指標は前回と一致し、raw のハッシュ・配列・マスクも一致しました。

対象テスト47件（回帰17件増）、構成監査・登録検証2件、Ruff・mypy が通過しました。固定 test の実データ評価は #2855 の工程です。新 HEAD の CI は実行中です。 [CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46236784309)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}