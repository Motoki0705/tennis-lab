正式レビューの blocker 7件と minor 1件を修正し、既存の2本の ready PR に push しました。

| PR | ブランチ | 完全 HEAD |
| --- | --- | --- |
| [#3726 実装](https://github.com/Motoki0705/tennis-lab/pull/3726) | `codex/parent-3714-issue-3718-primary` | `4e6a44f47f61bf3091850b4957ad5866a8abe776` |
| [#3727 実測記録](https://github.com/Motoki0705/tennis-lab/pull/3727) | `codex/parent-3714-issue-3718-knowledge` | `dc4dcf17af5b7530dc2f470f2c474b5d2618e510` |

先行 PR に積んだ境界は `a157dc981aa8e88fac8d1282774fdbd4c8f48e89` です。実装 PR は先行 PR のマージ後、`4dd1ef731bb70652e0480d62f38180a3304dcf41` 上に載せ替え済みです。

### V6 再監査

169件が「参照なし」から「参照未確定」に移りました。事実の件数、独立参照と同一出典の件数、比較可能数と正誤は前後で一致しました。test 11本は件数のみです。[種類・判断・理由・split 別と DB-QA 除外条件別の差分127行](https://github.com/Motoki0705/tennis-lab/blob/dc4dcf17af5b7530dc2f470f2c474b5d2618e510/knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/review-diff.csv)

| 構成 | split | 保留予測 正解／比較 | 確定 正解／比較 | 参照なし | 参照未確定 |
| --- | --- | ---: | ---: | ---: | ---: |
| reviewed_sequence | train | 42/72 | 766/768 | 1,411 → 1,313 | 7 → 105 |
| reviewed_sequence | val | 24/33 | 245/245 | 262 → 242 | 0 → 20 |
| auto | train | 371/441 | 782/787 | 1,825 → 1,783 | 3 → 45 |
| auto | val | 100/112 | 245/246 | 447 → 438 | 0 → 9 |

DB-QA の `landing_not_observed` は、着弾のイン・アウトに対応する事実に絞り、reviewed_sequence の train で272 → 68件、val で80 → 20件になりました。生成した QA 1,993問と統計の全10,060セルは修正前後でバイト一致しました。

| 出力 | SHA-256 |
| --- | --- |
| [reviewed_sequence 集計](https://github.com/Motoki0705/tennis-lab/blob/4e6a44f47f61bf3091850b4957ad5866a8abe776/outputs/issue-3718/review-fixes/reviewed_sequence-audit.json) | `61a36ddbfa23139e60c8b1d8ecf5b1f613507c799be8422c3fe9e1b1b4a72591` |
| [reviewed_sequence 場面 1,174件](https://github.com/Motoki0705/tennis-lab/blob/4e6a44f47f61bf3091850b4957ad5866a8abe776/outputs/issue-3718/review-fixes/reviewed_sequence-scenes.json) | `6b1246bfd2b870b4ebfb94089e6f52105df0af9682096d3be0ba92c0ee78c401` |
| [Auto 集計](https://github.com/Motoki0705/tennis-lab/blob/4e6a44f47f61bf3091850b4957ad5866a8abe776/outputs/issue-3718/review-fixes/auto-audit.json) | `76a14234bbadf76ffe28611c3f87d0c7681eac5edb73f49a7d5be15733bc198e` |
| [Auto 場面 2,342件](https://github.com/Motoki0705/tennis-lab/blob/4e6a44f47f61bf3091850b4957ad5866a8abe776/outputs/issue-3718/review-fixes/auto-scenes.json) | `12f433eb0d549f6de83317973c0dc8334f117c61e61b7ff39a50e70e977675db` |

修正前の `deliverables/` も保存しています。場面 JSON は前後でキーが一致し、保留 ID 全件と各構成36フレームの座標を照合しました。Auto の専用 DB は `tennis-lab-3714-audit-v6` の `127.0.0.1:55618/tennis_analytics` です。`owner_team_id=1`、Auto の `match_context_id=1`、GT 参照は `2` です。

### 修正と検証

B1〜B6 は `776bc5045cf779668d89c71566d34582d37abf1e`、B7 は `13a731ce2c709ad308c83e16aa8c087efad3ad0a`、M1 は実装 PR の HEAD です。

| 指摘 | 回帰テスト |
| --- | --- |
| B1 | `test_score_provenance_and_pending_review_are_not_scored`、`test_v4_return_witness_tracks_shared_events_across_ingests` |
| B2 | `test_unknown_gt_terminal_row_is_unresolved_instead_of_missing`、`test_unknown_gt_serve_row_is_unresolved_instead_of_missing` |
| B3 | `test_overlapping_clips_count_the_same_physical_prediction_once` |
| B4 | `test_unassigned_anonymous_identity_is_unresolved_even_when_names_match`、`test_assigned_doubles_members_use_the_stored_pair_key` |
| B5 | `test_terminal_gt_cannot_cross_points_in_one_clip` |
| B6 | `test_separate_gt_score_uses_the_sequence_team_order` |
| B7 | `test_qa_landing_exclusions_follow_the_generated_question` |
| M1 | `test_audit_cli_omits_test_judgments_unless_explicitly_enabled` |

対象65件、PostgreSQL を含む回帰844件（13件増）、push 前の規約検査289件、Ruff、mypy、pre-commit が通過しました。記録 PR の HEAD で `kg_validate.py` は912ノードでエラー・警告0件、`kg_repro_paths.py` は727参照で欠落・検証不能0件でした。

`clip_006` の勝者と終了原因は人間の確認待ちです。DB-QA の既存 CLI はパス初期化で停止するため、同じ snapshot・generate 関数を直接呼び出して生成物を照合しました。統計セルの一致は worker の再計算で確認済みで、親による独立再実行は未確認です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3726,"head":"4e6a44f47f61bf3091850b4957ad5866a8abe776","verification":[{"status":"passed","summary":"対象65件、PostgreSQLを含む回帰844件、push前規約289件、Ruff、mypy、pre-commitが通過"},{"status":"passed","summary":"固定V6の2構成で集計の再実行がバイト一致。場面1,174件と2,342件を照合し、test 11本は件数のみ"},{"status":"passed","summary":"修正前後の統計全10,060セルとDB-QA 1,993問の生成物がバイト一致"},{"status":"passed","summary":"記録PR #3727のHEAD dc4dcf17af5b7530dc2f470f2c474b5d2618e510でkg_validateとkg_repro_pathsが通過。両PRのremote HEAD・ready状態・更新本文を照合"}]}