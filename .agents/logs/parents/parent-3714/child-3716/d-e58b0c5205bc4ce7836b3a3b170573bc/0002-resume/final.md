正式レビューの blocker 7件と minor 2件を修正し、同じブランチ `codex/parent-3714-issue-3716-primary` に push しました。完全 HEAD は `2f190685717e2e783e3cb8eb45470597f1321a6d` です。[PR #3719](https://github.com/Motoki0705/tennis-lab/pull/3719)

全 blocker の修正は上記コミットに含まれます。追加した13ケースは修正前に失敗し、修正後の対象29件は通過しました。

| 指摘 | 主な回帰テスト |
| --- | --- |
| B1 | `test_scoring_team_keeps_the_opposing_anchor_vote` |
| B2 | `test_serve_number_follows_the_original_conflict_across_attempts_and_clips`、`test_serve_number_can_trace_a_replay_only_conflict` |
| B3 | `test_serve_keeps_conflicting_saved_overlap_candidates` |
| B4 | `test_pair_hold_without_participant_evidence_does_not_cite_overlapping_tracks` |
| B5 | `test_terminal_cause_cites_terminal_contact_instead_of_the_opening_serve` |
| B6 | `test_auto_terminal_cause_preserves_the_saved_rule_hold` |
| B7 | `test_unknown_identity_source_is_rejected`、`test_closed_fact_vocabularies_reject_unknown_values` |

V6 の6,266記録は再出力でバイト一致し、継承209件がすべて根に到達しました。終了原因の対象を69行修正し、30行で終端イベントを参照、39行で終端情報の欠測を明示しました。種類・判断・理由・連鎖・split 別の件数は前後で一致し、統計3,412セルも保存結果と一致しました。台帳 SHA-256 は `fe63533ce4ab356035d806f19857b96f7ad3990b9d1b66d0862960b1d56e246d` です。[V6 の検証出力](https://github.com/Motoki0705/tennis-lab/blob/2f190685717e2e783e3cb8eb45470597f1321a6d/outputs/issue-3716/review-fixes/v6)

回帰は並列で949件が通過しました。既存の `query` 起動が8秒制限に達した1件は、同じ HEAD の単独再実行で通過し、全950件を確認しました。pre-commit と push 前の規約検査289件も通過しています。

#3718 への契約上の引き継ぎは、保存されたリプレイ番号の競合を表す `serve_replay_index` の追加と、語彙外の出典・事実種別・予測欠落理由の拒否です。参加選手の参照が保存されていないペア保留は `global_identity_unresolved` の根として扱います。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3719,"head":"2f190685717e2e783e3cb8eb45470597f1321a6d","verification":[{"status":"passed","summary":"B1–B7の追加13ケースは修正前に失敗を再現し、修正後の対象29件が通過"},{"status":"passed","summary":"最終HEADでAnalytics・PostgreSQL統合・db_qa・Webの回帰950件を確認。並列949件通過、既存queryの起動制限に達した1件は単独再実行で通過"},{"status":"passed","summary":"V6の6266記録がバイト一致し、継承209件が根に到達。統計3412セルが値・根拠・世代ハッシュまで一致"},{"status":"passed","summary":"pre-commitのRuff・mypyとpush前の規約検査289件が通過"}]}