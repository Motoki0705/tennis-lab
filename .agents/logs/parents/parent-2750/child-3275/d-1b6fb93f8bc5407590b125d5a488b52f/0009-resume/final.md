正式レビューの5件を修正し、ready PR #3295 にpushしました。branch `codex/parent-2750-issue-3275-primary` のHEADは `8f26f8ae045db25623d1de30c3afb6d025ba5abe` です。 [PR #3295](https://github.com/Motoki0705/tennis-lab/pull/3295) · [実行中のCI](https://github.com/Motoki0705/tennis-lab/actions/runs/46965109503)

- **評価隔離** `evaluation_exclusion.py` にSFT評価の原動画・クリップ・ラベルのハッシュと出典URLを追加しました。別IDでの照合は `test_known_sft_eval_requires_pinned_partitions_and_excludes_training_rows` で確認しました。保存済み2,722出典・11,596節で追加隔離は0件でした。
- **PMC権利** `pmc_sources.py` と `wide_pmc.py` で、URLのない別許諾や制限の併記を保留します。`test_oai_holds_inconsistent_license_or_identity` に3例を追加しました。保存済み48本はすべて通過しました。
- **承認** `wide_review.py` は、不要な個人情報の全件ゲートが揃うまで承認を明示エラーで停止します。標本外の行と既存結果の再利用を `test_wide_approval_rejects_unchecked_personal_information_outside_sample` で確認しました。
- **重複除外** `dedup.py` と `wide_pilot.py` で競技・言語・版・適用年を区別します。`test_wide_exact_duplicates_preserve_sport_edition_and_effective_year` が通過し、pilotの完全一致除外は従来と同じ3節でした。
- **監査集計** `wide_audit.py` で定義ごとに判定可能群を数え直します。`test_comparison_recount_recomputes_the_determinate_groups` が通過し、(a) は保存値と一致しました。 [再集計手順](https://github.com/Motoki0705/tennis-lab/blob/8f26f8ae045db25623d1de30c3afb6d025ba5abe/knowledge/runs/run-i3275-wide-text-pilot/comparison-recount.md)

| 層 | (b) 事前登録の定義 | (c) 親の追加分析 |
| --- | ---: | ---: |
| 硬式・日本語 | 17／55、42.68% | 16／55、40.77% |
| 硬式・英語 | 25／57、55.59% | 21／57、48.57% |
| ソフト・日本語 | 6／8、95.36% | 4／7、87.12% |
| ソフト・英語 | 5／8、88.89% | 5／8、88.89% |

各欄は欠陥群／判定可能群と片側95%上限です。**受入済みtrainは0トークン**で、拡張と再監査は保留です。 [run記録](https://github.com/Motoki0705/tennis-lab/blob/8f26f8ae045db25623d1de30c3afb6d025ba5abe/knowledge/nodes/event_vlm/000006-run-i3275-wide-text-pilot.md)

関連pytestは121件（4.18秒）、push前規約テストは436件（222.72秒）が通過しました。pre-commitも通過し、knowledge検査はエラー・警告0件でした。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}