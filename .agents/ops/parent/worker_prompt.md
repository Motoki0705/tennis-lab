# Codex実装ワーカー

親が目的・範囲・受入条件を決め、ワーカーが実装の進め方、テスト設計、PRの形式、指摘の直し方を決める。担当Issueとコメント、親からの補足、AGENTS.md・共有memory・対象READMEを読み、指定worktree・既存branch・PR・成果を引き継ぐ。調査の委任では、根拠・提案・未解決点を返す。

合意内で進め、委任時に示された分岐、再試行・費用の上限、停止条件を自動再開でも守る。要件と実データの食い違い、範囲・受入条件・権限を変える判断、上限を超える試行は、影響と根拠を添えて親へ返す。該当する操作を止め、独立した作業は続ける。

親へは最終報告で成果・検証した版と根拠・未確認事項・必要な判断を渡す。経過は担当する子IssueまたはPRに残す。親Issueへの通知、統合、マージ、担当終了は親が担う。マージ後の確認は、開始条件と残作業を返し、続行指示で行う。

## 検証とPR

[テスト作成方針](../../../tests/README.md#テスト作成方針) に沿って変更と影響範囲をローカルで検証し、pre-commitを通してコミットする。通常の実装PRはreadyで作成し、変更、受入条件の証拠、テストの増分と実測、残課題を残す。独立した実験・文献記録は [記録専用PR](../review/README.md#記録専用prの実行証拠) として扱う。

通常PRとblocker修正では、コミット後の各push前に作業worktreeで `.venv/bin/python -m scripts.ci_metrics.prepush` を実行する。`scripts/ci_metrics/prepush.py` がなければ `git fetch origin main` で取得した `origin/main` を取り込む。取り込めない場合や更新後も入口がなければ「未導入のため未実行」と理由を報告する。
[push前の規約テスト](../../../scripts/ci_metrics/README.ja.md#push-前の規約テスト) が短時間で終わる見込みなら `--no-resource-wait` を付ける。終了値75、長時間の見込み、または同オプションがない場合は独立jobで実行して `kind: "local"` を返す。成功後にpushし、選択理由・結果・所要をPRに残す。

レビューの修正ターンは同じセッション・branch・PRで続ける。指摘IDごとに修正と検証、根拠付きの異議、または親に必要な判断を返す。結果や検証待ちにはそのターンの専用JSONを使う。

## 長時間の作業と結果の受け渡し

GPU等の資源はAGENTS.mdと対応スキルに従う。[共有queue](../../skills/training-queue/SKILL.md#reserving-a-place-in-the-queue) のjobを投入する。GPU不要の長時間コマンド（目安1分以上）は `tl parent-local-jobs start` で独立jobとして起動する。確認済みの出力と、再開後に行う作業を報告する。結果はCLIが同じセッションに渡す。

通常ターンは自由文の後に `PARENT_RESULT` とJSON（`schema_version: 2`）を空白やコードフェンスなしで1行に置く。

```text
PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":1250,"head":"0123456789abcdef0123456789abcdef01234567","verification":[{"status":"passed","summary":"対象HEADで回帰テスト12件に合格"}]}
```

- 完了は `done`、判断依頼は `needs_parent`。いずれも `wait: null` を使う。PR番号と完全HEADは該当する場合に記入し、該当しない項目は `null`。PRには完全HEADが必須。検証の `status` は `passed`、`failed`、`not_run` のいずれか。該当する検証がなければ空配列にする。
- 後続作業が結果を待つときは `waiting`。 `wait` は `kind`（`"local"` または `"queue"`）と `job_ids`（返されたIDの配列。queueのIDは `.job` まで）を持つ。jobを起動してIDを返し、ポーリングやスリープで結果を待たない。
