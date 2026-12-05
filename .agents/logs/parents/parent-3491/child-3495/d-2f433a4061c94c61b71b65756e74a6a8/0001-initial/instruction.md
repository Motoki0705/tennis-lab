# 研究 #3491 の終了の記録（研究ループの子 #3495、worker `primary`）

あなたは研究ループの子 #3495 の `primary` です。研究 #3491 は停止判定「成功」で終わりました。記録 branch `codex/research-3491-records`（draft PR #3521、この worktree）で、終了の記録を揃えてください。親が日々の記録（`state.md`・`ledger.md`・`hypotheses.md`・`experiments/`・`report.md`）を書いてあります。あなたの仕事は、knowledge のノードへの昇格と、記録の最終化です。

手順の正本：
- `.agents/skills/research-session/references/records.md` の「確定した知見を昇格する」
- `.agents/skills/knowledge-control/SKILL.md` と `references/record.md`
- run の保存基準：`knowledge/docs/artifacts-and-maintenance.md`

## やること

1. **main の取り込み**：`git fetch origin` のあと、`origin/main` を記録 branch にマージしてください（22 commit 遅れています）。衝突が出たら、両方の変更を残して解いてください。

2. **run ノード（採用）**：E012 の採用の根拠を、run ノードに昇格します。
   - 中身：
     - train の採否判定（`experiments/E012.md`）
     - val の再現と E014 の原因調査
     - 最終 test の証拠（いまは `knowledge/reports/match-sequence-confirmation-final-test/` に置いてある、`SHA256SUMS` つきの9ファイル）
   - 証拠ファイルは、run ノードの保管先に移してください。`knowledge/reports/` 側には残さないでください。保存基準を超える大きさなら、親に `needs_parent` で返してください。
   - 移したあと、`SHA256SUMS` が通ることを確かめてください。`report.md` と `state.md` からのリンクを、移した先に直してください。
   - 本文には次を書いてください：baseline の値、評価の条件（#3491 の固定条件、版4）、実験 ID、根拠。val を見たあとに採否規則へ例外を足したこと（人間の判断）と、最終 test ではその例外を使わなかったこと。
   - 関連付け：C18〜C23 の既存ノード、#3523・PR #3527。

3. **run ノード（明確な棄却）**：条件を明示して棄却できた結果を、run ノードにします。
   - 対象：
     - E010（頑健半径。無介入の M2 が 34 → 8）
     - E013（独立の観測どうしの照合。C20 の誤りは、どれもその事実の唯一の観測だった）
   - 証拠：
     - 各実験の記録（`experiments/E010.md`・`E013.md`）
     - 各 worktree の `outputs/`（`.claude/worktrees/parent-3491-issue-3495-e010/outputs/`）
   - 保存基準に照らして、要るものだけを持ってきてください。

4. **group ノード**：上の run ノードを `members` にした、研究のまとめの group ノードを作ってください。本文から `knowledge/research/match-sequence-confirmation/report.md` へ相対リンクしてください。

5. **summary.md**：各ノードの `summary_impact` を、`knowledge/summary.md` の該当する節と照合してください。
   - 全試合 DP の採用規則（`bounded_single_point`）が変わるので、たぶん `updated` です。
   - `updated` の場合は、その節を書き換えて、古い記述を置き換えてください。

6. **研究記録の最終化**：`state.md` と `report.md` に、次を反映してください。
   - 取り込み PR #3527 の状態：正式レビューで major 2件（事前登録に規則の版がない、測り直した接触の参照が欠ける）。#3523 が修正中。マージの確認は親が行う。
   - 統計の方針の見直しを、新しい親 issue #3545 として起票したこと。
     - 人間の判断（2026-12-05、会話）：「方針の見直しを別に立てる（推奨）」。
     - 人間の添えた文：「1 でお願いします。次の統計方針の見直しでは、無理に 1 つの数値に潰すのではなく、『確率の揺らぎ（DP の矛盾しない経路上の区間＋未確定点数）』を含めて選手に見せられる形にしたいです（Web サイトでのフィードバック利用を想定）。」
     - `report.md` の残課題「統計の見せ方」の行き先を #3545 にしてください。
     - 背景：C21 の再生成で、率の統計は A・B とも [0, 1] のままだった。原因は C21 の「結果に依存する根拠」の除外。
   - `state.md` の「実行中」「次の一手」を、終了の状態に書き換えてください。

7. **検証**：
   - `.venv/bin/python .agents/skills/knowledge-control/scripts/kg_validate.py --check-summary --base-ref origin/main` で ERROR を0にしてください。
   - 研究ディレクトリには `.md` だけを置いてください。

8. **PR**：
   - commit して push してください。
   - PR #3521 の本文に、次を書いてください：
     - `Closes #3495`
     - `Refs #3523, #3527, #3545`
     - 現 HEAD の検証結果
   - PR は draft のままにしてください。ready にするのは、#3527 のマージを確かめた後で、親が行います。

## 守ること

- 研究の数値・結論を変えないでください。記録にない数値を作らないでください。
- `parent-sessions/decision-logs/` の下の capture ファイルは、読まないでください。公開もしないでください。
- 判断が要ることが出たら、決めずに止めて `needs_parent` で返してください。
- 終わったら報告して、`state: "done"` で返してください。
