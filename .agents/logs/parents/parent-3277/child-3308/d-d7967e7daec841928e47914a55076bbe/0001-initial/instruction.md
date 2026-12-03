# #3308 primary の具体指示: 採用成果に付随する記録PRの準備（runノードの昇格）

研究issue #3277（Tennis Scene の向きの急変と短い消失）の研究ループの子 #3308。担当は `primary`（記録branch `codex/research-meiji-player-gap-heading`、この worktree、draft PR #3309）。

## 状況
- 予算の実験15件を使い切った。最終test（事前登録 commit `98187680048e4ab98b3ede6ba7e6b50c6e5f81ca`、1回）で E014 の G90F45 が採否規則を満たし（`eligible=true`）、採用した。結果は `knowledge/research/meiji-player-gap-heading/experiments/E014.md` の「最終test（2026-12-03）」と `state.md`・`ledger.md` にある（HEAD `e10086c8`）。
- 採用成果は、取り込みの子 #3403 の通常PRで main に入れる（別の worker が実装中。PR番号は未定）。
- research-session の手順（`.claude/skills/research-session/references/loop.md` の「採用成果のPRを取り込む」2、`records.md` の「確定した知見を昇格する」）では、実装PRに付随する記録PRに、研究記録とその成果の run ノードを揃える。明確な棄却も同じ記録PRで昇格できる。

## やること（このターン）
1. `git fetch origin main` して、記録branchに `origin/main` を merge する（記録branchは評価commitの取り込みで main から分岐しているので ff-only にはならない。merge commit でよい）。競合があれば解消し、研究記録の内容を変えない。
2. [knowledge-control](.claude/skills/knowledge-control/SKILL.md) の「Record or correct evidence」と `references/record.md`、run の保存基準（`knowledge/docs/artifacts-and-maintenance.md`）に従って run ノードを作る。
   - **採用成果**: E014 の G90F45 を1つの run にする。validation の結果（E014、独立再現 E015）と最終test の結果（test 11 clip、`eligible=true`）、基準値、評価条件（評価commit `9bdf7f649946b5942475cb6eb52db7cb39ac7c28`、multiview-v6、D0 評価manifest、採否規則 `meiji_player_gap_heading_v1`）、実行commit `dded860a3caec44aceab5609a3c1347e408f3de3`、設定（8項目）、実験ID、根拠を記す。E008（消失側の部分）との関係と、「向き側の上積みは合意した主指標の外（弱い参照と映像）にしか出ていない」という限界を書く。
   - **明確な棄却**: 採否規則か親の品質確認で、条件を明示して棄却できた実験を run にする。候補は E003・E004・E012（参照に合わせて符号を直す方式）・E013。ledger と各実験記録を読んで、評価を実行して判定した実験だけを選ぶ。診断だけの実験（E001・E006・E009・E010）と、採用成果に含まれる部品（E002・E005・E007・E008）・再現（E011・E015）は、別の run にせず採用成果の run から参照するか、研究記録に残す。選んだ理由を報告する。
   - 1つの run は1つの task に属する。関係は `knowledge/registry/relations.yaml` の型で張る。既存の関連ノード（`run-meiji-player-motion-ablation` など）があれば関係を検討する。
   - 成果物の保存: 出力は各 worktree の `outputs/`（`.worktree-outputs/` に実体がある）と最終test の出力 `[local path]`（`report.json`・`run/`）。保存基準に従って、run に入れる小さな証拠（report.json、receipt、実行スクリプトなど）と、入れずに所在と SHA-256 だけを記すものを分ける。大きな NPZ は入れない。
   - 各ノードの `summary_impact` を判断し、必要なら `knowledge/summary.md` を更新する。
   - 観測と仮説を分けて日本語で書く。根拠の無い値・日付・番号を書かない。
3. 検証: knowledge-control の「Complete a knowledge change」に従い、`kg_validate.py --check-summary --base-ref origin/main` を含む検査を通す。
4. commit して push する。PR #3309 は draft のまま、本文と ready は変えない（親が実装PRの番号を加えて整える）。
5. 報告: 作った run ノードの ID と選んだ理由、`summary.md` の変更の有無、検査の結果、push した完全な HEAD。`report.md` とまとめの group ノードは、このターンでは作らない（研究の終了時に別のターンで作る）。

## 守ること
- 研究記録（`state.md`・`ledger.md`・`hypotheses.md`・`experiments/`）の結論・数値を変えない。誤りに気づいたら直さずに報告する。
- コード（`src/`）は変えない。GPU は使わない。test のデータを新たに開かない。
