# 研究の現在地

- **研究 issue**：[#3491](https://github.com/Motoki0705/tennis-lab/issues/3491)。合意は版4（[#3492](https://github.com/Motoki0705/tennis-lab/issues/3492) の合意コメント）。研究ループの子は [#3495](https://github.com/Motoki0705/tennis-lab/issues/3495)。
- **評価の準備**：[#3494](https://github.com/Motoki0705/tennis-lab/issues/3494) の PR [#3502](https://github.com/Motoki0705/tennis-lab/pull/3502) は正式レビューの修正を受け入れ、2026-12-05 にマージした（merge commit `8f0a000cd`）。#3494 は完了。
  - 記録 branch は main を取り込み、draft PR #3521 の向き先を main に変えた。実験 branch は、#3502 の最終 HEAD `dd821c2f6` を含む。
  - 2026-12-05：正式レビュー（run `parent-3491-41bf811440794b0ab11c1a7da2a191f5`）が major 5件を出した。親は全件を採用し、#3494 に修正を指示した。
    - 修正の対象：split の和集合で1本の経路を求めること、採否規則を合意の文言どおりにすること（改善した指標には非劣性を求めない）、test の登録検証を評価本体で行うこと、A/B の規約を `joint.py` から評価の入口の初期状態へ移すこと、条件ごとの壁時計を親プロセスで計ること。
    - 修正後の HEAD は `dd821c2f6`。#3494 が、実行版の欄をそろえると DP の出力がレビュー前とバイト一致することを確かめた。
    - 親が `dd821c2f6` を全実験の branch に取り込んだ（E006・E009・E007 はマージ、E008 は早送り）。E009 は `joint.py`、E007 は評価の入口の4ファイルで衝突し、親が両方の変更を残して解いた。
- **記録 branch**：`codex/research-3491-records`（#3495 の `primary` に予約済み）。draft PR は [#3521](https://github.com/Motoki0705/tennis-lab/pull/3521)。
- **比較の起点**：[baseline.md](baseline.md)。
  - 新版の train：M1 30/47、M2 34/47、M3 25/46。
  - M4 の勝者 A/B：B5 0.1% で 24〜25/34、B5 0.25% で 11〜14/34、E4 ±1・±2 で 0/25。
- **採用**：[E012](experiments/E012.md)。最終 test では、val の後に追加した例外を使わず、採用条件を満たした。 [採用の run ノード](../../nodes/tennis_scene/000201-run-i3495-confirmation-bounded-single-point.md) · [最終 test の原本](../../reports/match-sequence-confirmation-final-test/)
- **実行中**：研究ループの実験14件と最終 test は完了し、実行中の実験は0件。
- **次の一手**：研究ループは終了。取り込み PR #3527 の修正は子 [#3523](https://github.com/Motoki0705/tennis-lab/issues/3523) が担当する。事前登録に規則の版がなく、時刻を測り直した接触の参照が欠けるという major 2件を受けて修正中。マージは親が確認する。 [正式レビュー](https://github.com/Motoki0705/tennis-lab/pull/3527#issuecomment-7432768563)
- **統計の方針**：C21 の再生成後も得点率などは A・B とも区間 [0, 1] だった。C21 が「結果に依存する根拠」を率の独立な分母から外すため。2026-12-05 の会話で人間は「方針の見直しを別に立てる（推奨）」を選び、DP の矛盾しない経路上の区間と未確定点数を Web で選手に示したいと伝えた。新しい親 issue [#3545](https://github.com/Motoki0705/tennis-lab/issues/3545) を起票した。 [人間の発言と背景](report.md#残課題と再開の条件)
- **予算**：厳密な上限なし（目安は3週間・実験15件）。実験14件が完了し、val の再現を1回採点した。token と時間は、各 worker の `result.json` から未回収。
- **停止判定**：成功（採否規則で採用候補が得られ、最終 test で採否を判定した）。最終報告は [report.md](report.md)。

## 最終testの事前登録

2026-12-05 に、test を開く前に登録した。 [事前登録の commit `94b898e1e8639493185268269215916f5322f2b1`](https://github.com/Motoki0705/tennis-lab/commit/94b898e1e8639493185268269215916f5322f2b1)

- **経緯**：E012 は val で、事前登録の4条件のうち「無介入の正しい確定を失わない」だけが未達だった（終了原因1点が保留に）。人間の判断「規則を改め E012 を test へ（推奨）」で、採否規則の非劣性に例外を足した（#3491 の「指標」と「固定条件の変更履歴」）。**val を見た後に規則を変えたことを、最終の報告に明記する。**
- **候補**：E012。commit `d181425fe286e4f97dfaca7537799ee08d66fa56`（branch `codex/parent-3491-issue-3495-e002`）の、全部を有効にした設定（E006・E007・E008・E009）。コードと設定は変えない。
- **baseline**：main の `8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676`。
- **登録ファイル**（評価の入口の `--preregistration` に渡す。中身はこのとおりに固定）：
  - 候補：`{"schema_version": 1, "candidate": "E012", "commit": "d181425fe286e4f97dfaca7537799ee08d66fa56", "adoption_rule": "match-sequence-confirmation.v1"}`
  - baseline：`{"schema_version": 1, "candidate": "baseline", "commit": "8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676", "adoption_rule": "match-sequence-confirmation.v1"}`
- **実行**：それぞれの commit を、変更のない作業ツリーで実行する。両モード、`--split test`、全14条件。各モードで `compare --baseline --candidate` を実行する。
- **1回だけ**：test の採点は1回だけ行う。採点の前に止まった場合は、原因を直さずに同じ条件で再実行してよい（親が確認する）。採点の後に止まった場合や、結果が出た後は、再実行しない。
- **判定**（固定の採否規則に、例外を1つ足したもの）：
  1. 改善：新版で、1つ以上の主指標が改善する。M1〜M3 は正しい確定が1点以上増える。M4 は3 seed すべてで保持率が上がる。
  2. 非劣性：残りの主指標が非劣性。M1〜M3 は正しい確定を失わない。M4 は3 seed の平均で5ポイント以上下がらない。
     - 例外：M1〜M3 で失った正しい確定が、すべて保留（誤った値の確定ではない）で、その件数の合計が、同じモードで減った誤確定の件数（無介入と M4 の全劣化条件の、全採点項目の合計）より少なければ、非劣性とみなす。
  3. 両モードのすべての項目で、誤確定が増えない。
  4. 副指標：無介入の誤確定0、劣化入力の誤確定が対照より増えない、正解の包含、正解の得点遷移が1本の経路でつながる、1条件 2 GiB・120秒以内。
  - 現行モードでは、2〜4 だけを確かめる。
  - 例外を使った場合は、使ったことと、失った確定の一覧を報告する。
- **注意**：test の11点は、Phase 3 の C18・C20・C22・C23 の採点に使われている。この研究の手法には未見だが、データとしては既知である。test は11点と小さく、M4 の分母も小さい。
