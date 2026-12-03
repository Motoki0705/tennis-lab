# #3308 primary の具体指示: 研究の終了時の記録（最終報告 report.md・group ノード・最終 state）

研究issue #3277 の研究ループの子 #3308。担当は `primary`（記録branch `codex/research-meiji-player-gap-heading`、この worktree）。現在の draft PR は #3424（HEAD `151111b4`、main に追従済み）。

## 状況（すべて完了済み）
- 予算（実験15件）に到達して停止。最終test（事前登録 `98187680`、test 11 clip で1回）で E014（G90F45）が `eligible=true`。
- 採用成果は取り込みの子 #3403 の PR #3404 で main に入った（merge commit `8c7697a6f3676145aa21de2f652750f376d2ce2d`）。正式レビューの major 3件（Blender 書き出しと候補ランキングの停止、FastHMR での明示指定の破棄、公開済み v6 の再生手順）を修正してから merge した。
- 付随する記録PR #3309 で run ノード5件（`000186`〜`000190`）と研究記録を main に入れた（merge commit `e5323fdc`）。
- 研究の経緯と判断は `knowledge/research/meiji-player-gap-heading/` の state・ledger・hypotheses・experiments にある。

## やること
1. **最終報告 `knowledge/research/meiji-player-gap-heading/report.md`** を、ひな形 `.claude/skills/research-session/templates/report.md` の7項目で書く。研究記録と run ノードから引用し、新しい数値を作らない。
   - 研究issueと固定条件の合意版（#3277 本文の合意、合意コメント https://github.com/Motoki0705/tennis-lab/issues/3306#issuecomment-7362841320 ）。
   - 停止理由: 予算（実験15件）に到達。最終testと取り込みまで完了。
   - 主指標・副指標の到達点: validation と test の基準比（run ノード `000190` の表）。消失側は改善、向き側は非劣性。向き側の上積み（局所再配置）は合意した主指標の外（弱い参照と映像）にしか出ていないことを明記する。
   - 独立再現（E011・E015）と最終testの結果。
   - 採用・棄却: 採用 E014（G90F45、部品として E005・E007・E008）、棄却した実験と理由（ledger の判定）、関連PR（#3317 評価の準備、#3404 取り込み、#3309 記録）。
   - 消費した予算（下の「使用量」）。取得できなかった項目は「未取得」と書く。
   - 残課題と再開の着手条件:
     - 公開済み v6 は新設8項目の無い設定で作られている。評価の採点基準は空の override の再生に限られ、評価commit `9bdf7f64` の checkout でしか作れない。G90F45 を基準に次の研究をするには、v6 の再生成か評価の再合意が要る（`state.md` の「取り込みで分かった残課題」）。
     - 置き換えなかった前後の反転（validation の R02 はゲートで戻り、R22 は旋回の規則で除外）が残る。
     - 強い参照にも符号の誤りがある（E012）。向きの主指標の改善を示すには参照の品質の改善が要る。
     - 評価の入口はカメラ間のID対応・追跡・GVHMR を再実行しない（`state.md`「評価の入口の制約」）。
     - FastHMR・ecpose の経路は研究で検証していない（ecpose は GVHMR の配置の既定を使う）。
2. **使用量**（report.md の「消費した予算」に使う）:
   - 実験の数: 15件（E001〜E015）。評価の準備（#3307）と最終test・取り込みは数えない。GPU: 0。期間: 2026-12-03 の1日（予算は 2026-12-23 まで）。
   - CPU: 各実験記録の「使用量」と、最終test の CPUジョブ（487.5秒、E014.md）から集計する。
   - worker（Sol、共通ランナーの `result.json` と `events.jsonl` の最後の値。token はキャッシュ込みの累計）: 親が集計した表を使う。

     | 担当（branch） | ターン | 実行時間（秒） | 入力 token | 出力 token |
     |---|---:|---:|---:|---:|
     | #3307 評価の準備 primary | 6 | 3,011 | 135,043,726 | 540,440 |
     | #3308 E001b | 2 | 1,362 | 12,701,045 | 106,290 |
     | #3308 E002 | 3 | 947 | 7,809,549 | 55,867 |
     | #3308 E003 | 2 | 1,518 | 17,168,168 | 100,272 |
     | #3308 E004 | 2 | 1,510 | 13,704,919 | 91,900 |
     | #3308 E005 | 2 | 1,194 | 10,718,286 | 73,778 |
     | #3308 E006 | 2 | 1,421 | 10,859,560 | 86,790 |
     | #3308 E007 | 2 | 1,117 | 11,288,486 | 79,614 |
     | #3308 E008 | 3 | 1,541 | 21,135,979 | 148,975 |
     | #3308 E009 | 1 | 754 | 4,039,822 | 33,173 |
     | #3308 E010 | 2 | 1,326 | 15,628,455 | 84,972 |
     | #3308 E011 | 2 | 856 | 4,557,837 | 48,920 |
     | #3308 E012 | 2 | 1,520 | 12,506,439 | 95,785 |
     | #3308 E013 | 2 | 1,920 | 26,384,869 | 139,238 |
     | #3308 E014 | 4 | 3,031 | 49,609,185 | 219,384 |
     | #3308 E015 | 2 | 2,041 | 12,619,959 | 116,205 |
     | #3403 取り込み primary | 7 | 3,614 | 174,345,563 | 553,092 |
     | #3308 primary（run ノード） | 1 | 1,024 | 6,487,244 | 43,260 |

     このターン（最終記録）の分は未集計と書く。E001（最初の起動）は失敗して e001b に替えた（#3147 の問題8）。
   - 正式レビュー（Sol）: #3317 は1回・345秒・入力 2,755,413・出力 13,022、#3404 は1回・361秒・入力 3,637,855・出力 12,547。
   - 開始時の外部知識調査（Opus、読み取り専用）と親（Claude）の使用量: 研究記録に値があれば使い、無ければ未取得。
3. **group ノード**: [knowledge-control](.claude/skills/knowledge-control/SKILL.md) と `references/record.md` に従い、この研究のまとめの group ノードを作る。`members` は昇格した run 5件（`run-i3277-gvhmr-local-refit-g90f45`、`run-i3277-single-view-exclusion-refit`、`run-i3277-gvhmr-boundary-joint-fit`、`run-i3277-reference-signed-heading-flip`、`run-i3277-gvhmr-yaw-penalty`）。関連付ける既存ノード（評価の D0 `run-i2743-player-motion-d0`、`run-meiji-player-motion-ablation` など）は関係で張る。本文から `report.md` へ相対リンクする。`summary_impact` を判断し、必要なら `knowledge/summary.md` を直す（文字数の上限を守る）。
4. **最終の state.md・hypotheses.md**: state.md を終了の状態に上書きする（現在の best、停止理由、最終報告へのリンク、記録PR #3424）。hypotheses.md の各仮説の状態が最終の判断と合っているか確かめ、合わなければ直して報告する。ledger.md・experiments の結論と数値は変えない。
5. **検証**: `kg_validate.py --check-summary --base-ref origin/main`、`kg_repro_paths.py`。直前に `origin/main` を取り込んでから行う（ノード番号の重複を避ける）。
6. commit・push する。PR #3424 は draft のまま。本文に `Closes #3308` と `## 実行証拠`（json 1つ、現HEAD、実行したコマンドと結果）を書いた本文案を報告に含める（本文の更新と ready は親が行う）。
7. 報告: 現HEAD、report.md の要点、group ノードの ID、summary.md の変更の有無、hypotheses.md を直したか、検査の結果。

## 守ること
- 研究記録の結論・数値を変えない。誤りに気づいたら直さずに報告する（hypotheses.md の状態の整合だけは直してよい）。
- コード（`src/`）は変えない。GPU・test のデータは使わない。
