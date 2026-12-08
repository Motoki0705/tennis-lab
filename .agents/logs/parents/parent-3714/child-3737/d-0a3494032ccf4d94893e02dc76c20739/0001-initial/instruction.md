# 委任: 子 #3737 保留基準の見直し（採否方針と3つの読み出し）

親 #3714 の本文（目的、合意事項、読み出し方3つ、保留基準の既定値）と子 #3737 の本文を先に読む。#3737 の Acceptance checklist が受入条件。

## 土台

- main は `5e567cb426a1f67789878733ba8b0c4891c7bdca`（監査の PR #3726 のマージ）以降。台帳は `src/tennis_scene/analytics/facts/`、監査は `facts audit`（`audit.py`、`audit_cli.py`、`references.py`、`scenes.py`、`qa_exclusions.py`）。
- 監査の記録は PR #3727（マージ進行中。未マージなら branch `codex/parent-3714-issue-3718-knowledge` を読む）。`knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/` に集計 CSV、`no-candidate.md`（予測がない保留の分類）、再現手順がある。knowledge の記録は、この run を親にする。
- 修正後の監査出力（読み取り専用の入力）: `[local path]` の `{reviewed_sequence,auto}-{audit,scenes,facts}.json`。集計の SHA-256 は reviewed_sequence `61a36ddbfa23139e60c8b1d8ecf5b1f613507c799be8422c3fe9e1b1b4a72591`、Auto `76a14234bbadf76ffe28611c3f87d0c7681eac5edb73f49a7d5be15733bc198e`。
- 専用 DB（どちらも所有者ラベル `parent-3714`。行を変えない）:
  - `tennis-lab-3714-v6`（`127.0.0.1:55616`）: reviewed_sequence。`owner_team_id=1`、`ingest_run_id=1`、`match_context_id=1`。
  - `tennis-lab-3714-audit-v6`（`127.0.0.1:55618/tennis_analytics`）: Auto は `match_context_id=1`、GT 参照は `2`。
- 本番 DB（`tennis-web-production-db`）と他の担当の `tennis-web-*` コンテナには触れない。

## 監査でわかっていること（train。判定は既定の閾値）

- 緩める候補は Auto の `contact_kind`・`contact_probable`（ルール検出の接触）だけ。350/354。
- 使わない: 勝者・スコアの保留予測。reviewed_sequence の `multiple_candidates` は 5/12、10/18、9/16。Auto の `score_before_unresolved` は 6/32、`score_after_unresolved` は 3/31、`court_side_undecided` の勝者は 11/22。
- reviewed_sequence の `contact_probable` は参照と同一出典で測れない。方針の鍵に予測の出典の種類を入れる理由になっている。
- 予測がなく参照がある最大の群は `scoring_team`・`no_confirmed_scoring_anchor`（train 164件・val 38件に独立参照あり）。

## 設計の指定

- 閾値は親 issue の既定値（緩める90%以上かつ10件以上、使わない70%未満）。人間の確認で変わりうるので、方針の導出は引数で閾値を受け、方針ファイルに閾値を記録する。閾値を変えた再導出が、コードの変更なしにできること。
- 方針の導出に使うのは train だけ。val は確かめに使う。**test は採点しない**。test を1回だけ採点する仕組み（方針の SHA-256 の指定、実行記録、再採点の拒否）を作るが、実行はしない。
- 方針は構成（reviewed_sequence・Auto）ごとに導出する。同じ鍵が両方にあっても、測った構成の方針だけをその構成に当てる。
- 追加する予測は、保存済みの値から一意に決まる場合だけ出す。候補が複数残る、紐付けが一意でない、のときは予測を出さず理由を残す。予測の正誤は監査で測る。予測の追加で統計の出力を変えない（全セルの前後一致を確かめる）。
- 既存の紐付け・変換（`sequence_outcomes.py`、経路選択の共有関数）を使う。同じ判定の別実装を作らない。
- 厳格の読み出しは台帳の `confirmed` と全件一致すること。教師・実用の読み出しは、元の判断と採用の根拠を記録に残す。
- 場面 JSON は、親のアーティファクトが読んでいるキーを変えない。方針の判定は追加のキーとして入れる。出力は `outputs/issue-3737/` に置く。

## 進め方

- ブランチとワークツリーは親 CLI が用意したものを使う。PR は main を base にし、本文に `Closes #3737` を書く。knowledge の記録は別の記録専用 PR（`Refs #3737, #<実装PR>`）にする。
- PR CI は使わない。対象テスト、analytics・PostgreSQL・db_qa の回帰、push 前の規約検査、Ruff、mypy を通してから push する。pytest は他の作業と重ならないようにする。
- 最終報告に書くもの: 両 PR の番号・完全な HEAD、2構成の方針ファイルの SHA-256 と判定の一覧（群、件数、正解率、判定）、追加した予測の件数と正解率、事実の種類ごとの厳格・教師・実用の採用数と誤り数（train・val）、#3694 の4項目の表の要約、統計の全セルの前後一致、出力ファイルの場所と SHA-256、未確認の事項。

## 停止条件

- 追加した予測で統計のセルが1つでも変わった場合は、その予測の追加を止めて原因を報告する。
- 厳格の読み出しが台帳の確定と一致しない場合は止めて報告する。
- 受入条件・範囲の変更が要ると判断したら、`needs_parent` で観測結果と必要な判断を返す。
