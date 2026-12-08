# 委任: 子 #3752 統計の採否を事実台帳の読み出しに一本化する

親 #3714 の本文と子 #3752 の本文を先に読む。#3752 の Acceptance checklist が受入条件。

## 土台（共通）

- main は `d547c289eb7d9a5cf352f29532e0629f86fdfacc`（PR #3749 のマージ）以降。台帳は `src/tennis_scene/analytics/facts/`。方針は `facts/policy.py`、3つの読み出しは `facts/readings.py`、追加の予測は `facts/saved_predictions.py`、監査は `facts audit`。
- 明治 V6 の固定出力（読み取り専用の入力）: `[local path]` に、2構成の `*-policy.json`、`*-facts.json`、`*-strict.json`、`*-teacher.json`、`*-practical.json`、`*-comparison.json`、`*-statistics.json`、`*-scenes.json` がある。方針の SHA-256 の先頭は reviewed_sequence `23e9979941f0a732`、Auto `3cfbc5acc059dddf`。
- 既定の閾値（90%・70%・10件）での方針: reviewed_sequence は `relax` なし、`reject` は勝者・勝者ペア・得点前後スコアの `multiple_candidates`（`match_sequence`）、`estimate` は着弾・サーブ結果・勝者ペアの4群。Auto は `relax` が `contact_kind`・`contact_probable`（`rule`、350/354）、`reject` が勝者とスコアの3群。A/B の割当の予測は参照と同一出典と分かり、保留のまま。閾値は人間の確認待ちで、方針ファイルは差し替えうる。方針を引数またはファイルで受け、コードに判定を埋め込まない。
- knowledge の記録: `knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/`（監査）、`knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/`（方針。PR #3750 がマージ進行中で、未マージなら branch `codex/parent-3714-issue-3737-knowledge` を読む）。新しい run はこれらを親にする。
- 専用 DB（所有者ラベル `parent-3714`。行を変えない。書き込みが要る検証は自分で別のコンテナを同じラベルで作る）:
  - `tennis-lab-3714-v6`（`127.0.0.1:55616`）: reviewed_sequence。`owner_team_id=1`、`ingest_run_id=1`、`match_context_id=1`。
  - `tennis-lab-3714-audit-v6`（`127.0.0.1:55618/tennis_analytics`）: Auto は `match_context_id=1`、GT 参照は `2`。
- 本番 DB（`tennis-web-production-db`）と他の担当の `tennis-web-*` コンテナには触れない。
- 統計の経路選択と紐付けは共有関数（`point_outcome/sequence/selection.py`、`sequence_outcomes.py`）を使う。同じ判定の別実装を作らない。静かなフォールバックを作らない。

## 進め方（共通）

- ブランチとワークツリーは親 CLI が用意したものを使う。PR は main を base にし、本文に `Closes #<子issue>` を書く。knowledge の記録は別の記録専用 PR（`Refs #<子issue>, #<実装PR>`）にする。
- PR CI は使わない。対象テスト、影響範囲の回帰、push 前の規約検査、Ruff、mypy を通してから push する。
- test split の正誤は採点しない。
- 受入条件・範囲の変更が要ると判断したら、`needs_parent` で観測結果と必要な判断を返す。

## この子の指定

- 現行の `readings.py` の実用の読み出しは `estimate` までを含む。この子で「正解率を測れなかったが予測を持つ保留」を未検証の推定として加え、採用の根拠の区分（確定・方針で採用・測定済みの推定・未検証の推定）を記録に持たせる。`reject` と、予測がない保留は入れない。
- 厳格の全10,060セルのバイト一致が最優先。一致しないセルが出たら、その置き換えを止めて原因を報告する。
- 実用の差分は `practical.v1`（現行の `filters.confirmation_evidence.practical_estimate`）とのセル単位の比較で出す。「値あり→値なし」になるセルは、原因の群を必ず付ける。`practical.v1` が採用していて台帳に対応する予測がない観測が見つかったら、黙って落とさず、件数と種類を報告する（台帳に予測を足すか、対象外にするかは親が決める）。
- Web（`src/tennis_web/backend/schemas.py`、`snapshots.py`、frontend の `openapi.generated.ts`・`types.ts`・テスト）は、任意フィールドの追加と版・出典語彙の更新に限って変えてよい。画面のコンポーネントは変えない。Web の backend・frontend のテストを実行する。
- 親が前後比較のアーティファクトを作る。次の集計を JSON で `outputs/issue-3752/` に置く: 3構成の統計セルの内訳（値あり・参考値・区間・算出不可の件数）の前後、実用のセル差分の区分別・原因別の件数、区間と未確定の点の数を持つ率のセルの一覧（セルの名前、値、下限、上限、未確定の点の数）。
- 最終報告に書くもの: 両 PR の番号・完全な HEAD、厳格のセル一致の結果、実用の差分の要約、統計側に残した判定の一覧、Web のテスト結果と OpenAPI の差分、出力の場所と SHA-256、未確認の事項。
