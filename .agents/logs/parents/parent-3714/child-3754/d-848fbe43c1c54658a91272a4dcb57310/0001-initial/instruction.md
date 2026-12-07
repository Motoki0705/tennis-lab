# 委任: 子 #3754 db_qa を事実台帳の教師の読み出しから生成する

親 #3714 の本文と子 #3754 の本文を先に読む。#3754 の Acceptance checklist が受入条件。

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

- QA は reviewed_sequence の構成（`build-v6.sh` と同じ。専用 DB `tennis-lab-3714-v6`）から生成する。教師にするのは、台帳の確定と、方針が `relax` の保留。いまの reviewed_sequence の方針に `relax` はないので、新版の教師は確定だけになる見込み。それでも、採否を台帳に一本化することと、設問から台帳の記録 ID をたどれることがこの子の成果になる。方針ファイルが差し替わったら、コードを変えずに教師が増えること。
- 現行の `db_qa` の CLI はパスの初期化で止まることが監査で報告されている（#3718 の最終報告。同じ生成関数を直接呼んで1,993問を照合した）。原因を確かめ、この子で直す。
- 旧版（1,993問: train 1,574・val 419）と新版の差を、設問単位で対応づけて出す。旧版にあって新版にない設問は、台帳の判断と保留理由ごとに数える（例: `tier3_uncertain` だった `probable` 接触由来の設問）。新版にだけある設問も原因ごとに数える。旧版の設問数が大きく減る種類があれば、その理由と件数を報告の先頭に書く。
- 監査の `qa_exclusions`（`facts/qa_exclusions.py`）は、設問の生成条件と共有する形になっている。生成側を変えるときは、この共有を保つ。
- #2750・#3696 が旧版のデータセットを読む経路（ファイルの場所、読み込みコード）を調べ、壊れないことを確かめる。旧版の生成コードを消すと再現できなくなる成果物があれば、消さずに `needs_parent` で報告する。
- 親が前後比較のアーティファクトを作る。次の集計を JSON で `outputs/issue-3754/` に置く: 種類別・split 別の設問数の前後、増減の原因別の件数、種類別の参照との一致率（照合数・一致数。方針で採用した保留に由来する設問を分ける）、#3694 の項目4の14件の記録ごとの前後。
- 最終報告に書くもの: 両 PR の番号・完全な HEAD、設問数の前後、一致率、旧版の再現の確認結果、QA 側に残した条件の一覧、出力の場所と SHA-256、未確認の事項。
