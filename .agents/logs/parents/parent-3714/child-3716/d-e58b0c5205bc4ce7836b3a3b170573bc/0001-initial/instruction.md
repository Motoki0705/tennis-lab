# 委任: 子 #3716 事実台帳の契約と投影

親 #3714 の本文（目的、合意事項、読み出し方3つ）と子 #3716 の本文を先に読む。#3716 の Acceptance checklist が受入条件。

## 進め方

1. まず既存の保存内容を調べる。`src/tennis_scene/analytics/README.md`、`db/models.py`、`statistics_confirmation.py`、`practical_estimates.py` と `practical.v1` を作っている統計の箇所、`point_outcome/sequence/`、`src/tasks/event_vlm/db_qa/generator.py` の除外条件を読み、事実の種類ごとに「確定の条件」「保留理由の語彙」「保留時に取れる第1候補の出どころ」「依存する事実」を表にする。表は PR の説明と README に入れる。
2. 記録の契約と投影を `src/tennis_scene/analytics/facts/` に実装する。事実の種類ごとに投影の関数を分け、1つの巨大な関数にしない。
3. 専用 DB を作って V6 を取り込み、件数表と `practical.v1` との照合表を出す。

## 設計の指定

- `decision=confirmed` は、その事実が現在 DB 上で解決済みとして保存されていること（例: 打者 `resolution_status=resolved`、`landing_result` が in/out の確定値で着地が `observed`、サーブ `result!=unknown`、`winner_team` が非 NULL で保留なし）。指標ごとの「独立な分母か結果依存か」（`CONFIRMATION_POLICIES`）は統計側の判断で、台帳の `decision` には入れない。確定の条件は事実の種類ごとに README に書く。
- `db_qa` の現行の除外条件（`adopted_in_v4=false`、`in_point=false`、`landing_source_kind!="observed"`、`landing_result="uncertain"`、`serve.result="unknown"`、`terminal_cause in ("unknown","other")` など）で落ちる事実は、台帳では保留か対象外のどちらかとして理由コードつきで表す。対象外（その事実がそもそも成り立たない。例: ポイント外のバウンド）は `held` と区別する。
- 保留の `prediction` は保存済みの根拠の第1候補だけを使う。新しい推定器は作らない。第1候補が取れない保留は `prediction` を空にして理由を残す。
- 同じ物理的な事実が複数クリップに重なる場合（`MatchPointId`、重複クリップ）は、記録を分けたまま同一性のキーを持たせる。
- モード（`gt` / `hybrid` / `auto` / `annotated_sequence` / `reviewed_sequence`）に依存しない読み出しにする。スコープに無いテーブルは「その事実の記録が0件」になり、欠落を別の値で埋めない。
- 既存の統計・QA・Web API の実装と出力は変えない。

## 実データ

- `src/tennis_web/deployment/README.md` と `build-v6.sh` の手順で、専用コンテナ `tennis-lab-3714-v6`（所有者ラベル `parent-3714`、専用ボリューム、空いているループバックのポート）に V6 を構築する。`C16_PLAYER` は `knowledge/runs/run-meiji-v6-player-observations/repro.sh` で再生成する。出力は worktree の `outputs/` 配下に置く。
- `tennis-web-production-db` と、他の担当の `tennis-web-*` コンテナには接続しない。
- 構築に数分以上かかるコマンドは `tl parent-local-jobs start` で起動し、待機を宣言する。
- 後続の子が同じ DB を使う。コンテナ名、ポート、`OUT` の場所、`ingest_run_id`、`match_context_id`、台帳の SHA-256 を最終報告に書く。コンテナは止めずに残す。

## 許可する分岐と停止条件

- V6 の構築が既存手順どおりに通らない場合: ログで原因が入力ファイルの場所か依存パッケージの不足と確認できたら、手順書の範囲（`uv pip install --target` の overlay、`DATA_ROOT` の指定）で1回だけ直して再試行する。それでも通らなければ止めて `needs_parent` で返す。
- `practical.v1` の推定と台帳の予測が一致しない事実が出た場合: 原因が「DB に根拠が保存されておらず統計の実行時にだけ計算される」なら、その事実の予測は空にして理由 `prediction_requires_statistics_runtime` を付け、件数と該当箇所を報告する（スキーマ変更や統計の改造はしない）。
- DB に無い根拠が必要でスキーマ変更が要ると判断した場合は、実装せず `needs_parent` で理由を返す。

## 返すもの

- ready の PR（`Closes #3716`、本文は日本語）。本文に、事実の種類ごとの確定条件・保留理由・依存の表、V6 の件数表（事実の種類×decision×保留理由×連鎖の区分、split 別）、`practical.v1` との照合表、テスト結果。
- 最終報告に、PR 番号と完全な HEAD、専用 DB の接続情報（上記）、未確認事項。
