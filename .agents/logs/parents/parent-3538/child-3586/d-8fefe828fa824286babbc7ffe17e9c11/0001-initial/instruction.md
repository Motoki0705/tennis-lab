# 具体指示: 開発用V6 DBを bounded_single_point と人手確定の勝敗で作り直す

担当Issueの本文（目的・変更内容・対象外・Acceptance checklist）が仕様の正本。ここには親の判断と前提を書く。

## 人間の判断（2026-12-05、会話）

- 「bounded_single_pointデータベースはこれに切り替えましょう。また、勝敗については、人が確定した勝敗データを使うようにしてください。」
- 親の合意記録: 親 #3538 の合意（2026-12-05 拡張）。

## 前提と方針

- 現在の構築手順は `src/tennis_web/deployment/build-v6.sh` → `knowledge/runs/run-i3392-match-sequence-analytics/repro.sh build`（`--sequence-rules legacy`）。開発用DB（`tennis-web-dev-postgres-1`、DB `tennis_web_dev`）では、69点すべてで `winner_team` がNULL、終了原因の確定は35点。
- match sequence の規則を `bounded_single_point` に切り替える。analytics README の「Store and inspect an annotated match sequence」と sequence rules の節に従う。
- 勝敗と終了原因には、人が確定した勝敗データ（point outcome GT、`outcome-gt store` と、GT選択の `metrics generate`）を使う。V6 release と GT の pin の対応は analytics README の「Point outcome GT」の節にある。入力ポリシーの選び方（GT / Hybrid）、confidenceの下限、GT由来の勝者の入り方を調べてから決め、PR本文に根拠を書く。
- 勝者がGTから点の行（`points.winner_team` など）に入らない場合や、GTとsequenceが矛盾する場合は、APIで勝者を作り出さない。実装を止めて `needs_parent` で選択肢を返す。analyticsの規則を変える必要がある場合も同じ。
- 自動推定と人手確定を混ぜない。APIは、勝敗の根拠（例 `source: "outcome_gt"` / `"inferred"` / `null`）を点ごとに返す。frontendは、まとめ画面とポイント一覧で、人手確定であることが分かるように表示する（ラベルの文言は最小限でよい）。
- 研究用DB・他担当のコンテナ（`tennis-lab-3523-pg` など）には触れない。開発用DBは作り直してよい。実行前後で既存コンテナの状態とマウントが一致することを記録する。
- 照合: `scripts/tennis_web/verify_v6.py` を新しいDBに合わせ、APIの全指標セル、失点内訳、勝者の件数と根拠の内訳が analytics の出力と一致することを確かめる。

## 返すもの

- `main` 宛ての ready PR（`Closes #3586`）。本文に、構築の所要時間、各段階の件数（勝者が確定した点の数、終了原因の内訳、失点内訳の対象点数）、入力ポリシーとGT選択の根拠を書く。
- frontend の `npm test`・型検査・lint・`build:demo`・`test:startup`、Pythonのテスト、pre-commit、prepush を新しいHEADで通す。CI完了の確認は親に渡す。
