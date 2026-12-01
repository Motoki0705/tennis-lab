# 担当: #3051 repo全体の規約テストを、ワーカーがpush前に変更ファイルに応じて実行する

## 方針（親の判断）
- **入口を作る**
  - 変更ファイル（既定は `origin/main...HEAD` の差分）から、影響する規約テストのnodeを選んで実行する。
  - 規約テストの範囲は、`scripts/ci_metrics/` のレーン定義と、`tests/e2e/development/` などの既存の規約テストから定める。
  - 規約テストを全部回しても数分以内に終わるなら、全部回す方式でもよい。その場合は所要を計測して示す。
- **選択規則を過去の失敗で確かめる**
  - 再調査で、規約テストだけの失敗が19件あった。そのうち実例のあるPRの変更ファイルで、失敗したテストが選ばれることをテストで確かめる。
  - 例: #2851、#2874 の再公開。実例は `gh run view` で特定する。
  - 選ばれなかった規約テストがPR CIで落ちた場合に、選択規則の漏れと分かるよう、選択の理由を出力する。
- **共通のワーカー指示**
  - `.agents/ops/parent/worker_prompt.md` に、push前の実行と結果の報告を短く追加する。
- PR CIのレーン選別（`lanes.json` のdeferなど）は変えない（#2609 の範囲）。

## 返すもの
ready PRの番号・完全なHEAD・検証結果。PR CIの完了前に `done` を返す。
## 親（#2891）からの共通の指示

- 親issue #2891「親ワークフロー律速」の子を実装する。最初に担当issue（`gh issue view <番号>`）と、#2891 の再調査結果 https://github.com/Motoki0705/tennis-lab/issues/2891#issuecomment-7297085196 を読む。
- 人間の合意（2026-12-01）: #3043〜#3051 を担当issueの本文どおりに実装する。担当issueの「対象外」と、#2609（PR CIのレーン選別）・#2692（GitHubの取得頻度）・#2820（wait-workerのregistry読取）の範囲は扱わない。
- 兄弟の子が並行して実装中。担当外の領域は、必要最小限の変更にとどめ、PR本文に理由を書く。
  - #3043 ワーカー終了の通知（worker_monitor・worker_followup・worker_result、`review/progression_notify.py` の配送部品）
  - #3045 判断記録の公開（decision_logs、parent/log_publication.py）
  - #3046 mainのCI失敗の通知（ci_watch）
  - #3047 共有memoryの検証日（shared_memory）
  - #3048 progressionの結び直し（merge_gate_impl・progression_backend・review_handoff・knowledge_progression）
  - #3049 ローカルjobの資源調停（local_jobs・pytest_locked.sh）
  - #3051 push前の規約テスト（scripts/ci_metrics、worker_prompt.md）
- 禁止事項
  - 共有 `.venv` の `uv sync`
  - メインcheckout（[local path]）の変更
  - systemd unitの有効化・起動・停止
  - 実運用の runtime・state（[local path] 配下）の変更
  - 実運用の親CLIの書き込み操作
  
  テストは一時ディレクトリのstateで行う。実stateの読み取りはよい。
- 静かなフォールバックを作らない。失敗・未配送・不明は、理由つきで記録・表示する。
- 受入条件のうち「実運用で再計測」の項目は、merge後に親が行う。PRには計測の方法（スクリプトまたは手順）を用意し、未実施と書く。
- push前に、変更に関係する規約テストも実行する。対象は `tests/e2e/development/` の文書・CLI境界・architecture boundaries・ライブラリのmain guardなど。
- PRの作り方
  - 本文は日本語で書き、`Closes #<担当issue>` を書く。
  - 受入条件ごとに証拠（テスト名・計測値）を示す。
  - READMEなどの文書は、AGENTS.md の住み分けに従って更新する。同じことを2か所に書かない。
- 報告にsession ID・個人のパス・トークンを書かない。

## 起動時点の兄弟の状況（親の追記）
- 前回の起動は開始前に失敗した。今回が最初の実行になる。
- #3043・#3045・#3046・#3048・#3049 はmerge済み。#3047 はmerge待ち。
- 着手前に、worktreeのbranchへ最新の origin/main を取り込む（03aa39f8 以降）。
- 親への呼び鈴・通知を送る処理は、#3043 で追加した共通の `board/parent_bells.py` を使う。同じ照合を別に実装しない。
