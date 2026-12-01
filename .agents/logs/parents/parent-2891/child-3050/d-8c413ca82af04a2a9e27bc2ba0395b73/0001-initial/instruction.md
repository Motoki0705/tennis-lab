# 担当: #3050 review-request と create-child の所要を区間別に計測し、律速の区間を短くする

## 方針（親の判断）
- **既存の計測を土台にする**
  - `PARENT_METRICS_FILE`（schema 2、`.agents/ops/parent/metrics.py`、README「計測」）は、すでに次を区間別に記録している: github.* のendpoint、lock、subprocess、import、state file。
  - まず、これで「GitHub・lock待ち・公開処理・ローカル処理」に分けられるかを確かめる。足りない区間（例: 証拠Issue・判断記録・ログの公開処理、review runの準備）だけを計測点として足す。
- **実ホストの記録**
  - 親は、実運用の `review-request`・`create-child` を `PARENT_METRICS_FILE` 付きで実行し、次のファイルに1行ずつ追記している（読み取りだけ可）。
    - `[local path]`
  - 改善前の記録が足りなければ、読み取りの操作を実ホストで計測してよい。対象は `status`・`review-preflight`・`merge-status`・`merge-parked` などで、記録はworktree内の一時ファイルに出す。
  - 実運用の書き込み操作（`review-request`・`create-child`・`agree` など）は実行しない。
- **短縮と比較**
  - 最も大きい区間を特定し、短くする。
    - 候補の例: 既知の証拠Issueへの取得経路、条件付きGETの利用、不要な再取得の削除、直列のGETの整理。
    - 結果を変えないこと（同じ照合・同じ拒否）をテストで示す。
  - 改善前後を同じ条件で比べる。
    - `tests/benchmarks/agents_ops/parent_profile.py`（fake GitHub）での比較を使う。
    - 実ホストでは、`review-request` と同じGitHub読み取りを使う `review-preflight` などで比べる。
  - merge後の実運用での各3回の計測は、親が行う。そのための集計手順（スクリプトまたはコマンド）をPRに用意する。
- **範囲**
  - GitHubの取得頻度・レート制御は #2692、wait-workerのregistry読取は #2820 の範囲で、扱わない。
  - 変更がこれらと重ならないことを、両issueへの参照つきでPR本文に書く。

## 返すもの
ready PRの番号・完全なHEAD・改善前後の計測（区間別）・検証結果。PR CIの完了前に `done` を返す。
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
- この担当は今回が最初の実行になる。
- #3043・#3045・#3046・#3048・#3049 はmerge済み。#3047 もmerge済み。#3044・#3051 は実装中。
- 着手前に、worktreeのbranchへ最新の origin/main を取り込む（03aa39f8 以降）。
- 親への呼び鈴・通知を送る処理は、#3043 で追加した共通の `board/parent_bells.py` を使う。同じ照合を別に実装しない。
