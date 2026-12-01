# 担当: #3046 mainのCI失敗を検知し、原因の候補PRと担当親へ知らせ、回復を記録する

## 方針（親の判断）
- **検知・候補PR・まとめと回復の部分は、配送から独立した純粋な部品にする。**
  - 失敗の検知と失敗の署名には、`.agents/ops/ci_watch/` の既存の収集を使う。
  - 原因の候補PRは、直前に成功したSHAとの間のfirst-parentのmergeから挙げる。
  - 同じ失敗はまとめ、後続のSHAで同じテストが成功したら回復として記録する。
- **担当親への配送**
  - 既存の `board.receivers.ReceiverBell` と `board.notifiers` を、`review/progression_notify.py` と同じ照合で使う。
  - #3043 が配送の共通部品を切り出す予定なので、`progression_notify.py` 自体は変更しない。
  - #3043 の部品がmainに入っていれば、それを使う。
  - 担当親が特定できない場合は、全担当親へ要約を出す（掲示板の全員宛てなど、既存の経路から選ぶ）。
- **どこで定期的に動かすか**
  - 既存の常駐・定期処理に載せることを優先する。
  - 新しいunitが必要なら、`tl ops install` の既存の仕組みに沿って追加する。有効化は人間の判断なので、手順をREADMEに書き、報告する。
- GitHubの取得はETagや既存のキャッシュを使い、頻度を抑える。取得頻度の全体設計は #2692 の範囲なので、重なる場合はPRに書く。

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
