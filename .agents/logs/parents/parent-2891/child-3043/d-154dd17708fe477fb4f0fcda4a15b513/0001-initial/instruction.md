# 担当: #3043 ワーカーの終了と親の判断待ちを、待機の有無にかかわらず担当親のセッションへ届ける

## 方針（親の判断）
- **通知の対象と配送**
  - 対象: 自動再開の系列（ローカルjob・CI完了後の再開を含む）が終端に達したとき。終端は `done`・`needs_parent`・失敗・人間待ちなど。
  - 担当親への通知を記録する。
  - 配送は `review/progression_notify.py` と同じく `board.receivers.ReceiverBell` と `board.notifiers` を使う。
  - 担当・session・generationの照合も同じく行う。
  - 冪等キーは系列とrunから決める。
- **共通部品の切り出し**
  - merge進行の通知と共通化できる部分を、共通の部品に切り出してよい（この子が担当する）。
  - #3046（mainのCI失敗の通知）も、後でこの部品を使えるようにする。
- **配送できなかった通知**
  - `route_unavailable`・`receiver_not_accepting`・結果不明は、状態を保存する。
  - 次の親CLI応答、または既存の再配送の経路で届ける。
  - 結果不明を成功にしない。
- **`status` の表示**
  - 親が未対応のワーカー結果（子・worker・結果・経過時間）を表示する。
  - 何をもって「対応済み」にするか（例: `inspect-worker`・`wait-worker` の結果取得、`run-worker --resume`）を決め、READMEに書く。
- **`wait-worker` を張っている場合の扱い**
  - 親が `wait-worker` で待機中の場合に通知を重複させるかを決め、理由を報告する。
  - 重複は避けるのが望ましい。ただし、取りこぼすよりは重複を選ぶ。
- 文書: `.agents/skills/parent-session/references/workers.md` に、自動再開のrunも待機なしで通知が届くことと、通知を受けたときの操作を書く。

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
