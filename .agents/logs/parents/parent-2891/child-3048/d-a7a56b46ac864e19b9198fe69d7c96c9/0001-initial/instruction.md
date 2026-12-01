# 担当: #3048 再合意・base変更・作成worker不明の後も、progressionを人間のmergeなしで進めて閉じる

## 方針（親の判断）
- **先に再現する。**
  - #2919 の事例を、テスト用のstateで再現する: 再合意の後、`merge-continue` が実行根拠の変更で拒否された。
  - #2944・#2950 の事例も再現する: 作成worker未登録でgateが停止した。
- **結び直しの操作**
  - 親が明示的に実行する。
  - 新しい実行根拠と、現在のHEAD・base・閉鎖対象を照合する。
  - 受入範囲やレビュー済みの差分が変わった場合は、必要な検証から再開する。
  - 古い承認・レビュー結果を、照合なしに引き継がない。
  - 更新は、既存のcontroller lockとPR leaseの下で行う。
- **事前検査**
  - merge-knowledge・review-requestの拒否理由を、1回の呼出で全部示す読み取り操作にする。
- **旧 `parent_wait` の一覧**
  - 読み取り専用にする。
  - 実stateに対しては読み取りだけを試し、出力例をPRに載せる。
- 文書: `.agents/skills/parent-session/references/review.md`・`recovery.md` の該当手順を更新する。
- 範囲が大きいので、受入条件ごとにcommitを分けてよい。1つのPRにまとめるのが難しい場合は、最初のターンで分割案を `needs_parent` で返してよい。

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
