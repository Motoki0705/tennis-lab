# 担当: #3049 ローカルの重いjobをホスト全体で調停し、CPU飽和とメモリ不足による監視の停止を防ぐ

## 方針（親の判断）
- **過去の経緯を先に確かめる。**
  - `pytest_locked.sh` は、もともとpytestを直列化していた。commit cb7793d0e「Allow pytest runs concurrently across parent sessions」で、host全体のlockを外した。
  - このcommitと関係issue・PRを読み、lockを外した理由（待ちの長さ、デッドロックなど）を確かめる。
  - 単純な直列化には戻さない。CPU・メモリの見込みに基づく枠（例: pytestの `-n` の合計に上限を設ける）で調停する。
- **枠の待ちは見えるようにする。**
  - 枠を待っている状態を、`status` とjob記録に理由つきで表示する。
  - 静かに待たせ続けない。
- **計測**
  - ピークの再現条件は、pytest `-n 8` 1件と `-n 4` 2件の相当。
  - 他のワーカーも動いている時期なので、計測時のホスト全体のload・PSI・swapを、改善の前後で同じ条件として記録する。
  - 条件がそろわない場合は、その旨を報告する。
- **監視サービス**
  - メモリ不足で監視サービスが先に止まらないよう、user serviceの設定を見直す場合は、unitファイルの変更までにとどめる。
  - 実ホストへの反映（daemon-reload・再起動）は、人間の判断として報告する。
- 長時間の計測は `tl parent-local-jobs start` で起動し、`waiting: local` を宣言する。

## 返すもの
ready PRの番号・完全なHEAD・検証結果と、改善前後の計測値。PR CIの完了前に `done` を返す。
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
