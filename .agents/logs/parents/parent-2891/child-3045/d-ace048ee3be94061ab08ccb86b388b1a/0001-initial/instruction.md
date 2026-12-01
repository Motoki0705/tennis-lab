# 担当: #3045 判断記録の公開を記録数とmainの前進に強くし、release --ended を公開で待たせない

## 方針（親の判断）
- 調査で分かっていること（担当issueと再調査コメントにある）
  - `journal.py:344–373` の記録ごとの全件読直し・再検証・書直しを、`publication.py:464–503` が記録ごとに呼んでいる。#3020 では、約80分のうち54分がこれだった。
  - Gitのスナップショットは、17,273ファイルを `cat-file` 1回ずつで読み、118.7秒かかった。
  - `publication.py:795–849` は、ログ配下の木が変わっていないmainの前進でも版を作り直す。27回中5回がこれに当たった。
- 最初に、#3020 相当の固定入力（実stateのコピーまたは合成）で計測の土台を作り、改善の前後を同じ条件で比べる。
- 守ること
  - 公開の契約（README・索引・逆参照の形式）を変えない。
  - 途中停止からの再開・重複防止・担当世代の照合を保つ。
  - 生成結果は現行方式とバイト一致させ、テストで確かめる。
- `release --ended` の変更
  - 終了の確定と残件の保存までを行い、公開は既存の明示再開の経路で完了させる。
  - 応答に、残件と再開の操作を明示する。
  - 文書（`.agents/skills/parent-session/references/finish.md` など）の手順も合わせる。
- 速くするための実装言語は任せる。Pythonで受入の目標に届かない場合は、Rust（`native/`）も選べる。その場合は理由を報告する。

## 返すもの
ready PRの番号・完全なHEAD・検証結果と改善前後の計測値。PR CIの完了前に `done` を返す。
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
