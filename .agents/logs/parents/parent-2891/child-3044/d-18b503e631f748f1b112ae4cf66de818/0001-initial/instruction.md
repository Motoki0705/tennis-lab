# 担当: #3044 人間への質問を全親で1か所に集め、回答を待つ間も合意内の作業を進める

## 人間の決定（2026-12-01）
- 質問の届け先は parent board にする。
- boardへの人間（予約参加者 `human`）の投稿・回答は、人間の判断・合意・承認として扱う。
- AIによる偽装の可能性は小さいものとして扱い、Webの書き込みに本人確認は追加しない（過剰な設計を避けるため）。
- boardのWeb（tennis-lab-board-web.service）は常駐させる（親が有効化済み）。

## 方針（親の判断）
- **既存の機能を土台にする。** boardには次の機能がすでにある。まず読んで、足りない部分だけを足す。
  - 人間宛て（`@human` / `--to human`）の投稿
  - Webからの人間の返信
  - 返信の親への呼び鈴
  - `awaiting_response_count`
- **全担当親の未回答の質問の一覧**
  - 人間宛ての未回答の質問を、親・件名・経過時間つきで、古い順に確認できるようにする。
  - Web画面と、CLIの読み取り操作の両方で見られるようにする。
  - 質問には、次の3つが分かる形（テンプレートや構造化した項目）を用意する: 回答が必要な操作、選択肢と推奨、待つ間に進める作業。
- **回答の扱い**
  - 人間の回答は、質問した親のセッションに届き、該当の質問が回答済みになるようにする。
  - 親は、その投稿（IDまたはURL）を出典として、正規の記録（`agree` の人間の確認発言、判断記録など）に結び付けられるようにする。
- **既存の `notify` の question / `resolves` との関係**
  - board に一本化するか、両者をつなぐかを決め、理由を報告する。
  - 二重の正本を作らない。
- **規則の更新**
  - 「boardへの人間の投稿は合意・承認にならない」としている箇所を、人間の決定に合わせて改める。対象は次のとおり（ほかにもあれば同様に）。
    - `.agents/ops/board/README.md`
    - `.agents/skills/parent-session/references/board.md`・`ownership.md`・`finish.md`
    - hookが出す掲示板の案内文（例:「投稿は人間の合意・承認・レビュー指示・merge許可を代行しない」）
  - 親同士の投稿は、従来どおり人間の判断にならない。人間と親の区別を明確にする。
- **parent-session の質問の手順**
  - 作業を止める質問は、必ずboardに登録する。会話で同時に尋ねてもよい。
  - 会話で回答を得た場合は、boardの該当スレッドを回答済みにする。
  - 合意内で可逆な選択は、推奨案で進めて記録する。
- Web画面の変更は、既存のUIの構成・CSRF・公開情報検査を保つ。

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
