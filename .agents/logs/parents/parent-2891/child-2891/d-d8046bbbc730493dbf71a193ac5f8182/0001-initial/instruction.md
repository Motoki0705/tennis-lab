# 親ワークフロー律速の再調査（#2891）— 共通の指示

## 背景
- 親issue #2891 は、2026-11-29 16:45〜17:05 JST に並行する親セッションを調べ、律速を B1〜B9 として起票した（本文を `gh issue view 2891` で必ず読む。コメント2件も読む）。
- その後、#2903（親CLI更新基盤: Rust Stable Core `tl`[local path]`tl-runtime`、不変の実行世代、自動更新、registry storeのRust化）が 2026-11-30〜12-01 に完了し、`ci-merge-no-post-merge-wait`（PR CI成功後はmainを取り込まずmergeし、merge後のmain CIを待たない）もマージされた。worker-logは `worker-log-batch/...` のbranchでまとめて公開されている。
- 今回の目的は、**現在の本当のボトルネック**を実データで再測定し、B1〜B9 のうち「解消済み」「残存」「悪化」と「新規」を分けること。推測ではなく測った数値で示す。推測を書くときは【推】を付ける。

## 観測期間と比較
- 主な観測期間: 2026-11-29 17:00 JST 〜 調査時点（約40時間）。必要なら 11-30 12:00 JST 以降（#2903の世代運用が始まった後）を別集計する。
- 比較の基準: #2891本文の数値（2026-11-29時点）。同じ指標を同じ方法で測り、前後を並べる。
- 時刻はJSTで書く（GitHubのUTCは変換する）。

## 使ってよいデータ（読み取りのみ）
- GitHub: `gh run list/view`、`gh pr list/view`、`gh api`（GETのみ）。リポジトリは Motoki0705/tennis-lab。
- 親の共有state: `[local path]`（progressions・worker-runs・local-jobs・decision-logs・worker-logs・merges・registry.json など）、`[local path]`、`[local path]`（世代・status）、`[local path]` など。
- 親のtranscript: Claude Code は `[local path]`、Codex は `[local path]`（あれば）。大きいので必ずスクリプトで抽出する（全文を読まない）。
- コード: このworktreeの `.agents/ops/`・`.github/workflows/`・`.agents/skills/parent-session/` と各README。原因はコードの位置（`path:line`）で示す。
- `journalctl --user`、`systemctl --user list-units/status`（読むだけ）、`[local path]`、`uptime`。

## 禁止事項
- 書き込みを伴う親CLI操作、`gh` の書き込み（コメント・PR作成・rerun・merge）、systemdの操作、共有 `.venv` の `uv sync`、メインcheckout（`[local path]`）の変更、runtime・stateファイルの変更をしない。
- commit・push・PR作成は不要（調査だけ）。集計スクリプトと中間データは、このworktreeの未追跡ディレクトリ `.worktree-outputs/i2891/` に置く。
- 報告にsession ID・個人のパス・トークンを書かない（issueに転記する前提）。親issue番号・PR番号・run IDは書いてよい。

## 報告の形式（最終メッセージ）
日本語で、次の順に書く。
1. **結論**: 担当範囲で、いま時間を最も消している箇所トップ3と、その根拠の数値。
2. **ボトルネックごとの表**: ID（B1〜B9または新規N1…）、状態（解消・残存・悪化・新規）、改善前の値、現在の値、観測期間、データ源。
3. **各ボトルネックの詳細**: 観測（数値・具体例のPR/run番号）、原因（コード位置または設定）、【推】の区別。
4. **改善案**: 律速ごとに、何を変えるか、期待する効果（何の指標がどれだけ下がるか）、変更範囲（ファイル・モジュール）、依存関係、リスク。既存issue（#2609・#2692・#2820 など）・マージ済みPRと重なる場合は明記する。
5. **ボトルネックではなかったもの**（測って小さかったもの）。
6. **集計の再現方法**: 使ったスクリプトのパス（worktree内）と入力。
時間の目安は90分以内。全部を測りきれない場合は、測れた範囲と未測定の項目を分けて報告する。
## あなたの担当: CI と merge 経路（B1・B6・hosted runner側のB7）

測ること:
- **main push CI**: 観測期間の main への merge commit 数と、`CI`・`Knowledge library` の push run の結果（成功・失敗・取消・開始前取消）。attemptごとに数える（`gh api repos/{owner}[local path]` か jobs）。`concurrency` は `.github/workflows/ci.yml` を読む。
- **mainが赤い時間**: main push CI が失敗していた区間（最初の失敗SHA〜次の成功SHA）の長さと回数、原因テスト、原因となったPR（どのmergeで壊れ、どのPRで直ったか）。参考: 2026-11-30 に `tests/e2e/agents_ops/test_decision_capture.py`・`test_architecture_boundaries.py`・`explain_html/test_browser.py` などで main CI が失敗している。
- **mainの赤がPRに与えた影響**: その区間にPR CIが同じテストで落ちた件数、親やgateの自動修正が「main起因の失敗」を直そうとした往復（progressionのattemptやworker runのrepair）。
- **merge gate の現在の挙動**: `ci-merge-no-post-merge-wait`（#2891の11/29マージ）の後、merge後に main CI を待つか、`main_ci_cancelled_before_start` の `parent_wait` は観測期間に何件か。`.agents/ops/review/` のコードで確認する。
- **PR CI**: 観測期間の実装PR（worker-log・decision-log・memory・記録専用を除く）について、PRあたりのrun数、失敗・新pushによる取消・rerun、失敗理由の分類（規約テスト・repo全体テスト・PR固有）。ready → merge の所要（中央値・p90）と、その内訳（CI待ち・レビュー・修正往復）。
- **正式レビュー**: 観測期間の件数、判定の割合（major/approve）、所要、major時のレビュー開始→mergeの所要。`[local path]` と progressions を使う。
- **hosted runner**: 同時実行ジョブ数の最大、CPU tests の queue待ち（job作成→開始）の分布。

改善案では、#2891本文の「未決事項: merge後のmain CIを確かめる方法」に対し、観測から推奨する方式（全SHA検証・最新SHAで祖先を代替・mainの失敗を別の仕組みで通知 など）とその根拠を書く。
