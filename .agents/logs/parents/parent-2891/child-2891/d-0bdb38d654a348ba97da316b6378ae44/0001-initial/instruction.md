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
## あなたの担当: progression・merge確認・親CLIの失敗（B3・B5・B8）

測ること:
- **progressionの状態**: `[local path]` の観測期間に更新されたものを、最終状態（completed・parent_wait・running 等）と `parent_wait` の理由コード別に数える。古いもの（11-29以前に更新が止まった parent_wait）は「放置残り」として別に数える。
- **人間mergeへの逃げ**: 観測期間にmergeされた実装PRのうち、merge gate（自動）でmergeされたものと、人間・親の手動でmergeされたもの（`gh pr view --json mergedBy` と progression の記録の照合）の件数。手動mergeの理由（直前の parent_wait 理由）。
- **B3の各経路の現状**: 再合意（agree）後の `progression execution authority changed`、stacked PRのbase付け替え、self-taskのstop後の `target_stopped`、CLIを迂回したresume、手動merge後の `release --ended` の拒否、merge-knowledge の事前一括検査。それぞれ #2891本文の後に修正PRがmergeされたか（`gh pr list --search` とコード）を確かめ、観測期間に再発したか数える。
- **B5**: `review requires related open PRs` や standalone→親issue移行の発生件数。
- **B8 親CLIの所要と失敗**: 現在の世代（`tl-runtime status`）で、読み取り専用の `tl parent --repo Motoki0705/tennis-lab --parent 2891 status` を `PARENT_METRICS_FILE` 付きで3回実行して壁時計・CPU・GitHub待ちを分解する（このコマンドは読み取り専用。他の親CLI操作は実行しない）。親のtranscriptからも `tl parent` 各操作の所要（ツール呼出の開始〜結果）を操作別に集計し、#2891本文の値（status 27〜54秒、delegate 120〜126秒、review-request 159〜301秒、register 74〜96秒）と比べる。非ゼロ終了の理由別件数（`registry changed`・`parent registry changed during GitHub retrieval; retry`・`registry_mismatch`・`GitHub pages remained inconsistent` 等）と、親が自前のretryで包んだ回数。GitHubの304応答が出ない件（#2891のコメント2）を、`.agents/ops/` のHTTP層のコードと実測で確かめる。
- **registryの古い担当**: `registry.json` で status=active のまま、session が何日も動いていない親の件数（例: #1216・#1329 など）。これが launch枠・掲示板・表示・lock に影響するか。

改善案では、progressionが「通常の操作で壊れる」経路ごとに、人間mergeなしで完了させる設計（状態の再束縛・base変更の追従・手動merge後の後確認経路など）を、コード位置を挙げて書く。#2820（wait-workerのregistry_mismatch）と重なる部分は明記する。
