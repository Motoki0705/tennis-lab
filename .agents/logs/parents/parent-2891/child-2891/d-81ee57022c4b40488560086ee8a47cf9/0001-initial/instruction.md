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
## あなたの担当: 判断記録・workerログの公開とmainの前進（B2、log PRによるmain前進）

測ること:
- **判断記録（decision log）の公開**: 観測期間の `publish-decision-log` の実行（state: `[local path]`、`publication-exits/`、`publication-recovery/`）ごとに、開始〜完了の所要、`regenerating` の時間、`pending / main_advanced` で返った回数、作ったPRのrevision数・ファイル数・行数、CPU時間（記録があれば）。参考: 2026-11-30〜12-01 に #2903 の親が `publish-decision-log` を実行し、dry-run だけで10分超、本実行は50分超（コマンド側timeout 3000秒で打ち切り）、PR #3020（659件）がmergeされた後の再実行で `saved_to_main: true` になった。release（`release --ended`）がその後にさらに5件の未公開判断記録を生んだ。
- **プロファイル**: 公開の処理時間がどこで消えているか（全記録の再生成、git操作、GitHub API、Python処理）。worktree内で、副作用の無い読み取り・dry-run相当の経路（コードで確認し、GitHubやmainに書き込まない経路だけ）を `py-spy`（あれば）や `cProfile`・`time` で測る。書き込みが起きうる経路は実行せず、コードとstateの記録から推定して【推】を付ける。対象コードは `.agents/ops/decision_logs/` と `.agents/ops/worker_logs/`、README。
- **releaseへの影響**: 観測期間に `release --ended` が公開待ちで止まった件数・時間（親のtranscriptやstateから）。
- **mainの前進**: 観測期間に main を進めたPRの種類別件数（実装・worker-log・worker-log-batch・decision-log・shared-memory・knowledge記録）と前進間隔の分布。worker-log batch化（`worker-log-batch/...`）の導入前後で、log PRの件数とmain前進回数がどう変わったか。log PRが main push CI を起動するか（`paths-ignore`）、`Knowledge library` を起動するか。
- **`.agents/logs/parents/` の規模**: ファイル数・総サイズの推移（git logで日別）と、再生成コストとの関係。

改善案では、#2891本文の未決事項「workerログをmainへ公開する頻度」についても、観測から推奨を書く。判断記録の公開を「全記録の和集合の再生成」から差分・追記型にできるか、mainの前進とlivelockしない方式（例: 専用branch・別リポジトリ・append-onlyのファイル配置・mergeキュー）を、コードの制約（なぜ和集合再生成になっているか）を確かめたうえで比較する。
