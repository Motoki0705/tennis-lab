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
## あなたの担当: 親セッションの時間配分・ホスト資源・更新経路（B4・B7ローカル側・B9、全体像）

測ること:
- **親セッションの時間配分**: 観測期間に動いた親のtranscript（Claude Code は `[local path]` のうち観測期間に更新されたもの。対象の親issueは `[local path]` の session と照合する。例: #2742・#2743・#2748・#2903。agy・Codexの親もあれば含める）について、#2891本文と同じ方法で時系列を再構成する: 人間の発話、ツール呼出の所要時間、5分を超える空白、外部待ち（CI・ワーカー・レビュー・公開・sleep/wait系）で無操作だった割合、親CLI（`tl parent ...`）に費やした壁時計の合計と割合、retryで包んだ呼出、`--help`の参照回数、compaction回数、親が直接読んだ大きな出力（スクリーンショット等）。
- **担当開始から最初の本作業子に着手するまで**の時間（#2891の完了条件①）と、**外部待ちの割合**（同②）を親ごとに出し、11-29の値（#2708 74%、#2711 79%、#2775 93%、#2741 4h24m、#2742 4h05m）と並べる。
- **人間待ち**: 親が人間に質問してから回答までの時間、その間に止まった作業。auto modeの権限確認で止まった時間。
- **ホスト資源（B7ローカル）**: 観測期間の load average・CPU/IO PSI・swap・同時に走ったpytestやワーカー数を、残っている記録（`[local path]` 配下の監視ログ、ops-report、journal、local-jobs）から集める。現在値も測る。`pytest.lock` や `isolated-cpu-tests.lock` がホスト全体で直列化しているか、コードで確認する。
- **更新経路（B4）**: `[local path]` の観測期間の実行結果（skip件数と理由）、メインcheckoutの origin/main からの遅れ、`[local path]` の世代の有効化時刻と merge からの遅れ。旧コードで動き続けているプロセス（`tl ops legacy` は読み取り専用なので実行してよい）。
- **ワーカー**: 観測期間の worker run（`parent-sessions/worker-runs/`）の件数・所要分布・完了率・同時実行数、ワーカーが0本だった時間の割合。累積input tokenが大きいresume連鎖。
- **dispatcher・自律親**: 観測期間に自律親（dispatcher起動）が動いたか、動かなかったならその理由（`[local path]`・`d-capacity/`）。

改善案では「親1件あたりの壁時計のうち何が何割か」を内訳で示し、最も大きい塊から順に、それを減らす変更を書く。#2891本文の未決事項「途中で人間に聞く質問の扱い」と「git-syncの更新方法」についても観測から推奨を書く。
