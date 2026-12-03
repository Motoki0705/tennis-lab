# PR #3219: 正式レビューの前に Codex TUI パッチのビルドとテストを済ませる

報告にあった「TUIクレートのビルド・テストが残っている」を、正式レビューの前に片付ける。正式レビューは1回で確定し、approve とCI成功でそのままマージに進む。そのため、PRが配る成果物（`codex-0.163.0-terminal-clear.patch`）は、レビューの前にローカルで検証を終えておく。

## 前提（親が確認した事実）

- このマシンで使っているCodexは公式の配布版（`[local path]` → `[local path]`）で、パッチは当たっていない。`CODEX_TUI_SESSION_CLEAR_COMMAND` もどこにも設定されていない。パッチ版のTUIは本番で使われていないので、実機での再開確認とバイナリの差し替えは、この段階では行わない。
- Codexのcheckoutは `[local path]` にある。その下に、以前のパッチ検証で使ったworktree `.claude/worktrees/herdr-clear-session`（branch `fix/herdr-clear-session`）がある。

## やること

1. `[local path]` から、`rust-v0.163.0` を基点に新しい専用worktreeを `[local path]` の下に作る。既存のworktreeとmainの変更は上書きしない。ビルドを速くするため、既存のworktreeのCargo target directoryを読み取って再利用してよい。ただし、既存worktreeのソースは変更しない。
2. herdr_labels README の「パッチの再現」の手順でパッチを当てる。そのうえで次を実行し、結果を記録する。
   - `RUST_MIN_STACK=8388608 cargo test -p codex-tui --profile dev-small --locked -- --test-threads=2`
   - `cargo build -p codex-cli --profile dev-small --locked`
   - 失敗したらパッチを直し、PRに反映する。
3. TUIのテストが、clearとresumeのpayload、clearの成功・失敗、通知の失敗、new・compactで表示を保つことを検証していることを確かめる。足りなければ、パッチの中のテストを補う。
4. 次の旧版との組み合わせを確かめ、PR本文に書く。
   - 旧パッチのTUI（clearだけを送る）と新しいcallbackの組み合わせ。新しいcallbackは、clearで旧threadへの配送を保留する。旧TUIは同じ会話の再開でresumeを送らない。この場合に保留した掲示板通知が永久に残らないか。残るなら、どの操作（`register`、次の入力のhookなど）で回収されるか。
   - 公式版（パッチなし、callbackなし）のCodexで、複数担当のセッションの表示・配送が従来どおり動くこと。
5. PR本文の「実行証拠」と「残る確認」を更新して、同じPRへpushする。実機での再開確認は、パッチ版TUIを導入するときに人間と時期を決める項目として、「残る確認」に残す。

## 引き渡し

コード（パッチを含む）を変更した場合は、ローカル検証とpre-commitを通してcommitし、`scripts.ci_metrics.prepush` を実行してからpushする。cargoのtest・buildの結果（件数・所要時間・失敗と修正）、4の確認結果、新HEADの完全SHAを報告し、`state: "done"` を返す。cargoのビルドが環境の理由（依存の取得、ディスク、ツールチェーン）で実行できなければ、試した内容と原因を付けて `needs_parent` で返す。
