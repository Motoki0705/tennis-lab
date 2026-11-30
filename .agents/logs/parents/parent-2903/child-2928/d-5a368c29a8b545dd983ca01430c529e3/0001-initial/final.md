#2928 の Rust Launcher `tl` と Supervisor `tl-runtime` を実装し、[ready PR #2940](https://github.com/Motoki0705/tennis-lab/pull/2940) を作成しました。[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46280544262) は進行中です。

- ブランチ `codex/parent-2903-issue-2928-primary`、HEAD `579862e855f3ae38f442cbd8aee1cf496436125a`
- Rust の fmt・clippy、単体5件・結合10件、関連 pytest 71件、オフライン release ビルドが成功しました。pre-commit は終了0で、Python hook の対象ファイルはありませんでした。
- 一時 bare origin で、検査失敗時の active 維持、保留候補の再検査、切替と GC の競合時に旧世代が完走することを確認しました。Launcher 開始から `execve` までの250回の実測は p50 **194 µs**、p95 **332 µs** でした。

契約 v1 の公開形式に沿い、exec 時の回収競合は世代ディレクトリの共有 flock で保護しました。C3 が読む `status.json` の `pending` は `null` または `{reason, detail}` です。C5 の導入・手動復旧手順は [README](https://github.com/Motoki0705/tennis-lab/blob/579862e855f3ae38f442cbd8aee1cf496436125a/.agents/ops/native/README.md) にあります。C3 本体との結合と実ホストへの導入・有効化は C5 に引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}