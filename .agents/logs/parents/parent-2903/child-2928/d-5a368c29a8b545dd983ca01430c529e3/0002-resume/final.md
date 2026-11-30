正式レビューの5件を [PR #2940](https://github.com/Motoki0705/tennis-lab/pull/2940) に反映しました。ブランチは `codex/parent-2903-issue-2928-primary`、新しい HEAD は `690555843a4e6b71e7bd9cedc514cf0063648d7c` です。[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46283182169) は進行中です。

| 指摘 | 対応と回帰試験 |
|---|---|
| 補助 Launcher と GC | 世代ディレクトリの FD を直接の子へ継承し、device・inode を照合します。`auxiliary_launcher_inherits_the_guard_while_waiting_for_gc`、`launcher_rejects_closed_or_mismatched_generation_descriptors` |
| 入口と検査モジュール | 実行前に選択ツリー内のソースを確認します。`launcher_rejects_modules_absent_from_selected_tree`、`supervisor_rejects_verifier_absent_from_selected_tree` |
| native 宣言の変更 | 正規化した宣言の SHA-256 を同等判定に加えました。`native_declaration_only_change_is_not_equivalent` |
| 停止中の復旧 | `enable --generation <id>` で別の互換世代を再検査して復旧できます。`enable_can_select_a_compatible_generation_when_parked_is_incompatible` |
| 運用済みの active 消失 | 有効化の記録を永続化し、repair・GC 後も明示選択まで自動更新を拒否します。`missing_active_remains_a_fault_after_repair`、`missing_active_remains_a_fault_after_gc` |

追加8件は修正前に失敗し、修正後にすべて通過しました。Rust の fmt・clippy、単体5件・結合18件、関連 pytest 71件、オフライン release ビルドが成功しました。pre-commit は終了0で、Python hook の対象ファイルはありませんでした。Launcher 開始から `execve` までは250回で p50 **189 µs**、p95 **239 µs** でした。

**C3・C5 への引き継ぎ**  
C3 の直接起動では `TL_RUNTIME_GENERATION_FD` を環境に残し、`child_command()` で組み立てた `tl --generation` を起動する `subprocess` に `pass_fds=(int(fd),)` を渡します。`systemd-run` などの独立起動では変数を外します。 [Python の `pass_fds`](https://docs.python.org/3.11/library/subprocess.html)

[C3 PR #2941](https://github.com/Motoki0705/tennis-lab/pull/2941) の現行版では `parent --help` が通りました。`__path__` の書換えに依存する `merge-gate`、`review-evaluation`、`ops-report`、`ops-report-mcp`、`ops-report-reproduction` は終了78でした。統合前に、C3 でこの5入口を検索パスから辿れる実ファイルに対応付ける必要があります。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}