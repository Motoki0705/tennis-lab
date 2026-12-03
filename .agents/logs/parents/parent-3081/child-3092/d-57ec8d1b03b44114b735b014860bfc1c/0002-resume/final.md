正式レビューの採用4件を修正し、checkpoint 保存については文書を更新しました。同じ ready PR に push し、指摘ごとの検証結果を追記しました。 [PR #3166](https://github.com/Motoki0705/tennis-lab/pull/3166)

- Branch `codex/parent-3081-issue-3092-primary`
- HEAD `144c6fafdb15af38a2ebfa85df95a095bcee4975`

| 指摘 | 修正と検証 |
|---|---|
| 1. bkill と終端送信 | `144c6fafd`。終端 JSON 送信直前まで取消を反映します。送信中の信号は、Drive が受理した場合はログに記録し、送信に失敗した場合は取消に反映します。入口テスト3件でローカルと Drive の JSON の一致を確認しました。 |
| 2. Drive の復旧期限 | `144c6fafd`。10分の期限に達した試行にも通常の I/O タイムアウトを与えます。期限前に復旧した場合の保存と、障害継続時の `drive_save_failed` を仮想時計で確認しました。 |
| 3. GPU 再判定 | `144c6fafd`。入力取得後とコマンド起動直前に判定します。途中で GPU が使われ始めた場合と、期限内に採取を終えられない場合の両方で、起動を止めることを確認しました。 |
| 4. checkpoint 保存 | `144c6fafd`。ArtifactStore の契約を維持し、`command_failed` から照合済み checkpoint へ戻る手順を文書化しました。`ArtifactStoreError` は通常 `stderr.log` に出ます。 |
| 5. 環境入力の照合 | `89f81256c`。bootstrap と投入で共通の Git 入力一覧を使います。CUDA RPM の版変更や CUDA ソースの追加を bsub 前に拒否し、実機 bootstrap で19個の入力を記録しました。 |

実機 LSF 3443 は A100 の行列積と固定 worktree からの import に成功しました。3444 は bkill から7秒で `cancelled` になりました。両方でローカルと Drive の終端 JSON がバイト一致しました。試験 run と Drive の試験フォルダは片付け、bootstrap 済み環境は再利用用に残しました。

pytest は35件（追加14件）、push 前の規約テストは120件（98.31秒）が成功し、pre-commit も通過しました。CI は起動済みで、完了確認と merge は親に引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}