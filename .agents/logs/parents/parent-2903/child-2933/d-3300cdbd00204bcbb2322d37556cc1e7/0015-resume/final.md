[実装 PR #2951](https://github.com/Motoki0705/tennis-lab/pull/2951) を `e3213821d856a14bf0eeda975fbc44fe460d31ff` に更新しました。PR は ready で、[CI は実行中](https://github.com/Motoki0705/tennis-lab/actions/runs/46440699979)です。

- `2868f0aa8` で未完了の expiry journal がある間の書込みを拒否しました。中断復旧の回帰試験で、別の親の書込みを拒否し、journal と永続データを保持し、復旧後に書き込めることを確認しました。`99075c0b` で掲示板の配送結果は共有ロック下で SQLite に保存できるようにしました。
- `2868f0aa8` でレビュー照合にも既存の実行根拠検査を適用しました。`test_review_request_refuses_invalid_saved_peer_review` の2ケースで、別の親の `schema_version: 99` と無効な権限を `registry_format` で拒否し、新しい進行を作らないことを確認しました。

C5 の main マージとの対比較は、並行5親・50 ms・warm、各コマンド各版15件です。想定外終了は0件でした。

| コマンド | CPU p95（秒） | 壁時計 p95（秒） | lock 待ち p95（秒） | registry CPU 削減 |
|---|---:|---:|---:|---:|
| status | 0.992 → 0.715 | 2.234 → 2.183 | 0 → 0 | 66.47% |
| wait-worker | 0.861 → 0.357 | 1.205 → 1.018 | 0 → 0 | 95.82% |
| merge-status | 0.745 → 0.381 | 1.004 → 0.535 | 0 → 0 | 97.09% |
| register | 8.388 → 0.982 | 47.644 → 8.338 | 36.745 → 6.082 | 97.56% |
| delegate | 19.059 → 1.315 | 106.684 → 7.934 | 81.116 → 2.704 | 98.67% |
| review-request | 15.139 → 1.159 | 84.460 → 6.305 | 64.154 → 2.100 | 98.38% |

読取り3コマンドは CPU・壁時計とも改善し、書込み3コマンドは両方の数値目標を満たしました。全180件の測定行・再現手順・ホスト負荷は [記録 PR #3012](https://github.com/Motoki0705/tennis-lab/pull/3012) に保存しました。記録 HEAD は `83641650f96b5a10c3a186f9a7224033526d15e8` で、[Knowledge library CI は成功](https://github.com/Motoki0705/tennis-lab/actions/runs/46441513460)しています。

最終 HEAD の一時世代 E2E、Rust 27件、fmt・Clippy・pre-commit は通過しました。agents_ops の並列全体実行は13,411件成功・3件失敗・4件スキップでした。失敗3件は同じ HEAD の直列再実行で全件通過し、両方の結果を PR に記録しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}