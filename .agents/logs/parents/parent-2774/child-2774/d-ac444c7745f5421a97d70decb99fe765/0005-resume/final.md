正式レビュー round 1 の major 3件を修正し、同じブランチに push しました。PR 本文も新しい HEAD と実データの検証結果に更新しました。[PR #2786](https://github.com/Motoki0705/tennis-lab/pull/2786)

- HEAD `c061bd38c07c3c09c78332c543d3566325575627`
- v5 のトラック ID 重複と、v1〜v4 の同一性予約キーを保存・読込で拒否します。サイドカーには専用のスキーマ識別子と公開ローダーを追加しました。打者推定の P 軸行 `1`、トラック ID `7` が `player_02` に対応することを結合テストで確認しました。

`multiview-v5` は再生成後に公開先を原子的に切り替えました。旧版は隣接する `.multiview-v5-before-p2786-round1` に保全しました。

| 成果物 | 新しい SHA-256 |
|---|---|
| `manifest.json` | `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7` |
| `SHA256SUMS` | `d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b` |

再実行は `verified` で終了しました。21,412件のチェックサムに重複・欠損・不一致は各0件で、v4 の既存 NPY 配列は69/69クリップでバイト一致しました。全69クリップの `MeijiBenchmark`、`Annotations.from_scene`、動画サイドカー、`HitterScene` の照合が通過しました。47/11/11 の split と275 `accepted`＋1 `mixed_track` を確認し、`clip_062/p0` は `[0,271)` が `player_04`、`[271,430)` が `player_02` でした。

pytest は今回追加の13件を含む260件が通過し、ruff、mypy、pre-commit も通過しました。新しい HEAD の CI は起動済みです。[CI run #46210265881](https://github.com/Motoki0705/tennis-lab/actions/runs/46210265881)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}