#2938 の実装と評価記録を push しました。**C3 のマージ待ち**です。PR CI は未実施です。 [C3 PR #2970](https://github.com/Motoki0705/tennis-lab/pull/2970)

| ブランチ | 完全な HEAD |
|---|---|
| `codex/parent-2748-issue-2938-primary` | `eda332d56fcd0e3b2084e4afb8bea7613283b014` |
| `codex/parent-2748-issue-2938-record` | `6828b6cd7127c4d860e3d4022b8a16e718016f3f` |

C2 の入力方針に `auto_score` と `P0` を加え、Auto で `P1`・`P2` を拒否します。C3 の保存ポイントを既存の `reconstruct_scores` に接続し、S3 のペアが示すコート側を規則上のサーブ順と照合します。欠測や矛盾があれば、その点から先を理由付きで保留します。復元済みの点はブレークポイント等の参考推定に使い、ゲーム勝率には全点がそろった通常ゲームを使います。硬式の途中セットからの開始は、前セットまでのゲーム数がサーブ順の決定に必要なため保留します。

**v5 全69クリップの評価**では oracle クリップ境界を使い、復元後に `projects.json` と照合しました。

| split | ポイント前の完全一致 | ポイント後の完全一致 | ゲーム数の一致（前・後それぞれ） |
|---|---:|---:|---:|
| train | 1/47 | 1/47 | 1/47 |
| val | 0/11 | 0/11 | 0/11 |
| test | 0/11 | 0/11 | 0/11 |
| 全体 | 1/69 | 1/69 | 1/69 |

`clip_001` で C3 が決着打を特定できず、`winner_side_unresolved` で1回停止しました。以降の67点は保留です。ソフトテニスのためセット数の比較対象は0件で、復元区間内にコートの側の交代はありませんでした。C3 と共通の1,686セルは状態・推定種別・値が一致し、ゲーム・スコアの24セルは算出不可でした。 [評価記録と再現手順](https://github.com/Motoki0705/tennis-lab/blob/6828b6cd7127c4d860e3d4022b8a16e718016f3f/knowledge/runs/run-i2938-auto-score-ledger/README.md)

**検証**は analytics 単体381件（17.75秒、+13件）、PostgreSQL 17結合38件（76.08秒、+1件）、境界検査48件（90.99秒）が通過しました。GT なしの `observed` E2E ではブレークポイントの集計を確認しました。Ruff・mypy・`db check`・knowledge 検証も通過し、analytics README を更新しました。互換 manifest 適用後の全 `src` digest は32条件すべてで変わるため、この識別子を使う経路は次回再計算されます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}