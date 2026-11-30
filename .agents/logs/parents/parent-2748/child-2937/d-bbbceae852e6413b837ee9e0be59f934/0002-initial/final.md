#2937 の実装と評価記録を、どちらも base `main` の ready PR にしました。

- 実装 `codex/parent-2748-issue-2937-primary`、HEAD `3fa63ad426503ae906bc024ef8ebdbd1dad44076`。 [PR #2970](https://github.com/Motoki0705/tennis-lab/pull/2970)
- 記録 `codex/parent-2748-issue-2937-record`、HEAD `210a1f86cb57d59ffa1eedb3fcbb567da8b1433f`。ノード124・125に評価と試験の証拠を収録しました。 [PR #2971](https://github.com/Motoki0705/tennis-lab/pull/2971)

状態機械の点・サーブ試行・終了原因・勝者を、選択した rule stream に結び付けて Auto 統計へ渡します。統合では C1 の GT ローダーを正本とし、C2 の出典・coverage・統計適格性の検証を維持しました。Alembic は `0006` の1本に揃え、互換データの downgrade 往復と、状態機械のデータがある場合の原子的な拒否を確認しました。

**69クリップの再評価**では、oracle と observed ともに各クリップ1点でした。開始サーブ検出66/69、試行照合80/94、サーブ番号70/71、in/fault/let 53/57、終了原因 macro F1 0.589、勝者側32/69で判定誤り0、得点チーム29/69でした。前任の主要値を再現し、両境界の1,686セルが一致しました。Auto の参考推定は C2 の8セルから110セルに増えました。

ボール先行試験は前任の実測を照合しました。150〜450秒で12/12クリップを被覆し、窓は区間の79.6%。全長の外挿は GPU 約29.21時間、1段目の保存容量は約32.6 GBです。窓の改善、2段目、全長評価は #2961 に引き継ぎます。

**検証**は単体368件（12.77秒）、PostgreSQL 結合37件（58.16秒、GTなし Auto E2E を含む）、境界検査48件（72.73秒）が成功しました。`db check`、Ruff、mypy、knowledge の検査も通過しました。互換 manifest 13件はバイト一致し、全 `src` digest は更新されました。両 PR の CI は起動済みで、結果は親のレビュー進行に引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}