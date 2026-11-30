#2935 の実装と検証記録を push しました。依存 PR #2919 のマージ待ちで、`main` 向けの PR は保留です。実装 HEAD のブランチ CI は実行中です。 [依存 PR](https://github.com/Motoki0705/tennis-lab/pull/2919) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46286158044)

- 実装 `codex/parent-2748-issue-2935-primary` · `e837e982c13add5aefe7add4f2438028d4475302`
- 実測記録 `codex/parent-2748-issue-2935-record` · `874bb3c3d9359e573960b88caceb62005f1617dd` · [再現手順と結果](https://github.com/Motoki0705/tennis-lab/tree/874bb3c3d9359e573960b88caceb62005f1617dd/knowledge/runs/run-i2935-v5-analytics-modes)

V4 注釈、V3 ルール、モデル出力を共通 stream に保存し、GT・Hybrid・Auto の入力方針をスナップショットに記録するようにしました。GT 資産がない環境での Auto 集計、注釈由来 ID の拒否、Hybrid の再実行、Alembic `0004` の区間制約を PostgreSQL で確認しました。

| multiview-v5 全69クリップ | 確定値 | 参考推定 | 上下限 | 算出不可 |
|---|---:|---:|---:|---:|
| GT | 356 | 0 | 454 | 548 |
| Auto | 0 | 8 | 0 | 1,252 |

Auto は `auto_link` で276行を受理し、425件の打球候補のうち361件で選手、338件でペアとA/Bを帰属できました。oracle のクリップ境界を記録し、検証用の初期 A 側を −Y に指定したため、モード間ではチーム名を合算した帰属件数を比較しました。終了原因 GT は C1、Auto のポイント・サーブ試行は C3 の接続待ちです。

単体271件（7.48秒）、PostgreSQL結合32件（38.14秒）、アーキテクチャ境界48件（64.57秒）が通過しました。Ruff・mypy・`db check` も通過し、Alembic head は1本です。再現実行の集計と連結サイドカーはバイト一致しました。互換 manifest 適用後も全 `src` の digest が変わるため、その identity を使う経路は次回に再計算されます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}