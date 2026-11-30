#2913 の実装と69クリップの監査を完了しました。両PRの base は `main` です。

- 実装ブランチ `codex/parent-2748-issue-2913-primary`、HEAD `0b30024dbc0af292e70eb897ccf2dd757a899988`。[ready PR #2917](https://github.com/Motoki0705/tennis-lab/pull/2917)
- 監査記録ブランチ `codex/parent-2748-issue-2913-audit`、HEAD `ac650113a99fd96c00c5c2049c61aef5d4301221`。[ready PR #2918](https://github.com/Motoki0705/tennis-lab/pull/2918)

SceneResult v5 とサイドカーを検証し、混合トラックの区間・未確定 ID・出典を保存します。ペアと A/B の根拠、確認済み文脈からのサーブ試行、元フレームからの打球帰属を JSON・CSV・scoped export で取得できます。

- **ペアと A/B**　全69クリップに確定区間があり、独立4視点ラベルと238区間すべてで一致しました。3,888フレームは保留しました。A/Bアンカー86件に矛盾はなく、コートチェンジ7か所でペアキーと A/B が維持されました。閾値の0.35 mと0.25秒は train/val で固定しました。
- **サーブと打球**　試行94件のうち in 61、fault 6、let 3、結果不明24件でした。番号は81件を保留しました。打球330件のうち、個人321件、ペア・A/B 302件を帰属できました。
- **検証**　単体293件が7.05秒、PostgreSQL 17.12 結合22件が16.97秒で通過しました。Ruff・mypy・`db check` も通過しました。#2827 との仮マージに競合はなく、取り込み後の Alembic head は `0003` の1本です。移行後の再処理でも S3 の行・ID・時刻・打球帰属が一致しました。

`auto_link` は結合テストで確認済みです。multiview-v6 の実データと、サーブ試行の独立ラベルに対する正解率は未確認です。実装CIと記録CIは起動済みで、結果の照合は親のレビュー進行へ引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}