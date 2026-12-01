正式レビュー Round 1 の major 5件を修正し、既存の ready PR に push しました。実装は `codex/parent-2748-issue-2913-primary` の HEAD `b24db5a2e607f8d23c6d45210a89beb91851c472`、監査記録は `codex/parent-2748-issue-2913-audit` の HEAD `fe19e9a18136a32396e5d580fcfc3529d626178e` です。両方とも base は `main` です。[実装 #2917](https://github.com/Motoki0705/tennis-lab/pull/2917) · [監査 #2918](https://github.com/Motoki0705/tennis-lab/pull/2918)

| major | 修正と回帰確認 |
|---|---|
| 0 | `ingest/v4_reader.py` と `db/hitters.py` を更新し、再構築リリース自身の manifest で S1・S2・S3 をそろえました。`test_identity_postgres.py` で公開 CLI による帰属と、V4 系譜を混ぜた打者行の保留を確認しました。 |
| 1 | `identity/serve_merge.py` と `db/identity.py` で、共有サーブの番号と結果を元映像時刻で統合しました。結合テストで `1st fault → 2nd in`、手動行IDの維持、再実行の一致を確認しました。 |
| 2 | `identity/serves.py` で試行間の未分類接触を検査します。`test_serve_attempts.py` で、レット後に未分類接触とネットフォルトが続く場合は番号・リプレイを保留し、デッドボールのバウンドだけなら維持することを確認しました。 |
| 3 | `identity/benchmark.py` と `db/identity.py` で観測マスクと元映像時刻を照合します。結合テストの時刻ずれに加え、実データの clip_002 で観測不能4フレームを書き換えて再ハッシュした入力も拒否しました。 |
| 4 | `db/identity.py` で試行と同じ点文脈を A/B アンカーに適用しました。`test_identity_anchors.py` で clip_026 の `e031` と反対側から打つ変種を保留し、確認済みの A/B が維持されることを確認しました。 |

主回帰8ケースは修正前に失敗し、修正後に通過しました。最終 HEAD では単体299件が6.32秒、PostgreSQL結合27件が20.14秒で通過しました。Ruff、mypy、`db check` も通過し、Alembic head は `0003` の1本です。

**69クリップの再監査**では、A/Bアンカーが86件から79件、試行番号の保留が81件から87件になりました。ペア側238/238、コートチェンジ7/7、個人帰属321/330、ペア・A/B帰属302/330、試行94件の結果内訳は同じでした。`shot_attributions` の列名と意味も維持しています。

S1 の公開 `audit` は実 multiview-v5 の69クリップを読めました。S4 の `geometry` は同じピンでも V4 限定検査で停止するため、#2914 の v6 集計には読み込みと保存時の系譜検査の対応が残ります。multiview-v6 実データと試行の独立正解率は未確認です。更新した実装CIは実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}