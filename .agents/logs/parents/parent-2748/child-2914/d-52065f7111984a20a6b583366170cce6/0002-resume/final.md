打球の個人・ペア・A/B 帰属を S3 の `shot_attributions` に一本化しました。単体・PostgreSQL fixture では S3 の行を直接与え、行の欠落、各列の保留、`hitter_scene_lineage_mismatch` が集計に残ることを確認しました。 [実装PR #2919](https://github.com/Motoki0705/tennis-lab/pull/2919)

- 69クリップの先行統合で、個人321/330打球、ペア・A/B各302/330打球を帰属できました。サーブ94試行のうち結果確定は70、番号確定は13でした。
- 終端後の除外イベントでラリー長が保留になる不具合を修正し、13点で接触47件・完了打球34件を算出しました。1,358セルの再生成結果は完全一致し、個人・ペアの2セルから元映像216フレームを照合しました。
- S3の確定帰属とスコア側・V4コート側の照合差分は0件でした。`clip_026` は1件の確認済みスコアに2系列のサーブとラリーがあり、S3 が両試行を `serve_after_live_play` で保留しています。再現手順はPR本文に記載しました。

ready PR #2919 の base は `main`、branch は `codex/parent-2748-issue-2914-primary`、HEAD は `b37fc81667aed30dd80164bb00787f3367849a87` です。単体233件、PostgreSQL 結合22件、Ruff・mypy・`db check` が成功しました。一時ブランチを削除し、PR CI と、S3 マージ後の最終監査・#2921 更新を親へ引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}