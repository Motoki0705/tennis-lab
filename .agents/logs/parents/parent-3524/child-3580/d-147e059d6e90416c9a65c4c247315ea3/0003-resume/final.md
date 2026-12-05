PR #3591 のレビュー指摘を修正しました。ポイント0件のクリップでもルールストリームのproducerを検証し、接触再生v1はクリップIDを含むエラーで拒否します。同じ入力でv2が通ることと、旧スコアv1・台帳欠落が拒否されることを回帰テストで確認しました。 [PR #3591](https://github.com/Motoki0705/tennis-lab/pull/3591)

修正HEADは `735f328de15262f863bbc540ee2f1e56592f6dd5` です。analytics単体654件とpre-commitが通りました。PostgreSQL結合テストとprepushの成功を確認してから、同じブランチにpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T123853Z_37538be76ac8_prepush","20261205T123854Z_98ed7c5ccb7d_postgres-3580-review"]}}