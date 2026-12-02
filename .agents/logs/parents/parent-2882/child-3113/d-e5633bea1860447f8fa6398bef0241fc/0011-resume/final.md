T2 の追跡記述子・配列とレビュー済み GT を公開物に含め、公開 manifest から SHA-256 を照合できるようにしました。凍結した scene index、GPU キャッシュ、Auto 用メタデータの読み込み順を修正し、退行テストを追加しました。[PR #3156](https://github.com/Motoki0705/tennis-lab/pull/3156)

ローカル HEAD `d42bd0b7634bdc69e9df0c31649b47c9901d2aac` で、関連67件、pre-commit、knowledge 検証が通過しました。実データの `clip_014` で、移した T2 追跡の読み戻しと比較動画の描画を確認しました。

全69本の組立・再検証、品質監査スクリプトの通し確認、push 前規約テストを起動しました。組立には保存済みの GPU 成果物と CPU 配置を使います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T215034Z_e6c5c92a5a8e_i3113-release-tracking-and-audit","20261201T215043Z_e878379b75f3_i3113-prepush-tracking-and-audit"]}}