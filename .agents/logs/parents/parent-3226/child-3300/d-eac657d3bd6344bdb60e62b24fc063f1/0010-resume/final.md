CPUノードとscene exportをプロセス化した実装は、ローカル検証を完了しました。ブランチは `codex/parent-3226-issue-3300-primary`、HEADは `555cf111f2789072c6eee6f11595defa3967cb55` です。

- 固定7本の本番レシピで、標準98件・多視点14件のCPUノードの投入データをシリアライズ・復元できました。最大5.75 MiBで、CUDA初期化は0件でした。
- push前規約試験は286件成功（280.93秒）。pre-commitのruff・mypyと、前回失敗した9件を含む再試験10件も通過しました。 [#3300の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7365651866)

#3321は未マージです。親でマージを確認した後に再開し、`clip_027`・`clip_037` で1・4ワーカーの成果物、wall、ピークRSSを比較します。pushとPR作成はその検証後に行います。 [#3321](https://github.com/Motoki0705/tennis-lab/issues/3321)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}