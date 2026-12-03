#3346 を取り込んだ `codex/parent-3226-issue-3300-primary` のHEAD `bf3a4c06000b0926d03ff52769d4b2ba838100d4` で、ローカル検証が完了しました。

- 関連回帰試験は159件成功、1件選択外。実行時間は323.47秒。
- push前の規約試験は286件成功。所要271.28秒。Ruff・mypyも通過。
- 固定7本でCPU投入要求112件をシリアライズ・復元。標準98件、多視点14件で、CUDA初期化はありませんでした。 [ジョブIDと検証記録](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7368390811)

30分は `--resource all` の占有時間として見積もりました。`clip_027`・`clip_037` を空のstoreから1・4ワーカーで比較すると、標準から多視点まで約31〜42分の見込みです。**GPU枠の延長可否を判断してください。** 30分を維持する場合は、受入に必要な比較範囲の指定をお願いします。GPU投入、実データ比較、push、PR作成は保留です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}