#3300 のローカル統合と検証が完了しました。ブランチは `codex/parent-3226-issue-3300-primary`、HEADは `9004125cae991a86140abad80ec80d62f8a3cea6` です。マージコミット `1a39507e63131c0e76505af1e034cb3c63ab8c7b` に #3319 と #3325 が入っています。

Gitの競合は0件でした。両方が編集した `batching.py` と `person_features.py` については、#3325 の互換表を保持し、審査済みのハッシュが揃う場合だけ旧キャッシュ識別を復元することを確認しました。回帰試験で失敗した1件は、人物検出スタブを本番と同じ `InferenceComponent` の既存fixtureに替え、モデルの占有順と公開・再読込の検証を維持しました。

| 検証 | 結果 |
|---|---|
| 関連単体・統合試験 | マージ後に261件成功。失敗1件を修正し、該当箇所とCPUワーカーの再検証10件が14.05秒で成功 |
| push前の規約試験 | マージコミットで286件成功、276.02秒。Ruff・mypyは修正コミットでも通過 |
| 固定7本のCPU投入データ | 標準98件・多視点14件のシリアライズと復元に成功、166.57秒。最大6,024,904 B、CUDA初期化なし |

ジョブIDと記録ファイルのSHA-256を担当issueに残しました。 [#3300の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7367826550)

成果はローカルコミットです。#3321のマージ確認と継続指示を受けてから、実データで1・4ワーカーの成果物、ピークRSS、wallを比較します。 [PR #3346](https://github.com/Motoki0705/tennis-lab/pull/3346)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}