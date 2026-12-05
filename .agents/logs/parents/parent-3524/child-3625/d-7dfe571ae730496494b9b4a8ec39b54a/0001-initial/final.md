#3625 は親の判断待ちです。直接注釈の結合・E2Eテストが、共有fixtureを経由して `ball3d.baseline` を使っています。baselineのimportを止めるとテストの収集が失敗しました。共有コートのテストにも `ball3d.court` への依存があります。残りの診断を削除するため、注釈fixtureを評価コードから切り離し、共有コートの観測検査を維持する変更まで含めてよいか判断をお願いします。[調査・検証記録](https://github.com/Motoki0705/tennis-lab/issues/3625#issuecomment-7440372399)

WASBの実行経路、V6のID作成CLI、LOCO、球3Dの `stages`・`acceptance`・`runner`・`scoring` をローカルにコミットしました。`ball_points.method` は `current` のみに限定しました。

- ブランチ `codex/parent-3524-issue-3625-primary`
- HEAD `0e2436413814a1128a6398259994a51fbeadb0ea`
- 関連pytestは重複を除いて89件成功。コミット時のRuff・mypyも通過しました。
- 固定V6 `clip_000` の356フレームで、公開SceneResult v5と保存観測の10配列が一致しました。4視点の再三角測量と選手IDも照合しました。保存済み球観測v5の `track_start` は合成データで復元を確認しました。
- pushとready PRは保留中です。作業HEADの [analytics]([local path]) と [prepush]([local path]) は独立ジョブで実行中です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}