Codex のボール注釈をクリップ書き出し直後に移し、同じ注釈をコート向きの判定と三角測量に使うようにしました。試合パイプラインからニューラルネットのボール検出を外し、注釈モデルを3つから選べるようにしました。公開 HEAD は `3b9bf1118` です。 [ドラフト PR #4193](https://github.com/Motoki0705/tennis-lab/pull/4193)

Sol と Terra はともに初回で3クリップを公開し、統計の人レビュー待ちに到達しました。入口の終了値は両方とも3です。全クリップでコート向き・終了原因・勝者が基準と一致し、コート向きの判定と公開3Dが同じ注釈を使ったことをSHA-256で確認しました。

| 実行 | 全体秒 | 観測秒 | 球3D有効フレーム（000 / 001 / 002） |
| --- | ---: | ---: | --- |
| 基準 `gpt-6.1-sol` | 10,267.922 | 3,196.629 | 263 / 541 / 972 |
| `gpt-6.2-sol` | 8,213.765 | 3,122.748 | 263 / 540 / 972 |
| `gpt-6.1-terra` | 7,939.754 | 3,003.240 | 263 / 540 / 976 |

実測版は Sol `937a6f9f7`、Terra `d38c8d3bc` です。#4126 を含む main の取り込み後は、回帰18件、規約テスト273件、Ruff、mypy、`knowledge/` の検証が合格しました。比較動画向けの確定ファイルは #4181 に記録済みです。マージ後は、親の続行指示を受けて main の入口と記録を照合します。 [実測と再現手順](https://github.com/Motoki0705/tennis-lab/blob/3b9bf1118d88d8ed477a7782a289952695439840/knowledge/nodes/tennis_scene/000235-group-i4181-match-ball-annotation.md) · [注釈ファイルの場所](https://github.com/Motoki0705/tennis-lab/issues/4181#issuecomment-7579171836)

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4193,"head":"3b9bf1118d88d8ed477a7782a289952695439840","verification":[{"status":"passed","summary":"SolとTerraが各1回の起動で3クリップを公開し、人の終了原因レビュー待ちまで到達。入口終了値は両方3"},{"status":"passed","summary":"両モデルの全3クリップで基準とコート向きが一致。注釈のSHA-256をコート向き判定と公開3Dの両方で照合し、ボール検出部品は0件"},{"status":"passed","summary":"比較用の確定注釈を4種類×3クリップ×4視点で読み込み、ファイルの場所と実測・再現手順を記録"},{"status":"passed","summary":"main取り込み後の回帰18件とRuff・mypyに合格。公開HEADの規約テスト273件は266.49秒で合格し、knowledgeの944ノードにエラー・警告なし"}]}