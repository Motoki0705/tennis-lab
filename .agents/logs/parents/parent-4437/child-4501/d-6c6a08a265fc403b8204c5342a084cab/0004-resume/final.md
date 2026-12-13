#4501 の実装を完了し、[PR #4546](https://github.com/Motoki0705/tennis-lab/pull/4546) をreadyで作成しました。

未使用モデル・固定長推論を削除し、注釈の事前推論を標準のConvNeXt #935 に切り替えました。

| 検証 | 結果 |
|---|---|
| CPU回帰 | 1,570件合格、6件スキップ |
| Hydra設定4構成 | 削除前と一致 |
| DPT・query・ConvNeXt | CPU各1更新成功 |
| ruff・mypy・push前テスト | 合格、規約テスト373件 |
| 全体CIのmainとの差分 | **新規失敗0件** |

[PRのCI](https://github.com/Motoki0705/tennis-lab/actions/runs/48995986749) と [mainのCI](https://github.com/Motoki0705/tennis-lab/actions/runs/48995989658) は、既存の失敗・エラー217件が全件一致しました。両CIとも全体合格には至っていません。

実campaignと旧データの削除は実施していません。追加判断は不要です。マージ後の確認は統合先コミット確定後、親の続行指示で行います。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4546,"head":"a6f9c482921921bbc69572f9f61202531db26d33","verification":[{"status":"passed","summary":"削除対象のモデル・設定・checkpoint形式・旧予測案の参照検索で該当なし"},{"status":"passed","summary":"小型ConvNeXtとJPEGの保存・再開・レビュー、実際の#935重みのCPU推論を確認"},{"status":"passed","summary":"Hydra合成4構成が削除前と一致。DPT・query・ConvNeXt各1更新成功"},{"status":"passed","summary":"CPU回帰1570件合格、変更対象307件全件合格。ruff・mypyと依存補完後のprepush373件合格"},{"status":"passed","summary":"PRとmainの全体CIでFAILED 183件・ERROR 34件が全件一致。PR固有の失敗0件"},{"status":"failed","summary":"両CIとも共通の既存障害により全体合格には至らず。Lintは両方成功"}]}