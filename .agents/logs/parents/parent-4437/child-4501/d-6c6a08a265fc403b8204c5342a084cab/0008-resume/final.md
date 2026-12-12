マージコミット `20196daa4` の検証が完了しました。**#4546による新規失敗は0件です。**

- 削除対象の参照は0件。Hydraの4構成は削除前と一致しました。
- 長系列DPT・query、ConvNeXt heatmapはCPUで各1更新に成功しました。
- 注釈・sceneの71件は再実行で全件合格しました。初回のシェル終了値との食い違いもPRに記録しました。
- 全体CIは統合前後とも既存の214件で失敗しました。共通27,404件の実行結果はすべて一致し、変更対象313件は全件合格しました。前回のmainから減った3件は #4328 の修正によるものです。

[PR #4546の検証記録](https://github.com/Motoki0705/tennis-lab/pull/4546#issuecomment-7656917503)と本文を更新しました。追加修正・親の判断は不要です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4546,"head":"9159660db69dccc867fef6e006c489add95aadfe","verification":[{"status":"passed","summary":"統合先20196daa44c3276b8f1438cb4d7c9a5812229a70で削除参照のrg 2本が該当なし"},{"status":"passed","summary":"Hydra合成4構成が削除前と一致し、長系列DPT・queryとConvNeXt heatmapがCPU各1更新を完了"},{"status":"passed","summary":"注釈・sceneの71件がローカルおよび統合先CIで全件合格。B1・B2の回帰を含む"},{"status":"passed","summary":"統合先CI 49003495200と直前main CI 49003498229の失敗集合が完全一致。新規失敗0件、共通27404件の結果一致、変更対象313件全件合格"},{"status":"failed","summary":"全体CIは統合前後とも既存のFAILED 180件・ERROR 34件で失敗。収集エラーにより公式集計は未完了。前回mainから減少した3件は#4328の修正に由来"}]}