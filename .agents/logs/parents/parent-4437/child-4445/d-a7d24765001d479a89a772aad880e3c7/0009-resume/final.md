統合コミット `0dff0cc42f6763d4cd9c31a016cfef4e9c7d8079` のマージ後検証を完了しました。 [PR #4537 の検証記録](https://github.com/Motoki0705/tennis-lab/pull/4537#issuecomment-7658376353)

- E: の3 dataset で全6,429ファイルと1,250,861画像の JPEG 境界を検証しました。Web `ae40f487…`、TrackNet `ee2d0302…`、Meiji `d05b2336…` の digest はすべて一致しました。
- データ層の pytest は155件が27.49秒で合格しました。
- 同時に手動実行した main `00f77c889` と全体 CI を比較し、合格27,320件と失敗・エラーの識別子214件が一致しました。**新規失敗は0件**です。 [統合コミットの CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49016408513)・[main の CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49016408505)

E: 検証の外側の job は終了値1でした。3件とも全件検証後の完了 JSON があり、終了値1は非対話ログインシェルのログアウト処理で再現しました。

修正時の CI から増えた逆 import 検査の失敗1件は、別 PR が追加した import が原因で、今回の main でも同じ行で失敗しました。減った4件は、統計ラベルと scene テストの fixture 修正によるものです。 [統計の変更 #4591](https://github.com/Motoki0705/tennis-lab/pull/4591)・[scene fixture の変更 #4533](https://github.com/Motoki0705/tennis-lab/pull/4533)

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4537,"head":"6b64ffcfbe84b061c0537bcea18cd956947ec177","verification":[{"status":"passed","summary":"統合コミット0dff0cc42f6763d4cd9c31a016cfef4e9c7d8079でE:の全6,429ファイルを検証し3 datasetのdigestが一致"},{"status":"passed","summary":"統合コミットのデータ層pytest155件が27.49秒で合格"},{"status":"passed","summary":"全体CI 49016408513とmain CI 49016408505で失敗・エラーの識別子214件が一致し、新規失敗0件"}]}