全2,076クリップの照合で、既定方針の ConvNeXt 教師が変わったのは観測14点、長系列の座標変化は0点でした。[出自・split別の比較表](https://github.com/Motoki0705/tennis-lab/issues/4771#issuecomment-7868046112)を記録しました。

規約テストで検出された `forward` 内の型判定を `fe6e2aa03` で修正しました。関連150件、ruff・mypy、実データ16点の左右反転検証は合格しています。

修正版の規約テストと全件照合を独立ジョブで再実行中です。両方の成功を確認してから push・PR作成・mainとのCI比較に進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261219T133543Z_657855cbff2e_i4771-prepush-fe6e2aa03","20261219T133544Z_6e05eb017a91_i4771-compare-fe6e2aa03"]},"pr":null,"head":"fe6e2aa0306682dd9d0134308872e61ac90e2f3d","verification":[{"status":"passed","summary":"4b55f485bで全2076クリップ・1250861フレーム・位置あり941614点を照合。既定方針のConvNeXt教師変化14点、長系列変化0点"},{"status":"failed","summary":"4b55f485bのprepushは99件合格、forward内の型判定により1件失敗。fe6e2aa03で修正済み"},{"status":"passed","summary":"fe6e2aa03の関連150件が8.67秒で合格。ruff・mypy合格。該当ファイルのforward規約違反0件、16点の反転後ピーク一致"},{"status":"not_run","summary":"修正版のprepushと全件照合を独立jobで再実行中。push、PR作成、全体CI比較は結果確認後"}]}