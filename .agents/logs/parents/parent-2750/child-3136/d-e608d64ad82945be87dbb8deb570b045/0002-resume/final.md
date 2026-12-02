初回pilotは8件中1件が完了し、残り7件は一次注釈または独立監査で900秒の上限に達しました。12試行で観測できた使用量は入力約2,752万トークン、出力約17.3万トークンです。時間切れの試行は、最後に記録された時点までの下限です。

完了したWTAの1件では15イベントが時刻で一致し、1件の細分類を裁定しました。307フレーム目は、頭上付近の打点と短いフォロースルーを照合し、`volley_forehand` を採用しました。[確認用動画](https://github.com/Motoki0705/tennis-lab/blob/7dadd4ee155b8dac0cf0c5dad1b887fd28f90ef1/outputs/event_vlm/web-events-pilot-v1/clips/-V_G-QIA_gg__29bd3ce66e77f6fe__f000002850-000003175/review.mp4)

画像確認をまとめて行うようpromptを改訂し、完了済みの5工程を引き継いで同じ8件を再投入しました。CLIを共通パス検証に接続し、追加・変更範囲のpytest 12件とpre-commitが成功しました。修正HEADは `7dadd4ee155b8dac0cf0c5dad1b887fd28f90ef1` です。再投入したpilotは共有CPU枠の空き待ちです。規約テストの再実行とPR作成も残っています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T162051Z_40c694a4ad36_i3136-web-events-pilot-retry","20261201T162051Z_44b3269fea61_i3136-prepush-retry"]}}