#3136 の棚卸しと注釈ツールを実装し、8チャンネル各1件の pilot を4並列で起動しました。一次注釈の4ワーカーが稼働しています。

| 棚卸し項目 | 結果 |
|---|---:|
| 対象 | 1,034クリップ、207動画、21チャンネル |
| 長さ | 3.7〜15.0秒、合計4時間17分54秒 |
| 元解像度 | 1080p 1,014件、720p 20件 |
| 既存split | train 724、val 155、test 155 |

指定先でMP4が見つからなかったため、pilot には `ball-mix-v2` の720p JPEGを使いました。全1,034件で準備台帳とのフレーム時刻、対象範囲、元クリップとボール注釈のハッシュの一致を確認しました。[棚卸しJSON](https://github.com/Motoki0705/tennis-lab/blob/ccf81225670a71f0af079a1374e2d74abe54318b/outputs/event_vlm/web-events-pilot-v1/inventory.json)

`codex/parent-2750-issue-3136-primary` の `ccf81225670a71f0af079a1374e2d74abe54318b` にコミット済みです。pytest 13件とpre-commitが成功し、V4定義に差分がないことを確認しました。pilot の費用・不一致率・確認動画の集計と、規約テスト通過後のpush・PR作成が残っています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T151319Z_3f547024c276_i3136-web-events-pilot","20261201T151250Z_ea7b56d877b2_i3136-prepush"]}}