ポイント一覧と詳細を、同じ試合詳細レスポンスから描画するよう修正しました。V6の回帰テストは修正前の追加GETを検出し、修正後は試合詳細1回の取得で一覧と詳細の得点表示が一致することを確認しました。 [PR #3671](https://github.com/Motoki0705/tennis-lab/pull/3671)

Python 4件、frontend単体158件、起動時検査6件、PC・スマートフォンのPlaywright 2件、lint・型検査・両構成のビルドが通過しました。変更したPythonフィクスチャのRuffも通過しました。追加で実行したmypyでは、修正前と同じデコレータ型の指摘3件が出ました。

ローカルHEADは `401093a658cf7313e6fd94d8567106c1accad5b6` です。映像再生・認可のPlaywrightと規約テストを独立ジョブに投入しました。両方の成功を確認してから、同じブランチへpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261206T035104Z_12f59ae6a372_3671-r1-prepush","20261206T035104Z_2863d583e153_3671-r1-playback"]}}