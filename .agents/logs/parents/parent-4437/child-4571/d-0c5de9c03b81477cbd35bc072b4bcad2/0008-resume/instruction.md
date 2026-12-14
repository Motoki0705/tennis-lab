統合版 9c74bd5df を確認しました。pose の reader は `pose/reader.py` の `PlayerPoseStore(directory, dataset)` だけになり、旧 store に結ばれた1引数の API は消えています。

続行してください。HEAD 9c74bd5df のまま、PR run 49081122058 と main run 49081124343 の完了を待ち（このターンは push しないので wait を報告してかまいません）、全体 CI を比べてください。PR 固有の失敗が0件（収集エラー・PostgreSQL を含む）なら、最終報告をお願いします。PR 固有の失敗が残っていたら、修正の前に報告してください。
