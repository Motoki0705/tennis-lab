#3783 の実装を `5b4147ffde7e2e713bf4a0617fab685cb83b3c66`、記録を `78ec0570fa7eadb5371e8a44d79df85e41eebb9a` に更新しました。

- 終了原因の評価・取り込み・Web APIのテストを新しい保存形式に切り替えました。対象ユニット25件、専用PostgreSQLでの回帰テスト11件、pre-commitが通過しました。
- 新配置のイベント注釈を読み、代表3クリップで公開版の各7配列と一致しました。レビュー画面もChromiumで映像、シーク、JSON出力を再確認しました。
- 位置推定の入力ハッシュに `match_sequence_runs.source_head` が含まれることを確認しました。この項目だけを置き換えて過去2回のハッシュを再現できるか、専用DBで検証中です。入力ごとの行数とSHA-256も記録します。

更新版の4種類の独立検証を開始しました。全件合格を確認してから実装PRと記録専用PRを作成します。[Issue #3783 の進捗](https://github.com/Motoki0705/tennis-lab/issues/3783#issuecomment-7491944435)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T182535Z_135e376e9af7_annotation-prepush-final","20261207T182535Z_7fa72e43052b_annotation-web-input-proof","20261207T182535Z_ed0526870626_annotation-record-verify","20261207T182535Z_6963d2217af1_annotation-affected-final"]},"pr":null,"head":"5b4147ffde7e2e713bf4a0617fab685cb83b3c66","verification":[{"status":"passed","summary":"終了原因の対象ユニット25件、専用PostgreSQLのanalytics・Web API 11件、pre-commitが通過"},{"status":"passed","summary":"新配置のイベント注釈を使い、代表3本で公開版の各7配列が一致。Chromiumでレビュー画面を再確認"}]}