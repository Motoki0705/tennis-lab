`post_train prepare` とSFTの `assemble` を試合ディレクトリ入力に切り替え、旧IDの対応を `event_vlm` 内に移しました。最新公開版と試合内シーンの比較では、3本すべてで選手特徴を含む学習配列がバイト一致しました。

試合注釈のイベント行は #2600 の固定学習入力と69本すべてで差があります。分割47/11/11は一致しました。学習時のラベル一致を受入条件としてどう扱うかは、親の判断が必要です。

実装 `d6a65b79e` でpytest 300件とpre-commitが合格しました。実データでのCPU準備、短窓2本の生成、固定SFTのRAW照合、push前規約テストを独立ジョブで開始しました。結果受領後に実装PRと記録PRを更新します。 [実装PR #3936](https://github.com/Motoki0705/tennis-lab/pull/3936) · [記録PR #3938](https://github.com/Motoki0705/tennis-lab/pull/3938)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T062606Z_f52320fcf202_issue3927-match-consumers","20261208T062607Z_884825297d36_issue3927-migration-prepush"]},"pr":3936,"head":"d7727bc9377f25f11964dd5070b4de35c6db1340","verification":[{"status":"passed","summary":"公開前の実装 d6a65b79ebdeb17d486c91aa175be94344158452 でpytest 300件とpre-commitが合格した。"},{"status":"passed","summary":"旧配置の最新公開版と試合内シーンの学習配列・選手枠IDがサンプル3本でバイト一致した。"},{"status":"failed","summary":"試合の分割は #2600 の固定準備と一致した。試合注釈と当時の学習入力のイベント行は69本すべてで差があった。"}]}