**親判断が必要です。** 承認済み501件のうち、Webに対応するのは293件です。残る208件はTrackNet 93件、Meiji 115件で、それぞれのdatasetに対応先があります。全501件を出自ごとに結び直すよう受入条件の変更を提案します。

Web eventsは`24ed39fb8`で実装済みです。1,034 clip・705,950フレームの画像、PTS、区間、元注釈の照合に成功し、公開済み3,514イベントも読み込めました。回帰テスト87件とpre-commitは合格しました。

旧poseの依存検査は501件すべて合格しました。rawの59件には関節点がないため、人物枠と採用後のposeを区別する必要があります。ball reviewの接続についても#4570との担当分担を確認したいです。

[検証記録とdigestを担当Issueに保存しました](https://github.com/Motoki0705/tennis-lab/issues/4571#issuecomment-7658859527)。pose移行、push、PR作成、全体CI比較は保留しています。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":null,"head":"24ed39fb8ce1e55d24de08d7f3d7715745b35d35","verification":[{"status":"passed","summary":"Web events 1,034 clip・705,950 frameのJPEG範囲、PTS、対象区間612,390・参考区間93,560、元注釈SHA-256が一致。公開済み258 clip・3,514イベントを読込確認"},{"status":"passed","summary":"旧poseの承認943行、重複除去後501件のpayload・raw・review依存検査でエラー0件"},{"status":"passed","summary":"回帰テスト87件合格、失敗・skipとも0件。pre-commitのruff・mypy合格"},{"status":"failed","summary":"Web単独では承認済み501件中208件に対応先がない。Web 293件・TrackNet 93件・Meiji 115件への出自別移行とball review接続の担当について親判断が必要"},{"status":"not_run","summary":"pose移行、新datasetとのpose全frame照合、両レビュー入口の切替、push・PR作成・全体CI比較は保留"}]}