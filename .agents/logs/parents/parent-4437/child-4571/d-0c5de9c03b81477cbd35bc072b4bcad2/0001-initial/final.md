Web eventsの切替を`24ed39fb8`にコミットしました。関連テスト66件とpre-commitのruff・mypyは合格しました。

**親判断が必要です。** 承認済み501件の内訳はWeb 293件、TrackNet 93件、Meiji 115件でした。Webだけでは208件を移行できないため、出自ごとのdatasetに結び直す案を提案します。pose移行は保留しています。

[担当Issueに調査結果を記録しました](https://github.com/Motoki0705/tennis-lab/issues/4571#issuecomment-7658681656)。Web全件照合、pose依存確認、回帰テストの3ジョブを起動済みです。再開後に結果を確認します。push・PR作成・全体CI比較は未実施です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T195019Z_a40014734e97_i4571-web-inventory","20261212T195019Z_2618e3db7c70_i4571-pose-dependencies","20261212T195020Z_f04ba14e64cb_i4571-web-regressions"]},"pr":null,"head":"24ed39fb8ce1e55d24de08d7f3d7715745b35d35","verification":[{"status":"passed","summary":"Web eventsとdatasetの関連テスト66件合格、8.23秒。pre-commitのruff・mypy合格"},{"status":"passed","summary":"既存inventory 1,034件のclip ID・split・寸法・frame数・元注釈と動画のSHA-256が一致。抽出3件1,629 frameの台帳照合に合格"},{"status":"failed","summary":"承認済み501件のWeb対応は293件。残り208件はTrackNet 93件・Meiji 115件で、受入条件の変更に親判断が必要"},{"status":"not_run","summary":"pose移行と両レビュー入口の切替、push・PR作成・全体CI比較は未実施"}]}