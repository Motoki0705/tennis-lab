#4508 の19理由に対応し、`7c9626637` にコミットしました。対象テスト160件と pre-commit が合格しました。

中心線上の X=0 は正側に分類し、外挿には最後の2観測から求めた速度と重力を使います。

69クリップの3ビルド、回帰テスト、push前検査の5ジョブを開始しました。結果受領後にstrict全セルの一致と対象理由の保留数を確認し、push・ready PR作成へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T174050Z_d8c98567497a_i4508-best","20261212T174050Z_78551da4b4be_i4508-strict","20261212T174051Z_4be5b2ce4bd9_i4508-main","20261212T174051Z_6e5506d94c3c_i4508-prepush","20261212T174051Z_21166e08dded_i4508-regression"]},"pr":null,"head":"7c9626637ad49cc00ba9fbf5b8a40119945b1287","verification":[{"status":"passed","summary":"コミット後の対象単体テスト160件合格、14.23秒。追加15件。"},{"status":"passed","summary":"pre-commit の Ruff と mypy 合格。"},{"status":"passed","summary":"専用PostgreSQLで既存行IDを保持した補間用観測の追加を確認。"}]}