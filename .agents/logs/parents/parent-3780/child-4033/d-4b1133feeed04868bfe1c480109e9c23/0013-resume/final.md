固定した共有校正と多視点追跡を使う経路を、ローカルコミット `21e2b5a8b601af27a146942a4248ad8b45ab8dbd` にまとめました。pre-commit の ruff と mypy は合格しました。親の判断で追加した範囲と根拠は [PR #4126](https://github.com/Motoki0705/tennis-lab/pull/4126) に追記済みです。

独立ジョブで、影響範囲のテスト、push 前の規約テスト、保存済み3クリップでのCPU照合を順に実行します。すべて通過したらコミットをpushし、承認済みの実データ通し実行を1回だけキューに登録します。公開構成の実測と終了原因レビュー待ちの確認は、その結果を受けて記録します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T202459Z_1eae228387cc_issue-4033-direct-geometry-verification"]},"pr":4126,"head":"42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56","verification":[{"status":"passed","summary":"ローカル版21e2b5a8b601af27a146942a4248ad8b45ab8dbdでpre-commitのruffとmypyに合格"},{"status":"not_run","summary":"影響範囲のpytest、push前規約テスト、保存済み3クリップのCPU照合を独立ジョブに登録し、結果待ち"}]}