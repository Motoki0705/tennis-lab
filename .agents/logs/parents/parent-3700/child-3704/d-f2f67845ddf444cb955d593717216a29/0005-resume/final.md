指摘1〜6の修正HEADで、回帰278件と規約418件が通過しました。push前に #3703 が `main` に入ったため、手順書3ファイルの競合を解消し、新しい委任・受領手順とレビュー区分を両方反映しました。[PR #3708](https://github.com/Motoki0705/tennis-lab/pull/3708)

統合HEAD `00ec46aba83e4eed7f3347fac1697dc2391dc279` で、pre-commit、実機systemdの隔離試験、実stateの写しに対する `runtime.verify` が通過しました。写しのファイル件数とSHA-256は検査前後で一致しています。

統合HEADの回帰と規約テストを登録済みです。両方の成功確認後に同じPRへpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T092605Z_9108a0858f69_3704-integrated-prepush","20261207T092605Z_cdc76d9d77d7_3704-integrated-regressions"]}}