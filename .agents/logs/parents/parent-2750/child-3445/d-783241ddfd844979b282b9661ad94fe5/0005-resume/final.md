meiji-ia の専用ルートに M4 の固定 revision を配置しました。重み18分割と processor 資産が既存キャッシュと同じ inode を参照することを確認しました。[#3445 の準備記録](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7397413288)

固定環境の構築は CPU LSF `3486` で実行中です。固定依存の導入、train 入力の配置と SHA-256 照合、CPU での processor 確認を後続の `3487` に登録しました。監視ジョブは一時的な SSH 切断時も継続し、Drive から完了記録を取得できます。

[draft PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452) の HEAD は `45247c15aaffee4cd58e390df4b375e185b5eec6` です。PR CI では `test_video_batch` の archive ケースが `KeyError: 'ball_detection/cam0'` で失敗しました。[該当 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47164867780/job/144462988558)

#3388 は OPEN です。GPU ジョブの投入は0件です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T010057Z_1b70b7ac2c32_i3445-meiji-cpu"]}}