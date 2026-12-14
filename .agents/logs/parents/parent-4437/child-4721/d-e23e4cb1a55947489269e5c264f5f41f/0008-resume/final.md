承認された1回の Drive 再開ジョブを起動しました。rclone の識別・停止条件と認証情報のマスキングはオフラインテストに合格しています。[再開条件を #4721 に記録しました](https://github.com/Motoki0705/tennis-lab/issues/4721#issuecomment-7671872935)。

結果受領後に、移動一覧、対象の不在、保持8,641ファイル、quota の前後を確認し、子 Issue と PR を更新します。追加の再試行は行いません。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261213T120602Z_7edf73e9afc1_i4721-drive-g01-g12-resume-1"]},"pr":4730,"head":"1ba8c01836b44bc027257e25ae06315277780868","verification":[{"status":"passed","summary":"rcloneの親子関係、PID再利用、10秒以内の終了判定、操作先の重複、認証情報のマスキングをオフライン検証"},{"status":"passed","summary":"全28操作の承認範囲と永久削除拒否を検証。前回の実操作0件を再確認"},{"status":"not_run","summary":"承認された唯一の再開ジョブを起動。全3か所の再照合、全28件のdry-run、ゴミ箱移動と事後検証の結果待ち"}]}