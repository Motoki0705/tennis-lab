WSLで `clip_037`、合成コートB00、TennisCourtDetector-v1を新規取得し、期待manifestで全24点のSHA-256を照合しました。3単位のmanifestもDriveに公開済みです。[取得結果](https://github.com/Motoki0705/tennis-lab/issues/3088#issuecomment-7306320941)

標準資産は、アップロード時に作成された同名の空フォルダをstagingへ退避し、Drive上の全16点をSHA-256で再照合しました。WSLからの新規取得はジョブ `20261201T090853Z_a2f1ed6db54b_drive3088-standard-recovery` で実行中です。[復旧の記録]([local path])

**親への依頼**。meiji-iaへのSSHが名前解決で終了したため、Windows VPNの再接続を依頼してください。meiji-iaでの4単位の取得・照合は接続復旧待ちです。[PR #3100](https://github.com/Motoki0705/tennis-lab/pull/3100) のHEADは `951291b0f712b970344be665a5deeae8d8a22245` です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}