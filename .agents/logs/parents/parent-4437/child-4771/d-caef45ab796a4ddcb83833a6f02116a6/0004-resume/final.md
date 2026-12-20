`c9f6e388a` への rebase が完了しました。新しいローカル HEAD は `52146333c96d5c54280e0bc171c3f95464fa2d86` です。変更内容は前回と同一で、ruff・mypy と3出自の digest 照合が通りました。

README のパッチを `outputs/ball_detection/4771/rebase/coordinates-8cb5dddde.patch` に保存しました。指定版と結合した木で適用検査済みです。**現行READMEに直接の矛盾はなく、画像端の教師を補正する規則の説明が不足しています。** PR上のREADMEは変更していません。

結合テストと prepush を独立ジョブで開始しました。再開後に結果を確認し、使い捨てworktreeの削除、rebase版のpush、両CIの比較へ進みます。PRのリモートHEADはまだ `fe6e2aa03` です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261220T003424Z_0097310da300_i4771-combined-prepush-52146333c"]},"pr":4777,"head":"fe6e2aa0306682dd9d0134308872e61ac90e2f3d","verification":[{"status":"passed","summary":"main c9f6e388aへのrebase後のローカルHEADは52146333c96d5c54280e0bc171c3f95464fa2d86。range-diffで変更2コミットの同一性を確認し、ruff・mypy合格"},{"status":"passed","summary":"Web・TrackNet・Meijiのdigest一致。8cb5ddddeとの変更ファイル重複0件。READMEパッチは指定版と結合した木への適用検査に合格"},{"status":"not_run","summary":"結合テストとprepushは独立jobで実行中。成功確認後に使い捨てworktree削除、push、PRとmainのCI比較を行う"}]}