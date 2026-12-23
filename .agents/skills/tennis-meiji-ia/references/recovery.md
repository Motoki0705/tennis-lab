# 復旧

まず `status <run_id>` の `state`、`reason`、`next` を見る。`next` に理由ごとの次の操作が入る。
SSH に届かないときは Drive の記録が返る。

- 投入の返事が来なかったときは、再投入の前に `status <run_id>` で確かめる。run ID は投入の開始時に表示される。
- `lost` は、サーバーの再起動や強制終了で記録だけが途中のまま残った状態。`cancel <run_id>` で閉じる。
  サーバーの `/tmp/$USER/<run_id>` が残っていれば、必要なファイルがないことを確かめて消す。
- `drive_save_failed` では、成果物がサーバーにだけ残っていることがある。先に `fetch` で回収する。
  Drive の認証が失効していたら、本人に再認証を頼む。
- 学習中の checkpoint の保存に失敗すると、`stderr.log` に `ArtifactStoreError` が出て `command_failed` で終わる。

## 再開

再開できるのは、Drive で照合できた最後の checkpoint から。checkpoint のない推論や診断は、同じ commit と入力で投入し直す。

1. 元の run が終わったことを `status <run_id>` で確かめる。
2. [tennis-drive](../../tennis-drive/SKILL.md) で、最後に保存できた checkpoint と設定を選ぶ。
3. 元と同じ入力に `--resume-of <元の run_id>` を加えて投入する。ジョブの中では `drive.py download … --verify` で
   checkpoint を `$TENNIS_MEIJI_IA_INPUT_DIR/ckpt/resume/` に取得し、`paths.checkpoint_root` を
   `$TENNIS_MEIJI_IA_INPUT_DIR/ckpt`、`run.resume` をその下の相対パスにする。

作業ルートごと消えた場合は、記録の `git.commit` を `bootstrap --commit` に渡して環境を作ってから投入する。
