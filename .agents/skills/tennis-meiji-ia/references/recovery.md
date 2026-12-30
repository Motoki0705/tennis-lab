# 復旧

まず `status <run_id>` の `state`、`reason`、`next` を見る。`next` に理由ごとの次の操作が入る。
SSH に届かないときは Drive の記録が返る。

- 投入の返事が来なかったときは、再投入の前に `status <run_id>` で確かめる。run ID は投入の開始時に表示される。
- `lost` は、サーバーの再起動などで、記録が途中のまま残った状態。`cancel <run_id>` で閉じると、
  [残りの片付け](jobs.md#終わった後の片付け)も始まる。
- `drive_save_failed` では、成果物がサーバーにだけ残っていることがある。先に `fetch` で回収する。
  Drive の認証が失効していたら、本人に再認証を頼む。
- 学習中の checkpoint の保存に失敗すると、`stderr.log` に `ArtifactStoreError` が出て `command_failed` で終わる。

## 再開

再開できるのは、Drive で照合できた最後の checkpoint から。checkpoint のない推論や診断は、同じ commit と入力で投入し直す。

1. 元の run が終わったことを `status <run_id>` で確かめる。
2. [tennis-drive](../../tennis-drive/SKILL.md) で、最後に保存できた checkpoint と設定を選ぶ。
3. 元と同じ入力に `--resume-of <元の run_id>` を加えて投入する。ジョブの中では `drive.py download …` で
   checkpoint を `/hpc_share` の上の `${TENNIS_MEIJI_IA_OUTPUT_DIR%/*}/ckpt/resume/` に取得し、`paths.checkpoint_root` をその `ckpt`、
   `run.resume` をその下の相対パスにする。ほかの重みも使うなら、同じ `ckpt` の下に置く。学習が終わったら消す。

作業ルートごと消えた場合は、記録の `git.commit` を `bootstrap --commit` に渡して環境を作ってから投入する。
