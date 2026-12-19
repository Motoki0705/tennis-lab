# 中断・消失・Drive 障害からの復旧

## 共通の手順

1. `meiji_ia.py doctor`、対象の `status --via drive --run-id <run-id>`、接続できる場合は
   LSF の `bjobs -a <LSF ID>` を照合する。Drive の運用記録から完全 commit SHA、入力、
   出力先、停止理由を確認する。LSF 上の元ジョブが終端にあることを確かめる。
2. 消失や不整合が見つかったら [bootstrap](environment.md#構築と再構築) で対象 commit の
   環境を構築し、doctor で照合する。別 commit でロックやビルド入力が違う場合は別ルートを使う。
3. [tennis-drive](../../tennis-drive/SKILL.md) で最後に保存できた checkpoint と設定を選ぶ。
   ジョブのコマンドで `drive.py download ... --verify` を使い、checkpoint を
   `$TENNIS_MEIJI_IA_INPUT_DIR/ckpt/resume/` に取得する。`paths.checkpoint_root` を
   `$TENNIS_MEIJI_IA_INPUT_DIR/ckpt` にし、取得先の相対パスを `run.resume` に渡す。
   [投入](jobs.md#投入) 時に同じ入力を指定し、`--resume-of <元run-id>` を付けて attempt を
   結び付ける。新しい run ID の出力先に保存する。

checkpoint のない推論・診断は、固定された入力と commit から再実行する。
学習で回復できる進みは、照合済み checkpoint の時点まで。

## 事象と確認先

| 事象 | 検知と対応 |
| --- | --- |
| `/hpc_share` の作業ルートが消えた | doctor の `root_missing` と Drive の運用記録を照合し、bootstrap からやり直す。 |
| 学習中に入出力が消えた | I/O エラーとコマンドの終了値を確認する。run 自体が消えた場合は LSF と最後の Drive heartbeat を照合し、復旧手順で attempt を記録する。 |
| venv や opt が消えた | `env.sh --job` の失敗や doctor の `environment_invalid` を確認し、bootstrap を再実行する。 |
| VPN が切れた | ジョブと Drive 同期は継続する。WSL は `status --via drive` に切り替える。SSH 操作が必要になったら [VPN 接続手順](setup.md#vpn) に従う。 |
| 他の利用者の GPU 使用 | `gpu_busy` や `foreign_gpu_process` と `gpu.csv` を確認する。空いていることを確かめてから予算内で再投入する。 |
| ラッパーの Drive 保存失敗・認証失効 | 運用記録の周期保存・正常終了時の保存と `--outputs` の最終照合には 10 分間の再試行を適用する。`drive_unwritable`、`drive_save_failed`、古い heartbeat を確認する。認証が失効したら人間が再認証し、サーバーのホームに専用設定を配置する。残っているサーバー側の成果物を先に照合・回収する。 |
| 学習の checkpoint 保存失敗 | ArtifactStore の保存エラーでコマンドはその時点で `command_failed` になる。`stderr.log`（コマンドが出力を統合している場合は `stdout.log`）の `ArtifactStoreError` を確認し、Drive の最新の照合済み checkpoint から再開する。 |
| サーバー再起動・LSF 停止 | `bjobs` の `EXIT` または古い heartbeat を照合する。SIGKILL や再起動で残った run 固有の `/tmp` はジョブ終端と回収状況を確認して片付ける。 |
