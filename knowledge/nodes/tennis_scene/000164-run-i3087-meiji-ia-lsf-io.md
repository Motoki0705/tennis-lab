---
id: run-i3087-meiji-ia-lsf-io
type: run
task: tennis_scene
sequence: 164
recorded_at: '2026-12-01'
title: meiji-ia の LSF 排他・ジョブ取り消しと入力 I/O
issue: 3087
provider: codex
date: '2026-12-01'
status: done
summary_impact: none
config:
  execution_site: meiji-ia
  lsf_queue: gpu
  lsf_gpu_request: 'num=1:mode=exclusive_process:j_exclusive=yes'
  lsf_job_terminate_interval_seconds: 10
  shared_filesystem: nfs
  local_filesystem: xfs
  rclone_version: v1.76.0
metrics:
  nfs_small_read_mb_s: [35.34, 103.98]
  tmp_small_read_mb_s: [204.60, 361.95]
  nfs_large_read_mb_s: [121.80, 138.44]
  tmp_large_read_mb_s: [540.21, 544.98]
  drive_large_upload_mb_s: 11.04
  drive_large_download_mb_s: 13.84
  drive_small_upload_mb_s: 0.15
  drive_small_download_mb_s: 0.35
  drive_roundtrip_sha256_matches: 129
artifacts:
  run_dir: knowledge/runs/run-i3087-meiji-ia-lsf-io
tags: [meiji-ia, lsf, storage]
---

2026-12-01 に meiji-ia の A100 1基で LSF を試験し、同じ実行ホストでストレージを比較した。結果は標準 pipeline のサーバー実行（#3095）と学習に使う共通の運用条件で、Tennis Scene のモデル選定・精度の判断は [研究サマリー](../../summary.md#標準pipelinetennis_scene) 掲載の検証に基づく。試験のコマンドと実行時のスクリプトは [run bundle](../../runs/run-i3087-meiji-ia-lsf-io/README.md) に保存した。[#3087 の計測コメント](https://github.com/Motoki0705/tennis-lab/issues/3087#issuecomment-7305139051)

## LSF の排他と取り消し

- `-gpu "num=1:mode=exclusive_process:j_exclusive=yes"` を指定した。GPU 0 の compute mode は投入前が `Default`、両ジョブの実行中が `Exclusive_Process`、両ジョブ終了後のアイドル時が `Default` だった。両ジョブ内で `CUDA_VISIBLE_DEVICES=0`、LSF の実効要求で `mps=no`、割り当てで `<host>:0` を確認した。
- ジョブ 3401 の稼働中に投入した同一要求のジョブ 3403 は `PEND` になった。`bjobs -l` の理由は `ngpus_physical` の確保不足。3401 の終了後に 3403 が GPU 0 を割り当てられ、`DONE` になった。
- 通常の `bkill 3401` で Bash と Python 子プロセスの双方が `SIGINT` を受け、約9.01秒後に `SIGTERM` を受けた。子の最終生存記録は `SIGINT` の約17.93秒後だった。同じ UTC 秒のジョブ履歴に `TERM_OWNER`、`bjobs` に終了値 `9` が記録され、約18秒での `SIGKILL` と判断した。強制終了時刻は生存記録とジョブ履歴からの推定。
- `bparams -a` は `JOB_TERMINATE_INTERVAL = 10 (seconds)` を返し、`bqueues -l gpu` には `JOB_CONTROLS` と `TERMINATE_WHEN` の表示がなかった。シグナル順序は IBM の既定動作と一致した。[IBM の bkill リファレンス](https://www.ibm.com/docs/en/spectrum-lsf/10.1.0?topic=reference-bkill)

## 入力 I/O

GPU ジョブと SSH ログインの実行ホストが同一だったため、ログイン先で `/hpc_share`（NFS）と `/tmp`（XFS）を比較した。毎回 `POSIX_FADV_DONTNEED` を指定し、対象データのクライアント側ページキャッシュが 0 B であることを `fincore` で確認した。メタデータと NFS サーバー側のキャッシュは制御外。計測区間は1プロセスによる open・read・close で、値は実測バイト数を経過秒と 1,000,000 で割った MB/s。

| 読み出し元 | 3,000 × 100 KiB（307,200,000 B） | 1 × 2 GiB（2,147,483,648 B） |
| --- | --- | --- |
| `/hpc_share` | 35.34 / 103.98 MB/s（8.692 / 2.954秒） | 121.80 / 138.44 MB/s（17.631 / 15.512秒） |
| `/tmp` | 204.60 / 361.95 MB/s（1.501 / 0.849秒） | 540.21 / 544.98 MB/s（3.975 / 3.940秒） |

同じホストの `/tmp` と Drive の間では、rclone v1.76.0 でサイズ別・方向別に1回ずつ転送した。時間には rclone の起動、接続、一覧取得を含む。

| 方向 | 1 × 128 MiB（134,217,728 B） | 128 × 100 KiB（13,107,200 B） |
| --- | --- | --- |
| サーバー → Drive | 11.04 MB/s（12.153秒） | 0.15 MB/s（88.577秒） |
| Drive → サーバー | 13.84 MB/s（9.699秒） | 0.35 MB/s（37.760秒） |

往復した129ファイル（147,324,928 B）の SHA-256 がすべて一致した。Drive の試験ディレクトリを `--drive-use-trash=false` で削除し、サーバーの NFS・`/tmp` 上の試験ディレクトリも削除して、3か所すべての消失を確認した。

## 採用した既定と #3092 への申し送り

- Drive を入力の正本とし、学習・推論ともジョブ専用のローカル `/tmp` へ取得する。今回の `/tmp` は小ファイルで NFS の約3.5〜5.8倍、大ファイルで約3.9〜4.4倍だった。`/hpc_share` は消去され得るため、再取得元は Drive に置く。小ファイルが多いデータはアーカイブ単位で取得し、実行ホストで展開する。転送の方針は上記のファイル数による実測差に基づく。
  - 2026-12-29 追記: 置き場所の推奨は取り下げた。管理者の依頼（2026-12-28）により `/tmp` にデータを置かず、入力は `/hpc_share` の run ごとの
    ディレクトリへ取得する。今の約束は [jobs.md](../../../.agents/skills/tennis-meiji-ia/references/jobs.md#入力) にある。
- `lsf_job.sh` は `INT` と `TERM` の両方を捕捉し、最初の受信から終了処理を始める。後続シグナルでの二重実行を防ぐ。子プロセスにもシグナルが届き、強制終了までの猶予は今回約18秒だった。大きな成果物とチェックポイントは通常運転中に Drive へ保存し、最終同期を状態や小さなログに絞る。
- LSF 経由で排他を確保し、LSF 外の利用も考慮して実行前の GPU 使用確認を続ける。大学への問い合わせ結果と利用方針は親で確認済み。[大学の回答要旨](https://github.com/Motoki0705/tennis-lab/issues/3087#issuecomment-7304324174)
