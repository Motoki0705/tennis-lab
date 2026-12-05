---
title: training queueのworkerは最小のPATHでjobを実行する
summary: queue workerのPATHは最小で、nvidia-smi等が見つからない。jobでは絶対パスを使う。
applies_to: all
source: 2026-12-04、#2710のqueue job（A0のfitとNHT参照描画）が同じ原因で起動前に失敗した。
created: &id001 2026-12-05
last_verified: *id001
evidence: '`systemctl --user cat` でqueue serviceのunitを開き、Environmentに PATH が無いこと、jobのログで `nvidia-smi` などの解決失敗を確かめる。'
citations:
- path: .agents/skills/training-queue/SKILL.md
---

training queueのworkerはsystemdのtransient unitとして動き、Environmentには `TRAINING_QUEUE_DIR` しか無い。jobはsystemd既定の最小のPATHで実行されるため、対話シェルでは通るコマンドでも見つからないことがある。

2026-12-04には、A0の下流学習のfitとvalが `nvidia-smi`（WSLでは `/usr/lib/wsl/lib`）を見つけられず、学習の起動前に終了した。同じ日にNHTの描画実行ファイルも解決できず、参照描画のjobが失敗した。

- jobのコマンドでは、外部の実行ファイルを絶対パスで呼ぶか、job内でPATHを明示する。
- 投入前に `env -i PATH=/usr/bin:/bin bash -lc ...` のような最小環境で、実行ファイルを解決できるかをCPUで確かめる。
- 失敗はGPUを使う前に起きるので、依存する後続jobもまとめて失敗する。再投入の前に後続の状態も確認する。

## 再起動後はworkerが止まったまま

手元のWSLが再起動すると、共有training queueのworkerは自動では起動しない（systemdの常駐unitが無く、`start` で起動したtransientなworkerが止まる）。queuedのjobは `wait=next` のまま残り、GPUは空く。2026-12-05 03:30の再起動では、約5時間GPUが空いた。

再起動で止まった走行中のjobは `Terminated` / exit 143 で `failed/` に入る。これは失敗ではなく中断で、依存する後段jobは前段の出力が無いため入口で止まる。親の手動ワーカー（Codex）も止まり、`followup_controller_lost` または `liveness_unknown` になる。

復旧の手順:
1. `training_queue.sh status` で `worker: stopped` を確かめ、`start --idle-timeout 2147483647` で起動し直す。
2. 中断したjobの後段でqueuedに残ったものはcancelし、前段からまとめて投入し直す。
3. 止まった手動ワーカーは、boot IDが変わったことを根拠に `agent_exec.sh stop --cleanup-confirmation` で回収を確認してから再開する（確認しないと `run-worker` は「follow-up is active」で拒否する）。
