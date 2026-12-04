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
