---
task: plcs
sequence: 45
recorded_at: 2026-06-21
date_source: experiment_date
papers: []
id: run-i539-deep16-chunked
type: run
title: i539_deep16_chunked
issue: 539
provider: claude
session: 8722d9dc-5894-4536-8e54-d03e3e34949a
date: '2026-06-21'
status: done
config:
  model: multiview_axial_split_asym_deep16
  loss: canonical_rot
  data: chunked_multiview_sequence_bs8
metrics:
  position_error_m: 0.632468
  position_error_std_m: 0.427218
  position_error_median_m: 0.570044
  angular_error_deg: 19.106464
  angular_error_std_deg: 17.564915
  angular_error_median_deg: 15.116028
  x_error_m: 0.386135
  y_error_m: 0.393653
  z_error_m: 0.054669
  position_accuracy: 0.444144
  angle_accuracy: 0.496832
  position_accuracy_0.5m: 0.444144
  position_accuracy_1m: 0.870986
  position_accuracy_2m: 0.975792
  angle_accuracy_10deg: 0.344749
  angle_accuracy_15deg: 0.496832
  angle_accuracy_30deg: 0.804058
repro:
  commit: d407e54cdb903d7082aa4011b2a6f8cb0426c7cc
  branch: exp/i525-asym
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/kamimura/projects/tennis-lab/.venv/bin/python
    -m src.tasks.plcs.scripts.train model=multiview_axial_split_asym_deep16 data.batch_size=4
    training.trainer.accumulate_grad_batches=2 data=chunked_multiview_sequence_bs8
    data.seq_len_range=[64,256] loss=canonical_rot training.trainer.max_epochs=200
    run.gpus=1
artifacts:
  run_dir: knowledge/runs/run-i539-deep16-chunked
  predictions: {status: deleted, record: knowledge/runs/run-i539-deep16-chunked/artifact-manifest.json#/files/0}
  log: .training_queue/logs/1782037138483198726_185287_i539_deep16_chunked.log
  curves: knowledge/runs/run-i539-deep16-chunked/curves.png
parents:
- run-i535-asym-deep16-rerun
- run-i518-exp10
relations:
- to: run-i535-asym-deep16-rerun
  rel: compares
- to: run-i539-wide-chunked
  rel: compares
- to: run-i539-ex10-chunked
  rel: compares
tags:
- plcs
- canonical
- split-trunk
- asymmetric
- depth
- chunked
- data-rich
- capacity-frontier
---

## 考察 / Findings

**訂正（2026-12-24）:** この実行はchunkを一度も読まず、固定データだけで学習していた。本文の「chunked」「data-rich」は、固定データでの学習と読み替える。値は変わらない。新しいデータの供給やchunkの切り替えで結果を説明している考察は、成り立たない。[根拠と影響](../../reports/chunked-training-fixed-data-20261224.md)

### 要約
非対称深さ deep16（rot16/512, 142.3M）を chunked（data-rich）で学習。回転 19.11°/位置 0.632m で**本群最下位**。深さ偏重は data-rich でも不利。

### アーキテクチャ詳細
`multiview_axial_split_asym_deep16` + `canonical_rot` + `data=chunked_multiview_sequence_bs8`。effective batch=8（bs4×accum2）、`data.seq_len_range=[64,256]`、val/test は固定 `scene_dir`。`exp/i525-asym` worktree（commit `6d24b4d`）。

### メトリクスの解釈
test 回転 `19.11°`（median `15.12°`）/ 位置 `0.632m`。curves.png: **ep86 で early-stop**（3群中最速）、train ang `13.50°` vs val `18.90°` ＝ 未収束気味で plateau。

### アーキテクチャ⇄メトリクスの因果考察
rot 偏重の 142.3M は、chunked の高分散ストリームを 86ep で取りきれず ex10（78.1M）より早く plateau して停止したと解釈（仮説）。容量を「深さ」に振っても data-rich で回転は伸びない。early-stop × chunk ローテーション交絡の注意は [[run-i539-ex10-chunked]] と同様。

### 既存実験との比較
固定データ [[run-i535-asym-deep16-rerun]]（10.41°/0.252m）より悪化。同一 chunked 条件で [[run-i539-ex10-chunked]]（15.84°）より悪く本群最下位、[[run-i539-wide-chunked]]（10.33°）に大きく劣る（`compares`）。「深さが回転の主レバー」(#535 当初・撤回済) は data-rich でも不成立。

### 次に有効な実験
深さ偏重ラインは打ち切り、容量は「幅」に振る（wide 路線）。early-stop 緩和での再確認は #539 Phase2。
