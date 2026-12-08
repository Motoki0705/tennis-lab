---
id: run-i3785-match-storage-cutover
type: run
task: tennis_scene
sequence: 220
recorded_at: '2026-12-08'
title: 試合データ配置切替の容量と参照の監査
issue: 3785
provider: codex
date: '2026-12-08'
status: done
summary_impact: none
config: {}
metrics:
  stage2_reclaim_d_bytes: 352583680
  stage2_reclaim_e_bytes: 171393236992
  stage2_e_retained_bytes: 91495600128
  stage2_e_external_link_names: 28099
repro:
  commit: 1ed274e0b4ae7c1dd8655009749904225b614304
  command: 'bash knowledge/runs/run-i3785-match-storage-cutover/repro.sh "$TENNIS_DATA_MOUNT"'
artifacts:
  run_dir: knowledge/runs/run-i3785-match-storage-cutover
parents: [run-i3784-match-scene-store]
relations: []
papers: []
tags: []
---

第1段では、Eの明治3カメラ・単眼7件を同一マウント内で移設し、旧参照を解除する。終了原因の旧ファイル57件と旧案内1件を対象にする。第1段後にEの既存497ファイルを保全し、常駐分類で完全なミラーを作る。第2段は #3927 のマージと旧読取経路の検査後に実行する。 [操作手順](../../runs/run-i3785-match-storage-cutover/README.md)

第2段で旧配置全体を取り除いた場合の回収見積りはDが352,583,680 B、Eが171,393,236,992 B。Eで残る91,495,600,128 Bは対象外の別名28,099件が保持する。同じinodeを複数の別名ディレクトリで数えた分を重複から除いた。 [容量と別名の一覧](../../runs/run-i3785-match-storage-cutover/inventory.md)

人物pose固定bundleの目録では、人間が選定を承認した6クリップと目視承認に使った動画24本を照合した。手入力の関節座標・box・マスクは0件で、評価画像6,844件の参照はSMPLの投影と保存観測に基づく。第2段の後は採点器に別の固定bundleを渡す必要がある。 [計測出力](../../runs/run-i3785-match-storage-cutover/dry-run.txt)

ここで確認したのはデータ配置、参照元、回収見積りであり、標準pipelineの採用構成・精度・研究上の次の判断は従来の要約を引き継ぐ。 [標準pipelineの要約](../../summary.md#標準pipelinetennis_scene)
