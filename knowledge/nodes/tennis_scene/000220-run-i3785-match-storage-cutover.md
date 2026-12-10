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

2026-12-08 に親が第1段を適用し、Eの既存部分コピーを保全して常駐分類で完全なミラーを作った。#3927 の統合後のdry-runで旧読取経路は0件。人間の承認を得た第2段はEの読み取り専用ディレクトリで一度停止し、親が残存対象を照合して手動で完了した。両ディスクに `matches` だけが残り、試合の全件検証と保管scanが通った。ミラー前のEの保全コピーは相対パスとサイズの照合後に削除した。 [実行結果と手順](../../runs/run-i3785-match-storage-cutover/README.md#2026-12-08-の第2段の実行結果)

第2段で旧配置全体を取り除いた場合の回収見積りはDが352,583,680 B、Eが171,393,236,992 B。Eで残る91,495,600,128 Bは対象外の別名28,099件が保持する。同じinodeを複数の別名ディレクトリで数えた分を重複から除いた。 [容量と別名の一覧](../../runs/run-i3785-match-storage-cutover/inventory.md)

人物pose固定bundleの目録では、人間が選定を承認した6クリップと目視承認に使った動画24本を照合した。手入力の関節座標・box・マスクは0件で、評価画像6,844件の参照はSMPLの投影と保存観測に基づく。固定bundleは第2段で削除した。採点の再実行には別の固定bundleが必要となる。 [計測出力](../../runs/run-i3785-match-storage-cutover/dry-run.txt)

ここで確認したのはデータ配置、参照元、回収見積りであり、標準pipelineの採用構成・精度・研究上の次の判断は従来の要約を引き継ぐ。 [標準pipelineの要約](../../summary.md#標準pipelinetennis_scene)
