#2707 の同一 job 計測、Co-DINO 取り込み、Pareto、overlay を `a1cd76a2973733b30d2bb27a77394ff384ee179f` にコミットしました。branch は `codex/parent-2707-issue-2707-primary` です。CPU テストは追加7件を含む104件が成功（5.89秒）、再現手順テストは1件成功（9.86秒）、pre-commit の Ruff・mypy も通過しました。push 前の規約テストをローカル job に登録済みです。

### Co-DINO と時間診断

両モデルの予測と receipt を SHA-256 で照合し、6,844画像・26,276参照BBoxで公開採点の全項目を再現しました。公式条件は Soft-NMS の減衰後最小 score 0.001 を含む公開後処理の残存行です。両モデルを10条件の bootstrap 対照に加え、全体の Recall@0.50／0.75 では両採点条件とも ViT-L が比較基準に選ばれました。 [出典と全指標](https://github.com/Motoki0705/tennis-lab/blob/a1cd76a2973733b30d2bb27a77394ff384ee179f/knowledge/runs/run-meiji-temporal-detr-detection/CODINO_BASELINES.md)

| PT16 条件 | Recall@.50／.75 | 小人物 Recall@.50 | 欠測長 P95（採点点） | 欠測→復帰 P95 | 交差で独立box | 重複候補つき一致 |
|---|---:|---:|---:|---:|---:|---:|
| Swin-L 公式 | 99.04%[local path] | 98.78% | 6.35 | 0.212秒 | 494／521 | 2,110 |
| Swin-L ≥0.50 | 97.51%[local path] | 96.31% | 13.20 | 0.440秒 | 312／521 | 0 |
| ViT-L 公式 | 99.14%[local path] | 98.96% | 7.00 | 0.234秒 | 497／521 | 4,729 |
| ViT-L ≥0.50 | 97.71%[local path] | 96.49% | 12.00 | 0.400秒 | 333／521 | 0 |

層別・残差・bootstrap の結果は [baselines.json](https://github.com/Motoki0705/tennis-lab/blob/a1cd76a2973733b30d2bb27a77394ff384ee179f/outputs/meiji-temporal-detr-detection/codino-comparison-v1/baselines.json) と [比較表](https://github.com/Motoki0705/tennis-lab/blob/a1cd76a2973733b30d2bb27a77394ff384ee179f/outputs/meiji-temporal-detr-detection/codino-comparison-v1/comparison.csv) に保存しました。

### 計測と下流接続

- **同一 job**では単フレーム8条件と TAQ・MeMOTR の標準 stride 1 を交互に配置し、390入力・定常300点で比較します。長系列は時系列モデルで測定します。前後の loadavg、上位 CPU プロセス、GPU compute 一覧を記録し、外部 CPU が2秒間隔で2回連続して1論理コア以上を使うか、別の GPU compute プロセスが見つかった条件は1回再測定します。再開で job ID が分かれた場合、Pareto は選んだ1 job の計測だけを使います。PT16 を含む10条件は約10.6–14.2分＋初期化・デコード等の見積もりです。 [実行手順](https://github.com/Motoki0705/tennis-lab/blob/a1cd76a2973733b30d2bb27a77394ff384ee179f/knowledge/runs/run-meiji-temporal-detr-detection/README.md%23same-job-speed-comparison)
- **Co-DINO の速度**は固定 #3197 の `Assets.verify()` と `benchmark_adapter()` を、固定 Co-DETR・MMCV 環境の別プロセスから呼べます。390入力の概算は Swin-L 約4.0分、ViT-L 約7.8分＋初期化です。同一 job への追加は Farah との確認待ちです。 [環境と入口](https://github.com/Motoki0705/tennis-lab/blob/a1cd76a2973733b30d2bb27a77394ff384ee179f/knowledge/runs/run-meiji-temporal-detr-detection/CODINO_BASELINES.md%23%E9%80%A3%E7%B6%9A%E5%8C%BA%E9%96%93%E3%81%AE%E9%80%9F%E5%BA%A6-job-%E3%81%B8%E3%81%AE%E6%8E%A5%E7%B6%9A%E8%AA%BF%E6%9F%BB)
- **Pareto と overlay**は、既存の連続速度8条件で frontier の算出を確認し、DINO TRT16 の保存予測で各25フレームの動画を作成・目視確認しました。時系列の raw・track パネルは CPU fixture で、ID の色分けと保持・不明行の破線表示を確認しました。 [Pareto smoke](https://github.com/Motoki0705/tennis-lab/blob/a1cd76a2973733b30d2bb27a77394ff384ee179f/outputs/meiji-temporal-detr-detection/pareto-smoke.json) · [004/cam3 f282](https://github.com/Motoki0705/tennis-lab/blob/a1cd76a2973733b30d2bb27a77394ff384ee179f/outputs/meiji-temporal-detr-detection/overlays/004-cam3.mp4) · [028/cam3 f641](https://github.com/Motoki0705/tennis-lab/blob/a1cd76a2973733b30d2bb27a77394ff384ee179f/outputs/meiji-temporal-detr-detection/overlays/028-cam3.mp4)
- **Tennis Scene**への検出差替えは `person_detections` v2 に変換し、ViTPose・CLIP と既存 tracker を使う経路です。native ID を使う経路は `person_tracks` v7 と観測・pose・外観の evidence を供給して tracker 段を置き換えます。視点間 ID は既存の `player_association` が決めます。次の検証候補は #2636 の2区間で、独立boxと ID の前後から選別・視点間対応・三角測量まで照合します。 [接続調査](https://github.com/Motoki0705/tennis-lab/blob/a1cd76a2973733b30d2bb27a77394ff384ee179f/knowledge/runs/run-meiji-temporal-detr-detection/TENNIS_SCENE.md)

変更は run の `baseline_inputs.py`、`score_baselines.py`、`paired_speed.py`、`speed.py`、`temporal_speed.py`、`pareto.py`、`render_overlay.py`、`sequence_outputs.py`、文書3本とテスト2本です。規約テスト成功後に push します。実重みの GPU 実行と queue 投入は引き続き親の指示待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T234335Z_1b84d8e8d348_temporal-paired-tools-prepush"]}}