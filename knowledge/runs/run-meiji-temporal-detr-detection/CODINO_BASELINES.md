# Co-DINO PT16 の単フレーム対照

#2702 の実行版は `829cda0d08fde4b5347a26e28a565d8f7c31266a`。PR #3197 の固定コミット `3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03` にある `stage1-evidence.json`（SHA-256 `4c4fb7a947627881bbecb8a52895e20406b9ee90bedce80698d727c98c4543dc`）から予測・receipt・queue の出典を照合した。両モデルとも6,844画像で `score_players` の JSON 出力が公開 receipt 全項目と一致した。 [#3197](https://github.com/Motoki0705/tennis-lab/pull/3197) · [固定した実行証拠](https://github.com/Motoki0705/tennis-lab/blob/3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03/knowledge/runs/run-meiji-codetr-dinov3-detection/stage1-evidence.json)

| #2702 PT16 B=1 | 予測 SHA-256 | 採点 receipt SHA-256 |
| --- | --- | --- |
| Swin-L | `b4f3dce2b579b74cd2f51ead7ff3ea0253072dc080c12b516ca441059588d91f` | `3df5264af1b51e89a0ff791c5dc53c4fe36e44126aee0d6cccdb1c4b154470ef` |
| ViT-L | `9540299cdfea38490e5600d2ed2d08a6126f5ea25fb4d0756c172c4004a3098e` | `9a7b5f82043aab767ec10b96554f2ecc1ae4cf67066fdc825e216faa8d803548` |

公式出力条件は全クラスの sigmoid top-k、class-aware linear Soft-NMS（IoU 0.8、減衰後の最小 score 0.001、offset 0）、全クラス上限、person 抽出を順に適用した残存行。top-k と上限は Swin-L が900／300、ViT-L が1,500／1,000。公式条件の receipt は `score_cutoff=null` で、抽出済み person 行に追加の閾値は適用していない。共通条件では、同じ行に score ≥0.50 を適用した。 [固定した公式後処理と照合結果](https://github.com/Motoki0705/tennis-lab/blob/3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03/knowledge/runs/run-meiji-codetr-dinov3-detection/CODINO.md)

| モデル・採点条件 | Recall@.50／.75 | 小人物 Recall@.50 | 完了欠測run／観測run | 完了欠測長 P95（採点点） | 欠測開始→復帰 P95（秒） | 部分遮蔽からの復帰 P95（秒） | 交差で独立box | 重複候補つき一致 | 中心残差 P95（BBox高） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Swin-L 公式出力 | 99.04%／49.00% | 98.78% | 94／100 | 6.35 | 0.212 | 0.002 | 494／521 | 2,110 | 0.0343 |
| Swin-L ≥0.50 | 97.51%／47.80% | 96.31% | 137／152 | 13.20 | 0.440 | 0.204 | 312／521 | 0 | 0.0298 |
| ViT-L 公式出力 | 99.14%／49.93% | 98.96% | 80／87 | 7.00 | 0.234 | 0.002 | 497／521 | 4,729 | 0.0330 |
| ViT-L ≥0.50 | 97.71%／48.72% | 96.49% | 131／146 | 12.00 | 0.400 | 0.177 | 333／521 | 0 | 0.0282 |

Recall の全体は26,276参照、小人物は13,330参照。中心残差は各採点条件で対照10条件がともに一致した前後の採点点を使う。部分遮蔽からの回復は60機会、完全遮蔽からの回復は0機会だった。表示している遅延は評価格子上の値。統合box候補の交差点数は公式の Swin／ViT が19／22、共通条件が146／139。10条件の層別 bootstrap では両採点条件の全体 Recall@.50 と Recall@.75 で ViT-L が優位判定の基準に選ばれた。採点条件間で残差を算出する共通一致集合は異なる。 [時間診断の定義](../../../src/tennis_scene/evaluation/player_pose/README.md)

CPU 集計はローカル job `20261201T232610Z_4dc3e527f56e_temporal-codino-baselines`、終了値0、資源取得から39.80秒。全体の経過は183.56秒。採点時点の基底 HEAD は `ce81302e1540ef7d9a73cbe1eb218434066f81e9` で、追加スクリプトを作業中のツリーから実行した。結果にはそのスクリプトの SHA-256 も記録している。作業出力 `codino-comparison-v1/baselines.json` は `357133a14419ecd9f1d3c93b3397881a8a1c70223d47af952752956caab5d497`、10条件×2採点条件の `comparison.csv` は `6c4f0ac2d6ad267444692be919f748a819dbac16af20293d4dfec065de585841`。 [再現手順](README.md#co-dino-controls)

## 連続区間の速度 job への接続調査

実行版と #3197 の `codino.py` は同じ Git blob `1328d05704ff9078027bec210e74a7c443c9162a`。固定コミットのファイルを自 worktree の作業出力へ取り出し、別プロセスから読み込める。入口は `Assets(model_id, upstream, weights).verify()` と `benchmark_adapter(assets, Backend.PT16, torch.device("cuda:0"), None)`。返る `BenchmarkAdapter` を本 run の `measure_control()` に渡せば、既存の BGR → native-pixel BBox と同期 stage を390フレームで計測できる。既存の `codino.py speed` は固定96画像 manifest 専用の入口。 [固定 adapter](https://github.com/Motoki0705/tennis-lab/blob/3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03/knowledge/runs/run-meiji-codetr-dinov3-detection/codino.py) · [連続区間の計測入口](temporal_speed.py)

必要な環境は Python 3.11、Torch 2.13.0+cu130、固定 Co-DETR ソースと MMCV 1.5.0、MMDetection 2.25.3、依存 overlay と sm_120 対応 MMCV ネイティブ拡張。元 worktree の資産を読み取りで利用し、`PYTHONPATH` には実行 worktree、`Co-DETR`、`mmcv-v1.5.0`、`python-deps`、旧対照の run を指定する。設定は B=1、Torch 4 threads、OpenCV 1 thread、TF32 無効。入力の pad 後サイズは1,152×2,048。公開96画像の定常平均から390入力へ単純換算すると Swin-L が約4.0分、ViT-L が約7.8分。過去の NVML peak delta は4.56／10.05 GiB。この時間には初期化等が加わる。Co-DINO の同一 job への追加は #2702 親との確認待ち。 [固定した環境設定](https://github.com/Motoki0705/tennis-lab/blob/3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03/knowledge/runs/run-meiji-codetr-dinov3-detection/codino_run.sh) · [計測 receipt の出典](https://github.com/Motoki0705/tennis-lab/blob/3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03/knowledge/runs/run-meiji-codetr-dinov3-detection/stage1-evidence.json)
