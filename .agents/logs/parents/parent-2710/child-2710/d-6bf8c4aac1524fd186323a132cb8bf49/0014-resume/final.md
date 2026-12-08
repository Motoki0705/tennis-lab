W2の本番形状SDSは計測未成立です。雨の9フレーム・720×480は、VAEの3D畳み込みが追加20.02 GiBを要求し、0更新で停止しました。同じモデルと精度で試した2つのメモリ対策は、小型の雨・霧ともSDS勾配の同等性基準に届きませんでした。本番形状の秒／更新と霧のVRAMは未計測です。結果を [Draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233) に反映しました。

| 小型での対策 | Torch最大確保／予約 | 雨の勾配cosine | 霧の勾配cosine |
| --- | ---: | ---: | ---: |
| VAEの32行分割 | 5.48／6.99 GiB | 0.99056 | 0.99434 |
| VAE初段のcuDNN向け配置 | 5.15／6.35 GiB | 0.98951 | 0.99331 |

採用基準はcosine ≥0.999です。latent相対L2は0.000678〜0.001042、勾配相対L2は10.78〜14.61%でした。従来の小型SDSは雨・霧とも3更新、本番放出数のMPMは各259 tickを完了済みです。 [計測内訳](https://github.com/Motoki0705/tennis-lab/blob/110c3fa41e8de2f83d286f51f7169f4fea231a88/knowledge/runs/run-court-weather-sun-letitsnow/cost-evidence.json)

校正32視点の床では、alignment平面に対する符号付きcamera Z誤差のp50／p95は、TSDFが **−0.167／−0.056 m**、NHT期待Zが **+0.605／+2.539 m** でした。命中率は65.50%と100%。共通の有効画素では、32視点すべてでTSDFの絶対誤差p95が小さくなりました。W2のMPMは既にalignmentの床で衝突を処理しています。解析平面を共有proxyに加える案は、W1の霧で床の欠測を補い、該当する光線の経路長を変えます。 [床の視点別結果](https://github.com/Motoki0705/tennis-lab/blob/110c3fa41e8de2f83d286f51f7169f4fea231a88/knowledge/runs/run-court-weather-sun-letitsnow/floor-depth-evidence.json)

GPU占有は今回177.315秒、累計 **0.47382 GPU時間** です。静的学習・TSDF・MPM・撮影キャッシュの残費用はp10／p50／p90で **1.828／2.197／3.347 GPU時間**。消費済み分と小計p50だけで2.670 GPU時間となり、W2の暫定配分2.5時間を超えます。SDS・rollout・1,024枚描画を含む総費用は未算出です。継続する場合の実行環境と配分、共有メッシュと解析平面の採否を親の判断に返します。

`codex/parent-2710-issue-2710-w2` のHEADは `110c3fa41e8de2f83d286f51f7169f4fea231a88`。CPU契約27件（追加3件）、pre-commit、push前の規約テスト113件が通過しました。 [Let it Snow!固定commit `b9482f2d5421ea025a13cb14b1e432b681381ffc`](https://github.com/Motoki0705/let-it-snow/commit/b9482f2d5421ea025a13cb14b1e432b681381ffc) · [2DGS固定commit `4fa2e12c1a3c8ea7443a4eb2478db2e495ac7438`](https://github.com/Motoki0705/2d-gaussian-splatting/commit/4fa2e12c1a3c8ea7443a4eb2478db2e495ac7438)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}