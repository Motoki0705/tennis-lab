**メモリ対策2案は雨・霧とも不合格でした。** 小型SDSで分割なしを各3回、決定性を強制して各2回実行し、各グループ内でlatentとRGB勾配がビット単位で一致しました。各効果内で入力RGB・timestep・拡散ノイズも照合しました。 [Draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233)

| 対策 | 効果 | latent相対L2 | RGB勾配相対L2 | 勾配cosine |
| --- | --- | ---: | ---: | ---: |
| 32行分割 | 雨 | 0.000688 | 13.86% | 0.99047 |
| 32行分割 | 霧 | 0.000678 | 10.78% | 0.99423 |
| 初段のcuDNN向け配置 | 雨 | 0.000996 | 14.61% | 0.98942 |
| 初段のcuDNN向け配置 | 霧 | 0.001042 | 11.75% | 0.99319 |

分割なしの基準は勾配相対L2 **0**、cosine **1** でした。小型計測のGPU総使用量は最大サンプル10.273 GiB、最大プロセスRSSは7.941 GiB以内です。合格案がなく、9フレーム・720×480は再試行していません。前回の雨は追加20.02 GiBの確保要求で停止し、完了更新は0件でした。 [計測記録](https://github.com/Motoki0705/tennis-lab/blob/9124f957d6bddfc4dd72018443348ad05f4489f5/knowledge/runs/run-court-weather-sun-letitsnow/cost-evidence.json)

GPU占有は今回359.684秒、累計 **0.57374 GPU時間** です。静的学習・TSDF・MPM・撮影キャッシュの残費用はp10／p50／p90で **1.828／2.197／3.347 GPU時間**。消費済み分と小計p50で2.770 GPU時間となり、暫定配分2.5時間を超えます。SDS・rollout・1,024枚描画を含む総費用は未算出です。継続する場合のGPU実行環境と配分を親の判断に返します。共有proxyはcourt-000の解析床と床より上のTSDFを使い、ネットを粒子・霧の遮蔽物から外す方針を記録しました。実装は予算判断後です。 [費用と床の方針](https://github.com/Motoki0705/tennis-lab/blob/9124f957d6bddfc4dd72018443348ad05f4489f5/knowledge/runs/run-court-weather-sun-letitsnow/README.md)

`codex/parent-2710-issue-2710-w2` のHEADは `9124f957d6bddfc4dd72018443348ad05f4489f5`。CPU契約29件（追加2件）、pre-commit、push前の規約テスト113件、CI、Knowledge libraryが通過しました。PRラベル付与のworkflowは起動に失敗しました。 [Let it Snow!固定commit `121dd332e68f4f4a9e4506edcc2a42bcf09df194`](https://github.com/Motoki0705/let-it-snow/commit/121dd332e68f4f4a9e4506edcc2a42bcf09df194) · [2DGS固定commit `4fa2e12c1a3c8ea7443a4eb2478db2e495ac7438`](https://github.com/Motoki0705/2d-gaussian-splatting/commit/4fa2e12c1a3c8ea7443a4eb2478db2e495ac7438) · [ラベル付与ログ](https://github.com/Motoki0705/tennis-lab/actions/runs/47022835958)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}