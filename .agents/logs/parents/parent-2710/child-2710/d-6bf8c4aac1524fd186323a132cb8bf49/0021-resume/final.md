meiji-iaの接続復旧後、LSF CPUジョブ **3551** が本番入力1,013件のSHA照合と雨・霧の入力検証を339秒で完了しました。A100 80 GBの排他ジョブ **3552（雨）・3553（霧）** は、各3更新、9フレーム・720×480、Torchの割当上限なしで投入済みです。先行ジョブの終了時刻が未定のため、完了時刻は未定です。各ジョブは開始後60分が上限です。

描画は、実データの32視点QAでメモリ上限内に収まることを確認したうえで、手元GPUを使う計画です。W1と同じ距離帯・被覆率で、W2の1,024視点を集計するスクリプトを追加しました。実B00の4視点とテスト用の1,024視点で集計経路を確認し、CPUテスト27件、規約テスト113件、pre-commitが通過しました。 [実行証拠と入力SHA](https://github.com/Motoki0705/tennis-lab/blob/6b1a441b6d5caa50555c1f7f18600276b854b02c/knowledge/runs/run-court-weather-sun-letitsnow/cost-evidence.json)

累計GPU時間は手元 **1.12495時間**、meiji-ia **0時間**です。本番1,000更新のジョブ分割と残りの費用は、両パイロットの実測で確定します。現時点で人間の追加判断は不要です。 [draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233) · [SDS固定fork](https://github.com/Motoki0705/let-it-snow/commit/121dd332e68f4f4a9e4506edcc2a42bcf09df194)

HEAD `6b1a441b6d5caa50555c1f7f18600276b854b02c`

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T145948Z_8cee534d3acc_i2710-w2-lsf-pilots"]}}