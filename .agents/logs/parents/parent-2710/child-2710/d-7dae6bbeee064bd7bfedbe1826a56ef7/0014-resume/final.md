W1の雨・霧各6段を32視点で評価するQAと、合格段だけを各512枚先行描画する雨・霧のジョブを、共有queueに順番に登録しました。実装と再現手順は [draft PR #3194](https://github.com/Motoki0705/tennis-lab/pull/3194) にpush済みです。HEADは `a6929fe7044159475abee351cc2f50503814538b` です。

- W2でも使える共通指標を追加しました。コート面とラインの減衰・遮蔽率・コントラスト保持率を測ります。幾何QAは全32視点、強度比較は効果ごとに凍結割当が一致する16視点を使います。 [測定関数と入出力](https://github.com/Motoki0705/tennis-lab/blob/a6929fe7044159475abee351cc2f50503814538b/knowledge/runs/run-court-weather-sun-weatheredit/README.md)
- 学習用1,024視点の深度を共有PLYから作成し、固定IDとハッシュを照合しました。CPUで117.69秒、ピークRSSは0.91 GiB。先行描画の見積もりは、全12段が合格した場合に約25〜28分です。
- 対象CPUテスト12件とpush前規約テスト113件が成功しました。CPU fixtureでは保存済みshardの再利用と、ハッシュが変わったJPEGの拒否を確認しました。CIは起動済みで、[PR labeler](https://github.com/Motoki0705/tennis-lab/actions/runs/47361399043) は `startup_failure` で終了しました。

3件のGPUジョブはFIFO待ちです。今回の描画実測は完了後に集計し、弱・中はW2の本番分布を受けて確定します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203603904436582994_2026-12-04T14-54-55-563417005Z_4100053_i2710-w1-shared-grid-qa.job","0-8203603488392587495_2026-12-04T15-01-51-607412504Z_61366_i2710-w1-shared-grid-rain-cache.job","0-8203603488046145979_2026-12-04T15-01-51-953854020Z_60706_i2710-w1-shared-grid-fog-cache.job"]}}