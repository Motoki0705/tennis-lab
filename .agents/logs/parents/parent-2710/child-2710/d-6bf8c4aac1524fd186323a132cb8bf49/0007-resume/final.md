W2の実測、TSDFの容量試算、SDSの修正をDraft PR #3233へ反映しました。公開HEADは `818f0d5cfd72ade61909b2235edf7475addd9f69` です。CPU契約テスト15件とpre-push規約テスト113件が通過し、Knowledge library CIの起動を確認しました。 [Draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46824581746)

| 診断 | 結果 |
| --- | --- |
| B00静的学習 | 429撮影視点で3DGS・2DGSとも100反復を完走。キュー占有は60.467秒、46.030秒。 |
| 雨・霧MPM | 各16 tick、最大320粒子。GPU総使用量は各4.50 GiB。 |
| 小型Video-SDS | 雨・霧ともモデル読込まで通過し、VAE符号化で停止。更新0件。キュー占有は雨50.255秒、霧54.499秒。プロセスRSSのピークは16.38、16.74 GiB。 |
| B00 TSDF | 逐次融合版も429視点を融合し、メッシュ抽出中に取消。RSSは最大26.62 GiB、ホスト空きは最小2.78 GiB。メッシュは未出力。 |

5フレーム用のVAE分割を4へ修正しました。固定版DiffusersのCPU試験では、5・9フレームとも一括符号化と潜在表現およびRGB勾配が完全一致しました。修正後のGPU更新と本番形状の13 GiB内での成立は未確認です。累計GPU占有は659.378秒（0.18316 GPU時間）です。 [Let it Snow! fork `dc8a036bd11227944ae030ac4c531cefae6e1c5b`](https://github.com/Motoki0705/let-it-snow/commit/dc8a036bd11227944ae030ac4c531cefae6e1c5b) · [2DGS fork `00d16ae5e9b2e25d8d71f0658cc53260bdda77c6`](https://github.com/Motoki0705/2d-gaussian-splatting/commit/00d16ae5e9b2e25d8d71f0658cc53260bdda77c6)

TSDFの再投入は保留しています。融合前に対象範囲をマスクした場合の試算は以下です。

| 対象範囲 | voxel幅 | 深度上限 | voxel数上限 | 推定RSS |
| --- | ---: | ---: | ---: | ---: |
| コート周辺20×32×4 m | 5.73 cm | 45 m | 4,026万 | 5.60 GiB |
| 周辺を広げた24×40×6 m | 7.16 cm | 50 m | 4,153万 | 5.71 GiB |
| 広域50×80×12 m | 12.89 cm | 75 m | 5,284万 | 6.72 GiB |
| 5.73 cmを維持して分割 | 5.73 cm | 80 m | 5,677万／タイル | 7.08 GiB／タイル |

深度上限だけを40 mに下げる試算は5.08〜8.16 GiBで、429視点中15視点ではコート周辺案の箱の角が深度上限を越えます。コート周辺案の最大camera Zは43.74 mでした。共通遮蔽proxyに必要な範囲とvoxel幅を親で決定してください。次回のTSDF投入には8 GiBのホストメモリ上限を設定し、ネットとフェンスの被覆をQAで確認します。 [試算の前提と算式](https://github.com/Motoki0705/tennis-lab/blob/818f0d5cfd72ade61909b2235edf7475addd9f69/knowledge/runs/run-court-weather-sun-letitsnow/README.md#b00-tsdf-capacity-estimates)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}