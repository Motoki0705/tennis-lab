**A2は共通32視点QAで不合格でした。** 投影床面の編集割合はA2が31.48%、A1が24.29%でした。輝度比のp5 / p50 / p95はA2が `0.306 / 0.923 / 1.828`、A1が `0.238 / 0.588 / 1.482` でした。

A2は88交点中27点が欠損し、上限4点を超えました。対応61点の変位p95は0.401 pxでした。欠損の内訳は白線の相関不足22点、2線の移動推定の不一致4点、探索範囲外1点です。A2では32視点すべてで編集対象画素がありました。 [視点別の比較表](https://github.com/Motoki0705/tennis-lab/blob/5b48a61351ad18a81197180237c039e1df57429f/knowledge/runs/run-court-weather-sun-gsir/README.md#a1とa2の同一32視点比較) · [同じ4交点の拡大図](https://github.com/Motoki0705/tennis-lab/blob/5b48a61351ad18a81197180237c039e1df57429f/knowledge/runs/run-court-weather-sun-gsir/figures/floor-irradiance-a1-intersections.png)

- NHT深度の初回起動は `src` の読み込みで失敗しました。起動環境を修正し、深度取得とA2の採点を完了しました。32視点の処理は深度取得16.11秒、照度計算26.19秒で、GPU総使用ピークはそれぞれ2,651 MiB、1,997 MiBでした。S1累計のキュー占有は2.203時間です。A2で1,024枚を生成する参考見積もりは0.38〜1.07時間です。 [GS-IR forkの固定commit](https://github.com/Motoki0705/GS-IR/commit/b1dc36465591fe31dd198057c34c0465100ed90e)
- `codex/parent-2710-issue-2710-sun` のHEAD `5b48a61351ad18a81197180237c039e1df57429f` をpushし、PR本文の実行証拠とCI起動を確認しました。CPUテスト27件、forkのテスト2件、規約テスト113件、knowledge検証が通過しました。保存上限に合わせ、過去の拡大図2点は同一内容の固定コミットへの参照に切り替えました。 [draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

**親の判断は、QAに合格したA1を編集範囲の制約込みで採用するか、S1を未成立として記録するかです。** A2用の生成定義は256視点ずつ4件を準備済みです。合格receiptがない状態で起動を拒むことを確認し、生成投入・学習用JPEGは各0件です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}