# #2710 sun担当 ターン2: ライセンス非依存のシーン入力と共通光源をCPUで実装する

あなたの設計 `tmp/i2710-sun-design.md` を受け取りました。親の判断: 公式コード(GS-IR/R3DG/2DGS/WeatherEdit/Let it Snow!)の取得・ビルド・改変は、人間へのライセンス質問の回答まで**引き続き禁止**。GPUも使わない。その間に、どのライセンス回答でも必要になるtennis-lab側の部品をCPUで実装する。

## 土台
- 統合担当(primary)のPR #3188 (branch `codex/parent-2710-issue-2710-primary`, HEAD `b78fc49a4e5d56ab64cd320b1fbd7d4c248c037a`) が、2,048学習視点・QA32・stress32・fit用val16と、編集ID・天候/太陽の割当を凍結済み。まず自分のworktreeのbranchへこのHEADを取り込む(merge可)。primaryは後でREADMEなどを追記するので、primaryのファイル(`knowledge/runs/run-court-weather-sun-foundation/`、src/、tests/)は**変更しない**。
- 凍結入力(読み取り専用): `[local path]`
  - `view-manifest.json` (schema `court_weather_sun_view_manifest_v1`)。`samples.{train,calibration,stress,fit_val}` の各rowに `camera`(959x539のK、メートルの camera_to_scene)、`camera_to_nht_scene`、`edit.sun`(azimuth_deg, elevation_deg, relative_direct_irradiance, direction_to_sun_in_court)、`edit.weather`、`target_court` がある。太陽の割当は**再計算せずこれを読む**。
  - B00 sceneの公開export・SfM・alignmentは `scene` 欄のパスとハッシュに従う(E:の管理ミラー上の `synthetic_data_generation/scenes/B00`)。

## 作るもの(置き場所: `knowledge/runs/run-court-weather-sun-scene/`。run同梱の実験コードで、src/は変更しない)
1. **B00 → COLMAP形式のworkspace export**: NHT公開export(歪み補正済み959x539 PINHOLE, 491枚, train 429/val 62)から、`images/`(読み取り専用元へのhard linkかcopy)と `sparse/0/{cameras,images,points3D}.txt` と `points3D.ply` を作る。worldは設計どおりNHT scene座標(N)、独自の中心移動・正規化なし、各画像の完全K(fx≠fy, cx, cy)をそのまま。exportのID・splitを別ファイルに固定し、名前順で作り直すloaderに依存しない。入力とすべての出力のSHA-256をmanifestに記録。GS-IR・R3DG・vanilla 3DGS・2DGSが共通に使う入力なので、方式固有の変換は入れない。
2. **合成視点のカメラexport**: view-manifestの各split(train 2,048、calibration 32、stress 32)を、N座標の `R_w2c,t_w2c`・K・width/height・base_sample_id のJSONに出す(`camera_to_nht_scene` を使い、`MetricSceneAdapter` 経由の値と一致することを検査)。各vendorのloaderに渡す共通形式。
3. **共通の太陽・天空光の定義**: 設計§4のとおり、court-000基準の方位・高度→ `d_N`、0.53°円盤の層化サンプル表(方向と立体角重み、サンプル数は引数で8/16/32)、天空放射 `L_sky(ω)=(3/(5π))(1+ω_z)`、`E_sun=3κ`、float32 lat-long EXR(QA・デバッグ用、軸は設計どおり)、36セルそれぞれのlight定義JSONとhash。光の色はD65白。
4. **共通の表示変換**: クランプ前linear RGB → 露出g → 輝度Reinhard → sRGB OETF → 8bit → JPEG quality 95。gは引数(初期1.0、校正は後工程)。
5. **CLI**: 上記を `prepare_scene.py`(1,2)と `lighting.py`(3,4のライブラリ＋36セル定義の書き出し)として、入出力パスとハッシュを引数で受ける。

## テスト(run dir内の `test_*.py`、各数秒以内)
- 非対称K(fx≠fy、中心外cx/cy)と回転+シフト+scale付き相似変換で、COLMAPへ書いたカメラが独立NumPy計算と同じ画素・深度を返す。転置・軸反転・scaleの回転混入・crop後K無更新を拒否する(往復で同じ誤りが相殺するテストにしない)。
- 実B00 exportを使い、points3Dを各撮影カメラへ投影した結果が、export自身のカメラ定義での投影と一致(最大誤差を記録)。
- 太陽: 立体角 Ω≈6.72e-5 sr、円盤サンプルの重み総和=Ω、直射照度の積分、天空の上向き面照度=1。court→Nの方位変換で、+X方位0°・+Y方位90°が期待どおりの向きになること。高さ1 mの柱の影の長さ(15/45/75°で3.732/1.000/0.268 m)と180°回転での向き反転を解析的に確認。
- 表示変換: gamma/OETFが1回だけ適用されること、g=1で既知値。
- 既存の関連テスト(設計§8の4件)も実行して結果を報告。

## 返すもの
- `.venv/bin/python` でテストを実行し、pre-commitを通してcommit。branchをpushし、**base=`codex/parent-2710-issue-2710-primary` のdraft PR**を作る(本文は日本語、`Refs #2710, #3188`)。
- 実B00で `prepare_scene.py` を実行した出力先(worktreeの `outputs/court_detection/campaign/weather-sun-ablation-v1/scene/` 配下)と主要なSHA-256、投影一致の数値を報告。
- 最終メッセージに draft PR番号・完全HEAD・テスト結果を書き、`PARENT_RESULT` は `state: "done"`。
