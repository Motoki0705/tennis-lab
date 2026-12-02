# #2710 W1 WeatherEdit General_Scene

B00のA0画像にWeatherEditの雨・霧の粒子を重ねる。W1の対象は公開 `General_Scene` の粒子分布とGaussian rasterizer。静止画のカメラ、A0、天候種別・強度ラベル・時刻・seedは [共通入力](../run-court-weather-sun-foundation/README.md) から読む。強度の値はW2との校正待ち。 [調査Issue](https://github.com/Motoki0705/tennis-lab/issues/2710) · [WeatherEdit論文](https://arxiv.org/abs/2505.20471)

## 公式版とfork

| 項目 | 固定値 |
| --- | --- |
| 上流 | [`Jumponthemoon/WeatherEdit` `bd7f10e11e58f5292a8d621b276b02c3fecd056c`](https://github.com/Jumponthemoon/WeatherEdit/tree/bd7f10e11e58f5292a8d621b276b02c3fecd056c) |
| fork | [`Motoki0705/WeatherEdit`](https://github.com/Motoki0705/WeatherEdit) の `tennis-lab-i2710`、[`977ab8ec85ce98aa7a773f164a8c3ab6f328e914`](https://github.com/Motoki0705/WeatherEdit/commit/977ab8ec85ce98aa7a773f164a8c3ab6f328e914) |
| ライセンス | ルートはAcademic Public License 1.0、`General_Scene`と同梱rasterizerはInria/MPIIの研究用ライセンス。各本文のパスとSHA-256は [`vendor.json`](vendor.json)。 [非商用研究としての利用承認](https://github.com/Motoki0705/tennis-lab/issues/2710#issuecomment-7330748577) |
| `General_Scene/court_weather_particles.py` | 公開の `weather_config.json` と `GaussianParticle` の分布・SH0・回転角・速度に、厳格な設定検査、メートル座標、絶対tick、安定した各seedの乱数列を追加 |
| `General_Scene/court_weather_render.py` | 任意のOpenCV K・pose・near/farを受け、公開のGaussian rasterizerからカメラZで遮蔽されたpremultiplied RGBと透過率を出力。各viewのbinning・GPU・ディスクを計測し、粒子stateを配列の格納順によらず行優先でハッシュ化 |
| 同梱 `diff-gaussian-rasterization` | `ext.cpp`、`rasterize_points.{cu,h}`、`cuda_rasterizer/{forward.{cu,h},rasterizer.h,rasterizer_impl.cu}` に専用のforward入口。一般の描画入口とbackwardを共有する。CUDA 13で必要な `<cstdint>` を `cuda_rasterizer/rasterizer_impl.h` に追加。8ファイルを同じforkで管理 |

公開版の乱数分布に対し、scale下限を元の単位で `0.0001`、opacityを `[0,1]` に制限する。元コードのscaleの3層分けは後ろ2つが空sliceになるため、確認した実効分布を採用した。PCG64のstateは `(particle_seed, kind, strength)` から初期化し、絶対 `time_tick` における位置を箱の長さで剰余計算する。落下の折り返しは余剰距離を保持し、視点・shard境界・再試行の順序から独立する。公式の `[+X,+Y,+Z]` はコートの `[+X,-Z,+Y]` に対応し、位置・速度・Gaussianのquaternionに同じ右手系変換を掛ける。

`court-000` の原点を基準に、両コートの角と凍結したtrain・calibration・stressのカメラ中心を使って天候箱を一度決める。水平の余裕は3 m、上限は8 mと最高カメラ+6 mの大きい方。CPUで確認したB00の最小は `(-23.408, -18.711, 0.000) m`、最大は `(10.140, 18.721, 9.500) m`。公開デモのextent `7` と水平の最大辺から、粒子のスケールと速度用の1元単位を `5.347402 m` とした。alignmentの `NHT units/m=0.06983810646574976` を用い、NHTのカメラと画像に対応する959×539のネイティブ画素で描く。

`adapter.py` はカメラの正のZと同じ単位の遮蔽proxyを使う。Gaussian中心より同じか手前にあるproxyが粒子を遮る近似で、Gaussianを奥行き方向に積分する処理は含まれない。smoke用proxyは既存alignmentから導く両コート床面と3 mの余裕を持つ矩形。床を横切らない光線は`+inf`として扱う。32視点の正式QA・本番の入力は検証済みの固定形状のカメラZを必要とする。各viewのproxy `.npy` は`(539,959)`の正のZまたは`+inf`で、manifest `court_weather_sun_proxy_v1` の `kind=verified_static_geometry`、`depth_space=nht_camera_z`、`view_manifest_sha256`、および `views[base_sample_id]` の相対パスとSHA-256を照合する。 [NHTのdepthと表示RGBの仕様](../../../src/synthetic_data_generation/rendering/nht/README.md)

NHTのA0 JPEGを表示sRGBと仮定し、sRGB逆伝達関数で線形作業空間へ移す。そこで `P_w + T_w · I_A0` を合成し、sRGBへ1回変換してJPEG化する。WeatherEditのSH0の灰色も同じ逆伝達関数で線形値へ変換する。これは表示画像上の作業仮定であり、撮影時の放射輝度の校正値を表さない。

## QA基準の確認

- 凍結した32視点に交点88件。順序11・21・22にはA0交点の採用が無く、コート面・有限性・輝度・天候層の指標は集計に入れ、幾何変位の有効組数と欠測理由を記録する。画面外・カメラ後方、白線両縁の支持不足・交角不足、探索窓外が確認された。 [共通の交点とROIの記録](../run-court-weather-sun-generation/README.md)
- 1・11・21・22・27・29番目の6視点をA0と重ねて目視した。空候補は空を捉えたが、27・29で建物壁面、21・22で建物や照明も含む。フェンス候補は遠方フェンスの一部と近傍の白線・ネット際を含む。ポスト候補は複数のネット支柱に重なったが、29の手前側の支柱は網羅しない。いずれも候補のままとし、線・コート面・距離binでの校正とは別に参考値を出す。
- A0交点とv3投影の差はネイティブ画素で中央値3.520 px、最大7.742 px。差の大きい29点のA0輝度を既存差と同じ方向へ3.746 native px（長辺512で2 px）、bilinear補間で平行移動した。既存窓では移動を1 native px以内で捉えた点が0件。12 px窓や再中心化にも欠測が残るため、方式間で共通の合否条件を決めるための結果として扱う。

| 探索中心と窓 | 欠測 / 29 | 期待位置から1 native px以内 |
| --- | ---: | ---: |
| v3・8 px（共有の現行設定） | 25 | 0 |
| v3・12 px | 15 | 8 |
| A0交点・8 px | 12 | 11 |

目視の比較図と探索試験の値はweather worktreeの `tmp/i2710-w1-roi-review.jpg` と `tmp/i2710-w1-search-probe.json` に保存した。候補描画の比較は凍結した共有QA設定で計測する。

## 実行と計測

fork・venv・wheelはext4上の `outputs/court_detection/campaign/weather-sun-ablation-v1/vendor/W1/` に置く。CUDA toolkitは13.0.88、ホストコンパイラはg++ 13.3.0。独立uv環境の対象はPython 3.11、torch `2.9.1+cu130`、torchvision `0.24.1+cu130`。 `build.sh` は `CUDA_VISIBLE_DEVICES=''`、`TORCH_CUDA_ARCH_LIST=12.0` とbuild isolation解除でwheelを作り、CUDAを使わず拡張のロードと `cuobjdump --list-elf` の `sm_120` を検査する。`requirements.lock`、wheel、拡張、`weather_config.json` のSHA-256と環境の版を `build.json` に記録する。

初回のnvccは `rasterizer_impl.h` で `std::uintptr_t`、`uint32_t`、`uint64_t` の宣言が見つからず終了コード2で停止した。宣言元のヘッダを追加した版でwheelを作成し、CPU上の拡張ロードと `cuobjdump` のnative `sm_120` cubin 4件を確認した。後続のPython修正は同梱rasterizerのGit tree IDが一致したため同じwheelを使用し、ビルド元と実行時のcommitを `build.json` に記録した。 [ビルド元のcommitとwheel・lockのSHA-256](vendor.json)

```bash
w1=knowledge/runs/run-court-weather-sun-weatheredit
shared=knowledge/runs/run-court-weather-sun-generation
campaign=outputs/court_detection/campaign/weather-sun-ablation-v1
vendor_root=$(realpath "$campaign/vendor/W1")

export PYTHONPATH="$w1:$shared:$vendor_root/WeatherEdit/General_Scene:."
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q -n 0 "$w1" "$shared"

tl parent-local-jobs start --name i2710-w1-wheel --cpu-slots 2 --memory-mib 6144 \
  -- bash "$w1/build.sh" "$vendor_root" 977ab8ec85ce98aa7a773f164a8c3ab6f328e914
```

GPU作業は共有training queueの`all`を使う。`smoke.py` に `--inputs` のprimaryの凍結フォルダ、`--scene-root data/synthetic_data_generation/scenes/B00`、`--anchors "$campaign/qa-reference"`、`--vendor-root`、`--output` を渡す。小型fixture、密な霧の2視点、残りの候補試行の順に実行する。候補は凍結したkindとstrengthの組ごとに先頭4視点を選び、2設定それぞれを雨8・霧8視点で比較する。既知平面では4視点の非対称Kと前後の粒子、near/far、遮蔽物なしの対照、同じtickの状態hashを検査する。

| 候補 | 粒子数 | Scale倍率 | Opacity倍率 |
| --- | ---: | ---: | ---: |
| rain-reduced | 10,000 | 0.80 | 0.75 |
| rain-upstream | 30,000 | 1.00 | 1.00 |
| fog-reduced | 150,000 | 0.85 | 0.80 |
| fog-upstream | 700,000 | 1.00 | 1.00 |

`fixture/fixture.json` と `b00/dense-fog/layers/render.json` に段階ごとの結果、`b00/calibration.json` に候補のQA結果を保存する。`smoke.json` はlock・wheelのpinと1024枚への外挿を含む。コート面を共通の距離bin `[0,5), [5,10), [10,20), [20,+∞)` mで分け、`1−T_w` の中央値とp95、0.02・0.10以上の面積率、線とコート面のコントラストを記録する。床のproxyが存在しない画素数と幾何の欠測も記録する。各renderの確定前の値は `layers/measurements.jsonl` から回収できる。

初回smokeは `known-0` と `rain-0` を描画し、最初の霧で列優先の回転配列をハッシュ化する際に終了コード1で停止した。途中出力の既知平面の点位置誤差は0.00105 px、遮蔽した粒子の出力は0、観測したGPU総使用量は171 MiB。格納順を揃える修正を加え、CPUで旧版が失敗し、修正版で列優先・行優先の同じ粒子stateが同じハッシュになることを確認した。初回のrequest・途中出力は `weatheredit-smoke-3fc81fb/fixture/render/` に保存した。

### GPU実測

修正版のsmokeはtennis-labの `677547fcb9544824d46e97d5845837e422dbde19` と上表のWeatherEdit固定commitで実行した。既知平面4視点の最大投影誤差は0.00184 px。手前・奥の遮蔽、near/far、遮蔽物なしの対照と同じtickの状態ハッシュを確認した。B00で70万粒の霧の2視点と候補を順に描画し、既知平面を含む45個の線形粒子層の値域・有限性、B00の32 JPEGの解像度・A0との差、16視点のK・姿勢・seed・tickを照合した。 [ジョブID、固定入力、結果と成果物ハッシュ](smoke-summary.json)

| 候補（各8視点） | CUDA ms/枚 中央値 | 描画＋JPEG ms/枚 中央値 | GPU総使用量の観測最大 MiB | torch最大 alloc / reserved MiB | 最大tile overlap | JPEG中央値 KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rain-reduced | 1.28 | 180 | 200 | 20 / 24 | 35,445 | 152.5 |
| rain-upstream | 1.04 | 120 | 213 | 26 / 44 | 133,811 | 158.4 |
| fog-reduced | 14.00 | 174 | 715 | 294 / 542 | 7,409,545 | 30.0 |
| fog-upstream | 39.26 | 397 | 4,929 | 1,587 / 4,760 | 42,787,475 | 14.6 |

先行した70万粒の2視点はCUDA 93.68 / 22.19 ms、GPU総使用量は両方1,663 MiB。4,929 MiBは続く8視点の比較で観測した最大で、GPU総使用量の観測値はいずれも13 GiB以内だった。vendorプロセスの最大RSSは884 MiB。初回失敗61.48秒と修正版48.73秒を合わせ、GPU queue占有を110.21秒（0.0306 GPU時間）消費した。修正版のコマンド本体は42.05秒、CUDAイベントの合計は0.753秒。暫定配分30分の残りは28分09.79秒。

| 候補 | コート面 `1−T_w` 中央値［距離0–5 / 5–10 / 10–20 / 20 m以上］ | 線とコート面の輝度コントラスト中央値（A0 → W1） | 交点の再検出数 / A0 | ペアの変位p95（長辺512 px） |
| --- | --- | --- | ---: | ---: |
| rain-reduced | 0.000 / 0.000 / 0.000 / 0.008 | 0.170 → 0.167 | 22 / 22 | 0.16 |
| rain-upstream | 0.000 / 0.000 / 0.062 / 0.218 | 0.170 → 0.151 | 20 / 22 | 3.70 |
| fog-reduced | 0.943 / 0.966 / 0.975 / 0.978 | 0.165 → 0.003 | 0 / 20 | 欠測 |
| fog-upstream | 0.9999 / 0.9999 / 0.9999 / 0.9999 | 0.165 → 0.000 | 0 / 20 | 欠測 |

距離binは対応するピクセルの中央値を視点間で再び中央値にした。両方の霧候補で、全4距離binの `1−T_w ≥ 0.10` の面積率中央値は100%だった。比較図の5・10番目で霧がコート線をほぼ隠し、2・17番目では雨粒が線・コート上に見える。弱／中用の霧には薄い候補が必要。rain-upstreamの変位は雨を含む画像上の線の再検出値で、共有探索窓の欠測と合わせて判断する。比較図と元の画像はweather worktreeの `outputs/court_detection/campaign/weather-sun-ablation-v1/weatheredit-smoke-977ab8e/` に保存した。 [距離binごとの数値と比較図 `comparison.jpg` のSHA-256](smoke-summary.json)

### 費用の外挿と次のQA

測定した候補の視点別中央値を雨・霧各512枚へ外挿すると、描画とJPEG化の壁時間は151–296秒（0.042–0.082 GPU時間）、CUDAは7.7–20.8秒、JPEGは約84–94 MiB。診断16視点で描画・JPEG化の計測に入らなかった残り16.70秒を2レンダープロセスで割り、64–128視点で8–16 shardを処理する場合の起動等の仮枠に加えると約3.6–7.2分。残差にはQA集計と床proxyの準備も含むため、正式な形状proxyの準備時間は別途計測する。JPEG容量は今回の濃い霧で平坦化した画像からの試算で、薄い霧で校正した後に更新する。生の粒子層は約7.89 MiB/枚、128視点shardの一時領域は約0.99 GiB。

正式な32視点QAには、検証済みのB00静的形状によるカメラZの共有proxyと、W2の結果を使った距離bin・コート面ROIの強度合わせが必要。今回の16視点は両コート床面の診断proxyを使用した。弱／中のレシピは `pending` のまま。薄い霧の候補選択と正式QAの開始条件は、共有proxyとW2の測定を受け取って統合担当が判断する。

GPU smokeは15分以内で打ち切る。準備・正式QAに進むには暫定予算内の見込みとGPU総使用量13 GiB以内の実測を確認する。実行時はbaselineと512 MiBの退避分を引いてPyTorchの確保量を制限し、各viewで総GPU使用量を記録する。正式QA後の本番は親の判断を受け、共通 `shards.py` の64〜128視点単位で確定と再開を行う。`adapter.py --request` は `W1` の編集ID、K、pose、A0 hash、weather割当、NHT checkpoint、vendor buildとproxyのpinを照合する。`settings` に `inputs`、`scene_root`、`vendor_root`、`weatheredit_commit`、`weatheredit_build_sha256`、`proxy_manifest` のpin、`recipes[kind][strength]` を記録する。公開用のschemaは `court_weather_sun_weatheredit_settings_v1`、校正済みの `strength_status` は `frozen`。変化のないJPEGは失敗として扱い、共通runnerの同じIDで再試行する。
