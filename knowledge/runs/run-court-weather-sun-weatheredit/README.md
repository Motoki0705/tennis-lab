# #2710 W1 WeatherEdit General_Scene

B00のA0画像にWeatherEditの雨・霧の粒子を重ねる。W1の対象は公開 `General_Scene` の粒子分布とGaussian rasterizer。静止画のカメラ、A0、天候種別・強度ラベル・時刻・seedは [共通入力](../run-court-weather-sun-foundation/README.md) から読む。強度の値はW2との校正待ち。 [調査Issue](https://github.com/Motoki0705/tennis-lab/issues/2710) · [WeatherEdit論文](https://arxiv.org/abs/2505.20471)

## 公式版とfork

| 項目 | 固定値 |
| --- | --- |
| 上流 | [`Jumponthemoon/WeatherEdit` `bd7f10e11e58f5292a8d621b276b02c3fecd056c`](https://github.com/Jumponthemoon/WeatherEdit/tree/bd7f10e11e58f5292a8d621b276b02c3fecd056c) |
| fork | [`Motoki0705/WeatherEdit`](https://github.com/Motoki0705/WeatherEdit) の `tennis-lab-i2710`、[`abacf5e885f0e2bb61b885a3be3b8ca83ca8bb8a`](https://github.com/Motoki0705/WeatherEdit/commit/abacf5e885f0e2bb61b885a3be3b8ca83ca8bb8a) |
| ライセンス | ルートはAcademic Public License 1.0、`General_Scene`と同梱rasterizerはInria/MPIIの研究用ライセンス。各本文のパスとSHA-256は [`vendor.json`](vendor.json)。 [非商用研究としての利用承認](https://github.com/Motoki0705/tennis-lab/issues/2710#issuecomment-7330748577) |
| `General_Scene/court_weather_particles.py` | 公開の `weather_config.json` と `GaussianParticle` の分布・SH0・回転角・速度に、厳格な設定検査、メートル座標、絶対tick、安定した各seedの乱数列を追加。粒子の透明度に一定の指数を掛ける校正オプションを追加 |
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

現行の幾何QAでは、A0中心の旧規則で交点欠測が455/1,496件だった平行移動試験を再測定した。A0の白線2本を個別に照合する新規則は±2 pxまでで欠測0件、推定誤差p95 0.198 px。現行の強度測定にも同じ規則を用いる。 [4方式共通の規則と検証表](../run-court-weather-sun-generation/README.md#known-shift-verification-on-the-frozen-b00-anchors)

## 実行と計測

fork・venv・wheelはext4上の `outputs/court_detection/campaign/weather-sun-ablation-v1/vendor/W1/` に置く。CUDA toolkitは13.0.88、ホストコンパイラはg++ 13.3.0。独立uv環境の対象はPython 3.11、torch `2.9.1+cu130`、torchvision `0.24.1+cu130`。 `build.sh` は `CUDA_VISIBLE_DEVICES=''`、`TORCH_CUDA_ARCH_LIST=12.0` とbuild isolation解除でwheelを作り、CUDAを使わず拡張のロードと `cuobjdump --list-elf` の `sm_120` を検査する。`requirements.lock`、wheel、拡張、`weather_config.json` のSHA-256と環境の版を `build.json` に記録する。

初回のnvccは `rasterizer_impl.h` で `std::uintptr_t`、`uint32_t`、`uint64_t` の宣言が見つからず終了コード2で停止した。宣言元のヘッダを追加した版でwheelを作成し、CPU上の拡張ロードと `cuobjdump` のnative `sm_120` cubin 4件を確認した。後続のPython修正は同梱rasterizerのGit tree IDが一致したため同じwheelを使用し、ビルド元と実行時のcommitを `build.json` に記録した。 [ビルド元のcommitとwheel・lockのSHA-256](vendor.json)

```bash
w1=knowledge/runs/run-court-weather-sun-weatheredit
shared=knowledge/runs/run-court-weather-sun-generation
campaign=outputs/court_detection/campaign/weather-sun-ablation-v1
vendor_root=$(realpath "$campaign/vendor/W1")

export PYTHONPATH="$w1:$shared:$vendor_root/proxy-deps:$vendor_root/WeatherEdit/General_Scene:."
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q -n 0 "$w1" "$shared"

tl parent-local-jobs start --name i2710-w1-wheel --cpu-slots 2 --memory-mib 6144 \
  -- bash "$w1/build.sh" "$vendor_root" abacf5e885f0e2bb61b885a3be3b8ca83ca8bb8a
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

修正版のsmokeはtennis-labの `677547fcb9544824d46e97d5845837e422dbde19` とWeatherEditの `977ab8ec85ce98aa7a773f164a8c3ab6f328e914` で実行した。既知平面4視点の最大投影誤差は0.00184 px。手前・奥の遮蔽、near/far、遮蔽物なしの対照と同じtickの状態ハッシュを確認した。B00で70万粒の霧の2視点と候補を順に描画し、既知平面を含む45個の線形粒子層の値域・有限性、B00の32 JPEGの解像度・A0との差、16視点のK・姿勢・seed・tickを照合した。 [ジョブID、固定入力、結果と成果物ハッシュ](smoke-summary.json)

| 候補（各8視点） | CUDA ms/枚 中央値 | 描画＋JPEG ms/枚 中央値 | GPU総使用量の観測最大 MiB | torch最大 alloc / reserved MiB | 最大tile overlap | JPEG中央値 KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rain-reduced | 1.28 | 180 | 200 | 20 / 24 | 35,445 | 152.5 |
| rain-upstream | 1.04 | 120 | 213 | 26 / 44 | 133,811 | 158.4 |
| fog-reduced | 14.00 | 174 | 715 | 294 / 542 | 7,409,545 | 30.0 |
| fog-upstream | 39.26 | 397 | 4,929 | 1,587 / 4,760 | 42,787,475 | 14.6 |

先行した70万粒の2視点はCUDA 93.68 / 22.19 ms、GPU総使用量は両方1,663 MiB。4,929 MiBは続く8視点の比較で観測した最大で、GPU総使用量の観測値はいずれも13 GiB以内だった。vendorプロセスの最大RSSは884 MiB。初回失敗61.48秒と修正版48.73秒を合わせ、GPU queue占有を110.21秒（0.0306 GPU時間）消費した。修正版のコマンド本体は42.05秒、CUDAイベントの合計は0.753秒。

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

### 段階校正

`smoke.py --ladder` で雨5段・霧7段を各8視点、計96組描画した。先行smokeと同じ凍結16視点を使い、各効果の弱・中の割当からそれぞれ4視点を取った。全段で粒子scale倍率は1。各段ではベースのopacityを `[0,1]` にクリップし、全粒子・seed・時刻・視点に一定の指数 `k` を使って `α'=1-(1-α)^k` を適用した。上流設定の雨は3万粒、霧は70万粒・初期opacity 0.01。70万粒の霧は先行smokeで計測した。

コート面の `1−T_w` は、診断用の両コート床面proxyの交点までの距離で分けた。各binのp50・p95は、視点内の画素から求めてから視点間の中央値を取った。全段・全binで8視点が有効だった。線コントラスト保持率は同じ視点のW1/A0比の中央値、交点再検出率は共通の `a0_court_stripes_v2` 規則が対応づけた交点数をA0採用点数で割った。 [段別の機械可読値](ladder-summary.json)

| 段 | 粒子数 | 指数 k | 0–5 m p50 / p95 | 5–10 m | 10–20 m | 20 m以上 | 線コントラスト保持率 | 交点再検出 / A0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rain-step-1 | 10,000 | 0.70 | 0.000 / 0.022 | 0.000 / 0.082 | 0.000 / 0.164 | 0.019 / 0.217 | 0.985 | 22/22 |
| rain-step-2 | 20,000 | 0.85 | 0.000 / 0.098 | 0.000 / 0.175 | 0.023 / 0.261 | 0.115 / 0.385 | 0.957 | 22/22 |
| rain-step-3 | 30,000 | 1.00 | 0.000 / 0.149 | 0.000 / 0.238 | 0.062 / 0.367 | 0.218 / 0.521 | 0.925 | 22/22 |
| rain-step-4 | 45,000 | 1.10 | 0.000 / 0.179 | 0.013 / 0.296 | 0.156 / 0.495 | 0.353 / 0.674 | 0.866 | 22/22 |
| rain-step-5 | 60,000 | 1.25 | 0.000 / 0.259 | 0.045 / 0.376 | 0.230 / 0.594 | 0.466 / 0.792 | 0.809 | 22/22 |
| fog-step-1 | 2,000 | 0.75 | 0.039 / 0.047 | 0.044 / 0.055 | 0.045 / 0.057 | 0.048 / 0.069 | 0.938 | 20/20 |
| fog-step-2 | 4,000 | 0.80 | 0.079 / 0.109 | 0.099 / 0.119 | 0.105 / 0.131 | 0.120 / 0.147 | 0.872 | 20/20 |
| fog-step-3 | 8,000 | 0.85 | 0.196 / 0.233 | 0.220 / 0.254 | 0.246 / 0.273 | 0.257 / 0.289 | 0.744 | 20/20 |
| fog-step-4 | 15,000 | 0.90 | 0.382 / 0.433 | 0.413 / 0.461 | 0.436 / 0.492 | 0.443 / 0.509 | 0.479 | 20/20 |
| fog-step-5 | 25,000 | 1.00 | 0.589 / 0.665 | 0.657 / 0.699 | 0.675 / 0.721 | 0.702 / 0.741 | 0.296 | 20/20 |
| fog-step-6 | 50,000 | 1.00 | 0.837 / 0.883 | 0.878 / 0.906 | 0.899 / 0.917 | 0.906 / 0.928 | 0.110 | 4/20 |
| fog-step-7 | 100,000 | 1.00 | 0.977 / 0.988 | 0.986 / 0.992 | 0.991 / 0.994 | 0.993 / 0.995 | 0.000 | 0/20 |

霧の10–20 mの減衰中央値は2,000粒で0.045、15,000粒で0.436、25,000粒で0.675となり、約0.05〜0.6の指定範囲を覆った。霧の最初の5段では全20交点を再検出した。50,000粒では4/20、100,000粒では0/20だった。雨は全5段で22/22。正式な弱・中のレシピはW2の強度分布と共有proxyを受領後に決める。

![雨・霧の距離別減衰、コントラスト保持率、交点再検出率](ladder.png)

#### 段ごとの費用

GPU総使用量は各viewで観測した最大、RSSは同じvendorプロセスの累積高水位。torchのreservedは同一プロセスのallocator cacheを含む。CUDAと描画＋JPEGの時間は各8視点の中央値。

| 段 | 最大tile overlap | GPU総使用量 MiB | torch最大 alloc / reserved MiB | vendor RSS MiB | CUDA ms/枚 | 描画＋JPEG ms/枚 | JPEG中央値 KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rain-step-1 | 46,288 | 195 | 21 / 22 | 886.7 | 0.79 | 125.2 | 152.5 |
| rain-step-2 | 90,399 | 215 | 24 / 42 | 886.7 | 0.78 | 133.4 | 157.4 |
| rain-step-3 | 133,811 | 222 | 26 / 42 | 886.7 | 0.85 | 117.3 | 158.4 |
| rain-step-4 | 198,194 | 222 | 31 / 44 | 886.7 | 0.98 | 129.7 | 155.0 |
| rain-step-5 | 263,895 | 223 | 35 / 44 | 886.7 | 1.16 | 126.7 | 150.7 |
| fog-step-1 | 129,618 | 213 | 23 / 44 | 886.7 | 0.76 | 125.7 | 138.8 |
| fog-step-2 | 232,361 | 223 | 26 / 44 | 886.7 | 1.07 | 106.7 | 132.6 |
| fog-step-3 | 466,770 | 224 | 35 / 44 | 886.7 | 1.21 | 113.4 | 120.3 |
| fog-step-4 | 864,578 | 275 | 50 / 102 | 886.7 | 2.28 | 114.7 | 102.4 |
| fog-step-5 | 1,471,523 | 421 | 72 / 252 | 886.7 | 3.29 | 113.3 | 75.9 |
| fog-step-6 | 3,085,155 | 817 | 131 / 648 | 886.7 | 7.33 | 127.2 | 46.9 |
| fog-step-7 | 6,134,107 | 1,423 | 243 / 1,250 | 886.7 | 11.79 | 153.8 | 20.7 |

![段ごとのGaussianとtileの重複数、メモリ、描画時間](ladder-costs.png)

共有queueの `all` 枠で実行し、`systemd-run --user --scope -p MemoryMax=8G` でホストメモリを制限した。GPU総使用量の観測最大は1,423 MiB、実行前は14 MiB。コマンド本体61.67秒、queueの `running` から `done` までは67.55秒。先行smokeの110.21秒と合わせて177.76秒（0.0494 GPU時間）を消費し、W1の暫定配分30分の残りは27分02.24秒。ジョブ全体の実測RSSは未取得。

段別の視点中央値から雨・霧各512枚へ外挿すると、1,024枚の描画＋JPEG化は115〜147秒、CUDAイベントは0.79〜6.63秒、JPEGは86〜149 MiB。先行smokeから得た起動等の仮枠8.35秒を8〜16 shard分加えた目安は3.0〜4.7分（0.050〜0.078 GPU時間）。W2 meshから共有proxyを作る処理と、正式QAの費用は未計測。

#### 実行証拠

- queue job `0-8203807036648475046_2026-12-02T06-29-23-351524953Z_4007503_i2710-w1-ladder-v1.job`、tennis-lab実行HEAD `5e685770382cfa59b2ebc2fe21ae2d7065093f2b`、WeatherEdit実行HEAD `abacf5e885f0e2bb61b885a3be3b8ca83ca8bb8a`。
- weather worktreeの `outputs/court_detection/campaign/weather-sun-ablation-v1/weatheredit-ladder-abacf5e/` に保存した。16視点のA0とK・pose・seed・tickを凍結manifestに照合した。96個の粒子層で解像度・有限性・値域、96枚のJPEGで解像度とA0との差を確認した。

| 保存ファイル | SHA-256 |
| --- | --- |
| `smoke.json` | `df5347144b10e22186bbd02a5afbf69b764b0954c1a00a314315698dc8db9710` |
| `b00/calibration.json` | `9ec44f0292d25408270a3f9273eea76b7a536f6c3c6a3a412b6c9bd11b0bce05` |
| `b00/render/request.json` | `38eb779b86f494ceff20cbcf21c3ece19786b782f7c77c8c38be2f4391931497` |
| `b00/render/layers/render.json` | `2e281bca4f758653144ce2ca19433954cec23d1ad47ebdf29c834f97f520beea` |
| `ladder-summary.json` | `b019c133a013ed489405220b913cc3a5076744ef958f8bb6848717040dc2c131` |

成果物の一覧は描画ID順に各行を `ID SHA-256` と改行で連結した。粒子層96件（794,013,696 bytes）の一覧SHA-256は `6166991cc922af280b451addf3133b245acb1388fc3ba29c9ba0f2429f7f9029`、JPEG 96件（11,525,153 bytes）は `fe97086ca344f256fd60ee638b53cd5f00d8cc76a1428221fb6eda0f534331c0`。

```bash
LADDER="$campaign/weatheredit-ladder-abacf5e"
LADDER_REPORT="$LADDER/report-repro"
export PYTHONPATH=.
.venv/bin/python -B "$w1/ladder_report.py" \
  --calibration "$LADDER/b00/calibration.json" --output "$LADDER_REPORT"
```

### 固定meshからの遮蔽proxy

`proxy.py` はW2のNHT world座標の三角形PLYとSHA-256を受け取る。視点ごとにEmbreeのCPUレイを小分けに投げ、最初の面のcamera Zを `(539,959)` float32で保存する。レイのcamera Z成分を1にそろえるため、斜めのレイも距離のまま保存しない。ピクセル端を原点とする座標では画素中心が0.5 pxにあり、Kも同じだけ移したものと等価。凍結したOpenCV Kでは座標の整数が画素中心に当たる。保存する正のZはNHT単位で、near/farも凍結したrenderと同じ。 [Embree Python binding](https://pypi.org/project/embreex/4.4.0.post1/) · [PLYの固定長リストとmmap](https://github.com/dranjan/python-plyfile/blob/master/doc/usage.md)

全てのミスは `+inf` を保存する。別のuint8配列にhit、確認済みsky、unknownを保存し、各件数とhit率、meshと出力各ファイルのSHA-256を `court_weather_sun_proxy_v1` のmanifestに記録する。skyは同じ視点でレビュー済みのマスクを渡した画素に限定する。その他のミスはunknownとして残す。合成meshの穴を通るレイを検証済み。B00のネットが網目を表現できているかは、W2のmeshの受領後に同じカメラで確認する。

```bash
deps="$vendor_root/proxy-deps"
uv pip install --python .venv/bin/python --target "$deps" --no-deps --only-binary :all: \
  'embreex==4.4.0.post1' 'plyfile==1.1.5'
export PYTHONPATH="$shared:$deps:."
tl parent-local-jobs start --name i2710-w1-proxy --cpu-slots 2 --memory-mib 8192 \
  -- systemd-run --user --scope --quiet -p MemoryMax=8G \
  .venv/bin/python -B "$w1/proxy.py" --inputs "$INPUTS" --scene-root "$B00_SCENE" \
  --mesh "$W2_MESH" --mesh-sha256 "$W2_MESH_SHA" --role calibration --output "$PROXY_DIR"
```

正式QA後の本番は親の判断を受け、共通 `shards.py` の64〜128視点単位で確定と再開を行う。`adapter.py --request` は `W1` の編集ID、K、pose、A0 hash、weather割当、NHT checkpoint、vendor buildとproxyのpinを照合する。`settings` に `inputs`、`scene_root`、`vendor_root`、`weatheredit_commit`、`weatheredit_build_sha256`、`proxy_manifest` のpin、`recipes[kind][strength]` を記録する。公開用のschemaは `court_weather_sun_weatheredit_settings_v1`、校正済みの `strength_status` は `frozen`。変化のないJPEGは失敗として扱い、共通runnerの同じIDで再試行する。
