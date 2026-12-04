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

`adapter.py` は検証済みのW1・W2共通proxyから、各画素で粒子を描けるカメラZの上限を読む。Gaussian中心がproxyの手前にあるとき、その粒子を描画する。先行smokeと段階校正は両コートの診断用床面で実施した。 [共有proxyの定義と検証](#w1w2共有の遮蔽proxy) · [NHTのdepthと表示RGBの仕様](../../../src/synthetic_data_generation/rendering/nht/README.md)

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

先行smokeの16視点は両コート床面の診断proxyを使用した。正式な32視点の天候画像QAには、共有proxy上でW2の結果を使った距離bin・コート面ROIの強度合わせが必要。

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

段別の視点中央値から雨・霧各512枚へ外挿すると、1,024枚の描画＋JPEG化は115〜147秒、CUDAイベントは0.79〜6.63秒、JPEGは86〜149 MiB。先行smokeから得た起動等の仮枠8.35秒を8〜16 shard分加えた目安は3.0〜4.7分（0.050〜0.078 GPU時間）。正式QAと共有proxyでの生成GPU費用は未計測。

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

### W1・W2共有の遮蔽proxy

`proxy.py` はW2の共通箱TSDFのSHA-256を検証してからPLYを開く。W2の記録HEADは `9124f957d6bddfc4dd72018443348ad05f4489f5`、元meshのSHA-256は `3f85120cf6d6486d1670ad9f2b55483f543869f599d6737680ebf1c342240b64`。NHT単位/mは `0.06983810646574976`、TSDFの1 voxelは0.005 NHT単位（約0.07159 m）。 [W2の床の測定](https://github.com/Motoki0705/tennis-lab/blob/9124f957d6bddfc4dd72018443348ad05f4489f5/knowledge/runs/run-court-weather-sun-letitsnow/floor-depth-evidence.json) · [W2の支柱・フェンス・ネットの測定](https://github.com/Motoki0705/tennis-lab/blob/9124f957d6bddfc4dd72018443348ad05f4489f5/knowledge/runs/run-court-weather-sun-letitsnow/mesh-qa-evidence.json)

- **床**はalignmentの `court-000 z=0` を、共通天候箱のXY全域 `[-23.408125, 10.140393] × [-18.710775, 18.721036] m` に2面で張る。TSDFの高さはcourt-000のダブルス面内でネット中心線から2 voxel以上離れた頂点を調べた。0.0358 m幅のbinは最頻区間 [0.0358, 0.0716) mで28,788頂点、[0.4296, 0.4654) mで1頂点、直後の [0.4654, 0.5012) mで初めて0頂点。下端の **0.4653619871 m** 以下の頂点を含む面412,480枚を除いた。
- **ネット**の除去帯は各コートの局所座標で中心線 `y=0`、半幅 `|y|≤0.143188 m`（2 voxel）、高さ `0≤z≤1.213188 m`（ポスト高1.07 m＋2 voxel）。左右は `|x|≤6.327406 m`（ダブルス半幅5.485 m＋ポストの外側オフセット0.914 m−支柱側1 voxel）。帯に重なる面のAABBを除外する。床の除去後に残った範囲内の面は両コートとも0枚だった。**雨粒と霧はネットを素通りする。**
- **成果物**は構造物721,326面＋解析床2面、432,197頂点。PLYのNHT world座標の範囲は `[-1.302627, -1.578452, -0.296971]〜[1.570524, 1.067911, 0.577500]`。メッシュ、変換とマスクを固定した32視点の深度manifest、計測値とハッシュを記録した。 [入力・変換・32視点の機械可読証拠](shared-proxy-evidence.json)

weather worktreeの `outputs/court_detection/campaign/weather-sun-ablation-v1/weather-shared-proxy-v1/` を共有する。

| ファイル | SHA-256 |
| --- | --- |
| `weather-proxy.ply` | `6bf532ad3c0050845be4896fe743c69b64e11cd336464ac333ab064de49aa448` |
| `proxy-manifest.json` | `f7a3cc06128768fbb5dadf5e50b0f7eaae279c79c9a7f59b871a97ef3c3935b8` |
| `proxy-qa-final.json` | `df06580ffcfe5ad8378f620cc918d4cf8573beefbb2d12d9785f3dfd3323e81c` |

W1は設定の `proxy_manifest` に上記manifestを指定し、PLYと視点ごとの深度・分類をSHAで照合する。W2はレンダー設定の `proxy_mesh` に**同じ** `weather-proxy.ply` の絶対パスとSHA-256を指定する。W2の既存MPM軌跡は元TSDFのAABBと一致する入力を使用する。32視点では同一PLYをW2のOpen3D CPUレイキャストでも読み、hit/missが全画素で一致した。両方が命中した11,675,791画素のcamera Z差はp95 0.00043 mm、最大0.396 mm。0.1 mmを超えた画素は1件。

各viewは整数画素中心の凍結OpenCV Kで、小分けのCPU raycastを行う。上限は最初の命中の正のcamera Zとし、`(539,959)` のfloat32で保存する。命中しない光線には `+inf` を保存し、奥行きによる天候粒子の遮蔽を掛けない。分類の `sky` はレビュー済みマスク上の非命中に限り、その他の非命中は `unknown` とする。どちらもZは `+inf`。今回の32視点は hit 11,675,791画素、unknown 4,865,041画素。ID欠落、NaN、分類と深度の矛盾はエラーとなる。 [Embree Python binding](https://pypi.org/project/embreex/4.4.0.post1/)

#### 32視点のCPU検証

W2の床・ネット・支柱・フェンスと同じ視点とマスクを使用した。支柱・フェンスの候補ROIは分析用で、同じ画素に床が見える場合がある。

| ROI | W2元TSDFの命中 / 画素数 | 共通proxyの命中 / 画素数 | 共通proxyの命中の内訳 |
| --- | ---: | ---: | --- |
| 床 | 3,856,669 / 5,888,224（65.50%） | 5,888,224 / 5,888,224（100%） | 全て解析床。平面との絶対誤差p95 0.00118 mm、最大0.01069 mm |
| 支柱候補 | 24,119 / 43,972（54.85%） | 30,544 / 43,972（69.46%） | 解析床30,128、TSDF構造物416 |
| フェンス候補 | 152,179 / 507,840（29.97%） | 279,983 / 507,840（55.13%） | 解析床263,095、TSDF構造物16,888 |
| ネット面 | 458,343 / 579,245（79.13%） | 561,034 / 579,245（96.86%） | 解析床559,781、背景構造物1,253 |

床の欠測は0。ネットのROIは床・背景に当たるか、18,211画素で非命中だった。ネット帯に残った構造物への命中とネット面より手前の構造物への命中はどちらも0。

霧割当16視点では、診断用床面から共有proxyへ切り替えると有限の遮蔽上限が4,571,580/8,270,416（55.28%）から6,031,749/8,270,416（72.93%）に増えた。新しく有限になった画素は1,460,169、両方が欠測した画素は2,238,667。両方が有限の画素で、光線距離差の絶対値p95は0.00193 mm。共有proxyでcamera Zが0.1 mmより手前になった125画素では、光線距離が中央値2.37 m、最大9.28 m短くなった。先行段階校正と同じ16視点（雨8、霧8）の差分も記録した。旧proxyだけが命中した1画素は、court-000のxが共通箱の下端より約1.36 mm外にあった。 [視点別の深度・遮蔽上限の差](shared-proxy-evidence.json)

PLYと32視点の変換はCPUで13.12秒、ピークRSS 0.97 GiB。W2のCPU raycastが11.17秒、0.42 GiB、集計が17.44秒、1.36 GiB。GPU消費の累計は先行smoke・段階校正の0.0494 GPU時間。弱・中の確定と正式な天候画像QAはW2のSDS方針の決定後に進める。

#### CPUで再現

```bash
deps="$vendor_root/proxy-deps"
uv pip install --python .venv/bin/python --target "$deps" --no-deps --only-binary :all: \
  'embreex==4.4.0.post1' 'plyfile==1.1.5'
w2_root=../parent-2710-issue-2710-w2
w2_run="$w2_root/knowledge/runs/run-court-weather-sun-letitsnow"
w2_campaign="$w2_root/outputs/court_detection/campaign/weather-sun-ablation-v1"
w2_smoke="$w2_campaign/w2-smoke-results"
w2_python="$w2_campaign/vendor/2dgs/venv/bin/python"
INPUTS="../parent-2710-issue-2710-primary/$campaign/inputs"
B00_SCENE=data/synthetic_data_generation/scenes/B00
bundle="$campaign/weather-shared-proxy-v1-repro"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$shared:$deps:."
systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 -- \
  .venv/bin/python -B "$w1/proxy.py" --inputs "$INPUTS" --scene-root "$B00_SCENE" \
  --mesh "$w2_smoke/b00-tsdf-common/fuse_post.ply" \
  --mesh-sha256 3f85120cf6d6486d1670ad9f2b55483f543869f599d6737680ebf1c342240b64 \
  --role calibration --output "$bundle"
jq '{views: [.samples.calibration[] | {id:.base_sample_id,K:.camera.intrinsics,
    width:.camera.width,height:.camera.height,camera_to_nht_scene,near:0.01,far:1e10}]}' \
  "$INPUTS/view-manifest.json" > "$bundle/w2-views.json"
systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 -- \
  "$w2_python" -B "$w2_run/proxy_z.py" --mesh "$bundle/weather-proxy.ply" \
  --views "$bundle/w2-views.json" --output "$bundle/w2-reference"
export PYTHONPATH="$shared:$w2_run:."
systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 -- \
  .venv/bin/python -B "$w1/proxy_qa.py" --inputs "$INPUTS" --scene-root "$B00_SCENE" \
  --anchors "$campaign/qa-reference/qa-anchors.json" \
  --references "$w2_smoke/b00-late-fixture/sds-inputs/qa-reference" \
  --proxy-manifest "$bundle/proxy-manifest.json" --w2-depth "$bundle/w2-reference" \
  --output "$bundle/proxy-qa-final.json"
```

正式QA後の本番は親の判断を受け、共通 `shards.py` の64〜128視点単位で確定と再開を行う。`adapter.py --request` は `W1` の編集ID、K、pose、A0 hash、weather割当、NHT checkpoint、vendor buildとproxyのpinを照合する。`settings` に `inputs`、`scene_root`、`vendor_root`、`weatheredit_commit`、`weatheredit_build_sha256`、`proxy_manifest` のpin、`recipes[kind][strength]` を記録する。公開用のschemaは `court_weather_sun_weatheredit_settings_v1`、校正済みの `strength_status` は `frozen`。変化のないJPEGは失敗として扱い、共通runnerの同じIDで再試行する。

### 共有proxy上での強度格子

各効果6段を同じ32校正視点で描画する。全32視点で画像の完全性・幾何を判定し、W2との強度比較には天候割当が一致する16視点（元の弱・中各8視点）を使う。残り16視点の幾何検査では、その行の固定カメラ・A0・seed・tickを用いて試験する効果を描画する。学習キャッシュでは各行に凍結された天候を用いる。

| 効果 | 弱い側からの粒子数と光学厚さの指数 k |
| --- | --- |
| 雨 | (10,000, 0.70)、(20,000, 0.85)、(30,000, 1.00)、(45,000, 1.10)、(60,000, 1.25)、(90,000, 1.45) |
| 霧 | (1,000, 0.70)、(2,000, 0.75)、(6,000, 0.83)、(15,000, 0.90)、(25,000, 1.00)、(100,000, 1.00) |

小型SDSでは各効果3更新を確認した。W2のB00 MPMの活動粒子ピークは雨36,544、霧629,496。雨ではその数を挟む30,000と45,000を含め、診断時に0〜0.23だった10–20 mの減衰中央値を強い側へ広げた。霧の診断は同じ区間で2,000粒が0.045、25,000粒が0.675、100,000粒が0.991だったため、さらに薄い1,000粒を追加した。方式間で粒子数と減衰の関係は異なる。弱・中の最終選択はW2本番の測定に基づく。 [W2のSDSとMPM実測](https://github.com/Motoki0705/tennis-lab/blob/e1b3c4a7cf4a7af8120f17a6aa13f30fa37f88b6/knowledge/runs/run-court-weather-sun-letitsnow/README.md)

#### W1とW2で再利用する測定関数

`calibration_metrics.measure_weather(a0, edited, transmittance, ray_distance_m, masks)` に、同じネイティブ画素のdisplay-linear sRGB（H×W×3）、遮蔽適用後の天候の透過率（H×W、0〜1）、共通proxyまでの光線距離（H×W、m）、凍結ROIを渡す。JPEGは共通 `qa_metrics.linear_rgb` で読み、距離はカメラZにZ成分1のレイのノルムを掛けてNHT単位/mで割る。非命中は `+inf` のまま渡す。必要なboolマスクは `court-000`、`court-001`、`line_core`、`line_band`、`court_near_line`。

返り値はコートとラインの `1−T_w` p50・p95と0.02／0.10以上の面積率、距離binごとの同じ値、コート面と線のコントラスト保持率。コート面は `line_band` を外した輝度のp90とp10のMichelson比、線はコアと近傍面の輝度中央値のMichelson比を用いる。保持率は同一画素のedited/A0で、A0コントラストが1e-6以下または空支持なら欠測。距離binは非命中画素を外し、全コートの面積率ではその画素も数える。 `test_calibration_grid.py` で既知の透過率と手計算のコントラスト、入力不正、QA境界、CPU選択とハッシュ照合を検査する。

#### 先行描画と選択

`train_proxy.py` は天候の編集1,024 IDの深度・分類を共有PLYから作成し、PLYのpinを持つ `weather-shared-proxy-v1/train-edits/manifest.json` を出力した。SHA-256は `d852feaa34bd17dd9e5a68a9404abb5e631de5bb1377f917b52fae72b26532b9`。CPUで117.69秒、ピークRSS 0.91 GiBを計測した。雨512、霧512で、各効果の弱・中は256 IDずつ。

| 順序 | training queue job |
| --- | --- |
| 32視点で各候補のQAと強度計測 | `0-8203603904436582994_2026-12-04T14-54-55-563417005Z_4100053_i2710-w1-shared-grid-qa.job` |
| 雨の候補キャッシュ | `0-8203603488392587495_2026-12-04T15-01-51-607412504Z_61366_i2710-w1-shared-grid-rain-cache.job` |
| 霧の候補キャッシュ | `0-8203603488046145979_2026-12-04T15-01-51-953854020Z_60706_i2710-w1-shared-grid-fog-cache.job` |

`smoke.py --grid-proxy PROXY_MANIFEST` の出力は `weatheredit-shared-grid-v1/b00/calibration.json`。後続の `grid_cache.py render` はQAジョブの完了ファイル、buildとproxyのpin、全32視点のID、固定規則の判定を再照合する。変位p95≦2 px（長辺512）かつ採用交点の欠測≦5%の段だけを描画する。各段で同じ効果の512 IDを64枚単位で保存し、各JPEGのSHA、shardの時間・ピークメモリ、CUDAイベント時間、枚数とバイト数を記録する。失敗したIDと理由をshardの失敗記録に残す。完了shardは次回も同じpinとSHAで照合する。雨・霧のジョブは各45分のタイムアウト、GPUは13 GiB、ホストメモリは8 GiBで実行する。診断時の1,024枚あたり115〜147秒にshard起動の8.35秒×16を加え、雨・霧各6段へ外挿した目安は25〜28分。追加した強度と共有proxyでの実績は計測後に記録する。

`ladder_report.py --cache` で各段のQAとキャッシュmanifestのSHA、時間、最大メモリを集計する。親が各効果の弱・中を指定したら、`grid_cache.py assemble` に `{"rain":{"weak":"候補ID","medium":"候補ID"},"fog":{"weak":"候補ID","medium":"候補ID"}}` 形式の選択JSONを渡す。CPUで凍結割当に従って1,024 JPEGとprovenanceを組み立て、共通publishへ渡す。

```bash
export PYTHONPATH="$w1:$shared:."
grid="$campaign/weatheredit-shared-grid-v1"
cache="$campaign/weatheredit-grid-cache-v1"
.venv/bin/python -B "$w1/ladder_report.py" \
  --calibration "$grid/b00/calibration.json" --cache "$cache" --output "$grid/report-repro"
.venv/bin/python -B "$w1/grid_cache.py" assemble \
  --inputs "$INPUTS" --cache "$cache" --selection "$SELECTION_JSON" --output "$W1_PUBLICATION"
```

#### 32視点QAと先行キャッシュの実測

QAは384枚（各段32視点）を描画し、雨・霧とも5段が合格した。12段すべての32視点で画像の完全性と有限性を確認した。雨の最強段は変位p95 0.075 px（長辺512）で交点5/88欠測（5.68%）、霧の最強段は88/88欠測（変位は欠測）。この2段の学習用キャッシュは除外した。残る10段はそれぞれ編集対象512枚を生成した。 [判定・欠測の視点IDと理由](shared-grid-evidence.json)

コントラスト、遮蔽率、距離別減衰は天候割当が一致する16視点の中央値。10–20 mの値は視点内のp50／p95をそれぞれ視点間で集約している。コントラストはコート面・ラインとも同一ROIのW1/A0比。幾何は全32視点を使った。

| 段 | 10–20 mの減衰 p50 / p95 | コート面の遮蔽率（減衰≧0.10） | コート面 / ラインのコントラスト保持 | 交点変位p95 px | 欠測 / A0 | キャッシュ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rain-g1 | 0.000 / 0.168 | 3.71% | 99.60% / 98.45% | 0.011 | 0/88 | 512枚 |
| rain-g2 | 0.024 / 0.261 | 9.39% | 98.93% / 95.72% | 0.015 | 0/88 | 512枚 |
| rain-g3 | 0.062 / 0.365 | 12.66% | 97.70% / 89.76% | 0.035 | 0/88 | 512枚 |
| rain-g4 | 0.156 / 0.482 | 19.09% | 97.61% / 82.76% | 0.055 | 0/88 | 512枚 |
| rain-g5 | 0.238 / 0.597 | 27.82% | 95.97% / 74.56% | 0.053 | 0/88 | 512枚 |
| rain-g6 | 0.384 / 0.753 | 39.61% | 95.02% / 65.13% | 0.075 | 5/88 | 除外 |
| fog-g1 | 0.028 / 0.037 | 0.00% | 96.61% / 96.12% | 0.008 | 0/88 | 512枚 |
| fog-g2 | 0.053 / 0.068 | 0.00% | 93.67% / 92.52% | 0.009 | 0/88 | 512枚 |
| fog-g3 | 0.198 / 0.229 | 100.00% | 75.57% / 75.99% | 0.016 | 0/88 | 512枚 |
| fog-g4 | 0.457 / 0.504 | 100.00% | 51.79% / 48.86% | 0.041 | 0/88 | 512枚 |
| fog-g5 | 0.685 / 0.727 | 100.00% | 31.70% / 26.27% | 0.053 | 0/88 | 512枚 |
| fog-g6 | 0.992 / 0.994 | 100.00% | 2.68% / 0.00% | 欠測 | 88/88 | 除外 |

![共有proxyでの距離別減衰とライン・交点の視認性](shared-grid-visibility.png)

W2の学習用の強度集計はcourt-000の投影ROIと解析床までの距離を使う。弱・中の選択には、W2の本番チェックポイントを同じ校正視点・両コートの共通ROI・共有proxyまでの距離で測った分布が必要。雨・霧の合格段の範囲から選ぶ場合、1,024枚の最終候補はCPUで組み立てられる。 [W2側の学習用集計](https://github.com/Motoki0705/tennis-lab/blob/6b1a441b6d5caa50555c1f7f18600276b854b02c/knowledge/runs/run-court-weather-sun-letitsnow/weather_strength.py)

QA秒は各段の描画とJPEG化を加算した値。キャッシュ秒は各段の8 shardに使った壁時間、CUDA秒はrasterizerのイベント時間の合計。GPUは観測した総使用量の最大。RSSはキャッシュのvendorプロセスの最大値。

| 段 | QA秒 | QA GPU MiB | キャッシュ秒 | CUDA秒 | キャッシュGPU MiB | キャッシュRSS MiB | JPEG MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rain-g1 | 7.79 | 178 | 142.33 | 0.83 | 200 | 985.4 | 73.52 |
| rain-g2 | 8.37 | 198 | 131.89 | 0.87 | 198 | 985.4 | 77.21 |
| rain-g3 | 6.98 | 198 | 188.82 | 0.96 | 216 | 951.9 | 78.92 |
| rain-g4 | 7.44 | 200 | 144.09 | 0.98 | 248 | 984.9 | 79.09 |
| rain-g5 | 7.68 | 200 | 119.57 | 1.00 | 280 | 985.4 | 78.17 |
| rain-g6 | 8.05 | 214 | — | — | — | — | — |
| fog-g1 | 6.79 | 214 | 112.72 | 0.91 | 198 | 996.9 | 65.42 |
| fog-g2 | 6.52 | 214 | 121.58 | 1.04 | 198 | 996.9 | 64.56 |
| fog-g3 | 6.86 | 214 | 153.29 | 1.01 | 210 | 986.0 | 58.40 |
| fog-g4 | 12.06 | 276 | 409.98 | 2.56 | 336 | 996.9 | 46.04 |
| fog-g5 | 6.54 | 432 | 217.10 | 2.62 | 442 | 996.9 | 34.72 |
| fog-g6 | 7.22 | 1,442 | — | — | — | — | — |

![共有proxyでの校正描画の資源使用量](shared-grid-costs.png)

共有queueの `running` から `done` の占有は、QA 252.75秒、雨キャッシュ735.88秒、霧キャッシュ1,032.64秒。合計2,021.26秒（**0.5615 GPU時間**）、先行smokeと診断の段階校正を含むW1累計は**0.6108 GPU時間**。キャッシュ5,120枚は656.05 MiB。QAのtorch最大allocated / reservedは247 / 1,286 MiB、vendor RSSは950 MiBだった。

3ジョブの再現記録は同じtennis-lab実行HEAD `a6929fe7044159475abee351cc2f50503814538b` を示す。QAのK・pose・seed・tick・proxy・JPEGのSHAとデコードを384枚で照合し、学習キャッシュは80 shard・全5,120枚のIDとSHAを照合した。先頭・末尾の160枚は独立に再デコードした。QA結果 `b00/calibration.json` のSHA-256は `6726cf93841066d6c8a66d8124d764914ffe376ad7f3ca5c920a08103da73b06`。各段のQA JPEG集合・キャッシュmanifest・JPEG集合の完全SHA、Torchメモリ、水準別数値、queueログ時刻は機械可読記録にある。 [実行証拠](shared-grid-evidence.json)
