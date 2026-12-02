# B00の太陽光再照明 S1

GS-IRを使い、B00の撮影校正、合成視点、太陽の割当、露出を[#2710](https://github.com/Motoki0705/tennis-lab/issues/2710)の共通入力に固定する。入力は[共通CPU export](../run-court-weather-sun-scene/README.md)から供給する。公式コードは非商用研究の承認を受けた公開forkに置く。 [利用承認](https://github.com/Motoki0705/tennis-lab/issues/2710#issuecomment-7330748577)

## 公式版との差分

| 入力・部品 | 上流・固定版 | ライセンスと対象 |
|---|---|---|
| GS-IR | 上流 [e5a030b3957c11bb70d893cbb74835065d87ee72](https://github.com/lzhnb/GS-IR/tree/e5a030b3957c11bb70d893cbb74835065d87ee72)。fork [Motoki0705/GS-IR](https://github.com/Motoki0705/GS-IR) の作業branch `tennis-lab-i2710`、[b5f4034a8eb8b8a7ee30d02e73c600d4c5fffc1a](https://github.com/Motoki0705/GS-IR/tree/b5f4034a8eb8b8a7ee30d02e73c600d4c5fffc1a) | ルートMIT。Inria由来のrasterizer・KNNとcamera/renderの非商用通知、PBR pluginのNVIDIA通知を保持。対象ファイルの機械可読一覧は [vendor.json](vendor.json)。 |
| nvdiffrast | 上流v0.4.0 [253ac4fcea7de5f396371124af597e6cc957bfae](https://github.com/NVlabs/nvdiffrast/tree/253ac4fcea7de5f396371124af597e6cc957bfae)。上流版を固定 | NVIDIA Source Code License (1-Way Commercial)。CUDAのtorch pluginとcubemap textureを使う。 |

- `scene/cameras.py`、`gaussian_renderer/__init__.py`、`tennis_s1/inputs.py` は、SfM exportのCOLMAP PINHOLE完全Kと明示splitを読む。取得順序は `captured-splits.json`、合成視点は `cameras/*.json` を使う。学習はNHT world座標のままで、撮影camera半径はGaussianの学習率とdensificationだけに使う。
- `tennis_s1/fit.py`、`state.py` はRGB・法線30kから材質10kへ進む。材質段階では座標、共分散、opacity、SH、法線を凍結する。同じステージの再開は入力・環境・更新数・順序・親checkpoint・bakeを照合し、Gaussian、光源、optimizer、撮影順序の残りと乱数を復元する。
- `tennis_s1/bake.py` は立方格子のうち、AABBに入るGaussianから得た8隣接セルを決定順で処理する。範囲ごとに既存の6面合成とSH射影を使い、セル順、geometry、bake設定が一致する範囲を全件揃えてからdilation・結合する。法線の受光位置はcamera-zと完全Kから復元する。
- `tennis_s1/optics.py` と同梱rasterizerは太陽方向を向く平行投影と正射影の共分散を使う。影mapは累積opacity 0.5に最初に達したzと、有効なcasterの有無を保存する。同じ円盤方向の強度3段・複数視点でmapを使い回す。map外の受光点は直射ゼロで、coverageをQAに残す。
- コート・周辺地面の影mapは、固定32視錐台とアラインメント済み地面の交差、および採択済みコートから範囲を決める。地平線をまたぐ視錐台を既存SfMの地面点の軸別p01–p99で有限化し、コートは必ず含める。holdout位置誤差のp95を地面の上下に加え、太陽方向へ伸ばした正射影範囲に裾が重なるGaussianを残す。範囲は同じ光線方向の全視点・全強度で共通。
- 直射の遮蔽に使うGaussianは、共通天候箱に中心が入るものに限る。箱は `court-000` のメートル座標で最小 `(-23.408, -18.711, 0.000)`、最大 `(10.140, 18.721, 9.500)`。両コートと固定のtrain・calibration・stress視点から求め、WeatherEditの `scene_geometry()` と上下限・座標変換が絶対誤差1e-12以内で一致した。箱外の建物等による投影影は欠ける。 [共通天候箱の定義](https://github.com/Motoki0705/tennis-lab/blob/a9812893b62f79ddd0b1a4a938f7d876eb5f2609/knowledge/runs/run-court-weather-sun-weatheredit/adapter.py)
- `tennis_s1/relight.py` と `pbr/shade.py` はD65の共通天空をcubemapとGS-IRのmips/BRDF LUTに接続する。編集時はbakeの幾何visibilityを使い、撮影照明で学習した間接項を除く。直射は固定太陽円盤の各サンプルについて、立体角、GGXとdiffuse、cosine、可視判定を合成する。PBRによるno-editは学習時のcubemap・irradianceも含める。SH対照は学習画像と同じsRGB符号化。太陽出力とPBR対照はlinear RGBを共通の露出、輝度Reinhard、sRGB OETF、JPEG q95に通す。
- `pbr/renderutils/setup.py` と `ops.py` はnvdiffrec由来のCUDA pluginをwheelにし、キューでのJITビルドを避ける。`simple-knn` と `gs-ir` 拡張を同じ独立環境へ導入する。

## 実行と検証

CUDA 13の初回ビルドは、rasterizerの実装ヘッダで `std::uintptr_t` と固定幅整数型を解決できず停止した。`<cstdint>` を明示してrasterizerのwheelビルドが通った。続くGS-IR本体のビルドにも固定幅整数型の診断が出た。同ヘッダを `gs-ir/src/utils.h` に追加し、固定幅型・`div_round_up`・Hammersley samplingを使う単独のCUDA 13 `sm_120` ビルドを確認した。

実行前提はRTX 5060 Ti、WSL2、CUDA Toolkit 13.0、Python 3.11.15、torch 2.9.1+cu130、torchvision 0.24.1+cu130。独立環境、wheel、拡張キャッシュをキャンペーンの `vendor/gsir/` へ置く。`build.sh` はCPUローカルjobで `env`、`wheels` の順に実行する。`wheels` にforkの完全HEADを渡す。nvdiffrastのwheelは固定したソースから別ディレクトリでビルドし、実行時に参照するcheckoutを維持する。公式ローダーがimportするtrimesh、matplotlib、TensorBoardも独立環境に固定し、CUDAを無効にした状態でS1の入口と拡張のロードを確認する。ロックと各wheelのSHA-256、g++、nvcc、torchと5個のnative sm_120バイナリを照合する。`make_request.py pin` で実行環境を確定する。Pythonのfixtureだけを変更した場合などでは、`--wheels-from` でビルド時のcommitを指定できる。差分検査で拡張のソースが一致する場合に限り、既存wheelを使う。

- `make_request.py stage --mode fixture --stage fixture` は96×68の非対称K、1 m柱と薄板、1,038 GaussianでKNN、rasterizerのforward/backward、checkpoint再開、bake、directional shadow map、linear renderを1件で実行する。柱の影を15°、45°、75°で、理想の中心線と有限Gaussianの投影による参照値に照らして記録する。0°／180°での向きと薄板の遮蔽も検査する。
- `--mode smoke` はB00の撮影trainから固定した間隔で4枚と、calibrationから4カメラを選ぶ。`geometry`（16更新）、`bake`（4³格子）、`bake_join`、`material`（8更新）、`relight` を段階ごとに実行する。`bake_probe` は同じgeometryで64³格子・256pxの6面・SH射影を最大32セル試す。専用の計測結果として扱い、低解像度bakeとは結合しない。各段階を15分以内のjobで計測する。
- `--mode production` の初期値はnative 959×539、全429 train、30k＋10kと64³ AO格子。`--stop-after-step`、`--start`、`--limit` で再開できる。分割点はsmokeの上限見積もりから、初期学習、bakeの連続範囲、材質、QAまで、共有queueの各jobに約60分の上限を取る。制作済みのバッチ結果から予算を再集計して次へ進む。
- `benchmark.sh` は全429撮影画像を使う定常速度計測。30k＋10kのschedulerで、geometry 1,000更新を保存し2,000へ再開する。AOの本番格子は空間順の範囲を5つ計測する。材質200更新は完成した小格子を使い、native 22 stress視点とQA用4校正視点を計時する。影map計測は固定1024 px・16方向のまま。入力を再生成できるよう受光範囲を `shadow_receivers.py` で作成し、SHA-256で固定する。
- `benchmark.sh box-first` と `box-second` で2,000更新checkpointを4,500、7,000まで延長し、opacityリセットと大小判定付きpruneを通過する。元request・checkpoint・wheel・撮影順・optimizerと乱数を照合する。変更するのは計測の停止点と実行コードの固定版。各checkpointに4方位×高度45°・75°の校正8視点を提示し、受光側の範囲を保ってcasterの天候箱だけを切り替える。
- `check_relighting.py` は固定の検査表と入力hashを読み、A0に対するSH・PBRの交点移動のp50/p95/maxと欠測、光量ごとの可視・直射・天空、旧影のalbedo/sky-only/直射の対、色・露出のROI統計を記録する。32視点の検査表は、A0を参照して交点、柱・柵の床面ROI、旧影候補、色参照を選定してから固定する。交点許容差は長辺512でp95 2px。欠測とcoverage不足を残し、失敗IDには同じIDで再試行する。no-edit画像はQAに保持する。

短時間計測の `smoke.sh` はキューの1件でfixtureを実行し、receiptの出力まで通った場合に実B00の6段階を順に実行する。各段階に独立のメトリクスとreceiptを残す。キューへの投入時に全体へ14分のtimeoutを設定する。

キューに渡すコマンドの入口は次のとおり。JSONの入出力には絶対パスを使う。`--receipt` の位置に成功証拠を1回だけ公開する。失敗ログと未完了のartifactは同じ試行のフォルダに保持し、新しい試行ディレクトリで再開する。

    .venv/bin/python knowledge/runs/run-court-weather-sun-gsir/run_gsir.py \
      --vendor "$vendor" --pin "$runtime" --request "$request" \
      --request-sha256 "$request_sha256" --metrics "$attempt/metrics.jsonl" \
      --receipt "$attempt/receipt.json"

WSLの `nvidia-smi` は子プロセスのPATHで解決し、キュー指定のGPU可視性を引き継ぐ。checkpointは学習率をPythonの `float` として保存し、`weights_only=True` で読み込む。fixtureの継続実行と再開は同じ保存点から分岐する。読込時は保存テンソルとAdam状態、更新後は世界共分散・損失・撮影順・乱数を照合する。

## スモーク実測

実行時のtennis-lab HEADは `30245d51ca506123212474e758166bf72fe65f3c`。出力は `outputs/court_detection/campaign/weather-sun-ablation-v1/gsir/fixture-b00-r6/` に保存した。キューは `done` で、全7段階のreceiptとSHA-256、8個のNPZ、24枚のJPEGをCPUで再検証した。8視点の `linear = sky_only + direct` の最大差は0だった。 [run ID・環境・raw metrics・receipt hash](smoke-evidence.json)

- 1,038 Gaussianのfixtureで全段階が完了した。完全Kの最大投影差は0.00000102 px。3高度・両方位の影profileは3,720点すべてがCPU参照と一致し、薄板の遮蔽も通過した。15°／45°／75°の影長は3.903118／1.060824／0.346914 m。参照には有限Gaussianと128px影mapのテクセルを含めた。
- checkpoint読込時の保存テンソルとAdam状態は完全一致。継続・再開の2更新目のlossは一致し、世界共分散の最大相対差は0.00000754だった。材質分解の再開前後でgeometry hashが一致した。fixtureの4視点では直射成分を確認した。
- B00では217,407 Gaussianのジオメトリ16更新、材質8更新、959×539の4視点の出力が揃った。4視点すべてで太陽可視率と直射成分が全画素ゼロだった。太陽中心方向の影mapは約0.60〜0.97 m/texelで、受光座標のp01〜p99範囲は投影軸ごとに約0.10〜2.56 texelに集中した。短時間学習のgeometryと全Gaussianを含む影mapの範囲を切り分ける必要がある。実B00で方向光の効果を確認できる品質には達していない。

| B00段階 | サンプル数 | 段階の壁時間 | カード全体のピーク | 出力 |
|---|---:|---:|---:|---:|
| RGB・法線 | 16更新 | 8.098秒 | 989 MiB | 177.43 MB |
| AO bake（4³、32px） | 64セル | 3.742秒 | 535 MiB | 6,757 B |
| AO結合 | 64セル | 1.522秒 | 451 MiB | 6,565 B |
| AO本番設定のprobe（64³、256px） | 32 / 39,509セル、192面 | 3.331秒 | 539 MiB | 4,453 B |
| 材質分解 | 8更新 | 8.587秒 | 1,155 MiB | 219.90 MB |
| 再照明の出力 | 4視点・3方向群 | 6.005秒 | 1,063 MiB | 188.16 MB |

成功したGPUキューの占有は177.13秒、先行4試行を含む累計は311.30秒。カード全体ピークは1,155 MiB。torchのピークはallocated 782,539,776 bytes、reserved 950,009,856 bytes。最大host RSSは2,232,604 KiBだった。全ステージの出力は計650,689,040 bytes、これにJPEG計222,921 bytesが加わる。メトリクスのCUDAイベント間時間にはホスト待ちを含む。予算にはキュー占有時間を用いる。

## 影mapの切り分け

16更新と2,000更新の両checkpointで、同じ4校正視点・太陽割当と、地面へ直接置いた受光点を確認した。ネットの予測影は固定太陽の方位90°・270°、高度45°で検査した。ネット中央の影は前者でコート座標の−Yに0.914 m、後者で＋Yに0.914 mが基準。中心線の両側を連続して測ったが、どちらも両側が遮蔽され、影の方向と長さは測定できなかった。

| 2,000更新時点の比較 | 従来の全Gaussian範囲 | 固定したコートと地面の範囲 |
|---|---:|---:|
| 高度45°・75°の中心光線の影map | 0.843〜0.970 m/texel | 0.027〜0.037 m/texel |
| 同方向で主コートが占めた格子（実サンプルでヒット） | 248〜335 texel | 172,760〜192,676 texel |
| 光線方向ごとのcaster数（高度45°・75°） | 206,501 | 147,203〜151,649 |
| ネット帯と外周1 mを除くコート内の太陽可視率中央値 | 0 | 0 |

SfMの地面点68,651点から有限な地面範囲を作り、holdout誤差p95の±0.188 mを上下に加えた。校正4視点のコート内部を通るカメラ光線は、2,000更新後も受光点が地面から光線上で中央値1.88〜4.70 m離れ、±0.188 m相当の距離以内の画素は0件だった。高度75°の1視点では、カメラが選んだ受光点の可視率中央値が両範囲で1へ上昇した。同じ光のコート面上の中央値は0だった。

高度45°の代表的な地面点では、太陽方向に遠いGaussianの大きな裾が累積opacity 0.5に到達していた。例として方位0°の代表点では、約111 m先にある長軸σ約57 mのGaussianが閾値を越えた。方位90°・270°では、コート付近の地上約4〜5 mのGaussianが原因となる点もあった。受光範囲の改善後も遠方の外れ点と近傍の浮遊成分が光線に残る。現行のGS-IR設定で最初のopacityリセットは3,000更新、大きさによるpruneは3,100更新で始まる。この効果は今回の2,000更新では未測定。

## 定常速度

従来の約8.77 GPU時間は短いsmokeの初期化を回数で割った値だった。今回の429撮影画像の計測は、warmupとdensification更新を区別し、更新ごとにCUDA完了までの壁時間を記録した。

| geometryの区間 | 更新数 | Gaussian数（中央値） | p10 / p50 / p90 秒/更新 |
|---|---:|---:|---:|
| 初回densification前 | 559 | 217,407 | 0.1135 / 0.1247 / 0.1370 |
| 初回densification直後 | 99 | 215,670 | 0.1057 / 0.1135 / 0.1239 |
| 1,000更新から再開後 | 950 | 203,089 | 0.0875 / 0.0972 / 0.1138 |

geometryと影の切り分けの実行HEADは `66efaed9dad231f1aecbe468d1b7fd6e38808b13`、appearanceの実行HEADは `0dc8b65e1a02a02a9c4b6c29e53a1f3bc00d3648`。GPUキュー占有はそれぞれ378.21秒と295.95秒。11段階のreceipt、43出力、34 JPEG、requestとmetricsのSHA-256を照合した。従前のスモークを含む累計は985.46秒。 [測定値・queue ID・出力hash](timing-evidence.json)

| 段階と定常サンプル | p10 / p50 / p90 秒/単位 | 段階の壁時間 | GPUピーク | 出力 |
|---|---:|---:|---:|---:|
| AO本番設定 64³・256 px、16更新、600セル・全39,509セル | 0.0075 / 0.0098 / 0.0253 | 30.25秒 | 589 MiB | 56,825 B |
| AO本番設定 64³・256 px、2,000更新、600セル・全38,816セル | 0.0071 / 0.0099 / 0.0231 | 16.89秒 | 577 MiB | 56,825 B |
| 材質分解200更新、最初の20更新を除く | 0.1668 / 0.2018 / 0.2966 | 62.20秒 | 1,409 MiB | 211.01 MB |
| 方向別の影map 16枚、初回を除く11方向群 | 0.1171 / 0.1873 / 0.2519 | 編集描画と合算 | 4,529 MiB | メモリ内で再利用 |
| 編集描画22視点、最初の1視点を除く | 0.2097 / 0.2302 / 0.5191 | 16.07秒 | 4,529 MiB | 136.47 MB |
| no-edit対照込み4視点、最初の1視点を除く | 0.6786 / 0.7039 / 0.7775 | 8.99秒 | 2,095 MiB | 188.16 MB |

AOは640セルずつ実行し、離れた5区間の先頭8セルを除いた。表のp10/p50/p90欄には区間p10の最小・p50の中央値・p90の最大を使う。材質の計時は 4³ AO格子と206,501 Gaussian。キャッシュ生成と編集描画は箱追加前の同じgeometryで計時した。4視点のlinear RGBは天空＋直射と一致した。高度75°の1視点は501,737画素で直射が正となった。ほかの3視点は全画素で直射ゼロで、高度75°の直射はコート面のQA成立と区別する。最大のTorch allocatedは958,028,288 B、reservedは4,492,099,584 B、host RSSは2,131,544 KiBだった。

### 本番の残り費用

| 定常速度の採り方 | geometry | AO | 材質 | 描画＋QA＋map | 残り合計 GPU時間 p10 / p50 / p90 |
|---|---:|---:|---:|---:|---:|
| 初回densification前 | 0.95 / 1.04 / 1.14 | 0.08 / 0.11 / 0.28 | 0.46 / 0.56 / 0.82 | 0.07 / 0.07 / 0.16 | **1.56 / 1.78 / 2.40** |
| 初回densification直後 | 0.88 / 0.95 / 1.03 | 0.08 / 0.11 / 0.25 | 0.46 / 0.56 / 0.82 | 0.07 / 0.07 / 0.16 | **1.49 / 1.69 / 2.26** |
| 1,000更新から再開後 | 0.73 / 0.81 / 0.95 | 0.08 / 0.11 / 0.25 | 0.46 / 0.56 / 0.82 | 0.07 / 0.07 / 0.16 | **1.34 / 1.55 / 2.18** |

本番の新規geometry 30,000更新、native AO 1回、材質10,000更新、編集1,024枚、QA32枚へ単位時間を掛けた。編集とQAのそれぞれで12方向群を構築し、初回の壁時間と残り11群の定常速度を加えた。起動、checkpoint分割とJPEG変換の待ちは別途かかる。本番密度とnative AOでの材質速度は未測定。計測後半を採った中央値1.55時間に既消費0.27時間を加えると、暫定配分1.5時間を超える。

CPUテストは割当・ファイルhashの照合、共有表示変換、既知の投影ずれ、影の欠測、キュー起動環境、wheelの再利用判定の6件。以下は共通CPU exportと設計で選んだノードを含む実行例。

    run=knowledge/runs/run-court-weather-sun-gsir
    PYTHONPATH="$run:knowledge/runs/run-court-weather-sun-scene:." .venv/bin/python -m pytest -q -n 0 \
      "$run/test_gsir.py" knowledge/runs/run-court-weather-sun-scene/test_*.py \
      tests/unit/synthetic_data_generation/test_scene_contract.py::test_scene_camera_strict_json_round_trip_and_projection \
      tests/unit/synthetic_data_generation/alignment/test_contracts.py::test_metric_scene_adapter_keeps_nht_similarity_outside_rigid_court_contracts \
      tests/unit/synthetic_data_generation/dataset/court/test_shards.py::test_shard_reuse_is_attempt_local_and_semantically_validated \
      tests/integration/tasks/court_detection/test_dataset_subset.py::test_subset_preserves_order_and_supervision

本番準備、1,024枚生成、32視点の交点・色QA、影の焼き付きと実画像での検出精度は未実施。
