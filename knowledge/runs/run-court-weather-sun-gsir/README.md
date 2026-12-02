# B00の太陽光再照明 S1

GS-IRを使い、B00の撮影校正、合成視点、太陽の割当、露出を[#2710](https://github.com/Motoki0705/tennis-lab/issues/2710)の共通入力に固定する。入力は[共通CPU export](../run-court-weather-sun-scene/README.md)から供給する。公式コードは非商用研究の承認を受けた公開forkに置く。 [利用承認](https://github.com/Motoki0705/tennis-lab/issues/2710#issuecomment-7330748577)

## 公式版との差分

| 入力・部品 | 上流・固定版 | ライセンスと対象 |
|---|---|---|
| GS-IR | 上流 [e5a030b3957c11bb70d893cbb74835065d87ee72](https://github.com/lzhnb/GS-IR/tree/e5a030b3957c11bb70d893cbb74835065d87ee72)。fork [Motoki0705/GS-IR](https://github.com/Motoki0705/GS-IR) の作業branch `tennis-lab-i2710`、[0bc06d593a15ab410ef8844f79de99251e1c5ca5](https://github.com/Motoki0705/GS-IR/tree/0bc06d593a15ab410ef8844f79de99251e1c5ca5) | ルートMIT。Inria由来のrasterizer・KNNとcamera/renderの非商用通知、PBR pluginのNVIDIA通知を保持。対象ファイルの機械可読一覧は [vendor.json](vendor.json)。 |
| nvdiffrast | 上流v0.4.0 [253ac4fcea7de5f396371124af597e6cc957bfae](https://github.com/NVlabs/nvdiffrast/tree/253ac4fcea7de5f396371124af597e6cc957bfae)。上流版を固定 | NVIDIA Source Code License (1-Way Commercial)。CUDAのtorch pluginとcubemap textureを使う。 |

- `scene/cameras.py`、`gaussian_renderer/__init__.py`、`tennis_s1/inputs.py` は、SfM exportのCOLMAP PINHOLE完全Kと明示splitを読む。取得順序は `captured-splits.json`、合成視点は `cameras/*.json` を使う。学習はNHT world座標のままで、撮影camera半径はGaussianの学習率とdensificationだけに使う。
- `tennis_s1/fit.py`、`state.py` はRGB・法線30kから材質10kへ進む。材質段階では座標、共分散、opacity、SH、法線を凍結する。同じステージの再開は入力・環境・更新数・順序・親checkpoint・bakeを照合し、Gaussian、光源、optimizer、撮影順序の残りと乱数を復元する。
- `tennis_s1/bake.py` は立方格子のうち、AABBに入るGaussianから得た8隣接セルを決定順で処理する。範囲ごとに既存の6面合成とSH射影を使い、セル順、geometry、bake設定が一致する範囲を全件揃えてからdilation・結合する。法線の受光位置はcamera-zと完全Kから復元する。
- `tennis_s1/optics.py` と同梱rasterizerは太陽方向を向く平行投影と正射影の共分散を使う。影mapは累積opacity 0.5に最初に達したzと、有効なcasterの有無を保存する。同じ円盤方向の強度3段・複数視点でmapを使い回す。map外の受光点は直射ゼロで、coverageをQAに残す。
- `tennis_s1/relight.py` と `pbr/shade.py` はD65の共通天空をcubemapとGS-IRのmips/BRDF LUTに接続する。編集時はbakeの幾何visibilityを使い、撮影照明で学習した間接項を除く。直射は固定太陽円盤の各サンプルについて、立体角、GGXとdiffuse、cosine、可視判定を合成する。PBRによるno-editは学習時のcubemap・irradianceも含める。SH対照は学習画像と同じsRGB符号化。太陽出力とPBR対照はlinear RGBを共通の露出、輝度Reinhard、sRGB OETF、JPEG q95に通す。
- `pbr/renderutils/setup.py` と `ops.py` はnvdiffrec由来のCUDA pluginをwheelにし、キューでのJITビルドを避ける。`simple-knn` と `gs-ir` 拡張を同じ独立環境へ導入する。

## 実行と検証

CUDA 13の初回ビルドは、rasterizerの実装ヘッダで `std::uintptr_t` と固定幅整数型を解決できず停止した。`<cstdint>` を明示してrasterizerのwheelビルドが通った。続くGS-IR本体のビルドにも固定幅整数型の診断が出た。同ヘッダを `gs-ir/src/utils.h` に追加し、固定幅型・`div_round_up`・Hammersley samplingを使う単独のCUDA 13 `sm_120` ビルドを確認した。

実行前提はRTX 5060 Ti、WSL2、CUDA Toolkit 13.0、Python 3.11.15、torch 2.9.1+cu130、torchvision 0.24.1+cu130。独立環境、wheel、拡張キャッシュをキャンペーンの `vendor/gsir/` へ置く。`build.sh` はCPUローカルjobで `env`、`wheels` の順に実行する。`wheels` にforkの完全HEADを渡す。nvdiffrastのwheelは固定したソースから別ディレクトリでビルドし、実行時に参照するcheckoutを維持する。公式ローダーがimportするtrimesh、matplotlib、TensorBoardも独立環境に固定し、CUDAを無効にした状態でS1の入口と拡張のロードを確認する。ロックと各wheelのSHA-256、g++、nvcc、torchと5個のnative sm_120バイナリを照合する。`make_request.py pin` で実行環境を確定する。Pythonのfixtureだけを変更した場合などでは、`--wheels-from` でビルド時のcommitを指定できる。差分検査で拡張のソースが一致する場合に限り、既存wheelを使う。

- `make_request.py stage --mode fixture --stage fixture` は96×68の非対称K、1 m柱と薄板、1,038 GaussianでKNN、rasterizerのforward/backward、checkpoint再開、bake、directional shadow map、linear renderを1件で実行する。柱の影を15°、45°、75°で、理想の中心線と有限Gaussianの投影による参照値に照らして記録する。0°／180°での向きと薄板の遮蔽も検査する。
- `--mode smoke` はB00の撮影trainから固定した間隔で4枚と、calibrationから4カメラを選ぶ。`geometry`（16更新）、`bake`（4³格子）、`bake_join`、`material`（8更新）、`relight` を段階ごとに実行する。`bake_probe` は同じgeometryで64³格子・256pxの6面・SH射影を最大32セル試す。専用の計測結果として扱い、低解像度bakeとは結合しない。各段階を15分以内のjobで計測する。
- `--mode production` の初期値はnative 959×539、全429 train、30k＋10kと64³ AO格子。`--stop-after-step`、`--start`、`--limit` で再開できる。分割点はsmokeの上限見積もりから、初期学習、bakeの連続範囲、材質、QAまで、共有queueの各jobに約60分の上限を取る。制作済みのバッチ結果から予算を再集計して次へ進む。
- `check_relighting.py` は固定の検査表と入力hashを読み、A0に対するSH・PBRの交点移動のp50/p95/maxと欠測、光量ごとの可視・直射・天空、旧影のalbedo/sky-only/直射の対、色・露出のROI統計を記録する。32視点の検査表は、A0を参照して交点、柱・柵の床面ROI、旧影候補、色参照を選定してから固定する。交点許容差は長辺512でp95 2px。欠測とcoverage不足を残し、失敗IDには同じIDで再試行する。no-edit画像はQAに保持する。

短時間計測の `smoke.sh` はキューの1件でfixtureを実行し、receiptの出力まで通った場合に実B00の6段階を順に実行する。各段階に独立のメトリクスとreceiptを残す。キューへの投入時に全体へ14分のtimeoutを設定する。

キューに渡すコマンドの入口は次のとおり。JSONの入出力には絶対パスを使う。`--receipt` の位置に成功証拠を1回だけ公開する。失敗ログと未完了のartifactは同じ試行のフォルダに保持し、新しい試行ディレクトリで再開する。

    .venv/bin/python knowledge/runs/run-court-weather-sun-gsir/run_gsir.py \
      --vendor "$vendor" --pin "$runtime" --request "$request" \
      --request-sha256 "$request_sha256" --metrics "$attempt/metrics.jsonl" \
      --receipt "$attempt/receipt.json"

初回のfixtureは、共有キューのPATHでWSLの `nvidia-smi` が見つからず、測定開始前に終了した。起動時に `/usr/lib/wsl/lib` を子プロセスのPATHに追加し、キューが指定したGPU可視性を引き継ぐ。

WSL起動修正後の試行は完全Kの投影誤差が最大約0.00000102 pxで、15°の柱影は3.903 mだった。1 mの理想的な中心線から求めた3.732 mに対し、Gaussianの広がりと128pxの影mapで端が伸びる。独立したCPUの投影・透過率計算は同じ位置を返した。fixtureには3高度・両方位の参照値と、日向側・薄板の検査を入れた。

修正版fixtureは3高度・両方位の影profileがCPU参照と一致し（各620点、計3,720点）、薄板の検査も通った。ジオメトリ学習は1更新してcheckpointを保存したが、再開時にschedulerがNumPyスカラーとして保存した学習率を `weights_only=True` が拒否した。forkで学習率を同値のPython `float` に変換し、保存・ハッシュ照合・再読込をCPUで検証した。

再試行ではcheckpoint後の2更新目まで進み、撮影順・乱数・Adamのstepは一致した。別初期化の対照との最大差は回転の0.003991、対応する世界共分散の相対差は最大0.000042、lossの差は約0.000000030。等方に近いGaussianでは微小な勾配差でも回転パラメータが変わるため、fixtureを同じ保存点から継続・再開に分岐させる。読込直後は保存テンソルとAdam状態の完全一致を要求し、更新後は共分散・損失・撮影順・乱数を検査する。

メトリクスにCUDAイベント間の秒、段階の壁時間、torchのallocated/reservedピーク、nvidia-smiで1秒ごとに観測したカード全体の使用メモリ最大値、host RSS、Gaussian数を保存する。時間・容量の予算判定にはqueueの壁時間と出力bytesも使う。GPU総使用量の上限は13 GiB。失敗試行を含めてS1の割当1.5 GPU時間に計上する。

| 段階 | CPU確認時点の計測状態 | 本番費用を求める方法 |
|---|---|---|
| RGB・法線 | GPU未計測 | 30,000 × native 1更新の壁時間。217,407疎点からdensificationで増えるGaussian数が不確実性。 |
| AO baking | GPU未計測 | native 1セル時間 × 完了geometryの占有セル数。6面ラスタライズとSH射影を含め、結合の所要とbytesを加える。 |
| 材質分解 | GPU未計測 | 10,000 × native 1更新の壁時間。固定geometryを使う。 |
| 32視点QA・1,024枚の生成 | GPU未計測 | 方向数別に影map構築時間と画像当たりの時間を取り、重複方向のmapを1回ずつ加算する。JPEG変換の時間とbytesも別測定する。 |
| CUDAピーク・ディスク | GPU未計測 | 初期設計では合計約67分から295分超の幅があり、90分枠への適合は現段階で不明。 |

CPUテストは割当・ファイルhashの照合、共有表示変換、既知の投影ずれ、影の欠測、キュー起動環境、wheelの再利用判定の6件。以下は共通CPU exportと設計で選んだノードを含む実行例。

    run=knowledge/runs/run-court-weather-sun-gsir
    PYTHONPATH="$run:knowledge/runs/run-court-weather-sun-scene:." .venv/bin/python -m pytest -q -n 0 \
      "$run/test_gsir.py" knowledge/runs/run-court-weather-sun-scene/test_*.py \
      tests/unit/synthetic_data_generation/test_scene_contract.py::test_scene_camera_strict_json_round_trip_and_projection \
      tests/unit/synthetic_data_generation/alignment/test_contracts.py::test_metric_scene_adapter_keeps_nht_similarity_outside_rigid_court_contracts \
      tests/unit/synthetic_data_generation/dataset/court/test_shards.py::test_shard_reuse_is_attempt_local_and_semantically_validated \
      tests/integration/tasks/court_detection/test_dataset_subset.py::test_subset_preserves_order_and_supervision

現時点の未解決事項はCUDA 13でのビルド、B00の材質支持と撮影時の影の焼き付き、影mapの解像度とバイアスの適合、nativeの消費時間とVRAM。1,024枚の生成判断は4方式のQAと費用を統合した後に行う。
