# #2710 w2担当: 派生W2（Let it Snow!）を公式fork上で実装し、16 GBでの成立を軽いGPU smokeで測る

あなたは #2710（3DGS合成データの天候・太陽光アブレーション）の補助担当で、W2（Let it Snow!）を担当する。設計は既にある。weather担当が書いた設計書を最初に全部読むこと: `[local path]`（特に§1、§2、§5「W2 Let it Snow! の接続」「公開版の雨・霧の差分」「16 GBとホストRAMで確認する点」、§6、§8、§9）。W1（WeatherEdit）は weather担当が並行して進めるので扱わない。

## 人間が決めたW2の範囲（派生W2）
- 公開版 `dd02634adf2f6d6a847c1861729f6f221876ec34` の霧には学習経路が欠けている。具体的には、`FogEffectRenderer` に `get_moving_gaussians`・`get_fallen_gaussians`・recurrentの `get_moving_data`・refine付き描画がない。
- 霧にも、雨と同じmoving neural dynamics・物理loss・Video-SDS（CogVideoX-2B）を接続する。MPMの `pos/ids` から、前tickとの対応と速度を作る。
- 雨は `configs/rain.json` の構造と `RainEffectRenderer` の読み方が食い違っている。`appearance` を厳格validationで正規化する。
- 論文設定（9 frames、720x480、1,000更新、LR 1e-4・cosine、guidance 100、timestep上限740へのanneal）は変えない。公開 `optimize.py` の既定 `steps=1001` は、1,000を明示して揃える。
- 公開版との差分は、すべてrun READMEに一覧で記録する（ファイル、変更内容、理由、論文・公開版との対応）。公開版のraw fog描画は診断用で、W2霧の受入には使わない。
- 雨の濡れ処理は使わない。`bg_path=""` を明示し、promptから濡れの記述を除く。衝突した雨粒はopacityを0に固定し、`gm_fallen` で可視化される枝も無効化する。MPMと衝突の時刻・IDは保持する。

## 土台
- このworktreeは weather担当のbranch `codex/parent-2710-issue-2710-weather` のHEAD `a2514999895ec97c627ab231885cdca23dc6e326`（draft PR #3194）から作られている。
  - `knowledge/runs/run-court-weather-sun-generation/` に、凍結視点（`frozen_views.py`）、天候層の合成（`composite.py`）、QA指標（`qa_metrics.py`、`qa_anchors.py`）、生成shard（`shards.py`）がある。
  - 静止画の最終出力は、この共通合成でNHT背景（A0）に重ねる。W1と同じ経路にする。
  - weather担当がこのrun dirを拡張中なので、変更しない。不足は自分のrun dirで包む。
- B00のCOLMAP形式export（2DGS・通常3DGSの入力）は、sun担当のdraft PR #3193 の `knowledge/runs/run-court-weather-sun-scene/prepare_scene.py` で作れる。成果物は sun worktree の `outputs/court_detection/campaign/weather-sun-ablation-v1/scene/`（scene-manifest SHA `a81e98d6c2284fea3ef1e8e720a2f521f1f6bf12c2389a3f27de26745bee8816`）にある。読み取り専用で参照するか、同じコマンドを自分のworktreeで実行してhash一致を確かめる。
- 床は、B00の既存alignmentから `ground_R, ground_T` を作る（RANSACで再推定しない）。court-000を原点とし、y-upの物理軸 `(x_p,y_p,z_p)=(x_c,z_c,-y_c)` を使う。

## 作るもの
- fork:
  - `galfiebelman/let-it-snow` → `Motoki0705/let-it-snow`（上流 `dd02634…` から `tennis-lab-i2710`）。
  - `hbb1/2d-gaussian-splatting` → `Motoki0705/2d-gaussian-splatting`（上流 `f3e3b9fa67bbd1c75e05167ff37391d8dab2a678`）。
  - `diff-surfel-rasterization`（`e0ed0207…`）と `simple-knn`（`f155ec04…`）は、改変が必要な場合だけforkする。
- CogVideoX-2B: `zai-org/CogVideoX-2b` のrevision `1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01`（Apache-2.0、非gated、約12.83 GiB）を、既定のHugging Face cacheへ一度だけ取得する。後続jobはoffline（`HF_HUB_OFFLINE=1`）で読む。
- 環境: W2用と2DGS用で別のuv環境を作る。Diffusers 0.30.3・Transformers 4.46.3の固定版がtorch 2.9.1+cu130で動くかを確認し、動かなければ最小の版変更とその理由を記録する。TaichiのCUDA（sm_120）は単独で確認する。
- 設計§9「W2外部の候補差分」を実装する。
  - `simulate.py`: `device_memory_GB` の設定化、seed、sim変換の記録、再開。
  - effects: config validation、霧のSDS接続、雨の濡れ禁止。
  - `optimize.py`: B00のaspect・主点を保ったresize/padで720x480にする。
  - `optimize.py`: resume時にscheduler・GradScaler・RNG・timestep scheduleを保存・復元する。
  - `optimize.py`: offloadフラグを排他にする（model offloadの `store_true, default=True` の問題に対処）。
  - `optimize.py`: T5は一度だけencodeする。
  - `render.py`: 任意カメラmanifest、時刻ごとのrollout。推論時にCogVideoXをロードしない。
- tennis-lab側の接続コードとテストは `knowledge/runs/run-court-weather-sun-letitsnow/` に置く。

## GPU smoke（設計§9の順。各job 15分以内）
1. 小fixtureで次を確認する。
   - 静的3DGS・2DGSのCUDA forward/backward
   - 雨・霧それぞれ小粒子で12〜20 tickのMPM（別job）
   - Taichiのpreallocateは2〜4 GiBから始める。
2. 小さいSDS: 例として5連続frame、352x240、少粒子で数更新。次を確認する。
   - load・forward・backward・重み更新が通る。
   - lossが有限で、粒子へnonzeroの勾配が流れる。
   - GradScalerが更新をskipしていない。
   - 雨・霧の両方で確かめる。
3. **本番形状の計測**: 9 frames、720x480、後半tickで、雨・霧それぞれ数更新を回す。秒[local path]、ピークVRAM（allocated・reserved・nvidia-smi総量）、host RSS・swapを測る。これが16 GBで成立するかの判定材料になる。
   - offloadの組合せ・VAE tiling/slicing・CFG 2枝の逐次計算は、同じloss・勾配を保つ範囲で試してよい。batch版との勾配照合を付ける。
   - 13 GiB以内に収まる構成が無ければ、解像度・frame数・精度・量子化は変えずに止まり、数値を返す（人間の判断事項）。
4. 静的3DGS・2DGSの30k学習とMPM 500 tickは本番工程。短い計測から外挿する。

## 費用の返し方
- 段階ごと（静的3DGS、2DGS＋TSDF、MPM雨・霧、SDS雨・霧 各1,000更新、rollout、静止画512枚×2）に、GPU時間の下限〜上限を返す。
- 4手法合計の生成予算は6 GPU時間。W2だけで大半を使う見込みなら、そのことを明記する。

## base
自分のbranchをpushし、**base=`codex/parent-2710-issue-2710-weather` のdraft PR** を作る（`Refs #2710, #3194`）。
## 全担当に共通の前提（人間の判断と規則）

### 人間の回答（2026-12-02、掲示板）
- ライセンス: 「A（推奨）: 非商用研究として利用を承認する」。選択肢Aの内容は次のとおり。各公式repoをMotoki0705配下に公開forkし、改変はfork側でcommit管理する（NHT・GVHMRのforkと同じ方式）。tennis-labには自前の接続コード、forkの固定commit、ライセンス情報だけを置き、手法のコードは取り込まない。
- W2: 「A(推奨): 派生W2として実装する」。霧にも雨と同じmoving neural dynamics・物理loss・Video-SDSを接続し（MPMの pos/ids から前tick対応と速度を作る）、雨のconfigは厳格validationで正規化する。公開版との差分はすべてknowledgeに記録し、論文設定（9 frames、720x480、1,000更新）は変えない。
- 記録: 親Issue #2710 のコメント（human-answers-license-w2）。

### forkと公式コードの置き方
1. forkの前に `gh repo view Motoki0705/<repo>` で既存を確認する。無ければ `gh repo fork <upstream> --clone=false` で作る。既存forkの既定branchは書き換えない。
2. fork内に、固定した上流commitから作業branch `tennis-lab-i2710` を作る。改変はこのbranchにcommitしてpushする。commit messageは英語でよい。
3. 上流の入れ子submodule（rasterizerなど）は、改変が必要なものだけ同じ方式でforkする。改変しないものは上流commitを固定する。
4. 共有部品の `nvdiffrast` は、改変不要なら上流 `253ac4fcea7de5f396371124af597e6cc957bfae`（v0.4.0）を固定して使う。改変が必要になった担当は、既存forkを確認してから `Motoki0705/nvdiffrast` を作り、方式名のbranch（例 `tennis-lab-i2710-s1`）にcommitする。
5. tennis-labにはgit submoduleを追加しない。`LICENSES.md` も変更しない（統合担当が最後にまとめて追記する）。代わりに、run READMEに「fork URL・作業branch・固定commit（fork HEAD）・上流commit・ライセンス・対象ファイル」の表を置く。同じ内容を機械可読の `vendor.json` にも置く。
6. 公式コードのcheckout、uv環境、ビルド出力、拡張キャッシュは、worktreeの `outputs/court_detection/campaign/weather-sun-ablation-v1/vendor/<方式>[local path]` に置く（ext4上）。`[local path]` 上でビルドしない。repoの `.venv` とNHT trainerの環境は変更しない。

### 環境
- 方式ごとに独立したuv環境を作る。Python 3.11、torch 2.9.1+cu130、torchvision 0.24.1+cu130 を第一候補とする。`CUDA_HOME` はWSLのCUDA 13.0、`TORCH_CUDA_ARCH_LIST=12.0` とする。CUDA拡張はtorch導入済みの環境で、build isolationを解除してwheel化する。`cuobjdump` で native sm_120 を確認する。
- lockファイル、wheelのSHA-256、コンパイラ・nvcc・torchの版、適用した改変commitを記録する。
- ビルドエラーは、実際に出た診断の箇所だけを直す。

### GPUの使い方（重要）
- GPUは必ずtraining queue経由で使う。`TRAINING_QUEUE_DIR=[local path]` を指定し、worktreeから `add` する。`resource=all` とする。queue workerを起動・serveしない。
- 人間から「今後GPUを本使用していいものとします」と許可が出ている。queueが他の親のjobで埋まっていても、自分のjobを追加してよい（queueが順番に流す）。ただし他の親（#2702・#2707）とGPUを共有するので、**1件のjobは約60分以内**とし、本番は再開可能な段階に分ける。
- 進め方は2段階。
  1. **smokeと計測**（各15分以内）: 小fixtureで全段階を通し、B00で短く走らせ、秒[local path]。生成（1,024枚まで）を含む自分の方式全体のGPU時間を見積もる。
  2. **本番の準備段階**: smokeが通り、実測に基づく見積もり（最も確からしい値）が下記の暫定配分に収まる場合に限り、本番の準備段階（初期学習・baking・分解・MPM・SDSなど）を順に投入してよい。**1,024枚の本番生成は投入しない。** 32視点QAまで進んだら止まって返す（QAの合否と生成本番は親が4手法をそろえて判断する）。
- 生成の予算: Issueの上限は4手法合計で6 GPU時間（失敗試行・smokeを含む）。親の暫定配分は W1 0.5、W2 2.5、S1 1.5、S2 1.5 GPU時間。
  - 見積もりが配分を超える場合は、準備段階を投入しない。smokeの結果と見積もりを返して止まる。親が4手法を合算し、必要なら人間に予算を確認する。
  - 実際の消費（queueの壁時間の合計）が配分に達したら、そこで止まって返す。
- 記録する値: `torch.cuda.max_memory_allocated/reserved`、nvidia-smiのGPU総使用量、host RSS、GPU時間、queueの壁時間、出力bytes、Gaussian数。
- WSL2ではVRAMが溢れるとホストが固まる。GPU総使用量は13 GiB以内に収める。16 GBに収まらない、または条件変更（解像度・密度・反復・方向数・精度・量子化・クラウド・手法の変更）が必要になったら、自分で条件を変えない。測定値と選択肢を返して止まる。人間の判断事項。
- queue待ちの手順: jobを `add` したら、job IDを `PARENT_RESULT` の `wait`（`kind: "queue"`）で宣言して終了する。結果が出ると同じsessionが再開される。再開は担当ごとに10回まで使える。build → smoke → 修正 → 再smoke → 準備段階、と小刻みに進めてよい。各段階は再開用checkpointを残し、途中で止まっても続きから再開できるようにする。

### 共通の凍結入力（読み取り専用。再計算しない）
- 統合担当（primary）のPR #3188（branch `codex/parent-2710-issue-2710-primary`）が凍結した視点・編集ID・割当: `[local path]`（SHA-256 `a253af5a…`、schema `court_weather_sun_view_manifest_v1`）。train 2,048、calibration 32（QA）、stress 32、fit_val 16。
- 下流の共通更新数は U=1,200 に確定済み（学習側の話で、このターンでは使わない）。
- primaryのファイル（`knowledge/runs/run-court-weather-sun-foundation/`、`src/`、`tests/`）と、他の担当のrun dirは変更しない。

### 返すもの（最終ターン）
- 自分のrun dirのREADMEに、公式commit、fork commit、改変の一覧（公開版との差分と理由）、環境、smokeの結果、段階別の費用表（秒[local path]、ピークVRAM、ディスク）、本番のjob分割案、未解決事項を書く。
- CPUテストは run dir内の `test_*.py` とし、各数秒以内とする。`.venv/bin/python -m pytest` で実行する。
- pre-commitを通してcommitし、pushする。下記のbaseに対してdraft PRを作る（本文は日本語、`Refs #2710`）。
- 最終メッセージには次を書く。draft PR番号、完全なHEAD、fork URLと固定commit、smokeの数値、消費済みGPU時間、残りの本番費用の見積もり（GPU時間の下限〜上限）、どの段階まで終えたか、人間の判断が要る事項。
