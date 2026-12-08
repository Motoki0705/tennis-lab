# #2710 r3dg担当: S2 R3DGを公式fork上で実装し、軽いGPU smokeで費用を測る

あなたは #2710（3DGS合成データの天候・太陽光アブレーション）の補助担当で、S2（R3DG: Relightable 3D Gaussian）を担当する。設計は既にある。sun担当が書いた設計書を最初に全部読むこと: `[local path]`（S2の段階は§1「S2 R3DGの段階」、§2、§4「S2の方向別レイトレーシング」、§6〜§8）。S1（GS-IR）は sun担当が並行して進めるので扱わない。

## 土台
- このworktreeは sun担当のbranch `codex/parent-2710-issue-2710-sun` のHEAD `82b5798e3362a244a2a1a831bfa23e167cd99058`（draft PR #3193）から作られている。#3193の成果を使う。
  - `knowledge/runs/run-court-weather-sun-scene/` の `prepare_scene.py` は、B00をCOLMAP形式（`sparse/0`、歪み補正済みPINHOLE、491枚、train 429/val 62）に変換し、合成視点のカメラも出力する。
  - 同じrun dirの `lighting.py` は、太陽円盤サンプル・天空放射・表示変換・36セルを提供する。
  - 出力は sun worktree の `outputs/court_detection/campaign/weather-sun-ablation-v1/{scene,lighting}[local path]` にある（読み取り専用）。scene-manifest SHA `a81e98d6c2284fea3ef1e8e720a2f521f1f6bf12c2389a3f27de26745bee8816`、lighting-manifest SHA `b32df9b9cc5e6511bea9a44f649d5e3d56880f884ce92cb18c4be6b21806f96d`。必要なら自分のworktreeで同じコマンドを再実行し、hash一致を確認してから使う。
  - `run-court-weather-sun-scene/` は変更しない（sun担当が拡張中）。不足があれば自分のrun dirで包む。

## 作るもの
- fork: `NJU-3DV/Relightable3DGaussian` → `Motoki0705/Relightable3DGaussian`。上流 `a102f14c7e34b7bd5e421990e6f1593d39ebab83` から `tennis-lab-i2710` を作る。`r3dg-rasterization`・`simple-knn`・`bvh` の改変もfork内でcommitする。
- 設計どおりのS2経路を実装する。
  - COLMAPローダーで、マスクなしを明示する派生入力を使う（MVS深度・法線・物体マスクの教師は無効）。完全Kを使う。
  - 固定split、遅延転送、freeze、同stage resume、visibilityのchunk化を入れる。
  - BVHは明示ビルドとし、JITへの静かなフォールバックを禁止する。
  - FreeImageのimport時取得を外す。headlessで動かす。
  - 太陽円盤の専用方向visibility cacheを作る（geometry hash・方向・sample数をcache鍵にする）。
  - 天空＋円盤のlinear出力を作る。
- 基準案は、論文§5.1の分解追加10,000反復・64方向。公開TnTの20,000・32方向とは別物として記録する。
- tennis-lab側の接続コードとテストは `knowledge/runs/run-court-weather-sun-r3dg/` に置く。

## GPU smoke（設計§8の順）
1. 64〜128 px、平面・柱・薄い遮蔽物、数百〜数千Gaussianで次を通す。
   - BVH構築、円盤2方向のtrace
   - 2つの遮蔽物のvisibility
   - BRDFのforward/backward
   - linear出力
   - checkpointの保存→復元
   柱の影を#3193の解析値と照合する。
2. B00の撮影4枚＋任意カメラ4つで短く試す。
3. 初期学習・64方向visibility・分解は、それぞれ15分以内のjobで秒[local path]、外挿する。
   - 分解のVRAMは16 GBを超える可能性が設計で指摘されている。先に、同じ式を保つchunk化とCPU保管を試す。
   - それでも13 GiBを超えるなら、方向数・密度・精度は変えずに止まり、数値を返す。

## base
自分のbranchをpushし、**base=`codex/parent-2710-issue-2710-sun` のdraft PR** を作る（`Refs #2710, #3193`）。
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
