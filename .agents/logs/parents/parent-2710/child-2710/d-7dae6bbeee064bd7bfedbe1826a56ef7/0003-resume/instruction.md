# #2710 weather担当 ターン3: W1 WeatherEditを公式fork上で実装し、軽いGPU smokeで費用を測る

前ターンの成果（draft PR #3194、HEAD `a2514999895ec97c627ab231885cdca23dc6e326`）を受け取りました。人間がライセンスを承認したので、あなたの設計 `tmp/i2710-weather-design.md` のW1（WeatherEdit General_Scene）を実装します。**W2（Let it Snow!）は別の担当 `w2` が並行して進める**ので、このターンではW1だけを扱う。W2担当はあなたの設計書と #3194 の部品（`composite.py`、`frozen_views.py`、`qa_metrics.py`、`qa_anchors.py`、`shards.py`）を使う。既存APIは互換を保ったまま拡張する。

## 作るもの
- fork: `Jumponthemoon/WeatherEdit` → `Motoki0705/WeatherEdit`。上流 `bd7f10e11e58f5292a8d621b276b02c3fecd056c` から `tennis-lab-i2710` を作る。General_Sceneの粒子・描画器・同梱rasterizerの改変はfork内でcommitする。Driving_Scene・背景拡散編集・SIBRは使わない。
- 設計§4のadapterを実装する。
  - `weather_config.json` を厳格に読む。
  - B00のextentと原点を使う。公式の `+Y down` から court へ軸を変換する（位置・速度・異方Gaussianの回転）。
  - 有効範囲の切詰めと乱数規約を明示する。
  - 効果・強度・episode seedごとに絶対tickを固定し、視点の順序やshard・再試行に依存しない状態共有にする。
  - 任意Kの静止画で粒子のRGBA・透過率を出力する。
  - #3194の `composite.py` で、NHT背景（A0）と遮蔽proxyに合成する。
- tennis-lab側の接続コードとテストは、新しいrun dir `knowledge/runs/run-court-weather-sun-weatheredit/` に置く。

## QAの準備（W1単独で進めてよい範囲）
- 前ターンの残件を確認する。
  - sky・fence・postのROI候補maskを数視点で目視確認し、結果をREADMEに書く。
  - 基準点の無い3視点の扱いを決める。
  - 既に記録済みの「A0基準点とv3投影の既存オフセット（p50 3.6 px、最大7.7 px）」に対し、`search_px 8` で足りるかを確認する。
- 校正用16視点で、雨・霧の候補設定（粒子数・scale・opacityの少数の組）を描画し、`qa_metrics.py` の指標とtile overlap・ピークVRAMを測る。
- **弱/中の最終設定はまだ凍結しない。** W1とW2は同じROI・距離binで分布を重ねる必要があり、W2のSDS結果が出てから合わせて決める。候補の表を返す。

## GPU smoke（設計§9「承認後の短いGPU smoke」の順）
1. 小さい既知平面＋4視点で、数千の雨粒と縮小した霧を短時間描画し、座標と遮蔽を確認する。
2. 最大密度（霧70万粒）に近い1〜2視点で、rasterのピークを測る。
3. 1,024枚の本番描画（雨512・霧512）の時間とディスクを外挿する。

## base
このworktreeのbranch（`codex/parent-2710-issue-2710-weather`）にcommitを積んでpushし、既存のdraft PR #3194を更新する。PR本文にW1の節を追記する。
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
