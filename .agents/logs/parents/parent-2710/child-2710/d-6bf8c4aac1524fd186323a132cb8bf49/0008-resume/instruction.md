# #2710 w2担当 ターン2: 共通の天候箱でTSDF meshを作り、SDSの更新を通して本番形状の費用を測る

前ターンの結果（Draft PR #3233、HEAD `818f0d5cfd72ade61909b2235edf7475addd9f69`、Let it Snow! fork `dc8a036b`、2DGS fork `00d16ae5`、累計GPU占有0.18316時間）を受け取りました。TSDFの再投入を止めて容量を試算したのは正しい対応でした。親の判断は次のとおりです。

## 親の判断: TSDFの範囲とvoxel幅
- 範囲は、W1（weather担当）が決めた**共通の天候箱**にする。court-000の座標で最小 `(-23.408, -18.711, 0.000) m`、最大 `(10.140, 18.721, 9.500) m`（weather担当の `knowledge/runs/run-court-weather-sun-weatheredit/adapter.py` の `scene_geometry()` が導く値。weather branch `codex/parent-2710-issue-2710-weather` の `bc8300979` 以降にある。同じ関数を読み込むか、同じ規則で計算して値の一致をテストする）。理由: 天候箱は凍結したtrain・calibration・stressのカメラ中心を含むので、カメラから箱の中の粒子への線分は箱の中に収まる。箱の外の形状は粒子を遮らない。設計§2-4の「場面全体で一つの領域」にも合う。床の下は0.5 mの余裕を付けてよい。
- 融合の前に、この箱の外のRGB-D標本をマスクする。深度上限は、429視点で箱の角までの最大camera Zを覆う値にする。
- voxel幅は、あなたの保守的な上限式（箱内の全blockが確保される仮定）で推定RSSが7 GiB以下なら0.004 scene units（5.73 cm）、超えるなら0.005（7.16 cm）にする。タイル分割はしない。
- jobには `systemd-run --user --scope -p MemoryMax=10G` などでホストメモリの上限をかける。上限で止まったら、設定を変えて再投入せずに数値を返す。
- 出力するもの: `fuse_post.ply`（NHTのworld単位）とSHA-256、使った範囲・voxel幅・深度上限・実測のピークRSS・block数。meshからカメラZへの変換（`court_weather_sun_proxy_v1`）はweather担当が作るので、受け渡し先のパスとSHAをREADMEに書く。
- meshのQA: 校正用32視点で、mesh由来の深度とNHTの深度（またはalignmentの床）を、コート面・ネット・支柱・フェンスのROIで比べる。ネットの網目はTSDFでは表せない見込みなので、ネットが不透明な板になるか欠けるかを記録する。判断は親がする。

## 2. SDSの更新を通し、本番形状を測る
- 直したVAE分割で、小型SDS（雨・霧）の数更新を通す。lossと勾配が有限であること、重みが更新されることを確認する。
- 効果ごとの文のT5埋め込みは固定なので、一度だけ計算してキャッシュし、SDSのjobではT5を読み込まない形にしてよい。その場合は、キャッシュした埋め込みが毎回計算した値と一致することを確かめる（同じ精度・同じrevision）。これは条件の変更ではない。
- 本番形状（9 frame・720×480、論文の設定）で数更新を測る。GPU総使用量13 GiB以内に収まるか、秒/更新、ピークのtorch確保量を記録する。収まらない場合は、量子化・解像度・frame数を自分で変えずに数値を返す（人間の判断事項）。
- 雨・霧のMPMを本番の粒子数で短く測る。
- 上の実測から、W2全体の残りGPU時間をp10/p50/p90で出す（静的3DGS/2DGSの30k、TSDF、MPM、SDS、rollout、1,024枚の描画）。S2のREADMEの「Measured cost and preparation decision」と同じ形にする。

## メモリと時間
- CogVideoXのモデルを読み込むjobに限り、ホストメモリ上限を `MemoryMax=18G` まで許す（前回のピークは16.4〜16.7 GiB）。それ以外のjobはRSS 8 GiB以下・MemoryMax=10Gとする。
- このターンのGPUは合計45分以内、1 jobは15分以内。本番の準備・32視点の天候QA・1,024枚生成は投入しない。

## 返すもの
- TSDF meshとそのSHA、範囲・voxel幅・ピークRSS、meshのQA。
- SDSの更新の確認と、本番形状のVRAM・秒/更新。
- W2の残りGPU時間の表。
- #3233へのpush（PR本文の追記）。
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
- WSL2ではVRAMが溢れるとホストが固まる。GPU総使用量は13 GiB以内に収める。ホストRAM（全体39 GiB、他の親と共有）も1 jobあたりRSS 8 GiB以下に抑え、`systemd-run --user --scope -p MemoryMax=10G` などで上限をかけてから投入する。TSDF融合・mesh抽出・全視点の一括読込のようにCPUメモリを大きく使う段は、縮小設定で先にピークRSSを測る（2DGSのTSDF抽出 voxel 0.004 では29 GiBを超え、親がcancelした）。16 GBに収まらない、または条件変更（解像度・密度・反復・方向数・精度・量子化・クラウド・手法の変更）が必要になったら、自分で条件を変えない。測定値と選択肢を返して止まる。人間の判断事項。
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
