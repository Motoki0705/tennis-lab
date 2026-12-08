# #2710 w2担当 ターン4: 条件を変えないメモリ対策で本番形状SDSを測り、床の精度とW2の総費用を出す

前ターンの報告（公開HEAD `0842c95d8776cb37704e9c3a8a7d1867b9165029`、累計0.42457 GPU時間）を受け取りました。自動再開の上限（10回）に達しているので、親が手動で再開します。

## 親の判断
- 本番形状（9 frame・720×480）のOOMに対して、**モデル・精度・解像度・frame数・更新内容を変えないメモリ対策**だけをこのターンで試す。具体的には、VAE encoderのgradient checkpointing、時間方向・空間方向の分割encode（overlapあり）、使っていないモジュールのCPU退避など。量子化・解像度・frame数・SDSの省略や簡略化はしない（人間の判断事項）。
- 分割encodeなど数値が変わりうる対策は、分割なしでも収まる小型形状で、分割あり・なしの差（latentの相対誤差、SDS勾配のcosine）を測って同等性を示す。同等と言えない場合はその対策を採らず、数値を返す。
- 共有メッシュの採否は保留する。床で、メッシュがNHT参照より約0.21 m手前（中央値）、p95 0.87 m、視点別命中率22〜87%なので、どちらが正しいかを確かめる。

## 1. 本番形状SDS（GPU）
- 上の対策で雨・霧それぞれ9 frame・720×480を3更新以上通し、GPU総使用量（13 GiB以内）、warm秒/更新、ホストRSSを出す。13 GiBに収まらなければ、各対策での要求量を表にして止まる。
- 投入前に入力・引数をCPUで検証する。このjob群は30分以内なので、**ターン内で完了を待ってから**集計して返す（待ち状態で返さない）。

## 2. 床の精度（CPUのみ）
- 32視点の床画素で、TSDFメッシュの深度とNHT参照の深度を、alignmentのコート平面（court-000のz=0）と比べる（符号付き誤差のp50・p95、命中率）。どちらが平面に近いかを示す。
- 床だけ解析的なコート平面に置き換え、TSDFメッシュは床より上の構造物に使う案について、W2のMPM衝突とW1の霧の深度への影響を数行で書く。実装はしない。

## 3. W2の総費用
- 前ターンの静的部分の残り（p50 2.126 GPU時間）に、本番SDS（論文・公式設定の更新数×実測の秒/更新）、capture cache、rollout、1,024枚の描画を足し、W2全体の残りをp10/p50/p90で出す。根拠の式と数値を `cost-evidence.json` に記録する。

## GPUと返すもの
- このターン合計30分以内、1 job 15分以内、GPU 13 GiB以内。ホストメモリはCogVideoX読込jobのみMemoryMax=18G、他は8 GiB以下・MemoryMax=10G。本番準備・天候QA・1,024枚生成は投入しない。
- 対策別のVRAMと秒/更新の表、同等性の数値、床の比較表、W2総費用の表、GPU消費累計を返す。#3233へpushしPR本文に追記する。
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
