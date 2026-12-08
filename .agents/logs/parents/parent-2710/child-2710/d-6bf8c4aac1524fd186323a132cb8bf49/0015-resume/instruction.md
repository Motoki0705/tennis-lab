# #2710 w2担当 ターン5: 分割encodeの同等性を、分割なしの再実行のばらつきと比べて判定する

前ターンの報告（HEAD `110c3fa41e8de2f83d286f51f7169f4fea231a88`、累計0.47382 GPU時間）を受け取りました。自動再開の上限に達しているので、親が手動で再開します。

## 親の判断
- 同等性の基準 cosine ≥0.999 は、分割なし同士の再実行が完全に一致する場合にだけ意味を持つ。VAE初段の配置変更（計算の内容は同じはず）でもcosine 0.9895〜0.9933だったので、分割なし同士でも同程度にずれている可能性がある。比べる相手を「分割なしの再実行」にして判定し直す。
- 床について: 共有proxyの床はalignmentの解析平面（court-000のz=0）にし、TSDFメッシュは床より上の構造物にだけ使う方針にする。ネットはメッシュで再現できないので、粒子・霧の遮蔽物として扱わない制約として記録する。実装は予算の判断の後にするので、このターンでは触らない。

## 1. ばらつきの測定（GPU、小型形状）
- 分割なしの小型SDSを、同じseed・同じノイズ・同じtimestepで3回以上繰り返し、回同士の勾配cosineと相対L2、latentの相対L2を出す。決定的なアルゴリズムを強制した場合に完全一致するかも1回確かめる。
- 前ターンの2つの対策を同じ条件で測り直し、判定する。基準は「対策ありと分割なしの差が、分割なし同士の差の最大値を超えない」（cosineと相対L2の両方）。

## 2. 合格した対策がある場合だけ本番形状を測る
- その対策で、9 frame・720×480の雨・霧を各3更新以上通し、GPU総使用量（13 GiB以内）、warm秒/更新、ホストRSSを出す。
- 論文・公式設定の更新数を使い、本番SDS、rollout、1,024枚の描画を含むW2全体の残りGPU時間をp10/p50/p90で出し、`cost-evidence.json` に式と数値を記録する。
- 合格する対策がない場合や13 GiBを超える場合は、数値を返して止まる。

## GPUと返すもの
- このターン合計25分以内、1 job 15分以内、GPU 13 GiB以内。ホストメモリはCogVideoX読込jobのみMemoryMax=18G。投入前に入力と引数をCPUで検証する。jobは**ターン内で完了を待ち**、集計してから返す。
- ばらつきと対策の比較表、合格した場合は本番形状のVRAMと秒/更新、W2総費用の表、GPU消費累計を返す。#3233へpushしPR本文に追記する。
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
