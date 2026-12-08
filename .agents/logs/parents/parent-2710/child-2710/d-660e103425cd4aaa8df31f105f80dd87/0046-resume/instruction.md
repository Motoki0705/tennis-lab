# #2710 sun担当 ターン18: 深度で判定しない床面マスク（A3）を32視点で採点し、A2の欠損の原因を切り分ける（CPU中心、生成しない）

前ターンの結果を受け入れます。プレー面内でA1が編集できたのは23.86%で、対象外の99.94%はGS-IRの深度が床面より手前（中央値0.479 m）でした。一方、同じプレー面でNHTの深度は94.82%が床面より奥（中央値0.613 m）でした。2つの表現が床面平面に対して逆向きにずれており、0.188 mの深度許容で「床を写す画素」を決める規則そのものが、この場面では機能していないと親は判断します。プレー面の上には、静的なB00の表現ではネット・支柱以外に床を隠す物がほぼありません。

## 親の判断
人間への選択肢を確定する前に、深度に頼らないマスクを試します。

**A3の規則**（これ以外の調整を入れない）:
- 輝度比はA2と同じ（凍結床面の受光点で、同じAO・影map・照明から計算する拡散の放射照度比。分母の下限、平滑化・上下限なしも同じ）。
- 編集対象は「プレー面と2 mエプロン」の投影床面から、公称ネット（高さ1.07 m、支柱位置まで）と支柱の3D形状を凍結カメラで投影した範囲を除いた画素。深度は使わない。外側の領域は編集しない。
- そのほかの扱い（sRGB、JPEG、対象外の画素をA0と一致させる、理由別の集計）はA2と同じ。

## やること
1. **A2の欠損27点の原因の切り分け**: 各欠損交点の周囲（QAの探索窓）で、(a) 編集・非編集のマスク境界が白線を横切るか、(b) 影mapの影の境界（直射可視率が0.5をまたぐ）が白線を横切るか、(c) どちらでもないか、を数える。A1の欠損4点も同じ分類をする。
2. **A3を保存済み32視点で採点する**（共通の `a0_court_stripes_v2`、しきい値は変えない）。A3の受光点・照度がA2の保存物で足りなければ、必要な分だけ短いGPU jobを投入してよい（1 jobあたり約60分以内）。
3. A1・A2・A3を1つの表にまとめる（欠損、変位p95、プレー面とエプロンの編集割合、輝度比のp5・p50・p95、欠損の原因の分類）。代表4視点にA3のマスクと合成画像を加えた図を作る。
4. A3用の1,024枚の生成定義を準備する（投入しない）。README・テスト・push・#3193の更新まで済ませ、最終メッセージの冒頭にA3の合否、プレー面の編集割合、A2の欠損の主な原因を書く。

## GPU予算の変更（人間の指示、2026-12-04）
人間がGPU時間の上限を撤廃しました（「GPUを使用してください。GPUは無制限に使用して構いません。」）。Issueの初期案（生成6・下流学習＋評価6 GPU時間）と各手法の暫定配分は、もう投入の制約にしない。消費GPU時間は引き続き記録し、主比較表に載せる。
- 手元GPUはtraining queue経由で他の親と共有する。1 jobは60分程度までの再開可能な段階に分け、GPU総使用量13 GiB以内、ホストRSSの上限（common-implの規則）を守る。
- 順に実行する段は、依存を投入前にCPUで検証したうえで**複数jobをまとめて投入**し、最後のjobを待つ形で返してよい（自動再開の上限に達しているため、待ちの回数を減らす）。
- 量子化・解像度・frame数・SDSの省略・手法の差し替えは、引き続き人間の判断事項。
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
- 進め方（2026-12-04更新）: 人間がGPU時間の上限を撤廃した。smokeと計測を済ませた方式は、本番の段（初期学習・baking・分解・MPM・SDSなど）、32視点QA、1,024枚の本番生成まで順に投入してよい。32視点QAは凍結した共通の幾何QA規則で合否を判定し、**不合格なら生成を投入せず**、数値を返して止まる。各ターンで指示された判定（直射の基準など）に落ちた場合も止まって返す。
- 生成の予算: Issueの初期案（4手法合計6 GPU時間）と親の暫定配分は撤廃した。消費GPU時間（queueの壁時間、meiji-iaを使う場合は別集計）は引き続き記録する。
- 記録する値: `torch.cuda.max_memory_allocated/reserved`、nvidia-smiのGPU総使用量、host RSS、GPU時間、queueの壁時間、出力bytes、Gaussian数。
- WSL2ではVRAMが溢れるとホストが固まる。GPU総使用量は13 GiB以内に収める。ホストRAM（全体39 GiB、他の親と共有）も1 jobあたりRSS 8 GiB以下に抑え、`systemd-run --user --scope -p MemoryMax=10G` などで上限をかけてから投入する。TSDF融合・mesh抽出・全視点の一括読込のようにCPUメモリを大きく使う段は、縮小設定で先にピークRSSを測る（2DGSのTSDF抽出 voxel 0.004 では29 GiBを超え、親がcancelした）。16 GBに収まらない、または条件変更（解像度・密度・反復・方向数・精度・量子化・クラウド・手法の変更）が必要になったら、自分で条件を変えない（W2のSDSをmeiji-iaのA100で計算を変えずに実行することだけは親が決めた）。測定値と選択肢を返して止まる。人間の判断事項。
- **GPUを止めない（人間の指示 2026-12-04「できるだけGPUは止まらないように使い続けてほしい。次の実験の準備はGPUが終わるまでには終わらせておいてほしい」）**: ターンの最初に、投入できる次のGPU jobを先に投入し、そのあとでCPU側の集計・図・文書・push・次段の準備を行う。依存のある段はまとめて投入する。判定で分岐する段も、判定jobの結果を後段jobの入口で照合して自動で止まる形にして先に積む。環境構築・入力転送・テスト・次段のrequest作成は、GPU jobが走っている間に終える。queueに自分のjobが無い状態でターンを終えるときは、その理由を最終メッセージに書く。
- queue workerはsystemdの最小のPATHでjobを実行する（2026-12-04にA0のfitとNHT描画が `nvidia-smi`・描画実行ファイルを見つけられず起動前に失敗）。jobのコマンドでは外部の実行ファイルを絶対パスで呼ぶか、job内でPATHを明示し、投入前に `env -i PATH=[local path]` の最小環境で解決できるかを確かめる。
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
