# #2710 primary担当 ターン9: 最終validationのホストメモリを計算を変えずに下げ、実測ハッシュを記録する形でA0を最初から再実行する

前ターンの結果（A0は1,200更新とcheckpoint保存まで完了、最終validation中にjob scopeのanon+mappedが8.16 GiBに達し、自前のresource guardがfitを止めた。GPUピーク11.65 GiB、fit占有31分09秒、初期重みとdraw順の実測ハッシュは欠測）を受け入れます。

## 親の判断
- **A0は最初から再実行する。** 保存済みcheckpointからの独立valは回収しない。5条件の比較では、全条件が同じ経路（初期重み・draw順の実測ハッシュをrun中に記録し、同じ入口照合を通る）で作られていることを優先する。事後にCPUで再計算したハッシュは実測の代わりにしない。
- **資源の上限は変えない**（1 jobのホストメモリ8 GiB、GPU総使用量13 GiB）。上限を上げるのではなく、最終validationのピークを下げる。
- 保存済みの `update-00001200.ckpt` は消さずに残し、再実行後のcheckpointと重みのハッシュを比べて記録する（一致しなくても止めない。CUDA kernelの非決定性の有無の記録として使う）。

## やること
1. 最終validationでホストメモリが増える原因を、CPUと短いGPU計測で特定する。例: 学習用DataLoaderのworkerがvalidation中も残っている、validation用workerの追加起動、予測の全量保持、`file_mapped` に数えられるCUDAライブラリのmap。job scopeのanon・file_mapped・各プロセスのRSSを分けて記録する。
2. **計算と数値を変えない**修正だけを入れる。例: validationの前に学習用DataLoaderのiteratorとworkerを解放する、validation用のworker数を減らす（validationに乱数が無いことを確かめたうえで）、予測を逐次集計する。学習用DataLoaderのworker数・seed・augmentation・batch・更新数・評価の手順は変えない。数値が変わる可能性のある修正が必要なら、変えずに返す。
3. checkpoint保存時（と学習開始時）に、初期重みのハッシュとdraw順のハッシュを実測してrun記録に書く。他の4条件のスクリプトも同じ修正とハッシュ記録を使う形にする。
4. CPUテストを通したら、**A0のfitと、fitの成功を入口で照合するvalを依存付きでまとめてqueueへ投入する**（queueはS1・S2の本番jobで埋まっているので、順番に流れる）。job内では外部の実行ファイルを絶対パスで呼ぶ。
5. 投入後に#3188へpushし、PR本文に中断の経緯と修正を追記する。fitとvalの終了をqueue waitで待つ。実testは5条件がそろった時点で評価する。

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
- 統合担当（primary）のPR #3188（branch `codex/parent-2710-issue-2710-primary`）が凍結した視点・編集ID・割当: `./outputs/court_detection/campaign/weather-sun-ablation-v1/inputs/view-manifest.json`（SHA-256 `a253af5a…`、schema `court_weather_sun_view_manifest_v1`）。train 2,048、calibration 32（QA）、stress 32、fit_val 16。
- 下流の共通更新数は U=1,200 に確定済み（学習側の話で、このターンでは使わない）。
- primaryのファイル（`knowledge/runs/run-court-weather-sun-foundation/`、`src/`、`tests/`）と、他の担当のrun dirは変更しない。

### 返すもの（最終ターン）
- 自分のrun dirのREADMEに、公式commit、fork commit、改変の一覧（公開版との差分と理由）、環境、smokeの結果、段階別の費用表（秒[local path]、ピークVRAM、ディスク）、本番のjob分割案、未解決事項を書く。
- CPUテストは run dir内の `test_*.py` とし、各数秒以内とする。`.venv/bin/python -m pytest` で実行する。
- pre-commitを通してcommitし、pushする。下記のbaseに対してdraft PRを作る（本文は日本語、`Refs #2710`）。
- 最終メッセージには次を書く。draft PR番号、完全なHEAD、fork URLと固定commit、smokeの数値、消費済みGPU時間、残りの本番費用の見積もり（GPU時間の下限〜上限）、どの段階まで終えたか、人間の判断が要る事項。
