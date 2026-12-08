# #2710 r3dg担当 ターン4: geometryを30,000更新までまとめて投入し、直射をv2基準で判定する。材質学習はA100で計算を変えずに行う

前ターンの結果（#3231 HEAD `a02cc4c1637c834392a5dd8b44a7457ef1b5a839`、fork `482692609ab88843c725cdf2f5465ae249884be7`、3,000更新で1,048,354 Gaussian・ピーク4.23 GiB、S2累計0.2721 GPU時間）を受け入れます。公式実写レシピ（`script/run_tnt.sh` の `densify_grad_normal_threshold 1e-8`・`lambda_depth_var 2e-2`）への修正は親も原典で確認しました。

## 親の判断
- 6,000更新までの単独計測は挟まない。geometry 3,000→30,000更新を再開可能な段に分け、前回と同じ依存構成でまとめて投入する。各段でGaussian数とピークGPU総使用量を記録する。プロセスのメモリ上限は維持するので、超えればOOMで止まり、直前のcheckpointが残る。そうなったら外挿をやり直して数値を返す。
- 材質学習（予測13.2〜24.1 GiB）と描画（11.0〜19.8 GiB）は手元の13 GiBに収まらない見込みなので、**meiji-iaのA100 80GBで計算を変えずに実行してよい**（W2のSDSと同じ扱い。分割なし・量子化なし・精度と更新内容は同じ）。手元のGPUを他の親と長時間共有しない目的もある。geometryと64方向bakeは手元のqueueで行う。
- 直射は下記の**判定基準v2**で判定する。旧基準（中央値0.9）は廃止した。

## やること
1. geometry 3,000→30,000更新の段をまとめて投入し、続けて直射判定に必要なvisibility bake（8光条件）までを同じ依存で投入する。最後のjobをqueue waitで待つ。
2. 待つ間（CPU）に、[tennis-meiji-ia skill](.agents/skills/tennis-meiji-ia/SKILL.md) に従ってmeiji-iaにR3DG fork・依存を用意する（sm_80向けにビルドし、手元との版の差を記録）。LSFの排他ジョブで、fixtureの材質学習を数更新だけ通してよい。
3. 再開したら、v2基準で直射を判定する。合格なら材質学習（A100）→ 描画環境の確定 → 32視点の正式QA → 1,024枚生成へ進む。QA不合格なら生成を投入しない。v2基準で不合格なら、偽の遮蔽の内訳（自己遮蔽・浮遊成分・人物の残像など）を返して止まる。光線の始点オフセットなどを自分で変えない。
4. 各段のSHA・所要時間・ピークメモリ・GPU消費（手元とA100は分けて）を記録し、#3231へpushする。
## 直射の判定基準 v2（親が2026-12-04に改定。S1・S2共通）

S1の診断（#3193）で、方位0°・高度45°の遮蔽成分は撮影画像に写る**+X側の樹冠**（高さ5 m以上、全成分が撮影視点で描画寄与あり）と判明した。実在の樹木はその太陽方向で実際にコートへ影を落とすので、「高度45°以上でコート面の可視率中央値0.9以上」という旧基準（開けたコートを前提にした親の目安）は廃止し、次の基準に置き換える。一方、高度75°の条件でも床面の可視率p10が0で、可視率0.9未満の床点が約17%ある。コート上には実在の遮蔽物がネット・支柱しかないので、これは床の自己遮蔽（shadow acne）か低い浮遊成分で、生成画像に斑点状の偽の影として出る。

- 床ROIは従来どおり（alignment床面、外周1 mとネットの想定影帯を除く）。8光条件（方位0/90/180/270°×高度45/75°）で測る。
- 可視率0.5未満の床点ごとに、遮った成分（S1は累積opacityが0.5に達したGaussian、S2は光線が最初に当たった成分）を特定し、次に分類する。
  - **実在の遮蔽物**: (a) 高さ5 m以上の成分（樹冠など）、(b) コートの外形（シングルス・ダブルスを含むプレー面の外縁）から水平0.5 mより外にある成分（フェンス・防風幕など）、(c) ネット・支柱の公称位置から水平0.3 m以内の成分。
  - **偽の遮蔽**: コートの外形から0.5 m以内の範囲にあり、高さ5 m未満で、(c)に当たらない成分（床の自己遮蔽、コート上の浮遊成分、撮影中の人物の残像など）。
- **合格条件**: 8条件すべてで、偽の遮蔽による床点が床ROIの5%以下。加えて支柱影の向きと長さが従来どおり合うこと。実在の遮蔽物による影の面積は条件ごとに記録するだけで、しきい値は置かない。
- 実在の遮蔽物の判定にも撮影視点での描画寄与（最大寄与）を併記する。
- caster範囲（共通天候箱）は変えない。樹冠は箱の上端9.5 mと+X側面10.14 mで切れるが、既知の制約として記録する。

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
