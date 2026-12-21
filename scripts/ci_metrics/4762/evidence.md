# #4762 の試験移動と実測

[PR #4831](https://github.com/Motoki0705/tennis-lab/pull/4831) の判断記録。時間は秒。CI の実行対象を決める入力には使わない。

## 旧ケースを探す

- [Unit と Integration の対応表](unit-integration.tsv) は `f94338aaa` 起点の116件。107件を Integration に移し、公開可否などの局所判断9件を Unit に戻した。旧 CI は [run 50477907081](https://github.com/Motoki0705/tennis-lab/actions/runs/50477907081) の各段階の合計で、失敗や skip の時間も含む。統合版 `0f9df3873` は移動先の JUnit と全件一致した。実プロセスでの再開、同時公開、障害後のストア復元は対応する Integration で確認する。
- [Unit と E2E の対応表](unit-e2e.tsv) は `0f9df3873` からレビュー1回目の修正版（R1）への132件。実 Git の履歴・作業ツリー・差分、公開 CLI の終了と保存、キュー制御などを移動先で実行し、全 node を JUnit と照合した。改行を含むパスの分割、入力の妥当性、公開条件、引数の変換は Unit で確認する。`test_missing_budget_has_no_training_default` は引数なしの生成拒否を Unit に残し、外部プロセスでの拒否と出力なしを E2E へ分けた。旧秒と R1 秒は同一マシン上の別実行で、同時負荷と fixture の初期化順は異なる。
- Web は node ID を維持した。`src/tennis_web/tests/test_ci_scope.py` の全17件は Git の履歴に対する E2E、`test_court_ends.py::test_app_startup_rejects_a_registered_c16_digest_mismatch` は FastAPI 起動時の登録を確かめる Integration。C16 自体の照合は同ファイルの `test_load_c16_documents_rejects_changed_bytes` で検出する。
- パスによる CI の延期、旧ジョブの分割・集約、専用サービスの起動を前提とする試験は該当機能とともに廃止した。現在の発火条件、収集失敗と skip の拒否、集約は [workflow 試験](../../../tests/e2e/development/test_ci_test_lanes.py) が、ローカルの差分選択は [Unit](../../../tests/unit/scripts/ci_metrics/test_prepush.py) と [Git E2E](../../../tests/e2e/development/test_prepush_git.py) が検査する。

### 正式レビュー2回目（R2）

[旧 node・契約・新 node・所要秒の対応表](unit-r2.tsv) は `9cd35fd2c` で CPU Unit だった279件。関数名とパラメーターは維持し、移動後の全件をローカル CPU で実行した。変更前は `0f9df3873` で計359.204秒、移動後は `81eeb5040` の作業中に計289.793秒。いずれも pytest 2 worker の JUnit で、別実行の各ケースの所要時間を合計した。並列実行の経過時間や移動による短縮量の推定には使わない。通常の CI にこの表を使わない。

- E2E 140件。シェルの終了・再実行、実 Git の履歴・版固定、HTTP 経由の画像・記録・ストアの読み書きなど。試合統計は実ループバック通信と代替 DB、選手検出の閲覧は生成・移行した小さなストアと ASGI クライアント、動画チャットは実際の API と記録処理に対して推論先をメモリ上で代替する。
- Integration 139件。別プロセスの起動・終了・再開、プロセス間の照合、ストア移行と選別、新規インタープリターでの設定・拡張・Hub の接続など。注釈ワーカーは合成コマンドを使い、監督・停止・成果の受け取りを実行する。
- Unit では DINO の選択とキャッシュ不一致、RT-DETRv4 の測定条件、注釈の受付と保存済み結果の同一性、選手ストアの欠測と読み取り専用ルートを検証する。BLCS・PLCS の観測値の検査はサービスを直接呼ぶ。PLCS プレビューの合成入力2件は常時実行し、実シーンを読む2件だけを `local_data` とする。

### 正式レビュー3回目（R3）

[全候補の旧 node・観測・判断・新 node・秒数](unit-r3.tsv) を記録した。`81eeb5040` の深さ1の checkout で、CPU Unit の選択式・監査・skip 拒否を有効にして2 worker で計測した。12,243件が832.29秒で成功し、全 node の開始・終了が各1件ずつ対応した。変更後の秒数は同じ CPU の対象別再実行で、どちらも JUnit のケース時間。共有 fixture の初期化が最初の利用ケースに乗るため、時間差をそのまま移動の効果とは見なさない。

| 旧 Unit での検出方法 | 対象 | E2E | Integration | Unit に維持 |
|---|---:|---:|---:|---:|
| プロセス起動、socket 接続・待ち受け、Trainer | 138 | 67 | 48 | 23 |
| 引数解析のみを検出 | 212 | 101 | 0 | 111 |
| 同じ関数の別パラメーター、公開入口のコード確認で追加 | 5 | 2 | 3 | 0 |
| 合計 | 355 | 170 | 51 | 134 |

- 一時計測では各 worker の setup から teardown まで Python の監査イベントと socket.listen、multiprocessing の spawn、Lightning Trainer の fit・validate・test、引数解析を記録した。プロセス起動経路は131件、socket は3件、Trainer は6件。DataLoader の2件はプロセスと socket の両方に現れた。共有 fixture の処理は初回実行先に記録される。子プロセス内部やネイティブ実装の全システムコールを追う計測ではない。
- 23件では、Git から得る版・checkout の位置をテスト入力で固定するか、入力の JPEG 生成に同じ符号化処理を直列で使う。実 Git、並列生成、ストア移行は移動先で確認する。引数解析だけの111件は、誤入力の拒否・代替処理への引数渡し・小さなデータの照合で、変更前も最大1.70秒だった。
- 実 Trainer の6件は Integration で起動する。Unit では sanity check と本検証の違い、進捗通知の抑制と最終更新、配信重みの内容固定、HTTP 待ち受け前の入力変更拒否、CUDA ビルド設定の欠落拒否を6件で検査する。
- 常設検査は [Unit の実行範囲](../../../tests/README.md#ci-とローカル実行) を参照。例外リストは設けない。引数解析の一律禁止は残した111件も拒否するため採用しない。同一プロセスの CLI の保存・検証や ASGI の境界はレビューでも確認する。
- 5秒を超えたギャラリー生成と最終シーン出力は、永続化した全コンポーネントと画像の照合、別プロセスでの最終成果物の公開が契約に含まれる。設定カタログの初回 import は両順序で新規プロセスが必要で、旧版で最大91.04秒のため期限を180秒とした。

### 正式レビュー4回目（R4）

`47ef662da` の PR CI [50583406894](https://github.com/Motoki0705/tennis-lab/actions/runs/50583406894) は12,037件成功（pytest 522秒）。R3 のローカル保存記録は変更途中の12,028件の収集と関連 Unit 1,771件の実行で、最後の Git ルート置換追加前に収集した。以下はローカルで同じ選択条件を使い、Unit・Web のファイル、テスト関数、クラス、パラメーター、fixture を照合した結果。PR のマージ結果とは区別する。

[移動前後の node と主な契約](unit-r4.tsv) は旧12,028件を起点とする。921ファイルの6,522関数について、テスト本体、収集時の fixture、共通ヘルパーの呼び出しを静的に調べた。同名の関数はファイル・クラスを含めて識別した。1件が複数の境界を通る場合は主要な目的に1回だけ計上した。条件分岐や動的 import の全経路を実行した記録ではない。

| 移動先と主な契約 | 件数 | CPU Unit で検出する局所的な誤りの例 |
|---|---:|---|
| Integration でのモデル構築と評価 | 41 | PLCS の padding 越しの勾配・欠測をまたぐ PVA loss、姿勢変換の誤り |
| Integration での重みの保存と別モデルへの復元 | 119 | Ball の非 strict 読み込み、PLCS の角度変換、入力の正規化情報の不一致 |
| Integration での更新、optimizer・scheduler・乱数の再開 | 14 | Event VLM の学習設定変更と不完全な manifest、乱数ストリームの欠落、初期化と再開の併用 |
| Integration での推論、ワーカーと閲覧サービス | 134 | Refiner の予測と入力・重み・評価条件の不一致、欠測切替によるノイズ設定の変化、Ball の不正な閾値と窓 |
| Integration での成果物の公開・再読込と複数モジュールの接続 | 896 | 提案を不在の正解に転用する操作、未解決の球への座標付与、選手の教師方針の欠落、学習用 clip と holdout の混入、チェックサムの重複と範囲外パス、DINO の不正な時間間隔 |
| E2E での HTTP（ASGI を含む） | 25 | 検出ワーカーの引数渡し、閲覧の拡張モジュール・予約名、カメラ指定の拒否 |
| E2E での CLI・パイプライン公開入口 | 16 | 動画の絶対パス・不正なクリップ、データルートの上書き拒否 |

R2 で保留した ASGI 25件と状態遷移4件を含む。Refiner の3モデルを用いる16件、SFT の次回更新一致、PLCS の実 checkpoint と scene からの推論、公開 annotation の再読込を移した。再開後の数値一致、実際の保存・復旧、サービス間の互換性は、該当する Integration・E2E を実行した時に検出する。独自形式の復元やコピー後の Tensor の追跡は [Unit の実行時検査](../../../tests/README.md#ci-とローカル実行) の対象外。全ての `load_state_dict` を拒否すると、保存を伴わず同じ重みで実装間の勾配を比較する試験も止まるためである。

| ローカルの版 | 条件と結果 |
|---|---|
| `e6be87f3a` | 深さ1の checkout、外部ネットワーク・共有入力・GPU なし。CI の選択・監査・skip 拒否を有効にして2 worker で1回実行。10,884件中10,883件成功、失敗1件、収集エラー・skip 0件、503.51秒。新設した Refiner の欠測切替試験の入力が P95 混合分布の有効範囲外だった。 |
| `b3b16681b` | 共通 fixture から公開済みのシーンなどを使う82件を追加移動。台帳のパスと重複、DINO のフレーム間隔に対する Unit を8件追加。 |
| `cc503ca37` | Refiner の入力を修正。この時点の収集は10,810件（旧12,028件から1,238件を移動し20件追加）。変更した17ファイルの Unit 193件成功、17.52秒。残る10,617件は全件実行時の成功 node と照合。 |
| `e10a9f18d` | main の画像端検査を引き継げるよう、プレビューとシャードの再読込をファイル単位で移し、関連の接続を含めて7件移動。検証前の読み取りを防ぐ Unit 2件を追加。関連 Unit 144件、Integration 28件成功。この時点の収集は10,805件（12,028 − 1,245 ＋ 22）。全 node の成功を照合し、全件の一括再実行はしていない。 |
| `fe2623519` | main の端画素検査と同じパスで検査式を共有する。保存済みデータに対する検査は Integration からだけ呼び、Unit はメモリ上のクリップ境界を検証。最終収集は10,806件（旧12,028件から1,245件を移動し、23件追加）。 |
| 移動先 | Integration 1,204件、E2E 41件。移動813関数のうち812関数は構文木が一致。残るプレビューの1関数も切り出した検査式を呼び出し位置に戻すと一致し、パラメーターも保持。初回の共通ヘルパーと fixture の配置不備を修正し、再実行を含む JUnit で1,245件の成功を確認した。表の各秒数は並列実行での個別ケースの計測値。 |

### 正式レビュー5回目（R5）

[ファイル別の判定](unit-r5-audit.tsv) は `f2e5e51e6` の選択記録と変更後の通常の pytest での収集を照合したもの。判定は [層と配置](../../../tests/README.md#層と配置) に従う。全ファイルでテスト関数・クラス、呼び出す関数、利用する fixture と共通ヘルパーを調べた。表の「残す契約の例」はテスト名から `test_` を除いたもの。選択外は対象のファイル名パターンに一致しても、CPU Unit の対象がないファイル。現 Unit は旧 Unit から移動を引いて新規分を加えた件数。

[移動先と時間](unit-r5.tsv) の549件はすべて移動後の JUnit 成功と一致し、315関数の本体は構文木が一致した。主な契約で一度ずつ数えた。動画を扱う復旧試験は復旧側に計上する場合がある。

| 主な確認対象 | 移動件数 | Unit での代表的な確認 |
|---|---:|---|
| 媒体の生成・符号化・復号・読込 | 255 | 15秒の窓とプレー時間の厳密な過半数、映像の不正な形状と型 |
| 保存物の別工程での参照 | 133 | 入力の形式、欠測と教師の分離、学習と検証の source・clip 重複 |
| 台帳・再開・引き継ぎ・復旧 | 102 | 処理中のカメラを残した終了の拒否、証拠の欠落・重複、不完全な末尾と途中破損の区別、世代パスの拒否 |
| 保存済み評価の比較 | 40 | 不均一な重みでも有効な2フレームの誤差が2 m と8 m なら平均は5 m。教師がない球の誤差は未定義 |
| 設定保存と再読込 | 13 | 出力ルートと実行名の衝突、不正なパス要素 |
| 公開入口 | 6 | 窓の境界、引数の拒否、代替した呼出先への引数渡し |

静的確認を補うため、映像・注釈・保存・評価関連の220ファイル、2,562件を変更前に2 worker で実行した。一時プラグインで Python のファイル操作と PyAV の呼出しを記録した。動画 encode / decode が発生した254件はすべて移動した。音声専用処理やコンテナのメタデータだけの読込はこの件数に含まない。独自のコーデック・子処理内の I/O や、ファイルを作った段階と利用した段階の意味上の違いは、実行時検査だけでは判定できない。

| 比較 | 移動前の JUnit 秒 | 移動後の JUnit 秒 |
|---|---:|---:|
| [R4 の1,245件](unit-r4.tsv) | 635.570 | 1,131.423 |
| [R5 の549件](unit-r5.tsv) | 364.270 | 391.133 |

R4 の移動直前の `47ef662da` には全件の個別時間がないため、同じ node ID の `81eeb5040` の計測を併記した。R5 の旧秒は今回の事前計測523件と前回の CPU Unit の記録26件。並列実行時の各テストの setup・call・teardown の合計で、経過時間ではない。同時負荷、実行順序、fixture の初期化、計測用フックが異なるので、増減を移動による性能変化として解釈しない。

#### R4・R5 の故障注入

テストと共通ヘルパーの移動が検出力を落としていないかを、一時プラグインで確認した。R4 は `47ef662da`、R5 は `f2e5e51e6` の旧テストを取り出し、同じ実装・CPU・直列実行で比較した。下表の故障で移動前後の各4件がすべて想定の値の不一致を検出し、解除後は各4件が成功した。秒数はこの比較の正常時の JUnit 秒。全件への個別注入はしていない。

| 元の版とテスト名 | 注入と検出した差 | 前 | 後 |
|---|---|---:|---:|
| R4 `test_saved_and_real_cpu_inference_share_exact_inputs_and_all_frames` | 実推論に別入力の識別子を返し、保存予測との不一致を検出 | 0.725 | 0.722 |
| R4 `test_saved_process_rng_continues_next_draw_without_reseeding` | 復元直後に Torch を再シードし、次の乱数が一致しないことを検出 | 0.014 | 0.009 |
| R5 `test_explicit_file_selection_keeps_previous_generations_without_recopying_them` | 復元した latest.json の参照を旧世代へ戻し、checkpoint-new.pt と checkpoint.pt の差を検出 | 0.036 | 0.034 |
| R5 `test_domain_scores_use_existing_unweighted_metric_contract` | 選手位置誤差を700 m に置換し、期待値2 m との差を検出 | 0.153 | 0.061 |

### main（`a7c790a31`）の取り込み

main から入った CPU Unit のうち、外部4データセットの小さな動画を符号化して生成する23関数59件は、[実行時の検査](../unit_boundaries.py) の `VideoStream.encode` で失敗した。関数本体を変えずに Integration へ移した（distribution の1件は関数内の import を先頭へ移しただけ）。リリースの文字列・ファイル木・設定の解析と拒否を確かめる9関数は動画を作らないため、Unit に残した。

| main の Unit（`tests/unit/tasks/ball_detection/` 以下） | 移動先 | 件数 |
|---|---|---:|
| `generate_dataset/test_external_sources.py` の19関数 | `tests/integration/tasks/ball_detection/generate_dataset/test_external_sources.py` | 54 |
| `data/test_external_datasets.py` の全3関数 | `tests/integration/tasks/ball_detection/data/test_external_datasets.py` | 4 |
| `data/test_distribution.py::test_external_datasets_travel_by_whole_recordings` | `tests/integration/tasks/ball_detection/data/test_distribution.py` | 1 |

衝突した `tests/unit/tasks/ball_detection/data/datasets/test_dataset.py` では、main が追加した保存形式の整数・小数の検証2件を Unit に残した。Integration へ移した4カメラの選択試験には、main の `pseudo_labels` 引数を反映した。

### D:/E: の中断位置

[全6,255件の変換規則](storage.tsv) は旧関数ごとに、旧 node の角括弧内の先頭に追加する文字列を示す。ファイルは `tests/integration/agents_ops/test_storage_tier_{crash,recovery}_boundaries.py` のまま。たとえば `test_mirror_new_persistence_boundary[000-…]` は `test_persistence_boundary[mirror-new-000-…]` になる。全6,255件で変換後の ID を照合した。代表の識別子は操作または復旧経路と0始まりの中断位置を示し、`-` は網羅版のみ。旧版と同じ書き込み順の27件、代表中断14件、再中断5件に所有者競合2件を加えた48件を通常実行する。残る6,209位置固有の問題には [網羅版](../../../.agents/ops/storage_tier/README.ja.md) が必要。統合前に計6,257件の収集を確認した。網羅版の全件は `f8b03884b` で実行した（下記）。

## CI 外の試験の監査

[PR #4889](https://github.com/Motoki0705/tennis-lab/pull/4889) で、[監査の手順](../../../tests/README.md#ci-外の試験の監査)に沿って実行した記録。ローカル CPU、Python 3.11、CPU 版の torch、`-n 2`。時間は pytest の壁時計。

| 対象 | 版 | 収集 | 結果 | 秒 |
|---|---|---:|---|---:|
| CPU Unit（`--unit-ci`、`--workers 2`） | `2fc6c5785` | 9,984 | 全成功。skip・収集エラー・不完全な call は0件 | 548.9 |
| `tests/integration` と `tests/e2e`（`cuda`・`local_data`・`postgres`・`system_deps` を除く） | `2fc6c5785` | 6,665 | 6,602 成功、52 失敗、11 skip | 3,714 |
| 上の失敗52件の再実行 | `f8b03884b` | 52 | 51 成功、1 失敗 | 34.4 |
| Web の integration・e2e | `f8b03884b` | 18 | 全成功 | 12.1 |
| D:/E: の網羅版（`TL_STORAGE_BOUNDARIES=all`） | `f8b03884b` | 6,257 | 全成功 | 2,294 |

52件の失敗の内訳は次のとおり。各修正の原因コミットと故障注入は PR に記載した。#4768 に追従していなかった `test_detached_runtime_launches_remove_generation_fd` は監査の前に直したため、52件には含まない。

| 区別 | 件数 | 原因 |
|---|---:|---|
| 試験が古い | 12 | 試験の前提が、自動 CI の停止中に入った契約の変更に追従していなかった。該当するのは 09f414a71、2730804f4、98a792229、`src/tennis_web/tests` の testpaths 追加と 0bbf00ffe、72a536dc1 で残った旧パス |
| 環境への依存 | 39 | 38件は既定の `paths` のまま E: に退避済みの `data/` を解決していた。1件は Playwright の準備が監査コマンドになかった |

残る1件の `test_migrated_papers_rank_in_top_five[paper-2023-doremi]` は、読書ライブラリに論文を加えた 7d528a8de 以降、DoReMi が上位5件から外れ、7位になった。検索の順位付けを直した（[下記](#読書ライブラリ検索の順位)）。

skip した11件の理由は次のとおり。

| 件数 | 理由 |
|---:|---|
| 6 | CUDA が必要 |
| 2 | DINO の CPU 拡張が未準備 |
| 1 | onnxruntime がない |
| 1 | `NHT_SOURCE_WORKSPACE` の実データが必要 |
| 1 | Typst がない |

網羅版の worker 時間は次のとおり。

| 試験 | 件数 | 合計秒 | 1件あたり平均秒 |
|---|---:|---:|---:|
| `test_persistence_boundary` | 1,622 | 1,263 | 0.78 |
| `test_recovery_boundary` | 4,606 | 3,292 | 0.71 |
| その他 | 29 | 15 | — |

### 週1回の監査の試行

[週1回の監査](../../../.github/workflows/integration-e2e-audit.yml)は main にないうちは `workflow_dispatch` で起動できない（`gh workflow run` は HTTP 404）。
PR の版に push の発火条件だけを足した一時コミットを専用ブランチへ push して2回実行し、終了後にブランチを消した。
GitHub-hosted の `ubuntu-latest`（4 vCPU）、各ジョブ `-n 4`。分はジョブの開始から終了まで。

| ジョブ | [50710960453](https://github.com/Motoki0705/tennis-lab/actions/runs/50710960453)（`1d359f500`） | 分 | [50713175094](https://github.com/Motoki0705/tennis-lab/actions/runs/50713175094)（`afba3bb55`） | 分 |
|---|---|---:|---|---:|
| integration-tasks | 2,107 成功、8 skip | 9.3 | 2,107 成功、8 skip | 7.8 |
| integration-scene | 866 成功、2 失敗、2 skip | 14.3 | 866 成功、2 skip | 18.4 |
| remaining | 3,189 成功、3 失敗、13 skip | 12.4 | 3,202 成功、3 skip | 7.7 |
| web | 18 成功 | 1.0 | 18 成功 | 1.0 |
| storage-boundaries | 6,257 成功 | 8.5 | 6,257 成功 | 11.0 |

1回目の失敗5件と skip 10件は次のとおり直した。2回目はすべてのジョブが成功した。

| 件数 | 区別 | 原因と対処 |
|---:|---|---|
| 1 | 実装の不具合 | DoReMi の順位（[下記](#読書ライブラリ検索の順位)） |
| 2 | 環境への依存 | `test_match_pipeline` の2件は実際の ffmpeg を使う（08a6575dc1、bcab635e1）。ffmpeg のない runner で失敗し、ローカルではホストの ffmpeg で通っていた。`system_deps` を付けた |
| 2 | workflow の不具合 | 結果を checkout 内に書いたため、作業ツリーの不変を確かめる `test_ci_metrics.py` の2件が失敗した。結果を `RUNNER_TEMP` に移した |
| 10 skip | 環境の差 | Ubuntu 24.04 の runner は AppArmor で非特権の user namespace を止め、D:/E: の mount 試験が skip した。remaining のジョブだけで解除した |

2回目に残る skip は13件。CUDA が必要な6件、DINO の CPU 拡張が未準備の2件、実データの2件（`NHT_SOURCE_WORKSPACE` と試合の評価資産）、Codex CLI・onnxruntime・Typst がない各1件。

### 読書ライブラリ検索の順位

旧版は、検索語から作る日本語の1〜3文字の n-gram を、内容語と文法の2系列とも独立の語として足し、フィールドの長さを考慮しなかった。
4文字の「事前学習」は10個の語として加点される。メモ・関係が長い論文は、「能力を」「問題の」のような助詞をまたぐ断片にも偶然一致する。
7d528a8de で強化学習の論文4本と、`paper-2025-does-rl-incentivize-reasoning` に付くメモ・関係が加わり、この論文の索引語は1,941個（全論文の中央値は602個）になった。
DoReMi の質問では、この論文が「事前学習」「モデル」の重なった n-gram と断片で1位になった。DoReMi は、「混ぜる比率」の同義語（文書頻度3）で一致しても7位に下がった。

直した点は2つ。検索語の各文字を、それを含む一致のうち最も重いもの一つだけで数える。各フィールドの一致を BM25 の長さ正規化（k1=1.2、b=0.75）で弱める。
語彙・重み・同義語の表は変えていない。評価には固定質問15件のほか、検索器を見ずに別のワーカーが書いた保持質問45件（言い換え27件、技術用語18件）を使った。
コーパスは現在の126件、7d528a8de の直前の120件、現在の126件に `knowledge/nodes` の本文985件を偽の論文として加えた1,111件。
[全60件の順位](reading-search-ranks.tsv)は、変更前（`cf7b7ca53`）と変更後の実装による。

| 質問 | コーパス | 上位5件 | 1位 | MRR | 最も低い順位 |
|---|---:|---:|---:|---:|---:|
| 固定15件 | 126 | 14 → 15 | 8 → 12 | 0.721 → 0.883 | 7 → 4 |
| 固定15件 | 120 | 15 → 15 | 10 → 13 | 0.802 → 0.933 | 5 → 2 |
| 固定15件 | 1,111 | 11 → 13 | 4 → 12 | 0.479 → 0.832 | 135 → 25 |
| 保持45件 | 126 | 43 → 44 | 40 → 40 | 0.915 → 0.928 | 47 → 25 |
| 保持41件（4件は未登録） | 120 | 39 → 40 | 37 → 36 | 0.925 → 0.921 | 42 → 24 |
| 保持45件 | 1,111 | 35 → 43 | 32 → 40 | 0.753 → 0.920 | 643 → 262 |

現在の126件では、60件のうち9件の順位が上がり、3件が下がり、48件は変わらない。
下がった3件はいずれも上位5件に残る。`paper-2025-invisible-leash` は2位から4位になり、上は同じ強化学習の3本。
`paper-2024-rho-1` は1位から2位になり、上は `paper-2025-fineweb2`。`paper-2020-voxelpose` も1位から2位で、上は `paper-2018-integral-pose-regression`。
保持質問の `paper-2025-mllm-continual-learning-survey` は47位から25位に上がったが、上位5件には入らない。「後から学ばせると忘れる」と「継続学習・忘却」は、共通の語がほとんどないためである。

60件で、偽の論文の数を変えて3通りの抽出の平均をとった。

| 加えた偽の論文 | 0 | 125 | 250 | 500 | 985 |
|---|---:|---:|---:|---:|---:|
| MRR（変更前） | 0.866 | 0.755 | 0.735 | 0.722 | 0.684 |
| MRR（変更後） | 0.916 | 0.909 | 0.910 | 0.900 | 0.898 |
| 上位5件（変更前） | 57 | 52 | 50 | 49 | 46 |
| 上位5件（変更後） | 59 | 58 | 57.3 | 56 | 56 |

[Unit の順位の契約](../../../tests/unit/skills/test_knowledge_reading_search.py)は、変更前の実装では2件とも失敗する。
文字ごとの加点を n-gram の単純な和に戻すと、重なった n-gram の試験が失敗する。長さ正規化を外すと、長いフィールドの試験が失敗する。元に戻すと2件とも成功する。

## 故障注入

- [公開・復元・評価の変異と検出 node](unit-faults.tsv) は `95c2de30b` で追加・復帰した35件に対する16種類の変更。プロセス内で該当関数の式を一時置換し、17件が意図した契約の違いで失敗した。元に戻した35件は成功した。旧116件すべてへの同一変異の注入は行っていない。
- [ストレージの故障別結果](storage-faults.tsv) は `d511c0433` の比較用旧3件、代表5件、Unit 4件。restore は隔離元の復元、identity は実体の照合、successor は復元先の保護、audit は監査、archive は削除計画の保存、journal は破損末尾の退避をそれぞれ無効にした。True はその試験が故障を検出したことを表す。6種類とも代表と Unit の両方が検出し、解除後は12件すべて成功した。
- R1 の Web は `page.tsx` の URL に既定値を入れた一時コピーで、未設定時のビルドが終了値0になり `npm run test:missing-url` が失敗した。元のソースでは変数名を含む未設定エラーで build が終了値1となり、同じ試験が成功した。

- R2 の比較では `9cd35fd2c` の試験と現行の試験に同じ故障を与えた。DINO の `test_build_rejects_existing_binary_before_build` はスクリプトの一時コピーで既存バイナリ拒否の終了値を 1 から 0 に変えると両方が終了値で失敗した。PLCS の `test_preview_rejects_bad_camera_window_and_reference` は重複カメラの拒否理由を `invalid selection` に差し替えると両方が `distinct` の不一致で失敗した。故障を外して4件成功。ほかの移動対象には個別に故障を注入していない。移動した176関数は、停止期限を追加した3関数を除いて構文木が一致する。

- R3 では一時プラグインで HTTP の `X-Source-Frame` を3から4に、Colab 最終通知の phase を `fit_finished` から `training` に変更した。前者は `test_rgb_api_binds_source_frame_and_detects_changed_index` の旧・新、後者は `test_progress_tracks_actual_optimizer_steps` の旧・新と新しい Unit `test_fit_end_replaces_throttled_progress_with_final_optimizer_step` が、それぞれヘッダー・phase の不一致を検出した。復元後に5件成功。移動130関数のうち126関数は構文木が一致し、残り4関数はタイムアウトと終了確認の変更がある。その他の各関数への個別の故障注入は未実施。

## [試験予算](../../../tests/README.md#ケース数と実行時間)の超過

`0f9df3873` のローカル CPU、Python 3.11、2 worker、12,647件全成功の記録。R1 の移動前の観測である。[各段階の時間](times.tsv) は合計5秒超の44件と setup 1秒超の88件の和集合129件。壁時計は pytest 1,352.43秒で、worker の処理時間合計とは異なる。fixture の時間は setup に含まれる。

- 実 CLI と実 Git を要するものは上記 E2E へ移した。設定監査は未登録のファイルを含めた検出が必要で、全ソースを走査する。部分集合では依存の見落としを検証できない。幾何・物理は共通の視野、複数視点、時系列のイベントを判別できる入力範囲を維持した。注釈の再試行・保護は失敗前後の実際の状態を残すため、最終結果だけを固定した代替物には置き換えていない。
- 50件超は `test_every_role_rejects_legacy_root_prefixed_children` 84件と `test_every_role_rejects_role_named_child_prefixes` 63件（7 role × 旧形式12種または予約名9種）、`test_all_task_cli_output_contracts` 84件（42入口 × 既定と独立の2配置）。前者は role ごとの拒否漏れ、後者は各入口での root 取り違えを検出する。既存の独立した対象を保持した。

最大 setup が1秒を超えた fixture は次の10種類。回数は実際の初期化回数。function の可変入力は試験間の上書き・破損・復旧状態の混入を防ぐために分けた。特に `store_template` は4クリップのエンコードとストア構築を共有し、各試験には通常コピーを渡して変更を分離する。

| fixture | scope | 回数 | 合計秒 | 最大秒 | 分離・共有する対象 |
|---|---|---:|---:|---:|---|
| `tests.unit.tasks.base.annotation.test_screening.example` | function | 40 | 66.739 | 1.782 | 審査用入力と台帳 |
| `tests.unit.tasks.ball_detection.annotation.test_review_worker.session` | function | 30 | 27.207 | 1.133 | レビュー状態と出力 |
| `tests.unit.tasks.ball_detection.annotation.video.test_agent.session` | function | 20 | 20.443 | 1.163 | レビュー状態と出力 |
| `tests.unit.tasks.annotation.test_local_controller.session` | function | 20 | 20.352 | 1.055 | レビュー状態と出力 |
| `tests.unit.utils.video.test_jpeg_source.source` | function | 13 | 12.434 | 1.023 | JPEG 入力 |
| `tests.unit.tasks.player_detection.test_dataset_review.review` | function | 4 | 12.144 | 3.102 | 保存・更新するレビュー |
| `tests.unit.tasks.ball_refiner_3d.test_coordinate_review.review` | function | 18 | 11.719 | 1.642 | 保存・更新するレビュー |
| `tests.unit.synthetic_data_generation.dataset.court.review.test_scale_review.versions` | function | 3 | 7.405 | 3.068 | 試験用の版と保存先 |
| `tests.unit.tasks.player_detection.test_snapshots.store_template` | module | 1 | 3.320 | 3.320 | 読み取り専用の原型 |
| `tests.unit.tasks.slcs.conftest.synthetic_dataset` | session | 1 | 1.469 | 1.469 | 合成した共通入力 |
