# #4762 の試験移動と実測

[PR #4831](https://github.com/Motoki0705/tennis-lab/pull/4831) の判断記録。時間は秒。CI の実行対象を決める入力には使わない。

## 旧ケースを探す

- [Unit と Integration の対応表](unit-integration.tsv) は `f94338aaa` 起点の116件。107件を Integration に移し、公開可否などの局所判断9件を Unit に戻した。旧 CI は [run 50477907081](https://github.com/Motoki0705/tennis-lab/actions/runs/50477907081) の各段階の合計で、失敗や skip の時間も含む。統合版 `0f9df3873` は移動先の JUnit と全件一致した。実プロセスでの再開、同時公開、障害後のストア復元は対応する Integration で確認する。
- [Unit と E2E の対応表](unit-e2e.tsv) は `0f9df3873` からレビュー1回目の修正版（R1）への132件。実 Git の履歴・作業ツリー・差分、公開 CLI の終了と保存、キュー制御などを移動先で実行し、全 node を JUnit と照合した。改行を含むパスの分割、入力の妥当性、公開条件、引数の変換は Unit で確認する。`test_missing_budget_has_no_training_default` は引数なしの生成拒否を Unit に残し、外部プロセスでの拒否と出力なしを E2E へ分けた。旧秒と R1 秒は同一マシン上の別実行で、同時負荷と fixture の初期化順は異なる。
- Web は node ID を維持した。`src/tennis_web/tests/test_ci_scope.py` の全17件は Git の履歴に対する E2E、`test_court_ends.py::test_app_startup_rejects_a_registered_c16_digest_mismatch` は FastAPI 起動時の登録を確かめる Integration。C16 自体の照合は同ファイルの `test_load_c16_documents_rejects_changed_bytes` で検出する。
- パスによる CI の延期、旧ジョブの分割・集約、専用サービスの起動を前提とする試験は該当機能とともに廃止した。現在の発火条件、収集失敗と skip の拒否、集約は [workflow 試験](../../../tests/e2e/development/test_ci_test_lanes.py) が、ローカルの差分選択は [Unit](../../../tests/unit/scripts/ci_metrics/test_prepush.py) と [Git E2E](../../../tests/e2e/development/test_prepush_git.py) が検査する。

### 正式レビュー2回目（R2）

[旧 node・契約・新 node・所要秒の対応表](unit-r2.tsv) は `9cd35fd2c` で CPU Unit だった279件。関数名とパラメーターは維持し、移動後の全件をローカル CPU で実行した。秒は pytest 2 worker の JUnit に記録された各ケースの時間。通常の CI にこの表を使わない。

- E2E 140件。シェルの終了・再実行、実 Git の履歴・版固定、HTTP 経由の画像・記録・ストアの読み書きなど。試合統計は実ループバック通信と代替 DB、選手検出の閲覧は生成・移行した小さなストアと ASGI クライアント、動画チャットは実際の API と記録処理に対して推論先をメモリ上で代替する。
- Integration 139件。別プロセスの起動・終了・再開、プロセス間の照合、ストア移行と選別、新規インタープリターでの設定・拡張・Hub の接続など。注釈ワーカーは合成コマンドを使い、監督・停止・成果の受け取りを実行する。
- Unit では DINO の選択とキャッシュ不一致、RT-DETRv4 の測定条件、注釈の受付と保存済み結果の同一性、選手ストアの欠測と読み取り専用ルートを検証する。BLCS・PLCS の観測値の検査はサービスを直接呼ぶ。PLCS プレビューの合成入力2件は常時実行し、実シーンを読む2件だけを `local_data` とする。

### D:/E: の中断位置

[全6,255件の変換規則](storage.tsv) は旧関数ごとに、旧 node の角括弧内の先頭に追加する文字列を示す。ファイルは `tests/integration/agents_ops/test_storage_tier_{crash,recovery}_boundaries.py` のまま。たとえば `test_mirror_new_persistence_boundary[000-…]` は `test_persistence_boundary[mirror-new-000-…]` になる。全6,255件で変換後の ID を照合した。代表の識別子は操作または復旧経路と0始まりの中断位置を示し、`-` は網羅版のみ。旧版と同じ書き込み順の27件、代表中断14件、再中断5件に所有者競合2件を加えた48件を通常実行する。残る6,209位置固有の問題には [網羅版](../../../.agents/ops/storage_tier/README.ja.md) が必要。統合前に計6,257件の収集を確認した。網羅版の全件実行は未確認。

## 故障注入

- [公開・復元・評価の変異と検出 node](unit-faults.tsv) は `95c2de30b` で追加・復帰した35件に対する16種類の変更。プロセス内で該当関数の式を一時置換し、17件が意図した契約の違いで失敗した。元に戻した35件は成功した。旧116件すべてへの同一変異の注入は行っていない。
- [ストレージの故障別結果](storage-faults.tsv) は `d511c0433` の比較用旧3件、代表5件、Unit 4件。restore は隔離元の復元、identity は実体の照合、successor は復元先の保護、audit は監査、archive は削除計画の保存、journal は破損末尾の退避をそれぞれ無効にした。True はその試験が故障を検出したことを表す。6種類とも代表と Unit の両方が検出し、解除後は12件すべて成功した。
- R1 の Web は `page.tsx` の URL に既定値を入れた一時コピーで、未設定時のビルドが終了値0になり `npm run test:missing-url` が失敗した。元のソースでは変数名を含む未設定エラーで build が終了値1となり、同じ試験が成功した。

- R2 の比較では `9cd35fd2c` の試験と現行の試験に同じ故障を与えた。DINO の `test_build_rejects_existing_binary_before_build` はスクリプトの一時コピーで既存バイナリ拒否の終了値を 1 から 0 に変えると両方が終了値で失敗した。PLCS の `test_preview_rejects_bad_camera_window_and_reference` は重複カメラの拒否理由を `invalid selection` に差し替えると両方が `distinct` の不一致で失敗した。故障を外して4件成功。ほかの移動対象には個別に故障を注入していない。移動した176関数は、停止期限を追加した3関数を除いて構文木が一致する。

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
