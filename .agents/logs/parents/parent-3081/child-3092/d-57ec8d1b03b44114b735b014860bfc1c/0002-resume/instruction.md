# PR #3166 正式レビュー（major 5件）への対応

正式レビュー（run parent-3081-a14c82cbdf9b405984ca8b013fedf1c8、HEAD b18e383eeefbd9a634dbc4daf76e58f7b392a52e）の指摘に対する親の判断。同じブランチ・同じPRで直す。

## 採用（4件）

1. **最終書き込み中の bkill が無視される**: 最終 status.json の送信中に SIGINT/TERM を受理し、送信が成功すると completed・終了値0になる。取消の受理と終端状態の確定の順序を一意にする（例: 終端状態を決める時点で取消フラグを確認し、決めた後に受理した取消は記録だけにする、など。どちらを採るかは理由とともに文書へ）。最終送信と信号が重なっても、ローカルと Drive の終端状態が一致することをテストで確かめる。
2. **Drive が10分の期限前に復旧しても失敗扱いにする**: 再試行の開始判定と試行の打ち切りを同じ期限に丸めているため、期限直前に復旧しても保存しない。「最初の失敗から10分間、保存できなかったら停止」を正しく実装し、仮想時計で、期限前の復旧で保存できる場合と、10分間保存できず停止する場合の両方を確かめる。
3. **入力取得後の GPU 使用の見逃し・待機上限後の開始**: GPU の判定を、入力の取得の後、CUDA の初期化とコマンド起動の直前に行う（入力取得前の判定を残すかは任せる）。再採取も含めて待機上限（`--gpu-wait`）の中に収め、上限を超えた採取で開始しない。両ケースを入口のテストに足す。
5. **実行 commit 側で変わった CUDA ビルド入力を拒否できない**: bootstrap 時の一覧にあるファイルだけを比べているため、`bootstrap.sh` の CUDA RPM の版・ハッシュや、新たに参照される入力の変更を検出できない。環境を決める入力を、実行 commit と bootstrap した commit の間で git のツリー[local path] の ID で比べる方式を推奨する（例: `uv.lock`、`pyproject.toml`、`.python-version`、`scripts/remote/` の bootstrap・env・build-constraints、`scripts/ci_metrics/system-deps.json` と `system_deps.py`、`src/tennis_scene/installation.py`、CUDA 拡張のソースのディレクトリ、DINO の gitlink）。一覧は1か所に定義し、bootstrap と submit の両方がそれを使う。旧一覧の外の入力が変わった場合も `bsub` の前に拒否するテストを足す。

## 対象外（1件、親の判断）

4. **学習の checkpoint 保存失敗が10分監視の対象から漏れる**: 採用しない。学習の checkpoint は共通の `ArtifactStore`（`src/utils/artifact_store`）が保存し、その README は「バックグラウンドの再試行や代替をしない」設計を定めている（Colab でも同じ）。ここに10分の再試行を足すのは共有モジュールの契約変更で、#3092 の範囲を超える。保存に失敗した時点でジョブは失敗で終わり、completed にはならないので、「サーバー内だけの成果を成功扱いしない」という要件は満たす。対応は文書だけ: `jobs.md`・`recovery.md` に、10分の再試行はラッパーが送る運用記録と `--outputs` で宣言した出力に適用されること、checkpoint の保存失敗は ArtifactStore の契約どおり即座にジョブの失敗（`command_failed`、stdout.log に `ArtifactStoreError`）になり、Drive の最新 checkpoint から再開すること、を書く。実運用で一時的な失敗が問題になるかは #3093 で観察する。

## 進め方

- 修正後、ローカルの検証（追加したテストを含む）・pre-commit・push 前の規約テストを通して push する。
- サーバーでは、変更が実機の挙動に関わる範囲で短い確認をする（例: 正常終了1件と bkill 1件）。GPU が他人に使われていたら割り込まない。試験 run と Drive の試験フォルダは片付ける。
- 指摘ごとに修正 commit・テスト・実機の結果を対応づけて報告し、`done` で返す（CI の完了は待たない）。
