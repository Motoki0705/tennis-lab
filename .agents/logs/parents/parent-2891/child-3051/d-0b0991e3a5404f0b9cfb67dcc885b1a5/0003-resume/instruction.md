# PR #3070 正式レビュー round 1 の major 4件の修正

正式レビュー（Sol）が major 4件を返した。親は4件とも採用する。3件目は、親が対応方針を決めた。

1. **CIが実際に依存する変更を取りこぼす**
   - 次の単独パスで、#2851 の `test_documented_preflight_exits_zero_when_assets_are_ready` が選ばれない。
     - `src/tasks/player_association/appearance/encoders.py`
     - preflightが `encoder_weights` を呼び、CIの `scene-cli` レーンは `src/**` を対象にしている。
   - `.agents/ops/shared_memory/ci_scope.py` だけの変更で、`test_shared_memory_ci_scope_checks_exact_filenames_and_the_event_diff` が選ばれない。
   - `prepush.py:68` で独自に依存範囲を狭めない。登録済みの依存定義（CIのレーンと同じ正本）を再利用する。
   - 両方の単独パスを回帰テストに加える。
2. **Gitの設定でsubmoduleの更新が消える**
   - `diff.ignoreSubmodules=all` があると、gitlinkだけの変更が空の差分になり、規約テストなしで成功する。
   - 差分の取得には `--ignore-submodules=none` を明示する。
   - gitlinkだけのcommitが、Gitの設定にかかわらず選ばれることをテストする（実在の例は NHT更新 `dec71ccf1`）。
3. **導入前のbranchで、新しい共通指示が実行できない**（方針は親が決定）
   - 共通指示は起動側の世代から読まれるが、作業worktreeは導入前のbranchのことがある（例: 実装中の #3044・#3050）。
   - 新しい配布・起動経路は作らない。共通指示を次のように書く。
     - worktreeに `scripts/ci_metrics/prepush.py` がない場合は、最新の origin/main を取り込んでから実行する。
     - 取り込めない理由がある場合は、「未導入のため未実行」と理由を結果に明示する。
   - 静かに省略しないこと、導入前のbranchでの文言が上の手順になっていることを、文書の規約テストか単体テストで確かめる。
4. **pytestが共有のCPU・メモリ枠を迂回する**
   - `prepush.py:227` のpytestを、#3060 で入った共有枠（`pytest_locked.sh` または local_jobs の既存経路）を通して起動する。
   - 代表的なソース変更（例: `src/utils` の1ファイル、`.agents/ops` の1ファイル）で、一式の所要を実測してPRに書く。
   - 1分を超える場合のローカルjobへの受け渡し（`kind: "local"` の宣言）を、共通指示に反映する。worker_prompt.md の既存の「長時間のローカル検証」の記述と重複させない。

## 返すもの
同じPR #3070 にpushする。完全なHEAD、各指摘の修正と検証の結果（修正前の再現を含む）を報告する。PR CIの完了前に `done` を返す。
