# PR #2851 CI失敗の修正（HEAD 27d6637482d43a95adbfda2588d600b39fd58e98）

新HEADのPR CI（run 46230953393）で、`CPU tests` の3 shardが失敗した。ゲートの自動修正ターンは、promptがCodexの入力上限を超えて起動できなかった（親が #2875 として起票済み。このPRでは扱わない）。代わりに親が失敗箇所を整理した。同じbranch・PRで修正してください。

## PRが原因の失敗（4件。親がローカルで4件とも再現済み）

1. `tests/e2e/development/test_architecture_boundaries.py::test_library_main_guards_are_absent`
   - `src/tennis_scene/installation_cli.py:178` の `if __name__ == "__main__":` が違反。ライブラリのmain guardは、`scripts/` 配下と `__main__.py` だけに許されている。
   - repoの既存の慣習に従って入口を置き直し、`.spin/bootstrap.sh` の起動先、テスト、文書を合わせること。
2. `tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities`
   - 発見されたargparse境界 `src.tennis_scene.installation_cli:main` が、明示inventoryにない。
   - 入口を移した後の境界を、inventoryに正しいauthorityで登録すること。旧 `src.utils.checkout_setup:main` の項目が残っていれば整理すること。
3. `tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit`
   - `runtime-path-literal`: `src/tennis_scene/installation.py:25` の `_DINO_SOURCES = Path("third_party/DINO/models/dino/ops/src")`。
   - `process-cwd`: `src/tennis_scene/installation_cli.py:124` の `Path.cwd()`。
   - `src/utils/configuration` のREADMEにある規約に従って直すこと（例: repo rootを明示引数として受け取る、パスは規約上の境界で解決する）。mainの `src/utils/checkout_setup.py` がこの監査を通っていた方法も参考にする。監査の除外・許可リストで黙らせる場合は、規約上の正当な理由があるときだけにし、理由をPRに書くこと。
4. `tests/e2e/tennis_scene/test_preflight_cli.py::test_documented_preflight_exits_zero_when_assets_are_ready`
   - `ValueError: No escaped character`。このテストは、`docs/installation/README*.md` から `-m src.tennis_scene.scripts.preflight` を含む1行を `shlex.split` する。導入手順でコマンドを `\` 継続の複数行に分けたため、壊れた。
   - 文書のコマンドを1行に戻すか、テストが継続行を結合して文書どおりの完全なコマンドを実行するようにする。どちらでもよい。3言語の文書で同じコマンドになるように保つこと。

## PRと無関係と判断した失敗（触らない）

- `tests/e2e/agents_ops/test_progression_cli.py::test_machine_notifications_do_not_claim_parent_verification`
  - PRは `.agents/` を変更していない。親が同じHEADでローカル実行すると通過した。次のCIでも失敗した場合だけ、最終報告に記載すること。

## 再発防止の確認

前回の「関連pytest」は、repo全体を対象にする境界・規約テストを含んでいなかった。push前に、少なくとも次を通すこと。

- `tests/e2e/development/test_architecture_boundaries.py`
- `tests/unit/utils/configuration/`
- `tests/e2e/tennis_scene/test_preflight_cli.py`
- 前回の関連pytest一式
- 移動したモジュール名（`installation_cli`・`checkout_setup`）を `git grep` して見つかるテスト

pre-commit（Ruff・mypy）と `bash -n .spin/bootstrap.sh` も通すこと。

## 実行証拠の更新

入口の配置と引数が変わるため、既存の新HEAD用workspace（`outputs/2711-verification/*-27d6637482d4`）のcloneを修正後のHEADへ進め、次を再実行する。新規cloneは作り直さなくてよい。

- dev-cpu: `bash .spin/bootstrap.sh`（profile省略の再実行。backendが維持されること）と `doctor --profile dev-cpu`
- dev-gpu: `doctor --profile dev-gpu` が終了0。空の `CUDA_VISIBLE_DEVICES` では非0
- scene: 構築済みcloneで `bash .spin/bootstrap.sh --profile scene …` を再実行する（追加コピー0件、CUDA拡張の再利用）。新しいシェルで `source .spin/scene.env` してからpreflightを実行し、`status=ok`・終了0を確認する。`doctor --profile scene` も確認する
- 実worktreeで、共有先を表示して停止すること

PR本文の「実行証拠」は、検証HEADを修正後のHEADに更新する。今回再実行した項目と、27d6637の結果をそのまま使う項目（その理由は、差分が当該経路に影響しないこと）を区別して書くこと。

容量の整理: 旧HEADのworkspace（`outputs/2711-verification/*-5b3a408f3be2`）は、`logs/` と `preparation.json` を残して、`repo/`・`.venv`・`cache/` などの大きなディレクトリを削除してよい（前回の許可をまだ実行していない）。

## 制約（前回と同じ）

- メインcheckoutの `.venv`・`ckpt`・`data`・`outputs` を変更しない。`ckpt/` はread-onlyの取込み元としてのみ使う。
- GPU推論を行わない。第三者資産を自動ダウンロードしない。
- 対象外の変更を混ぜない。`merge-continue` などの親の操作は行わない。

## 完了時

commit・pushし、PR番号・完全なHEAD・各失敗への対処・実行したテストと結果を報告すること。PR CIの完了前に `state: "done"` を返すこと。
