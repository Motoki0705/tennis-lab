#3616 は親判断待ちです。現行 `main` の球補完ショットが光線ショットを直接読み込んでいます。この依存を解消する PR #3591 は、#3616 の受入条件で保持する `analytics/hitter_audit.py` も削除します。#3591 側で打者監査を保持するか、#3616 側で復元するかの判断をお願いします。 [PR #3591 の差分](https://github.com/Motoki0705/tennis-lab/pull/3591/files)

選手配置ショットと旧 `body_parameters`・`person_poses` v1 読込の削除は `codex/parent-3524-issue-3616-primary` の `7ae1a0e5326eb6ca21ec30062b2ee69421af81b4` にコミットしました。CPU テスト204件と pre-commit が通過しました。

光線ショットの削除は、#3591 の球補完削除部分を重ねたローカル差分で検証しました。CPU テスト210件と境界テスト2件が通過し、現行コード・文書の検索一致は廃止モジュールの規約登録に限られました。最終 HEAD の prepush・push・ready PR 作成が残っています。 [光線ショット削除パッチ]([local path])

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}