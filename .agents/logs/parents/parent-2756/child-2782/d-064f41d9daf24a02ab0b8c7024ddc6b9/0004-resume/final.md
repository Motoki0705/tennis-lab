#2782 の実装を push し、[PR #2791](https://github.com/Motoki0705/tennis-lab/pull/2791) を ready で作成しました。

- Branch `codex/parent-2756-issue-2782-primary`
- HEAD `cd5c455e1d0a0384babcf533ef2e85b62f45674b`

`runtime`・`provenance`・`orchestration` を分離し、runner が宣言された終端ノードから `SceneResult` を公開するようにしました。Issue の記載は11件でした。基準コミットで参照されていた互換 manifest 全12件を移動し、wheel 内でもバイト一致を確認しました。キャッシュの再計算範囲は PR 本文に記載しています。

同じ変更内容で回帰テスト2,493件すべての通過を確認しました。注釈 E2E の再実行には一時 Python 3.11.17 環境を使い、worktree の `.venv` リンクは復元済みです。Ruff・mypy と、frozen V4 の69 clip・829ファイルの照合も通過しました。

CI は実行中です。 [CI 実行結果](https://github.com/Motoki0705/tennis-lab/actions/runs/46209765077)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}