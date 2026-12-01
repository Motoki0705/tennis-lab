正式レビューの major 4件を修正し、同じ ready PR に push しました。ブランチは `codex/parent-2891-issue-3051-primary`、HEAD は `21e843530853129040258d0ec13e1f2eb859ecd8` です。[PR #3070](https://github.com/Motoki0705/tennis-lab/pull/3070)

1. `encoders.py` と `ci_scope.py` の単独変更で検査が漏れることを再現しました。前者は `scene-cli` の依存定義を再利用し、後者は既存の CI 範囲検査に結び付けました。両方の回帰テストが通過しました。
2. `diff.ignoreSubmodules=all` で実際の NHT 更新が消えることを再現しました。修正後は同じ設定でも gitlink を検出し、architecture 検査を選びました。
3. #3044・#3050 のブランチに入口がないことを確認しました。共通指示に `origin/main` の取り込み手順と、実行できない場合の理由の報告を加え、文書テストで検証しました。
4. 修正前は隔離したメモリ枠が不足しても pytest が実行されました。共有ラッパーに接続した後は、枠不足を理由付きで拒否しました。長時間の場合は既存の `kind: "local"` 手順で結果を受け取ってから push します。

| 実測対象 | 結果 | 所要 |
|---|---:|---:|
| `src/utils/configuration/audit.py` の単独差分 | 169件成功 | 196.25秒 |
| `.agents/ops/shared_memory/ci_scope.py` の単独差分 | 139件成功 | 10.63秒 |
| 本 PR の差分 | 149件成功 | 57.79秒 |

関連テスト114件と pre-commit が通過しました。B6 の実運用再計測はマージ後に残ります。新 HEAD の CI は起動済みです。[CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46580577861)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}