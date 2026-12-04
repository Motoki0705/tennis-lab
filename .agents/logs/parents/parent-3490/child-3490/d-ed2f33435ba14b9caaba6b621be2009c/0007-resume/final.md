`Closes #3490` を記載した ready PR を作成しました。CI は起動済みです。 [PR #3512](https://github.com/Motoki0705/tennis-lab/pull/3512)

ブランチは `codex/parent-3490-issue-3490-primary`、HEAD は `eeb0970f7baf6729d9602083207dfd5d3620a51b` です。

- C20 の開始誤確定は69点中3件から0件になり、3点とも保留理由が残りました。C18 主条件は実行情報を除いて差分0件でした。
- C23 の10回連続再生では、解放後の RSS は初回から最大 **2.55%** の変動で、全回が5%以内でした。以前停止した `E4-5-s44` も完走しました。10回目の匿名 RSS は初回比で 37,832 KiB 増え、ファイル由来の RSS は 19,336 KiB 減りました。
- 5条件×2方式の予測 SHA-256 が一致しました。統計も、実行 HEAD に依存する `generation` だけを揃えると JSON 全体の SHA-256 が一致しました。
- 関連回帰テスト、pre-commit、push 前の規約テスト100件が通過しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}