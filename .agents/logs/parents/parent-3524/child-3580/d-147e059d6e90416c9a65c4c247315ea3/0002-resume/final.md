#3580 の4件を削除しました。対象は姿勢比較ページ、球補完の説明ショット、打者採点の単独CLI、Autoの旧スコア・旧接触との互換処理です。レビュー可能な状態でPRを作成しました。 [PR #3591](https://github.com/Motoki0705/tennis-lab/pull/3591)

ブランチは `codex/parent-3524-issue-3580-primary`、HEADは `09ceea0486c7b09e6586b35b9b77e48b95bde9a1` です。

- analytics単体650件、PostgreSQL 17結合75件（Web APIを含む）、多視点・Blender・設定262件、prepush 440件、pre-commitが通りました。
- 固定打者ラベルはV4・V6とも各111件を読み込み、記録済みのSHA-256と一致しました。削除対象の検索結果は過去記録17件と境界検査の登録3件でした。
- Blenderは光線のCPU書き出しと時間軸を検証しました。実映像のレンダリングは未実施です。GitHub CIは起動済みで、結果確認は親のレビュー進行CLIに引き継ぎます。 [CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47511390684)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}