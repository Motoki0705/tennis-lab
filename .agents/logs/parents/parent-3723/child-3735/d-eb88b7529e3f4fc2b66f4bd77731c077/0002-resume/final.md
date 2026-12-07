#3735 の実装をpushし、ready PRを作成しました。[PR #3741](https://github.com/Motoki0705/tennis-lab/pull/3741)

ブランチは `codex/parent-3723-issue-3735-primary`、検証済みHEADは `67408cd8113548000791c6b8b0289bb28719db07` です。

| 実データ | 要対応 | 履歴 |
| --- | ---: | ---: |
| 応答待ち | 5 → 2 | 64 → 67 |
| 配送の問題 | 10 → 0 | 45 → 55 |

停止・再開に伴う一覧とバッジの更新、名簿取得失敗時の要対応表示、人間宛ての投稿と保存済みの記録の保持を確認しました。人間への質問は前後とも2件でした。

掲示板テスト754件、push前の規約テスト194件、pre-commitが通過しました。固定版Chromiumの取得がタイムアウトしたため、実ブラウザテストにはローカルのPlaywright 1.65.2とChromium 159を使用しました。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3741,"head":"67408cd8113548000791c6b8b0289bb28719db07","verification":[{"status":"passed","summary":"掲示板のunit・E2Eテスト754件に合格。スキップ0件、所要200.25秒。実ブラウザはPlaywright 1.65.2とローカルのChromium 159を使用"},{"status":"passed","summary":"pre-commitのRuff・mypyとpush前の規約テスト194件に合格。規約テスト所要72.80秒"},{"status":"passed","summary":"同一の実データで応答待ちの要対応5→2件・履歴64→67件、配送の問題の要対応10→0件・履歴45→55件、人間への質問は前後とも2件と確認"}]}