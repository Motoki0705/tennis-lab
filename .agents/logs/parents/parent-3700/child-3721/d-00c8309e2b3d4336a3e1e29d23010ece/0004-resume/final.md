正式レビューのB1〜B4とM1を修正し、[PR #3725](https://github.com/Motoki0705/tennis-lab/pull/3725) にpushしました。PRはreadyです。

| 指摘 | 修正と回帰検証 |
|---|---|
| B1 | HEADが変わるたびに以前の修正も指摘ごとに再検証します。後続修正と競合解消の両方で、旧HEADの証拠だけではマージに進めないことを確認しました。 |
| B2 | 親が競合を解消した後、新HEADの検証を渡せば元のレビューから続行できます。レビュー起動1回でマージまで進むことを確認しました。 |
| B3 | 移管済みPRの指摘を履歴として保持します。旧形式と現行形式それぞれで、全件移管と一部移管の計4ケースを確認しました。 |
| B4 | 保留対応を確認できない旧コントローラーが稼働中の場合、`merge-hold` はエラーを返します。旧世代と同じロックを使った隔離テストで確認しました。 |
| M1 | `status` と `merge-status` で旧blocker通知の未受領表示を揃えました。 |

対象テスト90件、関連E2E 110件、push前の規約テスト195件、pre-commitが合格しました。実環境から複製した進行記録309件とCLIエントリ49件の候補検査も通過しました。実レビュアーと実ワーカーでの直送確認はマージ後の予定です。

ブランチ `codex/parent-3700-issue-3721-primary`  
HEAD `811e1e864f5de22e005eb83d501845120c1c63fb`

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3725,"head":"811e1e864f5de22e005eb83d501845120c1c63fb","verification":[{"status":"passed","summary":"B1〜B4とM1を修正前の7ケースで再現し、修正後の対象テスト90件が合格"},{"status":"passed","summary":"関連E2E 110件が合格（332.39秒）"},{"status":"passed","summary":"対象HEADのpush前規約テスト195件とpre-commitが合格"},{"status":"passed","summary":"実環境の写しに対するruntime.verifyが進行記録309件とCLIエントリ49件で合格"}]}