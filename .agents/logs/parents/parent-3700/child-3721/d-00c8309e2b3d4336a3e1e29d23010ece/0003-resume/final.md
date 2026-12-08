[PR #3725](https://github.com/Motoki0705/tennis-lab/pull/3725) の指摘を、ローカルコミット `811e1e864f5de22e005eb83d501845120c1c63fb` で修正しました。

| 指摘 | 修正内容と回帰検証 |
|---|---|
| B1 | 後続のblocker修正や競合解消でHEADが変わる場合、以前の修正も新HEADで指摘ごとに再検証します。古い証拠だけではマージに進めないことを確認しました。 |
| B2 | 親が競合を解消した後、新HEADの検証を渡せば元の正式レビューから続行できます。必要な検証が揃った場合にマージまで進むことを確認しました。 |
| B3 | 移管済みPRの指摘を履歴として保持します。旧形式と現行形式の両方で、全件移管済みの場合と別PRが残る場合を確認しました。 |
| B4 | 保留への対応を確認できない旧コントローラーが稼働中なら、`merge-hold` はエラーを返します。旧世代と同じロックを保持した隔離環境で確認しました。 |
| M1 | `status` と `merge-status` が旧blocker通知を同じ未受領状態として表示するよう修正しました。 |

対象テスト90件とpre-commitは合格しました。同じHEADで、実環境から複製した進行記録309件とCLIエントリ49件の候補検査も合格しました。関連E2Eとpush前の規約テストを実行中です。結果を確認してから同じPRへpushします。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T104404Z_ca1ad022c11c_issue3721-review-fixes-e2e","20261207T104405Z_f57970eac0ec_issue3721-review-fixes-prepush"]},"pr":null,"head":"811e1e864f5de22e005eb83d501845120c1c63fb","verification":[{"status":"passed","summary":"修正前の7ケースでB1〜B4とM1を再現し、修正後は追加回帰を含む90件が合格"},{"status":"passed","summary":"対象HEADでpre-commitのruff・mypyが合格"},{"status":"passed","summary":"対象HEADのruntime.verifyが実環境の写しの進行記録309件・CLIエントリ49件で合格"}]}