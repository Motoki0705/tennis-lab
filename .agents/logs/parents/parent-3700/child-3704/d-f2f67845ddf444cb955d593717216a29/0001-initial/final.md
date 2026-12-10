#3704は、`delegate` で起動を確認し、`receive-worker` で次の結果を受領する2操作にまとめる案を推奨します。公開コマンドと応答は手動親・自律親で共通にし、実行には既存の手動ランナーとdispatcherを使います。実装・テスト・文書の切替は1 PRで行うのが妥当です。

### 親が使う操作と応答

```bash
tl parent --parent 1216 delegate --child 1217
tl parent --parent 1216 receive-worker

# 追加依頼や、受け取った質問への回答
tl parent --parent 1216 delegate --child 1217 --resume \
  --result-id RESULT_ID --instruction-file reply.md
```

- **委任**では、子Issue本文と `worker_prompt.md` を起動時に固定します。目的・範囲・受入条件はIssueから取り、追加文があればそのまま添えます。通常は既定ブランチの確定commitを使い、積み重ねが必要な場合は既存の依存PRと祖先条件を照合します。保存済みの予約・worktreeは一致するものを再利用します。応答は `started`、子・担当名、委任・ターン・runの識別子、branch、基準commit、次に使える操作です。ランナーの記録でエージェント起動を確認した時点で返します。共通テンプレートの連結は既にあり、初回指示の必須チェックと保存契約を変えればIssueだけで起動できます。 [指示生成](https://github.com/Motoki0705/tennis-lab/blob/7b141604099026718f65f1284f5aaf05501a3012/.agents/ops/parent/worker_instruction.py#L25)
- **受領**では、指定した親Issueの全子・全担当から、未受領の終端結果を確定順に1件返します。応答に結果ID、終了種別、最終報告の本文、PR番号と完全HEAD、検証結果、待機・自動再開の要約、次に取れる操作を含めます。`--child`・`--worker`・`--result-id` で対象を絞れます。通知にも同じ結果IDを使い、応答を書き出した後に担当世代を照合して対応済みにします。書き出しと保存の間で中断した場合は、同じIDで回収できます。受領記録と成果の受入判断はそれぞれ既存の責務に従います。 [現行の受領処理](https://github.com/Motoki0705/tennis-lab/blob/7b141604099026718f65f1284f5aaf05501a3012/.agents/ops/parent/cli_impl.py#L858)
- **失敗時**は、理由コード、どこまで適用済みか、既存の予約・run、次に取れる操作を返します。台帳の一時競合は、対象を再取得して安全に再実行できる段階からCLI内で有限回再試行します。起動済みか不明なら予約を保持して同じrunを照合します。権限・依存・入力が変わった場合は、変わった条件を返します。受領の時間切れは終了値124とし、再度同じ操作で待てます。

現行の手動経路で、親が起動を確認してから報告本文を読む場合は `run-worker --from` の背景起動 → `inspect-worker` → `wait-worker` → ファイル読取で、親CLI 3回と読取1回です。起動照会を省ける場合は親CLI 2回と読取1回です。現行の `wait-worker` も対象の結果を自動で対応済みにできるため、`ack-worker-result` は毎回の必須操作には数えません。実装後は同じ成功シナリオで、新経路の2操作と比較します。 [現行の手順](https://github.com/Motoki0705/tennis-lab/blob/7b141604099026718f65f1284f5aaf05501a3012/.agents/skills/parent-session/references/workers.md#L29)

| 現行の操作 | 提案 |
|---|---|
| `delegate`、`run-worker --from`、`start-worker` | `delegate` が準備・予約・起動確認まで実行 |
| `run-worker --resume`、`continue-worker`、`decide-worker-plan` | `delegate --resume` に統合。計画への回答は受領した結果IDと判断を指定 |
| `wait-worker`、`inspect-worker --result-id`、`ack-worker-result` | `receive-worker` へ統合し、旧入口・ヘルプ・旧契約のテストを削除 |
| 実行状況の調査、停止、起動前の取消、未登録runの回収 | `tl worker-status` と既存の停止・復旧操作を使う。`dispatcher start-child` は予約のみ残った場合の復旧入口 |

### 起動・自動再開と世代切替

Claude Code・Codex・agyの手動親は、前景のCLIで担当を確認してからsystemdのユーザーサービスへ起動を渡します。agyは従来どおりTUI祖先と会話を前景で照合します。サービスは保存した予約と実行権限を再確認します。自律親はdispatcherで予約と枠を確保し、supervisorの起動証拠を同じ応答形式に載せます。予約直後に返る現行の `start-worker` と、ターン終了まで待つ `run-worker` の両方で、この起動確認の境界が変更点です。 [agyの担当照合](https://github.com/Motoki0705/tennis-lab/blob/7b141604099026718f65f1284f5aaf05501a3012/.agents/ops/parent/README.md#L214) · [自律側の予約処理](https://github.com/Motoki0705/tennis-lab/blob/7b141604099026718f65f1284f5aaf05501a3012/.agents/ops/parent/development.py#L355)

`queue`・`local` の待機は、両経路で監視結果を元のワーカーへ自動で渡します。自律側は現状、子のターン終了で親を起こすため、待機を宣言したターンでは監視へ引き渡し、系列の終端や親判断が必要な失敗で親を起こす接続が要ります。イベントの消費と次ターンの予約、起動応答を失った場合の二重起動防止、通知と同時受領、担当交代時の照合が主なリスクです。安定した結果IDと根拠への参照を保存しておけば、後続の記録・公開は同じ結果を再利用でき、操作案内は応答の理由コードと `next_actions` を拡張できます。 [現行の自律側の起床条件](https://github.com/Motoki0705/tennis-lab/blob/7b141604099026718f65f1284f5aaf05501a3012/.agents/ops/dispatcher/supervisor.py#L1593)

世代切替は、既存の予約・run・応答済み記録と、稼働中の旧世代の監視を引き継ぐ方式を推奨します。新CLIは保存済みの形を読み、担当・系列・消費済みイベントを照合します。実stateの読み取りでは、#3704自身の稼働中runと、旧 `ci` 待機を含む終端記録23件を確認しました。旧監視が生きていればその世代で継続し、回収時に旧CI待機だけが残った場合は、根拠を添えて親判断へ返します。実装後は実stateの写しで `runtime.verify` を通し、別途、旧世代で起動して新CLIで受領・継続する回帰を実行します。実装は並行できますが、実環境での有効化と新経路の実機確認は #3702 の解消後です。 [候補世代の検査契約](https://github.com/Motoki0705/tennis-lab/blob/7b141604099026718f65f1284f5aaf05501a3012/.agents/ops/runtime/README.md#L23) · [#3702](https://github.com/Motoki0705/tennis-lab/issues/3702)

### PRの境界と親に確認したい点

**1 PRを推奨します。** 実装は、①Issue起点の指示生成と起動の再試行、②手動・自律の起動確認と待機の接続、③受領・旧入口削除・文書更新の順に進めます。分割する場合は、最初のPRを内部処理と保存済みstateの回帰までに絞り、公開入口の切替と旧入口削除を次のPRで同時に行います。既存のagy起動、手動・自律の複数担当、通知・時間切れのE2Eを拡張し、起動応答喪失と世代をまたぐ継続を追加します。

- **研究の予約だけの操作。** `delegate --reserve-only` を研究の記録担当向けの明示オプションとして残す案を推奨します。現行の研究ループは、`primary` を予約した状態で補助ワーカーを起動し、研究の終了時に `primary` を初回起動します。このオプションを廃止する場合は、研究側の担当と記録PRの手順変更が要ります。 [研究の記録担当の予約](https://github.com/Motoki0705/tennis-lab/blob/7b141604099026718f65f1284f5aaf05501a3012/.agents/skills/research-session/references/records.md#L56)
- **検証結果の形式。** 新しい通常ターンには、PR・HEAD・検証結果を構造化した `PARENT_RESULT` v2を推奨します。保存済みv1は本文と照合できる証拠から返し、欠けた項目は未確認と示します。v1のまま本文だけで渡す案は変更が小さい一方、後続の自動記録で自由文の解釈が必要になります。
- **自律親が長時間枠を返すとき。** `receive-worker` に明示の休止オプションを設け、内部で既存の `workflow-report` の待機契約に接続する案を推奨します。もう一案は、長時間の場合だけ親が `workflow-report waiting` を別に実行する形です。前者なら親が使う受領操作を長時間の場合も揃えられます。

調査版は `codex/parent-3700-issue-3704-primary` の `7b141604099026718f65f1284f5aaf05501a3012` です。作業ツリーに差分はなく、PRは未作成です。通知と待機の受領照合、および時間切れ後の再待機の既存E2Eは4件通過しました。開発worktreeに不足していた `tl-registry` は、同じHEADの候補世代のバイナリをハッシュ照合して使用しました。実装は上記の判断を受け取ってから開始します。 [#3704の調査証拠](https://github.com/Motoki0705/tennis-lab/issues/3704#issuecomment-7474679904)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}