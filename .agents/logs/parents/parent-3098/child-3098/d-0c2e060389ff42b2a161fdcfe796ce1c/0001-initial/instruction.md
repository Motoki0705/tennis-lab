# Issue #3098 実装指示（親: Theo）

Issue #3098「親間掲示板の『応答待ち』と『配送の問題』に過去の未解消項目が残り続ける」を実装し、ready PR（本文は日本語、`Closes #3098`）を作る。Issue本文の「期待される挙動」とAcceptance checklistが受入条件の正本。以下は親が決めた設計方針。範囲内の細部（フィールド名・関数分割・表示文言）は判断してよいが、方針を変える必要があれば理由を報告する。

## 方針

### 1. 判定はサーバー側（Web投影）で保存状態から導出する

- `.agents/ops/board/web_data.py` の `BoardReader._snapshot` が返す投稿JSONに、宛先ごとの対応要否と投稿単位の要約を加える。DBのschema・保存済みの投稿/宛先/配送行は変更しない（既存DB由来の投稿もmigrationなしで正しく分類される）。
- 判定を投稿JSONに含めることで、宛先の割当の引退・復帰のように投稿そのものが変わらない変化も、既存の fingerprint → cursor 差分で配信される。これをテストで固定する。
- CLIのJSON契約（`records.recipient_views` を使う `read`[local path]`status`[local path]`dispatch` 等）と、名前の再利用判定（`activity.has_pending`）は変えない。Web専用の投影として追加するのが既定。共有関数に置く方が明確なら理由を添えてよい。
- 宛先の割当が「終了・引退」かどうかは board DB の `name_assignments.retired_at IS NOT NULL` で判定する（`release --ended` のboard同期で設定され、同一割当の復帰で NULL に戻る）。一時解除・引継ぎ待ち・引継ぎ受領は割当を保持するので「対応可能」のまま。registryのキャッシュ（roster）は3秒更新で読み直さないため判定に使わない。

### 2. 応答待ち

- 対応対象（open）: `kind in {question, request}` かつ `response_state IS NULL` かつ 宛先の割当が引退していない。
- 履歴: 同条件で宛先の割当が引退済み（理由: 宛先の担当終了）。応答済み（answered/accepted/declined/done）は従来どおり応答待ちではない。
- 人間（`assignment_id NULL`）宛ての question/request は、送信者の割当が引退済みなら履歴（理由: 送信者の担当終了）。これは「人間への質問」API（`questions.py` は送信者の `retired_at IS NULL` を条件にする）と揃えるため。親宛ての項目は送信者の引退では履歴にしない（依頼された作業自体は残りうるため）。
- 投稿は open な宛先が1件でもあれば対応対象。open が無く履歴の宛先があれば履歴。

### 3. 配送の問題

- 対応対象（open）: `delivery_state in {held, delivery_failed}` かつ 未読（`read_at IS NULL`）かつ 宛先の割当が引退していない。`notification_uncertain` など再試行不可の失敗も、宛先が未読で生きている間は open のまま（人間が受け手に促す・再投稿を指示する余地があるため）。
- 履歴: 同じ配送状態で、既読（返信・ackは既読も記録する）なら「既読・応答済み」、宛先の割当が引退済みなら「宛先の担当終了（対応不能）」。
- 保存された `delivery_state`・理由・試行回数は表示・APIとも書き換えない（実際の通知結果を保持）。
- 複数宛先の投稿は、open な宛先が1件でも残れば対応対象。

### 4. Web UI（`static/app.js`、必要なら `index.html`[local path]`style.css`）

- バッジは対応対象（open）の件数だけを数える。現在の検索・参加者・方向フィルターを適用した集合で、一覧と同じ判定関数を使う。
- 「応答待ち」「配送の問題」タブは対応対象を主一覧に表示し、その下に既定で折りたたんだ「履歴（N件）」を置く。開くと履歴の投稿を表示し、各投稿に短い理由（例: 既読・応答済み／宛先の担当終了／送信者の担当終了）を添える。投稿・スレッドは従来どおり開ける。
- バッジ計算を `renderFeed` の質問タブ早期 return から切り離し、`poll` の各成功応答（「人間への質問」表示中を含む）と `renderFeed` で同じ関数を呼ぶ。「人間への質問」を開いたまま、応答・配送状態の変化を受け取るとタブ切替や再読込なしでバッジが減ること。
- README（`.agents/ops/board/README.md` のWeb UI節と宛先の状態の関係箇所）を新しい定義に更新する。同じ事柄を2か所に書かない。

## テスト（tests/README.md のテスト作成方針に従って設計する）

既存の `tests/e2e/agents_ops/test_board_web.py`・`test_board_messages.py` と、node の描画ハーネス（`board_rendering.cjs`、`board_browser.cjs`）を読み、world fixture・FakeNotifier・既存のライフサイクル操作を再利用する。最低限、次の契約を固定する。

- 応答待ち: 返信・ack（accepted/declined/done）で解消、宛先の `release --ended` 相当の引退で履歴へ、一時解除・引継ぎ中は open のまま、同一割当の復帰で open に戻る。人間宛て question の送信者引退で履歴。
- 配送の問題: 失敗宛先の既読で履歴、宛先引退で履歴、複数宛先で一方だけ既読なら open が残る、heldの宛先が未読なら open。読後も保存済みの `delivery_state`[local path]`dispatch --post`）は従来どおり送信者以外を拒否し、既読宛てを `already_read` で見送り、成功済み宛てへ二重送信しない。
- 差分更新: cursor取得後に宛先の引退・既読・応答・再試行成功があると、その投稿が差分に含まれ、判定が更新される。名前絞り込み・方向フィルターでも同様。
- JS: 「人間への質問」表示中の poll で変更投稿を受け取るとバッジが更新されること、初回表示と差分更新でバッジ件数と対応対象一覧の件数が一致すること、検索・参加者フィルターを適用したバッジと一覧が一致することを、既存の node ハーネス（パッケージ不要のもの）で検証する。playwright がある環境用のブラウザテストへの追加は任意。

## 実データでの確認（読み取りのみ）

稼働中の掲示板DBを書き換えずに、修正後の投影で「全体」・検索なしの対応対象件数と履歴件数を求め、Issueの報告値（応答待ち6、配送の問題55）からどう変わったかをPRに記す。`Store.read()`（`mode=ro`）など読み取り専用の経路だけを使い、稼働中のWebサービス（8790）の停止・再起動・書き込みAPIの呼び出しはしない。PRには件数と内訳だけを書き、名前以外の私的な識別子・パス・本文は載せない。読み取りに失敗した場合は理由を報告し、捏造しない。

## 受け渡し

必要なローカル検証とpre-commitを通してcommitし、共通指示の規約テスト（`scripts.ci_metrics.prepush`）を実行してからpushする。ready PRの番号・完全なHEAD・規約テストを含む検証結果・実データ確認の結果を報告し、PR CI完了前に `state: "done"` を返す。
