PR #3725 の正式レビュー（run parent-3700-348bca78c3194479a2a2c228bb20c6a9、対象HEAD e2f62e9637a6750f9b11ca04bedd19a0bfb262ae）で blocker が4件、minor が1件ありました。いずれも静的な根拠によるものです。

blocker B1〜B4 について、コードと実行で事実を確かめたうえで、指摘ごとに「修正した（commitと、指摘の筋書きを再現する回帰テスト）」または「異議あり（成り立たない根拠）」を返してください。直し方は任せます。minor M1 の対応は任意です。直すか、見送って理由をPRに記すかを決めてください。

親からの補足:

- B3 は、保存済みの進行を読めなくなると次の候補世代の検査が失敗し、全体の有効化が止まります（#3702 と同じ種類の停止）。実環境の写しに加えて、指摘にある2つの形（旧版で手動マージして確認済みのrun、新版で未解決のblockerを残して手動マージしたrun）を回帰に含めてください。
- B4 は世代切替の途中だけで起きる筋書きです。旧世代のコントローラーを止められない場合は、保留が効いていないことを親へ正しく返す形でも構いません。成功と表示して効かない状態は避けてください。

返してほしいもの: 指摘ごとの対応表、新しい完全HEAD、実stateの写しに対する候補検査の再確認。

## B1: 後続の修正で以前のblocker修正が消えてもマージできる

受入条件2に違反します。B1をHEAD Aで修正・検証し、B2への異議を親が修正要求に変えると、次のターンにはB2だけが渡ります。そのターンのHEAD BでB1が再発しても、B2の報告が通れば `blocker_repaired` は対象HEADをBに更新し、B1をAでの修正済みのまま残します。親がB2だけを `confirm_fix` した場合も同様です。全件確定後の競合修正では `verification: []` の旧形式報告でも対象HEADが更新されます。最終ゲートは更新済みの対象HEADと現在のPR HEADを比較するため、B1の証拠がマージ対象に対応しないまま送信できます。静的根拠は `.agents/ops/review/progression.py:968,1084,1133`、`.agents/ops/review/blocker_resolution.py:162`、`.agents/ops/review/progression_backend.py:592,644`、`.agents/ops/lib/repair_turn.py:68` です。`tests/e2e/agents_ops/test_merge_progression.py:422` の競合ケースは別HEADのマージを確認しますが、先に直したblockerがそのHEADでも解消しているかは確認しません。

## B2: 親が競合を修正してpushした後に同じレビューを続行できない

全blockerが確定した後、競合の自動修正が上限に達するなどして `gate_wait` を再開先に停止した場合、READMEの手順どおり親が修正を検証してpushし、`merge-continue` しても、保存済みHEADとの差で `blocker_head_changed` に戻ります。`confirm_fix` は `blocker_wait` にある未解決の指摘に限られ、この新HEADの証拠を受け取れません。`merge-rebind` は未登録のHEADをレビュー入力の変更と判定し、新ラウンドを要求します。通常の競合修正を親が引き取ると、合意どおり元のレビューを使って続行できません。静的根拠は `.agents/ops/review/README.md:81`、`.agents/ops/review/progression.py:849,1034`、`.agents/ops/review/blocker_resolution.py:149`、`.agents/ops/review/progression_rebind.py:310,364` です。

## B3: 手動マージ後の移管済み状態を保存・復元できない

旧版でblockerによる親待ちから手動マージし、`merge-confirm` 済みのrunでは、元runのレビューが `parent_wait`、対象が `transferred` のまま保存されます。新版の読み込みはレビュー側だけを見て対象を `parent_wait` に戻し、移管済みのPRを再び進行対象として扱います。新版で未解決のblockerを残したまま同じ手動マージを行うと、逆に `transferred` と未解決の対応表が保存され、次の読み込みで `unresolved blockers cannot enter merge verification` が発生します。複数PRの残りを続行できず、このファイルを読む次回のruntime候補検査も失敗します。静的根拠は `.agents/ops/review/post_merge.py:271`、`.agents/ops/review/progression.py:155,384`、`.agents/ops/review/blocker_resolution.py:26,119`、`.agents/ops/runtime/state_contract.py:114` です。旧状態のテストは未処理または通常完了を、既存の移管テストはblocker対応表のない状態を使っています。

## B4: 旧世代のコントローラーは成功と表示された保留を無視してマージできる

旧世代のコントローラーが依存待ちを続けている間に新版を有効化し、新版で `merge-hold` を実行すると、CLIは台帳に保留を保存して成功を返します。コントローラーは起動した世代で同じrunを続けるため、依存が解消すると保留を読まずに `gh pr merge` を送信できます。親が進行を止めて判断へ切り替えられるという合意に違反します。静的根拠は `.agents/ops/native/README.md:134`、`.agents/ops/review/merge_gate_impl.py:528` と、固定base `4dd1ef731bb70652e0480d62f38180a3304dcf41` の `.agents/ops/review/progression_backend.py:119,546` です。新規テストは新版の模擬backendか停止済みrunを使っており、旧世代が稼働中のマージ送信は観測していません。

## M1（任意）: 旧blocker通知の未対応表示が照会操作によって変わる

未受領の旧blocker通知は、`merge-status` では移行後のレビューが `accepted` になったことだけで `acknowledged: true` と表示されます。同じ通知を `status` が読むと、保存時の `parent_wait` を参照するため未対応のままです。`receive-worker` では受領できます。静的根拠は `.agents/ops/review/merge_gate_impl.py:489,522` と `.agents/ops/review/progression_notify.py:148,170,279` です。
