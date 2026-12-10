# Herdrの担当表示

HerdrのAgent一覧へ、自分の名前・セッションの要約・担当中の全Issue番号を同期する。

担当の正本はparent registry。`parent display <操作>` で使い、共通引数は付けない。
仕様・ホスト設定・失敗時の扱いは[表示CLI README](../../../ops/herdr_labels/README.md)を参照する。
[担当と合意](../SKILL.md#担当と合意)の担当登録・引継ぎを済ませてから表示する。
会話に現れたissue番号や古いターミナル題名から担当を推測しない。

parent CLIの`register` / `reconcile` / `sync` / `handoff` / `release`が同期する。
結果の `display_sync` を確認する。引継ぎ受領では `previous_display_sync` で前任の表示・未読も確かめる。
`parent_action_applied: true`なら担当操作は適用済みなので、表示だけを`parent display sync`で再試行する。

表示する要約はセッションの作業をまとめ、`parent summary --text` で保存する（[親CLIの要約](../../../ops/parent/README.md#セッションの要約と担当一覧)）。
保存済みの要約がない `register` / `handoff --accept` は、担当を書き込む前に拒否される。
`register --summary` / `handoff --accept --summary` で指定して再実行する。
`missing_legacy` が出た場合も、名前・担当番号・未読で作業を続けられる。要約を入れるときは `parent summary --text` で保存・同期する。
接続失敗などで `parent_action_applied: true` と表示エラーが返った場合は、
`display_sync.repair` に従い、原因を解消してから表示だけを再試行する。

自分の実行環境のセッション識別子とHerdr paneを使う。他セッションのIDを設定して実行しない。
通常はHerdr環境変数が必要。欠落する実行基盤では、READMEの明示bind手順で
自分の会話であることを照合する。フォーカスや一覧順から対象を選ばない。
`not_configured`は表示未設定であり、成功ではない。
agyは[専用ランチャー](../../../ops/herdr_labels/README.md#agyの手動起動と表示)で端末から起動し、
同じ端末の会話で登録・再開する。切替は会話ロックを確認したstatusLine、終了はランチャーで同期する。

Claudeの起動・再開・終了hookでセッションの表示と受信経路を同期する。担当登録・解除には親の明示操作を使う。
Codexで切替時に表示と受信経路を同期するには[パッチ適用済みのTUI](../../../ops/herdr_labels/README.md#codexのclear通知)を使う。
別画面で再開した登録済みClaudeの担当は、旧端末が空いたと確認できれば表示先が自動で移る。
移動・拒否・通知の条件は[READMEのSessionStart仕様](../../../ops/herdr_labels/README.md#claudeのsessionstartによる表示先の移動)を参照する。

SessionStartから失敗が通知されたら理由を確認する。取得失敗ならHerdrへの接続を直し、
同じ会話が生存中なら、残る実担当と旧画面・新画面の役割を確認する。
通常のsyncだけで移動を強行せず、手動修復が必要なら
[READMEの明示bind手順](../../../ops/herdr_labels/README.md#herdr環境変数が届かない実行基盤)で自分の表示先を確認・再設定し、syncする。
owner記録がない場合もこの手順を使う。会話や表示先を確認できなければ推測で書き換えない。

終了後に表示だけ残った場合は、自分のセッションから`parent display clear`を同じ環境で実行する。
色・稼働状態の更新、プロセスの起動・停止、他のpaneの操作はこの手順の範囲外。

他セッションの初回移行は、人間が一括変更を明示依頼したときだけ親が実施する。
実担当をローカル記録と会話で照合し、親・関連作業・親未登録を区別する。
ローカル識別子やセッション対応表を公開issue/PRへ貼らない。
