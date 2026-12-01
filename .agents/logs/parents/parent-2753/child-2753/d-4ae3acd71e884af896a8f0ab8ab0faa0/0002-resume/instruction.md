# 追加依頼（同じPR #2827 で続ける）: train/val の保留監査とルールの抜けの修正

PR #2827 の実装と報告を確認した。oracle_v4 で判定した25点がすべて正解なのはよいが、58点中33点が保留で、その中にルールの抜けや入力の扱いの誤りが混じっているように見える。正式レビューの前に、**train/val だけ**を使って次を行ってほしい。test split と終了原因GTは引き続き使わない。

1. **保留理由の監査**: oracle_v4 の33点と auto_events の44点について、保留理由ごとに (a) 根拠が本当に足りない正当な保留、(b) ルールの抜け、(c) 入力・座標・符号の扱いの誤り、に分ける。各点を映像のフレームか3Dで確かめ、根拠を残す。特に次を確認する。
   - `serve_restart_unresolved`（clip_009/016/022/034/047/049/058）: 1stサーブのバウンドがサービスボックス外か、ネットにかかったかなど、S4のサービスボックスの線判定（line_margin とガード幅）と V4 イベント列から1st faultを確定できるはず。確定できる範囲で次の試行へつなぐ。レット（service_let）は同じ番号の再試行として扱う。
   - `self_court_bounce`（clip_006/007/012/065）: 例えば clip_007 は server B・サーブ側+1、最後が `smash@+1 → bounce` で勝者はA。打った側の自陣でバウンドしたという判定が物理的に妥当か、court_side の意味（打者側か、イベントが起きた側か）や ±Y の符号の取り違えがないかを確かめる。
   - `uncertain_contact`（8点）・`uncertain_landing`（5点）・`no_decisive_contact`（3点）: どの閾値・条件で保留になったかを示し、その閾値の根拠が train/val の実データで妥当かを確かめる。
2. (b)(c) に当たるものを直し、回帰テストを足す。保留の原則（根拠が足りないときは推定しない、次shotが無いだけで勝者を確定しない）は変えない。閾値を変えたら、変えた理由と train/val での前後比較を残す。
3. 規則版を上げて commit で固定し、train/val の再評価（入力モード別の coverage・勝者正解・誤確定、保留理由の内訳の前後比較、P0/P1/P2）を出す。
4. #2756 の PR #2816 が `src/tennis_scene/pipeline/components/event_detection.py` を `src/tennis_scene/pipeline/components/events/event_detection.py` へ移す（互換用の旧パスは残さない）。まだ未マージなら、このターンでは対応しなくてよい。マージ済みなら main を取り込んで参照を直す。
5. pre-commit とテストを通して同じPRへ push し、PR本文の暫定結果と監査の要約を更新する。

最終メッセージには、保留理由ごとの監査結果（a/b/c の件数と代表例）、直した内容、前後の train/val 指標、新しいHEADを書き、PR CI完了前に `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}` で終える。
