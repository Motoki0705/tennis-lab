正式レビューの4件を修正し、同じ [PR #3187](https://github.com/Motoki0705/tennis-lab/pull/3187) にpushしました。branchは `codex/parent-2750-issue-3135-primary`、HEADは `86ede15c951951db3542fa165d54b8830f3b94a6` です。[CIはキュー登録済みです](https://github.com/Motoki0705/tennis-lab/actions/runs/46788503724)。

- train 47クリップ・414イベントで窓長を再検証し、前2秒・後3秒を維持しました。教師用の窓取得とシート描画はval/testを拒否します。
- `score_clip` の共通採点とV4固有の除外を別々に記録しました。指摘された別クラスの2件はFPに戻り、V4の非TP割合はtrain 7.11%、val 4.90%、test 6.82%です。
- SFTの観測・時系列・根拠を共有入力に限定しました。確定サーブの `no_event`、未確定ボレーの確定化、ポイント外バウンドの `no_event` を拒否する回帰テストが通過しました。

改訂版v2は **1,347窓、23.99 GB**。4,536ファイルのSHA-256照合が通り、旧版とMP4全4,392本のhashが一致しました。pre-commit、関連pytest 43件、push前規約テスト436件が成功しました。各指摘の対応箇所・テスト名・改訂版のhashはPR本文に記録しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}