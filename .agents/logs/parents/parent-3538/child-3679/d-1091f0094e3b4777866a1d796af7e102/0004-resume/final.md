PR #3681 のレビュー指摘2件を修正し、既存の ready PR に push しました。 [PR #3681](https://github.com/Motoki0705/tennis-lab/pull/3681)

- ブランチ `codex/parent-3538-issue-3679-primary`
- HEAD `781b9b1891d8a665b9683b0ae87379e5c0c1d7ad`

試合一覧は公開済みの概要を取得する方式に変更しました。実 V6 DB の専用コピーでは、1試合のコールド初回が中央値 **77.33 ms**（74.03〜110.22 ms）でした。実 V6 入力を複製した5試合では、ヘルスチェック後の初回が **13,900.53 → 214.58 ms**、反復が **11,839.04 → 12.50 ms** でした。分析入力の全読込は毎回5件から **0件** になりました。5試合の初回は100 msの目標を超えています。

試合ヘッダーと分析本体は同じ詳細応答から描画します。概要と詳細が異なる集計世代でともに HTTP 200 を返すケースの Playwright 回帰テストが通過しました。ポジショニング画面の再計測は中央値 **961 ms** でした。

Python 175件、frontend 単体174件、Playwright 119件（端末条件で6件スキップ）、lint、型検査、API・デモ両ビルド、pre-commit、prepush 289件が通過しました。配備時は migration `0014` の適用と `publish-match-list` による概要の公開が必要です。計測条件と検証結果は PR 本文と報告書に記録しました。 [final.md](https://github.com/Motoki0705/tennis-lab/blob/781b9b1891d8a665b9683b0ae87379e5c0c1d7ad/outputs/issue-3679-validation/final.md)

GitHub の CI と Tennis Web は起動済みです。Pull request labeler は前の HEAD と同じ `startup_failure` でした。CI の確認は親のレビュー進行 CLI に引き継ぎます。 [Labeler の実行結果](https://github.com/Motoki0705/tennis-lab/actions/runs/47629154021)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}