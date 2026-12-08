正式レビュー（run parent-3524-8d869faa372448aca303c28ab0c588b1）の major 3件を採用する。修正を同じbranch・PR #3650 にpushしてほしい。

1. 保存済み v5 の再捕捉情報を復元する回帰テストが失われる。削除した `test_loess_keeps_reacquired_ball_tracks_separate` は `ArtifactCodec(BallPointsOutput)` で非nullの `track_start` を復元していた。PRに記録した合成payloadの手動確認を既存の codec テストへ取り込み、保存済みの `method="wasb"`、`track_start`、時刻、理由コードが復元されることを固定する。廃止した選択処理の実行は不要。
2. 廃止した選手ID作成CLIの専用補助が残る。`player_identity/meiji_tracking_inputs.py` の `load_meiji_tracking_clips` と `tracking_evaluation.py` の `compare_tracking_sidecars` は、現行コードからは削除したCLIだけが呼んでいた。公開V6の統計が使う `validate_published_auto_links` と公開版の読込・sidecar は残し、CLI廃止で未使用になった専用補助（とそのテスト）を消す。knowledge の過去スクリプトからの参照は、記録時のcommitで実行するので残ってよい（PRに例外として書く）。
3. `player_identity/README.md` L40 の新しいリンクが、現行版の #3114 再現記録を開き、そこから削除済みの `#入力と再現` に戻るため手順が辿れない。README のリンクを、再現記録・見出し・CLIが揃うコミット（削除前の main の固定SHA）に固定する。knowledge の過去記録は編集しない。

関連テスト、固定V6 `clip_000` の読込、analytics、pre-commit、prepush を通してpushし、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
