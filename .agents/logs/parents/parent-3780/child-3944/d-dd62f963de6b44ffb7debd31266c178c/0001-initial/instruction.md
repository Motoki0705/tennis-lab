# 親からの補足（#3944）

- 人間の判断（2026-12-08、親 #3780 の会話）: 「分析DBの値の名前（`adopted_in_v4` など）の改名も含めましょう。」版名はコードにも出力にも残さない方針である。
- 親が main で数えた目安（正式な洗い出しはやり直す）: `src/tennis_scene/analytics` に `adopted_in_v4` 61か所、`oracle_v4` 9、`v4_clips` 4、`v4_return_orders` 3、`reviewed_v2` 3、`excluded_in_v4` 2、`v4_point_eligibility`・`v4_not_adopted`・`v4_detailed_annotation` 各2、`reference_v1` 6。`clip.v4`・`scored.v4`・`first.v4`・`auto_score.v4` のような名前は、データセットの版か定義の版かを中身から判定する。`src/tennis_web` に `excluded_in_v4`・`adopted_in_v4`・`certain_v4`。DBの移行は17本で、最初の移行に列 `adopted_in_v4` と制約がある。
- 分類表と対応表をIssueコメントに書いたら、止まらずに実装へ進む。判断がつかない名前だけを `needs_parent` に残す。
- 並行する変更: 子 #3927 が `src/tennis_scene/analytics/ingest/published_clip.py` の削除と利用箇所の変更を進めている。そのファイルと利用箇所の旧クリップIDの扱いには触れない。子 #3785 のPR #3932 は保管設定とREADMEを変更中。マージ前に最新の main を取り込む。
- 比較の基準は、作業開始時点の main の変更なしcheckoutで、試合ディレクトリから作った対照とする。固定の過去の基準は使わない。
- DBの構築は、自分で作ったコンテナとボリュームだけを使い、終了時に片付ける。名前が `tennis-lab-3714` で始まるコンテナとボリュームに触れない。
- 物理 D: の空きは約 32 GiB、しきい値は 20 GiB。新規の書き込みが 3 GB を超える作業はしない。超える見込みなら実行せずに `needs_parent` で返す。
- `match_001` のファイルを変更しない（読み取りだけ）。
- フロントエンドの変更は、名前の置き換えと、それに伴うテスト用データの更新に限る。表示の文言や画面の構成を変える必要が出たら `needs_parent` で返す。
- 公開リポジトリなので、選手名・ペア名、メールアドレス、ホームディレクトリを含む絶対パスを、PR・コメント・記録・コミットに書かない。
- 実装PRの本文1行目は `Closes #3944`。記録専用PRを作る場合はknowledgeのノード文書と採番を含め、本文1行目は `Refs #3944, #<実装PR番号>`。本文に「未確認」「未実施」「未検証」「未完了」「未着手」「未実行」や unverified / incomplete を書かない。
- 待機を宣言した後にpushしない。
