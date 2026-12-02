# PR #3100 正式レビュー（major 1件）への対応

正式レビュー（run parent-3081-829e70936c834599afb5a36d88ed57b5、HEAD 951291b0f712b970344be665a5deeae8d8a22245）の major を親は採用する。同じブランチ・同じPRで直す。

指摘: 取得手順に、信頼済みの manifest SHA-256 の参照先がない。`storage-policy.md` 70–73行は「配置 receipt に記録した SHA-256 で sidecar を照合する」とするが、取得者がその値をどこから受け取るかが決まっていない。`commands.md` 59–68行も照合済みのローカル manifest を前提にしている。新しい環境や復旧先（#3092 の手順を使う meiji-ia など）が、Drive 上の sidecar を Drive とは独立した期待値で照合できない。

親の方針:
- 各取得単位・版の「期待 manifest の SHA-256」の正本を、repo が追跡する1か所に置く。取得側は repo の commit で固定された値を使い、Drive から取った sidecar をそれで照合してから中身を照合する。issue コメントは経緯の記録で、正本にしない。
- 置き場所は既存の仕組みを先に探して決める（例: 導入カタログ `docs/installation/`、knowledge の deployed-checkpoint registry、tennis-drive skill の既存ファイル）。同じ値を2か所に書かない。新しく作るなら機械が読める形式（JSON など）で、どこに置いたかと理由をPRに書く。
- 今回の4単位（標準資産 `standard-v1`、`clip_037`、B00、TennisCourtDetector-v1）の値は、#3088 issuecomment-7314233183 に記録した照合済みの値を入れる。
- 規約（storage-policy.md）に、新しい版を作るときにその正本へ値を足す手順と、取得時の照合の流れ（repo の値 → sidecar → ファイル）を書き、commands.md からそれを参照する。
- 機械が読む形式にした場合は、その値で `download-tree --expected-manifest` の照合まで通るテスト（またはCLIが値を使う経路）を足す。CLIに手を入れる場合は既存の Drive CLI テストを通す。
- 公開repoなので、Drive のフォルダ/ファイルID、アカウント、token は書かない（SHA-256 と root 相対パスはよい）。

検証を通して同じPRへ push し、修正commit・テスト結果を指摘と対応づけて報告して `done` で返す（CIの完了は待たない）。
