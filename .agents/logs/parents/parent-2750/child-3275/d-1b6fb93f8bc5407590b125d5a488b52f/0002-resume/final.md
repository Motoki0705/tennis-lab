英語Wikipediaは、接続断で止まった範囲の robots.txt を再確認し、HTTP 206で取得できました。保存済みの範囲を再利用し、3,486範囲のうち1,200範囲まで処理を確認しています。

日本語Wikipedia 294記事・論文48件・既存版の予備選別では、監査前のtrain候補は **333,420 token** でした。日本語ソフトは **7群・10,928 token** です。固定済みSFT評価版のval/test 1,512件を追加照合し、候補量は同じでした。

監査の事前登録、独立再判定、層別集計を実装しました。予備母集団で、比較と受入の重複判定を再利用した場合の見積もりはキャッシュ込み入力約2,196万、キャッシュ除外入力約366万、出力約70万tokenです。英語版の統合後に見積もりを更新し、母集団・標本・監査計画のハッシュをコミットしてから判定を開始します。監査後の量、push前規約テスト、PR作成は未実施です。

ブランチ `codex/parent-2750-issue-3275-primary` の `49dd3c3f99aeab3774aa85c6a1a7c53946a27f77` で、関連pytest 114件とpre-commitが通過しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T162909Z_a5907accfe9f_wide-wiki-en-robots-resume"]}}