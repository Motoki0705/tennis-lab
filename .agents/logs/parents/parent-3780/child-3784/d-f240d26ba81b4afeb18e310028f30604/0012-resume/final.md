`match_001` の69クリップを試合内の再構成ストアへ移し、analyticsとWebの入力を試合ディレクトリに切り替えました。両PRはレビュー可能な状態です。

- 実装 `18c9edd3476779e6901220aa08c9aa49174213a3`。[PR #3873](https://github.com/Motoki0705/tennis-lab/pull/3873)
- 変換スクリプト、配列別SHA-256、DB比較、再現手順 `fdcf64c8c7fb32508f9bfe16d8b427039ba674c5`。[記録専用PR #3874](https://github.com/Motoki0705/tennis-lab/pull/3874)

標準APIで69クリップと依存鎖を検証しました。選手ID以外の2,484配列はバイト一致し、選手IDは自動連結の276行と一致しました。31,162ファイルを対象とする `manifest.json` と `SHA256SUMS` の生成・検証も成功しました。

取り込み時のmainで作った旧配置の対照と、Web統計3,412セルの値・区間・分子・分母・状態・確認根拠、主要14表の行数・行IDが一致しました。固定基準との差727セルは旧配置の対照でも再現し、mainの集計変更による差として記録しました。Web一覧のタイトルは `match_001` です。

最終HEADでPostgreSQL・Web APIの回帰47件、push前検査425件、pre-commitが通りました。3構成の実データ生成は直前の `6bc31cf3e` で成功し、成果物のチェックサムを確認しました。後続対象の学習入力3箇所と旧IDへの依存は両PRに記載しました。統合後の確認は、親の続行指示を受けて統合HEADで行います。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3873,"head":"18c9edd3476779e6901220aa08c9aa49174213a3","verification":[{"status":"passed","summary":"69クリップと依存鎖、配列2484件、自動連結276行、試合内31162ファイルのマニフェストを照合"},{"status":"passed","summary":"旧配置対照とWeb統計3412セルおよび主要14表の行数・行IDが一致"},{"status":"passed","summary":"最終HEADで回帰47件、push前検査425件、pre-commitに合格"},{"status":"passed","summary":"直前版で3構成の台帳・統計・QAを実データで生成し、出力ハッシュを照合"}]}