レビュー前の指摘A〜Cを反映し、両PRを更新しました。

- 実装 `37e4e181622669c6ca3cf8730cb44cada7244024`。[PR #3873](https://github.com/Motoki0705/tennis-lab/pull/3873)
- 変換コードと検証記録 `d4b37db09f78541b4a9292a63c05d64f3505abe7`。[記録専用PR #3874](https://github.com/Motoki0705/tennis-lab/pull/3874)

**A — 試合ストア。** 復旧済みの注釈・評価145ファイルは作業前後でバイト一致しました。69クリップの標準API読み込みと依存鎖、選手ID以外の2,484配列、自動連結276行を照合しました。36,599ファイルのマニフェスト生成・検証が通り、再構成のJSON・YAML 3,407件に旧収録名・公開版名・旧ID・絶対パスの該当は0件でした。新規書き込みは65,685,135バイトです。移行の来歴として残した記述キーの差は記録PRに列挙しました。

**B — 準備と再現。** 旧配置の対照とWeb統計3,412セル、主要14表の行数・行IDが一致しました。#3714の再現手順に計測時のコミットを明示し、両PRを統合した検証用checkoutで整合性検査924ノードと再現パス760参照が通りました。

**C — 回帰テスト。** 取り込みfixtureを試合形式に統一しました。最終HEADでPostgreSQL・Web APIの回帰38件、push前検査425件、pre-commitが通りました。

マージ後の確認は、親の続行指示を受けて統合HEADで試合マニフェストとWeb取り込みを照合します。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3873,"head":"37e4e181622669c6ca3cf8730cb44cada7244024","verification":[{"status":"passed","summary":"69クリップと依存鎖、2484配列、自動連結276行、36599ファイルのマニフェストを照合"},{"status":"passed","summary":"注釈・評価145ファイルがバイト一致し、再構成記述3407件に旧収録名・公開版名・旧ID・絶対パスの該当0件。新規書き込み65685135バイト"},{"status":"passed","summary":"Web統計3412セルと主要14表の行数・行IDが旧配置対照と一致"},{"status":"passed","summary":"統合checkoutで整合性検査924ノードと再現パス760参照に合格"},{"status":"passed","summary":"最終HEADでPostgreSQL・Web回帰38件、push前検査425件、pre-commitに合格"}]}