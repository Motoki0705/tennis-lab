既存のAI注釈と人のレビューを `match_001` の新配置へ移行し、読み手を切り替えました。[実装PR #3820（ready）](https://github.com/Motoki0705/tennis-lab/pull/3820) · [記録専用PR #3821](https://github.com/Motoki0705/tennis-lab/pull/3821)

- ボール2Dは69クリップ・184,912カメラフレームで、座標・状態・下流の採否と棄却理由が一致しました。
- イベントは採用620件、除外293件、判定不能1,885フレームで不一致0件でした。代表3クリップの各7配列も公開版と一致しました。評価分割は47/11/11本、選手ID参照は276行です。
- 人の訂正を適用した終了原因69ポイントは全項目で一致しました。Web用DBは参照ハッシュと再構築時のメタデータを補正した後、統計3,412セルと主要14表に差分がありませんでした。
- 影響範囲のpytest 1,229件、専用PostgreSQLの11件、push前検査425件、pre-commit、記録の再現が通過しました。Chromiumで4視点映像、シーク、レビューJSONの出力も確認しました。

両PRの取り込みと親の続行指示を受けて、`main` で注釈の読み込みとWeb統計を再確認します。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3820,"head":"5b4147ffde7e2e713bf4a0617fab685cb83b3c66","verification":[{"status":"passed","summary":"ボール2D全184912カメラフレーム、イベント採用620件・除外293件・判定不能1885フレーム、終了原因69点で不一致0。代表3クリップの公開版イベント配列も一致"},{"status":"passed","summary":"専用DBで終了原因69点・統計3412セル・主要14表の補正後差分0。PostgreSQL統合テスト11件に合格"},{"status":"passed","summary":"実装HEADで影響範囲のpytest 1229件、push前検査425件、pre-commitが通過。Chromiumでレビュー画面を確認"},{"status":"passed","summary":"記録PR #3821のHEAD 16c56649a7acecf4f952acd79446c9b87bedde96 で実データ再現とknowledge検査が通過"}]}