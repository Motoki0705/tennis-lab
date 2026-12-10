`match_001` の移行と実データのWeb API照合が完了しました。標準APIで69クリップと依存鎖を検証し、非ID配列2,484件は採用済みexportと、自動連結276行はサイドカーと一致しました。`manifest.json` と `SHA256SUMS` は31,162ファイルを照合し、生成・検証ともに終了値0でした。

Web API照合も終了値0で、統計3,412セル、サーブ94試行、位置1,580行を確認しました。同じ集計v19の旧配置対照とは3,412セルすべての値と主要14表の行IDが一致しました。固定v18基準との差727セルは、旧配置のままv19で再構築した時点で再現しています。 [照合結果](https://github.com/Motoki0705/tennis-lab/issues/3784#issuecomment-7499734194)

分岐元 `2b0e7d45d29b208bf6b7c64520c83477de53348d` の作業差分で、CPU回帰1,201件とPostgreSQL回帰39件が通りました。CPU回帰で失敗・エラーになった15件は過去の固定版実験に属し、再現手順を記録して固定版で関連21件の合格を確認しました。現行の関連テストは再検証で169件合格、1件スキップでした。変更ファイルのpre-commitも通過しました。実装PRと記録専用PRは未作成です。

親に判断を求める点は次の3つです。

- 同じ集計v19の旧配置対照を受入基準に使うか。
- 試合IDへの切り替えで変わるWeb一覧タイトルを許容するか。
- 旧クリップID対応を使う学習用入力3箇所を、試合形式へ移す範囲に含めるか。対象は `ball_refiner_3d` の後処理学習、`event_vlm` の予測入力と評価除外です。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":null,"head":null,"verification":[{"status":"passed","summary":"標準APIで69クリップと依存鎖を確認。非ID配列2484件と自動連結276行が一致し、manifestとSHA256SUMSの31162ファイルを検証"},{"status":"passed","summary":"実データのWeb API照合は終了値0。同一v19の対照と統計3412セルおよび主要14表の行IDが一致"},{"status":"failed","summary":"固定v18基準と統計727セルの値が異なる。同じ差を旧配置のv19で再現"},{"status":"passed","summary":"現行関連169件、PostgreSQL回帰39件、固定版実験21件、変更ファイルのpre-commitに合格"}]}