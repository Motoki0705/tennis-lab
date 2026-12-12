**親の判断が必要です。** [#4511の検証結果](https://github.com/Motoki0705/tennis-lab/issues/4511#issuecomment-7657482372)に20理由の比較と残存原因を記録しました。

HEAD `abf9aaa77` で保存済みの全69クリップを再集計し、strict はmainの3,304セルと完全一致しました。最善推定では12理由が0件になり、保留ありのセルは2,777件から2,480件に減りました。

判断をお願いしたいのは次の3点です。

- **終了原因20ポイント・56セル**。系列の確定値・候補・台帳予測がすべて空です。勝者と整合する局所仮説9件の採用と、残り11件の扱いを決める必要があります。
- **自陣バウンド6打球・ネット停止2打球**。前者を失敗として率に計上し、後者を `net_error` とする案です。
- **ポイント外バウンド1サーブ**。後続の採用済みバウンドによる幾何再判定を上流で行うか、保留を残すかの判断が必要です。

現HEADの単体106件とpre-commitは合格しました。追加規則の適用、push、PR作成は判断待ちです。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":null,"head":"abf9aaa77ad560cccb4084752cb36e5516d762ed","verification":[{"status":"passed","summary":"現HEADで単体106件とpre-commitのRuff・mypyに合格"},{"status":"passed","summary":"mainの保存入力で再集計しstrict全3304セルの差分0件。最善推定の保留2480件、対象20理由中12理由が0件"},{"status":"failed","summary":"終了原因20ポイントに系列の推論値がなく56セル保留。自陣バウンド6件・ネット停止2件・ポイント外バウンド1件の扱いも親判断待ち"},{"status":"passed","summary":"修正前c20ebbf8bで実DBビルド、回帰915件、PostgreSQL25件、push前規約275件に合格。専用DB削除済み"},{"status":"not_run","summary":"現HEADのDB再構築、push前規約テスト、上流2件マージ後の再集計は未実行"}]}