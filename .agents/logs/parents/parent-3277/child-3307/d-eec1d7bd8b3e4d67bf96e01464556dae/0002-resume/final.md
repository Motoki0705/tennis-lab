v6 validation 11 clip の CPU 基準は、mesh 可用率 **99.664651%**、消失 **46区間**、幾何参照と135°以上ずれた **22 player-frame**、frame をプールした heading P95 **17.337520°** でした。独立2回の再生では、全11指標の差と95%区間が厳密に0でした。

公開 SceneResult との比較では、有効 mask と棄却理由コードの差は0件、root 位置差の最大は約77 µmでした。v5 E0 は全11指標と幾何参照22配列が #2743 の記録に一致しました。

参照ハッシュをコミットし、HEAD は `8429756a13b843dd7252e804989b2920f6c99f4b` です。関連pytestは新規15件を含む61件が通過し、pre-commitも通過しました。最終HEADの規約テストと、参照の再生成・保存済み出力の再採点を起動しました。結果の確認後に push と ready PR 作成へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T010152Z_6ea7ea179ea4_i3307-final-verify"]}}