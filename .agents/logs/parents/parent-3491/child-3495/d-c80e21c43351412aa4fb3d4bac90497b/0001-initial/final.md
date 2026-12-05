E002 を `codex/parent-3491-issue-3495-e002` の `2335251903a0e3456159982489820dd7873d81dc` にコミットしました。欠測区間を位置範囲で検査し、実測の着地への接続、ネット停止・通過、自陣への落下、返球なしの判定に適用しました。接触の可能性と判定境界の横断は別の理由で保留します。単体テスト213件と pre-commit が通りました。

train 47クリップで測定誤差を **0.12 m** に較正しました。B5 で削除した元の有効フレーム1,191件のうち、894件に位置範囲を出せ、そのうち **892件（99.78%）** が削除前の測定値を含みました。範囲外の2件は、異なる劣化率で削除された同じフレームでした。どちらもサーブ再開の連続性で保留され、局所判定は勝者を確定しませんでした。加速度上界の根拠と前提は [README](https://github.com/Motoki0705/tennis-lab/blob/2335251903a0e3456159982489820dd7873d81dc/src/tennis_scene/analytics/point_outcome/README.md) に記録しました。

固定 HEAD の baseline 再測定と B5 1% の baseline 計測を実行中です。最初の再測定は Python が `memfd_create` を持たず終了したため、匿名の共有メモリを使う形で再投入しました。baseline の一致確認後に、変更版の計測・比較と push を続けます。M1〜M4 と誤確定の差は計測待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T001202Z_f1093521c1bc_e002-baseline-train","20261205T001847Z_0c520d5e778e_e002-baseline-stress"]}}