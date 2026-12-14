修正前の実データ全1,250,861行を調査し、**不明・保留注記ともに0件**でした。#4569 の同値検査の結論は変わりません。

ローカル `59817bf95` に共通判定を実装しました。合成公開結果の frame 1〜4 が、両入口・3方針・全 split の18通りで正例・負例・masked・masked となることを確認しました。判定を個別に外す変異も検出できました。

旧 CI 2件は取消済みです。修正版の検証5 job を登録し、[担当 Issue](https://github.com/Motoki0705/tennis-lab/issues/4570#issuecomment-7666259136) に記録しました。このターンでは push していません。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261213T045322Z_81faca5ba17e_i4570-prepush-59817bf95","20261213T045322Z_664820dd5655_i4570-regression-59817bf95","20261213T045322Z_75e09f306d1b_i4570-counts-59817bf95","20261213T045323Z_56eb23484103_i4570-preview-cli-59817bf95","20261213T045323Z_c7c6f7908d37_i4570-contracts-59817bf95"]},"pr":4651,"head":"51ab998073c351e459ce83bba09c4c6b1a9ffc84","verification":[{"status":"passed","summary":"修正前のWeb 957242行、TrackNet 19835行、Meiji 273784行でunknown・blockingとも各0件"},{"status":"passed","summary":"ローカル59817bf95813d272be9aafea512ba069cd1f3d73で教師18通り、3種類の変異検出と復元後の合格を確認。ruff・mypy、Node 17件合格"},{"status":"not_run","summary":"旧CIは両方取消済み。修正版の検証完了・push後に全体CIを再比較する"}]}