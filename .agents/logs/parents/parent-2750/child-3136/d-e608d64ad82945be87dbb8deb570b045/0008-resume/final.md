停止時の台帳で、最終ラベルが保存されていたのは258件（train 180・val 41・test 37）でした。途中中断29件、工程失敗12件、未着手735件です。保存ラベルは3,514イベントで、裁定前の一次注釈と盲検監査の差異は832/3,550件（23.4%）でした。

中断分を含む837試行の観測下限は、入力409,409,628・出力14,292,894トークンです。試行時間の合計は113時間7分で、請求額は未取得です。

オフライン取りまとめを `c7cb31129864da1ba50a5c30d455354f929e40d2` にコミットしました。pre-commitと関連pytest 22件は通過しました。注釈用Codexの追加起動は0件です。

`data/event_vlm/web-events-v1` への固定処理とpush前の規約テストは、共有ローカル資源枠を待っています。結果を受け取ったら固定版のハッシュとsplitを照合し、[実装PR #3191](https://github.com/Motoki0705/tennis-lab/pull/3191) と [記録PR #3201](https://github.com/Motoki0705/tennis-lab/pull/3201) を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T042556Z_be519561bf29_i3136-offline-finalize","20261202T042850Z_c368bce79044_i3136-partial-prepush"]}}