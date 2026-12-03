**#2874のmerge版で、validation 11 clipの22配列がすべて一致しました。** 002・012・022・023・024・029・032・033・045・047・063の各clipで、`heading_score_mask` と `reference_heading_rad` のdtype・shape・行順・SHA-256を照合しました。正式maskは28,483行で、validationの判定は **向きE0、E3省略、補完候補E5** です。 [配列ごとの照合結果](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/turn5-parity/parity.json)

main `5d7932225e3406ab3aa8b82aedba604483d81c2b` を衝突なく取り込みました。ターン3の版、PRのmerge時HEAD、main、作業branchの実ファイルで、以下のSHA-256が一致しました。 [PR #2874](https://github.com/Motoki0705/tennis-lab/pull/2874)

| ファイル | SHA-256 |
|---|---|
| `heading.py` | `f115770428af65998dce0eb47bcc3d0ac626eed4ca1b61706acc8c7021f0d678` |
| `stages.py` | `b368a83c53986cd518a4c1795cb30ee1b27734ae3a4a23d5798cdf1bf44b6aaf` |
| 比較CLIの`src`コード全体 | `c11bca37007d3062f357b57102946cdade678b6ddf9ea2945fe08f47e60281e8` |

mask契約は `08bff9311183555ade7423b68dea5984672f63fe` です。鼻と両耳で向きの符号を決めたSMPL正面基準の2π周期ラジアンを使い、強い参照があり左右交換疑いのない行を採点します。結合キーはclip ID・raw player ID・元frame・clip内時刻・body segment IDです。 [契約とハッシュ定義](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/turn5-report.md)

| 更新した成果物 | SHA-256 |
|---|---|
| [validation記録](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/validation-record-draft.json) | `47e93ff80358a51df17dee35900240b97e19185c481afb22835609c0aab63896` |
| [記録の照合証拠](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/validation-record-draft-evidence.json) | `f17f3444c90ce3998f5054e4f7c2d02c65ca53fa06637397375f50aeb5cfc476` |
| [merge版の配列ハッシュ一覧](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/turn5-parity/heading-array-sha256.json) | `193939d34e1ff18249ccc19e0fcfa63e8e9c4f2d9034b56272989664e83106e7` |

固定manifestとmerge後のコードで、比較CLIの照合は `matched` でした。旧記録SHA、旧コードSHA、異なるmanifest SHA、E6設定変更はすべて拒否しました。**実testは未起動で、clip・指標は未読です。** 残る起動条件は、親による #2743 への事前登録です。

照合ジョブ `20261130T080353Z_d785515a9240_i2855-val-merged-heading-parity` は終了値0、サービス92.612秒、処理内84.352秒でした。既存テスト24件とpre-commitが成功し、担当branchの完全HEAD `4004ac4acaf086a8511c62695fb6c29200720387` をpushしてCIを起動しました。PRは未作成です。 [ジョブ記録](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/turn5-parity-job.json) · [子issueの証拠](https://github.com/Motoki0705/tennis-lab/issues/2855#issuecomment-7272544528) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46378881409)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}