**本番前検証は両条件とも通過しました。** 各4件が停止 ID `248046` で終わり、`submit_contact` を1回だけ呼びました。思考の4件は `<[local path]>` 直後に改行が2つあり、打ち切りは0件でした。1件で同じ時刻列が12回現れましたが、前後を確認し、フレーム割り当てを再検討する際の再掲と判断しました。

Drive と meiji-ia の生出力・指標の SHA-256 が一致し、厳格再採点でも保存済み指標を再現しました。スモークのGPU確保時間は合計796秒でした。[検証結果とハッシュ](https://github.com/Motoki0705/tennis-lab/issues/3506#issuecomment-7410848972)

非思考の val 848件は、実行 HEAD `eef420eb313c09f2b74333edd58f40a506b0ae0a` で独立ジョブを起動しました。最終確認時点では meiji-ia で作業ツリーを準備中です。非思考の完了確認後に思考の本番へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T115703Z_184460f0bd05_i3506-m4-nonthinking-val848"]}}