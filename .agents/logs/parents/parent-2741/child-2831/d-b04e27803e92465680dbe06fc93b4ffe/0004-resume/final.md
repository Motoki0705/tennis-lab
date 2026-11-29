PR #2837 のmajor 2件を、担当ブランチで修正しました。main を取り込んだ後のローカルHEADは `9c54c0a3b04e1054912e5e897a41f6a3046c7e67` です。

- `0a4b6131d` で三角測量と画像境界の判定を共有しました。平滑化前後の画面外出力を欠測として採点し、`out_of_frame` に件数を記録します。境界の内側・境界上・外側を確認するテストを追加しました。
- `9c54c0a3b` で両paired入口に幾何inventoryと `split` を必須にし、`summarize_cohort` と同じ適格集合を照合します。両側欠落・片側欠落・余分なclip・同数の別split混入を、両入口の8ケースで確認しました。

関連22件が9.42秒で通過し、両コミットでpre-commitのRuffとmypyが通過しました。構成監査を含む回帰一式と69件の幾何再生成を実行中です。結果を照合後、同じPRにpushします。 [PR #2837](https://github.com/Motoki0705/tennis-lab/pull/2837)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T051515Z_a25cc34d06ea_2831-major-regression","20261129T051515Z_530e0994f099_2831-major-geometry"]}}