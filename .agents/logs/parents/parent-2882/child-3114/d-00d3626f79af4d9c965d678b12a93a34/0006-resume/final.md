v4・v5 の `scene.npz` は、manifest の SHA-256 と一致した場合に同じファイルハンドルで P 軸を読むようにしました。同じモジュールのシーンインデックス、メタデータ、追跡記述子と配列には既存の照合があります。

`test_legacy_selected_rejects_swapped_scene_with_same_p_axis` の v4・v5 両ケースで、修正前の誤受理と修正後の拒否を確認しました。コミット `3c6bbca336480cf4ba9ef0429491c14519c5630f` で pre-commit と対象テスト48件が通過しました。

この HEAD で実データの7文書を前回の検証済み出力と比較するジョブと、push 前の規約テストを起動しました。結果を受けて同じ ready PR に反映します。 [PR #3139](https://github.com/Motoki0705/tennis-lab/pull/3139)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T163738Z_db71b434f6df_meiji-v6-identity-round2-replay","20261201T163738Z_355f8535fc7d_meiji-v6-identity-round2-prepush"]}}