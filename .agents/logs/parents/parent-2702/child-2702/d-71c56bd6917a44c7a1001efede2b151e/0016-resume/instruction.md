# #2702 primary 第6ターン: push とworkspace 4 GiBジョブの投入

親が確認したこと:
- pre-push の規約テスト（job `20261202T000752Z_e8b3a6910065_codino-trt4-qualification-prepush`）は exit 0、121 件成功。
- 2026-12-02 09:10 時点で、共有 queue に実行中・待機中のジョブは無い。

自動再開は上限に達している。今後、待機が終わるたびに親が手動で再開する。

1. `cae3d7ae1698042b3a146d503b4d496044165bc8` までを push する。
2. 投入直前に、もう一度 `status` と `list` で queue が空いていることを確かめる。他のジョブが入っていれば投入せず、`needs_parent` で返す。
3. 空いていれば、準備した workspace 4 GiB の排他ジョブ（両モデルの build と、PT16 との逆順込みの parity）を投入し、job ID を `wait.kind: "queue"` で宣言して終える。

ジョブが queue にある間は、ジョブが使うファイルを変更しない。結果を受けた後の扱いは第5ターンの指示 2 と 3 のとおり。
