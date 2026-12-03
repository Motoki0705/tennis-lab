PR [#3156](https://github.com/Motoki0705/tennis-lab/pull/3156) のレビュー修正で、69本の CPU 準備が成功しました。T2 の参照と配列ハッシュは前回と全件一致し、身体入力と代表視点の実行キーは全件更新されました。push 前の規約テストは286件通過しました。

GPU 成果物をマージ後も再利用できるよう、実行キーに影響する `src/utils/io.py` の変更を含む `main` を取り込みました。新 HEAD は `73d2b8fdc3ff57fb8ccac7e9aa787759d61a9c02` で、関連テスト43件が通過しています。

新 HEAD で CPU 準備と規約テストを再登録しました。完了後に HMR2・GVHMR の再計算を共有キューへ登録します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T031754Z_e2b6c6ece553_i3113-round1-main-prepare","20261202T031754Z_f5ec8165c43c_i3113-round1-main-prepush"]}}