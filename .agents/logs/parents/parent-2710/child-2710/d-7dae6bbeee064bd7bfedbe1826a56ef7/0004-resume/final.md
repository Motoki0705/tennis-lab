規約テスト113件が通り（pytest 18.68秒、全体22.12秒）、[ドラフトPR #3194](https://github.com/Motoki0705/tennis-lab/pull/3194) に `204811e03e0f0011caf7907021f9fe7889a5482f` をpushしました。PR本文に実測結果を追記し、CIの起動も確認しました。

独立uv環境でtorch `2.9.1+cu130` とtorchvision `0.24.1+cu130` を確認し、W1のカメラ・粒子処理がCPUで動作しました。sm_120向けwheelは共有メモリの割当待ちです。GPU消費は **0 GPU時間** で、wheelの検証後に共有queueへsmokeを登録します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T012636Z_ed5cea70c579_i2710-w1-wheel"]}}