A0のcheckpoint保存を一時ファイルへの直接書き込みと原子的な置き換えに変更しました。5条件で同じ保存方式を使います。CPUテストは26件合格し、実際の10更新checkpointでもモデルの569テンソル、246件のoptimizer state、更新数、乱数状態が保存前後で一致しました。

固定した同じ重みでの4 worker・0 worker比較、本番の1,200更新fit、実valを依存付きで登録しました。比較で入力と指標が一致し、ホスト8 GiB・GPU 13 GiB以内で完走した場合に本番へ進みます。両方が通れば元の4 workerを使います。実testは5条件がそろった時点で評価します。

ローカルHEADは `0d510ac6c9d23bf8a134f9ebe90694088a66ed4f` です。規約テストの成功を確認してから既存PRへpushし、本文を更新します。 [PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T174420Z_bd871fe0aac9_court-weather-sun-prepush-direct-checkpoint"]}}