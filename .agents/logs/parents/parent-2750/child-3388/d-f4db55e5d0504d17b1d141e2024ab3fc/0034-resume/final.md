M4思考の計測を **LSF 3514** に投入しました。runは `20261204T051122Z-6c85`、評価HEADは `47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9` です。A100排他・`-n 1`・上限75分で、先行ジョブの順番に従います。[投入・計測条件 #3388](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7402131912)

3501では推論中の41サンプルすべてでGPUカーネル稼働率が100%でした。CPUの律速箇所を判断するため、今回はGPU・プロセス別CPU・vLLMの統計を1秒間隔で照合します。このA100ではGPMが利用できないため、GPU側で取得できるのはカーネル稼働率とメモリアクセス活動率です。SM占有率とピーク帯域に対する使用率は欠測として扱います。[NVIDIA NVMLの指標定義](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html)

同時実行数とバッチ上限の比較は1回のモデル読み込みで行います。MTPありは同じジョブ内で別に初期化し、ウォームアップを除いた区間で速度を比較します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T051131Z_246f46421f93_eval-3388-watch-m4-profile"]}}