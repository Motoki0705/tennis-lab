W1・W2共通の遮蔽proxyをCPUで作成しました。共有PLYは721,328面で、SHA-256は `6bf532ad3c0050845be4896fe743c69b64e11cd336464ac333ab064de49aa448` です。W1は32視点の深度manifestを読み、W2は同じPLYを参照できます。 [共有manifest](https://github.com/Motoki0705/tennis-lab/blob/4388f11923571d28685ce3aa51239a0c5ad914cc/outputs/court_detection/campaign/weather-sun-ablation-v1/weather-shared-proxy-v1/proxy-manifest.json)

- 床は5,888,224画素すべてに命中し、解析平面との絶対誤差はp95 **0.00118 mm**、最大0.01069 mmでした。ネット帯で構造物への命中は0件でした。W1とW2のCPUレイキャストでhit／missは全画素一致しました。
- 霧の16視点では、有限の遮蔽上限を持つ画素が55.28%から72.93%に増えました。CPUピークRSSは1.36 GiBで、GPU消費の累計は0.0494 GPU時間です。
- CPUテスト39件が成功し、共有PLYと深度・分類各32枚の再生成でSHA-256の一致を確認しました。弱・中の確定と正式な天候画像QAはW2のSDS方針の決定後です。

ローカルHEADは `4388f11923571d28685ce3aa51239a0c5ad914cc` です。push前の規約テストが共有メモリ枠を待っています。成功後に [draft PR #3194](https://github.com/Motoki0705/tennis-lab/pull/3194) へpushし、本文に証拠を追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T031230Z_18a8cd8a0eda_i2710-w1-shared-proxy-prepush"]}}