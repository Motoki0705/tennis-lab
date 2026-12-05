# 親の判断: M2 の思考のサンプリングと、GPU 実行の開始

## 思考のサンプリング（提案を承認する）

固定 revision に `generation_config.json` がないため、同じ版のモデルカードにある思考の推奨設定を、明示的に固定して使う。
- temperature 1.0、top_p 0.95、top_k 20、presence_penalty 1.5、min_p 0.0、repetition_penalty 1.0
- seed 0、生成上限 65,536 は変えない。
- 設定値と出典（固定版モデルカードの URL）を、実行記録と knowledge に残す。暗黙の既定値に頼らず、`SamplingParams` にすべて明示する。
- 4 件の関門は指示どおり。presence_penalty で tool call の引数が崩れるなど、関門を満たさない場合は、本番に進まず生出力の例を添えて `needs_parent` で返す。

非思考（A0・A1）は `temperature=0` のままにする。

## VPN

人間に VPN の再接続を依頼した。このターンの最初に `scripts/meiji_ia.py doctor` の network の項目で接続を確かめる。
- つながっていれば、前の指示の 2〜4 の段階に進む。
- つながっていなければ、GPU の作業は始めずに `needs_parent` で返す。

ほかの指示は変えない。
