# 旧クリップIDを使う学習入力

試合内のクリップIDを受け取る3箇所では、固定済みの外部成果が旧クリップIDを持つ。
`published_clip_id` が `match_001/clip_NNN` を `video_000/clip_NNN` へ対応させる。対象外の試合IDはエラーになる。

| 呼び出し元 | 外部入力と固定方法 | 旧配置への依存 |
| --- | --- | --- |
| `src/tasks/ball_refiner_3d/post_training/dataset.py` | 後処理学習の `post_train prepare` に公開シーンのディレクトリと `--manifest-sha256` を渡す。独立採点の6クリップは `--reference-labels` の下に置き、`--reference-pins-sha256` とpins内のラベル別SHA-256を照合する | 公開シーンの `manifest.json` が指す各クリップの `scene.json`、`scene.npz`、`scene.metadata.json`。独立採点の `video_000/clip_NNN/labels.json` は外部ラベルディレクトリにあり、pinsが公開シーンの元manifestを固定する |
| `src/tasks/event_vlm/dataset.py` | `generate` がCoverage R2 Sharedの `shared-s42` リプレイ成果を読む。 `--prediction-sha256`、manifest内の各予測のSHA-256、preparedデータと重みのダイジェスト、固定splitを照合する | リプレイの `manifest.json` と `predictions/video_000--clip_NNN.npz` のキーおよびヘッダーが旧IDを使う。リプレイは #2600 の固定済みprepared成果を参照する |
| `src/tasks/event_vlm/domain_corpus/evaluation_exclusion.py` | 評価除外は試合内val/testの `evaluation/splits.json`、イベント注釈、クリップ映像のSHA-256を記録する。指定する場合は外部教師JSON/JSONLもファイル単位でSHA-256を記録する | 評価除外の集合に旧IDを加え、旧IDを持つ外部例も除外する。 `run-i3146-tennis-domain-corpus-curation/plan.json` は試合内の入力を指定し、教師ファイル一覧は空。除外関数が旧公開ストアから直接読むファイルは0件 |

広域コーパスの `scripts/analysis/wide_domain_corpus.py` には、旧manifestとGTディレクトリの
設定を使う呼び出しがある。取り込んだmainにある呼び出しで、この作業で差分は生じていない。

固定した公開シーンと独立ラベルの追跡には、[準備済みデータの照合](../group-i2600-motion-fusion/verified-inputs.json)、
[リプレイ用の固定値](../group-i2600-motion-fusion/pins.json)、
[イベント採点の入力](../run-i2542-meiji-ball-events/inputs.json)を使う。
