# 出自別の配布

`prepare_distribution(dataset, destination, clip_ids=...)` は指定した camera-clip の
注釈、JPEG、index、関連する同期・イベント文書を検証し、独立して開ける
[dataset](../datasets/README.md) を作ります。出力は元の dataset と重ならない未作成の絶対パスを指定します。
選択した clip は元の順序と split を保ち、Meiji では同期する全 camera を一緒に選びます。
`clip_ids` の省略で全件を配布します。戻り値は配布内容の SHA-256 digest です。
外部4件は録画単位で配布します。録画の clip を一部だけ選ぶと止めます（Ball-YOLO は全 part の clip で1録画）。
出自の文書 `source.json` は、選んだ録画の `outside_clips`（clip の外の原本の行）だけを残して書き直し、
`excluded` は原本全体の記録としてそのまま残します。全件の配布では元と同じ byte 列になります。

```python
from pathlib import Path
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.distribution import prepare_distribution

source = BallDataset(Path("data/ball_detection/web"), "web")
output = Path("outputs/share/web").resolve()
selected = [clip.clip_id for clip in source.split_clips("val")]
digest = prepare_distribution(source, output, clip_ids=selected)
BallDataset(output, "web", expected_digest=digest).verify()
```

ファイルは byte 単位でコピーし、配布先と元の画像の inode を分けます。
同じ内容を別の場所へ移した場合も digest で照合できます。
