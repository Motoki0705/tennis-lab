# Ball detection diagnostics

GPUを使うコマンドはすべて元repo共通training queueの`resource=all`で実行する。通常のpytest CPU suiteとは別に、実データを明示して起動する。

| module / script | 責任 |
|---|---|
| `jpeg_decode_probe.py` | 実JPEGのOpenCV/nvJPEG画素・MDD差分を計測 |
| `jpeg_prefetch_check.py` | 同期/非同期復号の画素・順序・教師・例外/終了処理を確認 |
| `architecture.py` | CNN候補のparameter/MAC数をmeta deviceで比較 |
| `detection_holdout.py` | Meiji holdoutの固定checkpoint比較 |
| `detection_evidence.py` | sceneへの検出証拠出力とload-only再開の契約確認 |

各scriptの`--help`を参照する。例：

```bash
PYTHONPATH=. .venv/bin/python tests/benchmarks/ball_detection/jpeg_decode_probe.py --help
```

固定BS一覧を順番に実行するshell、特定campaignのcase sweep、学習CLIを複製したsmoke入口は保守しない。
長系列とConvNeXtの保存・再開は `tests/integration/tasks/ball_detection/` で検証する。
過去の試行の正本はknowledgeのrun ID・commit・再現bundle。記録済みのコマンドは当時のcommitで実行する。
ベンチマークの少数窓の速度・loss低下を精度や長時間安定性の証拠と解釈しない。

`efficiency.py` supplies CUDA Events/synchronized wall phases, raw samples,
cold starts, memory/state bytes and explicit Conv/Linear/attention MAC contracts.
The fixed architecture matrix, reordered three-block execution and resume/Drive
persistence belong to the campaign under `knowledge/runs/`; this module does not
choose architecture conditions. MSDA sampling has a separate upper bound and
uncounted coordinate/memory operations, rather than being reported as zero.
