B00のCOLMAPシーン、凍結済みの合成カメラ、36セルの太陽・天空光定義と共通JPEG変換をCPUで実装しました。統合ブランチをbaseに [draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) を作成し、CIの起動を確認しました。HEADは `82b5798e3362a244a2a1a831bfa23e167cd99058` です。

実B00の491カメラと217,407疎点を照合しました。画面内の最大投影差は **7.14×10⁻¹¹ px**、全ペアの最大z-depth差は **4.26×10⁻¹⁴ NHT単位**でした。合成視点は学習2,048、校正32、stress32の順序を保持しています。光源出力は円盤16方向・露出1.0で、8192×4096のfloat32 EXRを1枚生成しました。

| 出力 | SHA-256 |
|---|---|
| [scene/scene-manifest.json](https://github.com/Motoki0705/tennis-lab/blob/82b5798e3362a244a2a1a831bfa23e167cd99058/outputs/court_detection/campaign/weather-sun-ablation-v1/scene/scene-manifest.json) | `a81e98d6c2284fea3ef1e8e720a2f521f1f6bf12c2389a3f27de26745bee8816` |
| [lighting/lighting-manifest.json](https://github.com/Motoki0705/tennis-lab/blob/82b5798e3362a244a2a1a831bfa23e167cd99058/outputs/court_detection/campaign/weather-sun-ablation-v1/lighting/lighting-manifest.json) | `b32df9b9cc5e6511bea9a44f649d5e3d56880f884ce92cb18c4be6b21806f96d` |

CPUテストは新規14件・既存4件すべて合格し、push前の規約テストも113件合格しました。追加コードへの直接ruff・mypy検査も通過しています。公式レンダラーへの接続とGPU描画は、ライセンス確認後の工程です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}