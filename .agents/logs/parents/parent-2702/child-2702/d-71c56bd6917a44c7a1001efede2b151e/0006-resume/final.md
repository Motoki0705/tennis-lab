DINOv3を統合したHEAD `829cda0d08fde4b5347a26e28a565d8f7c31266a` をpushし、[PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197) の本文を更新しました。関連テスト118件、push前の規約テスト121件が成功し、CIも起動しました。両モデルのB=1 ONNX複製と固定評価・速度manifestのSHA-256を照合済みです。

投入直前の `status` と `list` で、[#2707](https://github.com/Motoki0705/tennis-lab/issues/2707) の `temporal-detector-baseline-speed` が共有GPUの専有枠を使用中でした。Co-DINO第1段の投入は0件です。共有queueが空いた時点で、投入の継続指示をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}