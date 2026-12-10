補足（Issueにない事情）:
- #4068（登録簿・来歴・重み準備）が並行して `src/tasks/event_vlm/serving/registry/` と `src/utils/provenance/` を実装し、`serving/__init__.py` と `serving/README.md` の骨格も #4068 が作る。この子は engine/・gateway/・fidelity.py を担当し、README は #4068 のマージ後に自分の節を追記する。登録簿APIは #4068 の子issueコメントに出る要約に合わせる。
- repo の `.venv` には vLLM が入っていない。ローカル用の vLLM 0.34.0 環境は、worktree を消しても残る場所に作り（場所はREADMEに明記）、人間と C4（UI接続）が同じ手順で使えるようにする。RTX 5060 Ti（Blackwell）で動く wheel・CUDA の組み合わせを確かめ、実測を残す。
- M2 の重みはローカルに未取得。m2-base は Hugging Face の固定 revision を取得して使う。学習済み3モデルの重みは #4068 の成果を待つ。
- val 64件の L3 照合はGPUを長く使うので、training queue のジョブとして投入し、結果を待つ間は `waiting` で返す。
