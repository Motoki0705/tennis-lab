"""Checksum the tracked Wiki inputs without requiring a Git history in Unit."""

from hashlib import sha256

from tools.wiki_assets.sources import DEFAULT_REVISION, ROOT, Sources

# The Git-backed Integration checks the complete set against DEFAULT_REVISION.
INPUT_DIGESTS = {
    "knowledge/runs/run-fasthmr-camerahmr-pt16-speed/speed-summary.json": "ae2ca166ec843123c9fbbbb72dd8519cea11587306df379b6ced1b45677a45f6",
    "knowledge/runs/run-fasthmr-camerahmr-smoke/observations.json": "097bdfdfba9259b53e64641aec6f1395a4a37cf19330cc46a021a18c8bb2361f",
    "knowledge/runs/run-fasthmr-camerahmr-trt-export-probe/trt-export.json": "82b4324eea61003f814c90ca0138e5e5b86b919ed7cfe6baa250f7d4e3dfe7eb",
    "knowledge/runs/run-meiji-multiview-player-evaluation/publication.json": "b2d573b2eb1b4184cb13ffdb8d623567cc36f6f039cbc5005eb2bc717603973e",
    "knowledge/runs/run-meiji-multiview-player-evaluation/quality_counts.csv": "b8c627d66b186286397cbb5230152f8164b8ee9ffb3ef0bf12df44a43096cfd2",
    "knowledge/runs/run-meiji-player-model-comparison/comparison-evidence.json": "5151012936a7f561e19c90e1bc5d0166989f6b4942f8d9a60f5fa4a269a9fe7c",
    "knowledge/runs/run-meiji-player-model-comparison/conditions.csv": "423434643bfc4fdcb548667bfb180b0cef0d77d7043fef904f95845cfaa346f6",
    "knowledge/runs/run-meiji-player-model-comparison/joint-speed/cases.csv": "c97e8bfea5a76bb5ba0092ccea000778648f2ad0fdf342029151088b483929f8",
    "knowledge/runs/run-meiji-topdown-pose-comparison/accuracy.csv": "c48d6b30dd43f2f6084f12e50f72d88b2a8f429a9fe6371f025adf3d32260c9e",
    "knowledge/runs/run-meiji-topdown-pose-comparison/comparison.csv": "8db41414d8a7935cd12a192a49365ec6c21bc4b7bf35b8feed8b9f9a5ec0980f",
    "knowledge/runs/run-meiji-topdown-pose-comparison/difficulty_pt32.csv": "cbc79cca61e5df118446303ff191eb2258c24074ad85d6b3b489cfc252557da1",
    "knowledge/runs/run-meiji-topdown-pose-comparison/sapiens2_attempts.json": "e0a35b7cade604667a9e08b24116025f986469199e2f1ad18377355c37a749e2",
    "knowledge/runs/run-person-model-speed-baseline/cases.csv": "5246fd0c2fca302681f4bdf6f784f1442e16e93978edc7e5b62a1c480de74af1",
    "knowledge/runs/run-person-model-speed-baseline/timing-protocol.json": "39e362cb87c7c373f8c1ad25e5e28025aab89b1467be21ca3139c2fb456136a2",
    "knowledge/runs/run-person-model-speed-low-precision/cases.csv": "f6e11f5a5ecde39b29c4d7d2df2f6bdecdefcc8f4dbef7a9504a55a4b394d3cd",
}


def pinned_sources() -> Sources:
    def read(path: str) -> bytes:
        data: bytes = (ROOT / path).read_bytes()
        if sha256(data).hexdigest() != INPUT_DIGESTS[path]:
            raise ValueError(f"{path} differs from Wiki revision {DEFAULT_REVISION}")
        return data

    return Sources(DEFAULT_REVISION, read)
