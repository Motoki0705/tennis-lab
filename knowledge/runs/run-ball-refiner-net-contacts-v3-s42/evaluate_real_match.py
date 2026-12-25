"""Detect events on the 3D ball of the real match with one checkpoint and score them (CPU)."""
import hashlib, json, sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from src.tasks.ball_refiner_3d.inference.predictor import RefinerPredictor
from src.tasks.ball_refiner_3d.inference.scene import predict_scene_result_events
from src.tasks.ball_refiner_3d.post_training.dataset import MatchTrainingInputs
from src.tasks.ball_refiner_3d.post_training.scoring import score_clip, summary

checkpoint, output = Path(sys.argv[1]), Path(sys.argv[2])
torch.set_num_threads(2)
match = Path('data/tennis_multiview/matches/match_001').resolve()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
inputs = MatchTrainingInputs.load(match, sha(match / 'manifest.json'), sha(match / 'SHA256SUMS'))
predictor = RefinerPredictor.from_checkpoint(checkpoint, device='cpu') if hasattr(RefinerPredictor, 'from_checkpoint') else RefinerPredictor(checkpoint, device='cpu')
role = {c: r for r, ids in inputs.splits.items() for c in ids}
rows = []
for clip_id in inputs.clips:
    scene, _ = inputs.scene(clip_id); labels, _ = inputs.labels(clip_id)
    prediction, _ = predict_scene_result_events(predictor, scene, seed=42, fps_tolerance=0.06)
    for d in score_clip(prediction.event_probability[0].numpy(), labels, scene.fps):
        rows.append({'clip': clip_id, 'split': role[clip_id], **asdict(d)})
def recall(pick):
    found = Counter(r['outcome'] for r in rows if r['label'] and r['outcome'] in ('tp', 'fn') and pick(r['label']['subtype']))
    return [found['tp'], found['tp'] + found['fn']]
class R:  # summary() reads attributes
    def __init__(s, r): s.__dict__.update(r)
def scores(rs): 
    m = summary([R(r) for r in rs]); return {k: {n: (round(v, 4) if isinstance(v, float) else v) for n, v in b.items() if n in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1')} for k, b in m['by_class'].items()} | {'macro_f1': round(m['macro_f1'], 4)}
result = {
    'checkpoint_sha256': sha(checkpoint), 'manifest_sha256': sha(match / 'manifest.json'), 'clips': len(inputs.clips),
    'overhead_serve_recall': recall(lambda s: s == 'serve_overhead'), 'other_shot_recall': recall(lambda s: s not in ('serve_overhead', 'bounce') and s is not None and 'net' not in s),
    'all': scores(rows), **{split: scores([r for r in rows if r['split'] == split]) for split in ('train', 'val', 'test')},
    'recall_by_subtype': {s: recall(lambda x, s=s: x == s) for s in sorted({r['label']['subtype'] or '-' for r in rows if r['label']})},
}
output.write_text(json.dumps(result, ensure_ascii=False, indent=1)); output.with_suffix('.rows.json').write_text(json.dumps(rows))
print(json.dumps({k: result[k] for k in ('overhead_serve_recall', 'other_shot_recall', 'all', 'recall_by_subtype')}, ensure_ascii=False))
