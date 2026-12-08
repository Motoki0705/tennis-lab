import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

old = Path('data/tennis_multiview/processed/meiji_4cam')
match = Path('data/tennis_multiview/matches/match_001')
release = old / 'benchmarks/multiview-v6'
old_runs = Path('../../../.worktree-outputs')
observations = old_runs / 'parent-2278-issue-2363-primary/i2363/i2363-all-v1/inputs/dataset/videos'
candidates = old_runs / 'parent-1739-issue-2444-primary/i2444'
candidate_stores = (
    'refine/qualified/meiji4', 'refine/timing/meiji4', 'acceptance/meiji4', 'eval/meiji4',
)
artifact_counts = Counter()
errors = defaultdict(list)
file_paths = {}
matches_by_role = Counter()
legacy_artifacts = Counter()
direct = Counter()
file_presence = Counter()
available_exports = Counter()
old_hash = Counter()

@lru_cache(maxsize=4096)
def read_document(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()

def references(value):
    if isinstance(value, list):
        for item in value:
            yield from references(item)
    elif isinstance(value, dict):
        if {'artifact_id', 'sha256', 'execution_key', 'schema', 'version', 'path'} <= set(value):
            ref_path = Path(value['path'])
            if 'components' in ref_path.parts:
                n = ref_path.parts.index('components')
                yield {**value, 'path': Path(*ref_path.parts[n:]).as_posix()}
        else:
            for item in value.values():
                yield from references(item)

manifest, manifest_sha = read_document(release / 'manifest.json')
for row in manifest['clips']:
    clip_id = row['clip_id']
    clip_name = clip_id.split('/')[1]
    match_clip = match / 'clips' / clip_name
    release_scene = (release / row['scene']['path']).parent
    scene, scene_sha = read_document(release_scene / 'scene.json')
    if scene_sha != row['scene']['sha256']:
        errors['scene index digest'].append(clip_name)
    stores = {
        'release': release_scene,
        'observations': observations / 'video_000/clips' / clip_name / 'annotations/tennis_scene',
        **{f'candidates:{name}': candidates / name / clip_id for name in candidate_stores},
        'dataset': old / 'dataset/videos/video_000/clips' / clip_name / 'annotations/tennis_scene',
    }
    stores.update({
        f'prior:{i}': release.parent / f'multiview-v{i}' / 'videos' / clip_id / 'scene'
        for i in range(1,6)
    })
    pending = [(ref, True) for ref in references([row, scene])]
    seen = set()
    while pending:
        ref, entry = pending.pop()
        ref_key = (ref['path'], ref['sha256'])
        if ref_key in seen:
            continue
        seen.add(ref_key)
        role = Path(ref['path']).parts[1]
        direct[role] += entry
        found = False
        mismatches = []
        for store_key, store in stores.items():
            path = store / ref['path']
            if not path.is_file():
                continue
            descriptor, digest = read_document(path)
            if digest != ref['sha256']:
                mismatches.append(store_key)
                continue
            if any(
                descriptor[k] != ref[r]
                for k, r in [('artifact_id','artifact_id'), ('execution_key','execution_key'),
                              ('output_schema','schema'), ('output_version','version')]
            ):
                errors['descriptor identity'].append([clip_name, role, ref['path']])
                break
            missing_arrays = [
                name for name in descriptor['arrays']
                if not (path.parent / name).is_file()
            ]
            if missing_arrays:
                mismatches.append([store_key, missing_arrays])
                continue
            found = True
            artifact_counts[role] += 1
            matches_by_role[(role, store_key)] += 1
            file_paths[f'{clip_name}/{ref["path"]}'] = [store_key, ref['sha256']]
            file_presence['arrays'] += len(descriptor['arrays'])
            if not entry:
                legacy_artifacts[role] += 1
            pending.extend((child, False) for child in references(descriptor))
            break
        if not found:
            errors['missing artifact'].append([clip_name, role, ref['path'], ref['sha256'], mismatches])
    for metadata_path in sorted((release_scene/'exports').glob('*/scene.metadata.json')):
        metadata,_ = read_document(metadata_path)
        selected = metadata_path == release_scene / scene['exports']['scene']['files']['metadata']['path']
        available_exports[(metadata['scene_schema_version'], selected)] += 1
    new, _ = read_document(match_clip / 'clip.json')
    for k_row, k_clip in [('frames','num_frames'),('fps','fps')]:
        if row[k_row] != new[k_clip]:
            errors['clip timebase'].append([clip_name, k_clip])
    ai, _ = read_document(match / 'ai_annotation/ball_events' / f'{clip_name}.json')
    old_media = {c['camera_id']:c['sha256'] for c in row['cameras']}
    if ai['media_sha256'] == old_media:
        old_hash['same annotation media pins'] += 1
    else:
        errors['annotation media pins differ'].append(clip_name)
    for f in scene['exports']['scene']['files'].values():
        if not (release_scene / f['path']).is_file():
            errors['selected export missing'].append(clip_name)

sidecar_dir = release.with_name('multiview-v6-identity') / manifest_sha / 'match_default'
links, links_sha = read_document(sidecar_dir / 'player_identity_links.json')
if set(row['clip_id'] for row in manifest['clips']) != set(link['clip_id'] for link in links['links']):
    errors['link clip ids'].append('automatic identity links differ in coverage')
summary = {
    'published_manifest_sha256': manifest_sha,
    'published_clips':len(manifest['clips']),
    'published_export_versions': {f'{k[0]}:adopted={k[1]}': v for k,v in sorted(available_exports.items())},
    'automatic_identity_links_sha256': links_sha,
    'automatic_identity_status_counts': Counter(link['status'] for link in links['links']),
    'array_files_with_descriptors': file_presence['arrays'],
    'artifact_reference_locations': {':'.join(k): v for k,v in sorted(matches_by_role.items())},
    'annotation_media_pins': old_hash,
    'errors': {key: len(value) for key,value in errors.items()},
}
print(json.dumps(summary, indent=2, ensure_ascii=False))
out = Path('outputs/scene-store-preflight')
(out / 'missing.json').write_text(json.dumps(errors, indent=2, ensure_ascii=False) + '\n')
(out / 'found.json').write_text(json.dumps(file_paths, indent=2, ensure_ascii=False) + '\n')
