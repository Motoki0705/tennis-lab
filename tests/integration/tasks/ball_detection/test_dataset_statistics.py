import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.dataset_statistics import (
    StatisticsConfig,
    compute_dataset_statistics,
)
from src.tasks.ball_detection.dataset_statistics.inputs import annotation_details
from src.tasks.ball_detection.visualization.inference.service import DetectionService
from src.tasks.ball_detection.visualization.review.statistics import (
    StatisticsService,
    statistics_router,
)
from src.tasks.base.visualization.detection.web import create_detection_app
from src.utils.checksum import dual_sha256
from tests.support.tasks.ball_detection.web import ball, frame, write_web_clip


@pytest.fixture
def dataset(tmp_path: Path):
    root = write_web_clip(tmp_path / 'data/ball_detection/web', 'chat_annotation/game__clip',
                            [frame(i, ball(xy=(20., 20.))) for i in range(40)])
    return tmp_path, root


def test_statistics_http_lifecycle_scope_assets_and_origin(dataset):
    project, _ = dataset
    backend = DetectionService(project)
    statistics = StatisticsService(project, project / 'data', None)
    app = create_detection_app(backend, task='ball_detection', mode='review', service_config={},
                               review_router=statistics_router(statistics), statistics_ui='/statistics-static/panel.mjs')
    try:
        with TestClient(app) as client:
            assert client.get('/api/catalog').json()['statistics_ui'] == '/statistics-static/panel.mjs'
            settings = client.get('/api/statistics/config').json()
            assert client.get('/statistics-static/panel.mjs').status_code == 200
            for name in ('plot_base.mjs', 'plots.mjs', 'dashboard.mjs'):
                assert client.get(f'/statistics-static/{name}').status_code == 200
            assert client.get('/statistics-static/secret.py').status_code == 404
            body = dict(dataset='web', settings=settings)
            assert client.post('/api/statistics/jobs', json=body, headers={'Origin': 'http://elsewhere'}).status_code == 403
            invalid = dict(body, settings=dict(settings, strides=None))
            assert client.post('/api/statistics/jobs', json=invalid).status_code == 422
            response = client.post('/api/statistics/jobs', json=body)
            assert response.status_code == 202
            identifier = response.json()['id']
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                status = client.get(f'/api/statistics/jobs/{identifier}').json()
                if status['state'] not in ('running', 'pending'):
                    break
                time.sleep(.02)
            assert status['state'] == 'complete', status
            overview = client.get(f'/api/statistics/jobs/{identifier}/result').json()
            assert overview['groups']['all']['clip']['pooled']['counts']['frames'] == 40
            assert len(overview['clips']) == 1
            detail = client.get(f'/api/statistics/jobs/{identifier}/clip', params={'scene': 'web::chat_annotation/game__clip'})
            assert detail.status_code == 200 and len(detail.json()['times']) == 40
            assert client.get(f'/api/statistics/jobs/{identifier}/clip', params={'scene': 'tracknet::chat_annotation/game__clip'}).status_code == 422
            assert client.get('/api/statistics/jobs/unknown').status_code == 404
    finally:
        statistics.close()


def test_raw_text_and_interpolation_support_require_matching_digest(tmp_path):
    from dataclasses import replace
    rows = [frame(i, ball()) for i in range(40)]
    rows[10] = replace(frame(10,ball("interpolated",support=(9,11))),notes="背景との重なり")
    root = write_web_clip(tmp_path/"web","chat_annotation/source__clip",rows,issues=("イベント位置が未確定",))
    store = BallDataset(root,"web")
    meta = store.clips[0]
    details = annotation_details(store.read_clip(meta.clip_id))
    assert details.notes == {10:"背景との重なり"} and details.endpoints == {10:(9,11)}
    assert details.issues == ("イベント位置が未確定",)
    moved = tmp_path/"relocated"
    shutil.copytree(root,moved)
    assert annotation_details(BallDataset(moved,"web",expected_digest=store.digest).read_clip(meta.clip_id)) == details
    (root/meta.annotation).write_bytes(b"{}")
    with pytest.raises(ValueError,match="SHA-256"):
        store.read_clip(meta.clip_id)


def test_pose_integrity_and_frame_alignment(dataset):
    project, root = dataset
    store = BallDataset(root,"web")
    poses = project / 'data/poses'
    poses.mkdir()
    artifact = poses / 'pose.npz'
    points: NDArray[np.float32] = np.full((40, 1, 17, 3), .9, np.float32)
    points[..., :2] = 20
    observed: NDArray[np.bool_] = np.ones((40, 1), bool)
    boxes = np.tile([0, 0, 40, 40], (40, 1, 1)).astype(np.float32)
    np.savez(artifact, keypoints=points, observed=observed, boxes_xyxy=boxes,
             player_ids=np.array(['p1']), frame_index=np.arange(40), pts=np.arange(40),
             raw_track_ids=np.ones((40, 1), np.int64), detection_rows=np.arange(40)[:, None])
    review = poses / 'review.json'
    raw_tracks_sha256 = 'fixture-raw-tracks'
    review.write_text(json.dumps(dict(status='approved', clip_id=store.clips[0].clip_id,
                                     raw_tracks_sha256=raw_tracks_sha256)))
    manifest = dict(schema='ball_detection_player_poses.v1', coordinate_system='stored_jpeg_pixels',
                    ball_dataset=dict(directory=str(root),digest=store.digest),
                    clips=[dict(clip_id=store.clips[0].clip_id, pose_status='approved', file=artifact.name,
                                sha256=dual_sha256(artifact), raw_tracks_sha256=raw_tracks_sha256,
                                review_file=review.name, review_sha256=dual_sha256(review))])
    (poses / 'manifest.json').write_text(json.dumps(manifest))
    report = compute_dataset_statistics(store, [store.clips[0].clip_id], StatisticsConfig.shipped(), project_root=project, pose_directory=poses)
    assert report['pose_available_clips'] == 1
    assert report['groups']['all']['clip']['pooled']['distributions']['pose/left_wrist/speed']['max'] == 0
    with artifact.open('ab') as out:
        out.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        compute_dataset_statistics(store, [store.clips[0].clip_id], StatisticsConfig.shipped(), project_root=project, pose_directory=poses)


def test_changed_dataset_during_computation_is_rejected(dataset):
    project, root = dataset
    store = BallDataset(root,"web")
    def changed(completed, total):
        with (root / 'clips.jsonl').open('a') as out:
            out.write(' ')
    with pytest.raises(ValueError, match='changed during'):
        compute_dataset_statistics(store, [store.clips[0].clip_id], StatisticsConfig.shipped(), project_root=project, progress=changed)
