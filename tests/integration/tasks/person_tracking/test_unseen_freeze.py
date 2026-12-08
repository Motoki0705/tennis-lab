"""The reserved clips may only open after the exact person freeze was pushed."""
import importlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.utils.paths import PROJECT_ROOT


@pytest.fixture
def freeze_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / 'tests/benchmarks'))
    return importlib.import_module('person_unseen_freeze')


def test_freeze_requires_push_and_unchanged_manifest(freeze_module: Any, tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(['git', '-C', str(tmp_path), *args], text=True, stderr=subprocess.DEVNULL).strip()

    git('init', '-b', 'fixture')
    path = tmp_path / 'freeze.json'
    path.write_text(json.dumps({'schema': 'i964_person_freeze_v1', 'unseen_media_opened': False,
                               'unseen_labels_opened': False, 'scoring_batches': 0}))
    git('add', '.')
    git('-c', 'core.hooksPath=/dev/null', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
        'commit', '-m', 'freeze')
    commit = git('rev-parse', 'HEAD')
    remote = 'origin/frozen'
    with pytest.raises(subprocess.CalledProcessError):
        freeze_module.require_pushed(path, commit, root=tmp_path, remote=remote)
    git('update-ref', f'refs/remotes/{remote}', commit)
    assert freeze_module.require_pushed(path, commit, root=tmp_path, remote=remote)['scoring_batches'] == 0
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='changed'):
        freeze_module.require_pushed(path, commit, root=tmp_path, remote=remote)


def test_changed_source_or_checkpoint_stops_before_media(
    freeze_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / 'src').mkdir()
    code = tmp_path / 'src/config.yaml'
    code.write_text('fixed: true\n')
    weights = tmp_path / 'model.pth'
    weights.write_bytes(b'frozen checkpoint')
    external = tmp_path / 'dino'
    external.mkdir()
    manifest = {
        'source': freeze_module.source_hashes(tmp_path), 'assets': {'model': file_identity(weights)},
        'environment_files': [], 'person': {'association_config': file_identity(code)},
        'reservation': file_identity(code), 'generator': file_identity(code),
        'dino_source': {'root': str(external), 'files': {}}, 'packages': {},
    }
    monkeypatch.setattr(freeze_module, 'CODE', tmp_path)
    freeze_module.verify(manifest)
    weights.write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError, match='Frozen input'):
        freeze_module.verify(manifest)
    code.write_text('fixed: false\n')
    with pytest.raises(ValueError, match='source/config'):
        freeze_module.verify(manifest)


def test_published_freeze_uses_logical_paths_and_requires_local_binding(
    freeze_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def git(root: Path, *args: str) -> str:
        return subprocess.check_output(
            ['git', '-C', str(root), *args], text=True, stderr=subprocess.DEVNULL,
        ).strip()

    dino = tmp_path / 'third_party/DINO'
    dino.mkdir(parents=True)
    git(dino, 'init', '-b', 'fixture')
    git(dino, '-c', 'core.hooksPath=/dev/null', '-c', 'user.name=Fixture',
        '-c', 'user.email=fixture@example.invalid', 'commit', '--allow-empty', '-m', 'DINO')
    dataset = tmp_path / 'custom-match'
    reservation = dataset / 'annotations/player_association/unseen_protocol.json'
    reservation.parent.mkdir(parents=True)
    reservation.write_text(json.dumps({'clips': freeze_module.CLIPS, 'evaluation_attempts': 0}))
    weights = tmp_path / 'private-assets/model.pth'
    weights.parent.mkdir()
    weights.write_bytes(b'fixed weights')
    monkeypatch.setattr(freeze_module, 'enabled_model_assets', lambda runtime: {'person': weights})
    monkeypatch.setattr(freeze_module, 'source_hashes', lambda root: {})
    monkeypatch.setattr(freeze_module.importlib.metadata, 'version', lambda name: '1.0')
    common = tmp_path / '.git'
    git(tmp_path, 'init', '-b', 'fixture')
    check_output = subprocess.check_output

    def git_output(args: list[str], **kwargs: Any) -> Any:
        if args[-1] == '--git-common-dir':
            kwargs['cwd'] = tmp_path
        return check_output(args, **kwargs)

    monkeypatch.setattr(freeze_module.subprocess, 'check_output', git_output)
    target = tmp_path / 'freeze.json'
    report = tmp_path / 'private-report'
    freeze_module.freeze(tmp_path, dataset, report, target)

    published = target.read_text()
    assert str(tmp_path) not in published
    assert all(part not in published for part in ('private-assets', 'private-report', 'custom-match'))
    public = json.loads(published)
    assert public['schema'] == freeze_module.PUBLIC_SCHEMA
    assert public['assets']['person'] == {'path': 'person', 'sha256': file_identity(weights)['sha256']}
    assert public['reservation']['path'] == 'annotations/player_association/unseen_protocol.json'
    assert public['pipeline_config']['paths']['data_root'] == 'data'
    git(tmp_path, 'add', 'freeze.json')
    git(tmp_path, '-c', 'core.hooksPath=/dev/null', '-c', 'user.name=Fixture',
        '-c', 'user.email=fixture@example.invalid', 'commit', '-m', 'publish freeze')
    commit = git(tmp_path, 'rev-parse', 'HEAD')
    git(tmp_path, 'update-ref', 'refs/remotes/origin/frozen', commit)
    assert freeze_module.require_pushed(target, commit, root=tmp_path, remote='origin/frozen') == public
    local = freeze_module.bind_local_freeze(public)
    assert local['report'] == str(report)
    assert local['reservation']['path'] == str(reservation)
    freeze_module.verify(local)
    binding = freeze_module._local_binding_path(public)
    assert binding.parent == common / 'person-unseen-freezes'
    local['report'] = str(tmp_path / 'different-report')
    binding.write_text(json.dumps(local))
    with pytest.raises(ValueError, match='differs from the published freeze'):
        freeze_module.bind_local_freeze(public)
    binding.unlink()
    with pytest.raises(ValueError, match='requires its private local'):
        freeze_module.bind_local_freeze(public)
