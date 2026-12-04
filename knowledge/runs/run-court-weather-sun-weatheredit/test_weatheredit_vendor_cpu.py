import json
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture
def weatheredit() -> ModuleType:
    return cast(ModuleType, pytest.importorskip("court_weather_particles"))


def test_reads_shipped_weather_config_and_rejects_ambiguous_values(
    weatheredit: ModuleType, tmp_path: Path
) -> None:
    assert weatheredit.__file__ is not None
    source = Path(weatheredit.__file__).with_name("weather_config.json")
    config = weatheredit.read_weather_config(source)
    assert config["rain"]["nums"] == 30_000
    assert config["fog"]["nums"] == 700_000
    changed = tmp_path / "weather.json"
    changed.write_text(
        source.read_text().replace('"nums":30000', '"nums":30000,"nums":1')
    )
    with pytest.raises(ValueError, match="Duplicate"):
        weatheredit.read_weather_config(changed)
    config["rain"]["velocity"] = [0, True, 0]
    changed.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="finite weather parameter"):
        weatheredit.read_weather_config(changed)


def test_absolute_ticks_match_after_reordering_and_map_down_to_court(
    weatheredit: ModuleType,
) -> None:
    assert weatheredit.__file__ is not None
    config = weatheredit.read_weather_config(
        Path(weatheredit.__file__).with_name("weather_config.json")
    )
    args = ([-4, -6, 0], [4, 6, 5], np.eye(4), 1.0, "rain", "weak", 42, 200, 1.0, 1.0)
    episode = weatheredit.ParticleEpisode(config["rain"], *args)
    start, next_tick = episode.at_tick(0), episode.at_tick(1)
    step = next_tick.position - start.position
    np.testing.assert_array_equal(step[:, :2], np.zeros((len(step), 2)))
    # At the bottom wrap preserves overshoot, so the net modular step is still down.
    np.testing.assert_allclose((step[:, 2] + 5) % 5, 4.9, atol=1e-6)
    assert np.all(next_tick.scale > 0) and np.all(
        (next_tick.opacity >= 0) & (next_tick.opacity <= 1)
    )
    orientation = Rotation.from_quat(
        next_tick.quaternion_wxyz, scalar_first=True
    ).as_matrix()
    assert np.all(orientation[:, 2, 1] < -0.9)
    episode.at_tick(99)
    restarted = weatheredit.ParticleEpisode(config["rain"], *args)
    for name in start.__dataclass_fields__:
        same_tick = getattr(next_tick, name)
        np.testing.assert_array_equal(same_tick, getattr(episode.at_tick(1), name))
        np.testing.assert_array_equal(same_tick, getattr(restarted.at_tick(1), name))


def test_fog_sampling_digest_ignores_array_storage_order(
    weatheredit: ModuleType,
) -> None:
    vendor_render = pytest.importorskip("court_weather_render")
    assert weatheredit.__file__ is not None
    config = weatheredit.read_weather_config(
        Path(weatheredit.__file__).with_name("weather_config.json")
    )
    episode = weatheredit.ParticleEpisode(
        config["fog"],
        [-4, -6, 0],
        [4, 6, 5],
        np.eye(4),
        1.0,
        "fog",
        "weak",
        42,
        200,
        1.0,
        1.0,
    )
    state = episode.at_tick(11)
    row_major = replace(
        state, quaternion_wxyz=np.ascontiguousarray(state.quaternion_wxyz)
    )
    column_major = replace(
        state, quaternion_wxyz=np.asfortranarray(state.quaternion_wxyz)
    )
    assert not column_major.quaternion_wxyz.flags.c_contiguous
    expected = vendor_render._sampling_digest(row_major)
    assert vendor_render._sampling_digest(column_major) == expected
    assert vendor_render._sampling_digest(state) == expected


def test_constant_opacity_rule_changes_alpha_without_changing_particle_motion(
    weatheredit: ModuleType,
) -> None:
    assert weatheredit.__file__ is not None
    config = weatheredit.read_weather_config(
        Path(weatheredit.__file__).with_name("weather_config.json")
    )
    shared = (
        config["fog"],
        [-4, -6, 0],
        [4, 6, 5],
        np.eye(4),
        1.0,
        "fog",
        "weak",
        42,
        200,
        1.0,
    )
    baseline = weatheredit.ParticleEpisode(*shared, 1.0).at_tick(11)
    derivative = weatheredit.ParticleEpisode(*shared, 0.75, "optical_depth").at_tick(11)
    np.testing.assert_array_equal(baseline.position, derivative.position)
    np.testing.assert_allclose(
        derivative.opacity, 1 - (1 - baseline.opacity.astype(float)) ** 0.75, atol=1e-8
    )
    with pytest.raises(ValueError, match="opacity"):
        weatheredit.ParticleEpisode(*shared, 1.0, "unknown")


def test_vendor_camera_matches_pinhole_with_skew_and_offcentre_principal_point(
    weatheredit: ModuleType,
) -> None:
    vendor_render = pytest.importorskip("court_weather_render")
    k = np.array([[88, 4, 18], [-1.7, 95, 49], [0, 0, 1]])
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", 0.42).as_matrix()
    pose[:3, 3] = [0.5, -0.2, 0.1]
    width, height = 102, 118
    _, view, projection = vendor_render.camera_matrices(k, pose, width, height, 0.1, 10)
    camera = np.array([0.35, -0.1, 2.0, 1.0])
    world = pose @ camera
    np.testing.assert_allclose(world @ view, camera, atol=1e-6)
    clip = world @ projection
    raster = ((clip[:2] / clip[3] + 1) * [width, height] - 1) / 2
    np.testing.assert_allclose(raster, (k @ camera[:3])[:2] / camera[2], atol=1e-6)
