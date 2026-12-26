import pytest

from tests.support.gpu_video import let_ffmpeg_use_the_gpu


@pytest.fixture(autouse=True)
def gpu_for_ffmpeg(request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker("cuda") is not None:
        let_ffmpeg_use_the_gpu()
