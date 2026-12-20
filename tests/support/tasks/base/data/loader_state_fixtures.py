from torch.utils.data import DataLoader


def _epoch(data):
    return list(
        DataLoader(
            list(range(11)),
            shuffle=True,
            generator=data.loader_generator("train"),
            batch_size=None,
        )
    )
