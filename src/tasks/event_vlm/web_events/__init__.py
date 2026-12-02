"""Web tennis contact-event annotation."""

PARTIAL_DATASET_SCHEMA = "web_event_dataset_partial.v1"
SPLIT_SCHEMA = "web_event_split.v1"
SPLIT_DIRECTORIES = {"train": "sft/train", "val": "sft/val", "test": "evaluation/test"}
SPLIT_USES = {
    "train": "sft_training",
    "val": "sft_validation",
    "test": "evaluation_only",
}
