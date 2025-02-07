"""Module for the sequential dataset, which doesn't transfrom user sequences."""

from typing import Any, Callable, Optional

from ptls.data_load.augmentations import SeqLenLimit
from ptls.data_load.datasets.augmentation_dataset import AugmentationDataset
from ptls.data_load.utils import collate_feature_dict


class SequentialDataset(AugmentationDataset):
    """Simple dataset, which doesn't transfrom user sequences."""

    def __init__(
        self,
        data: Any,
        add_seq_len_limit: bool,
        max_seq_len: int,
        strategy: str,
        f_augmentations: Optional[list] = None,
        collate_fn: Optional[Callable] = None,
    ):
        """Initialize dataset.

        Args:
        ----
            data (Any):
                Data, compatible with ptls.datasets
            add_seq_len_limit (bool):
                if true, slice sequences according to max_seq_len and strategy
            max_seq_len (int):
                maximum len of sampled subsequence
            strategy (str):
                strategy of slicing sequence, if it is bigger that max_seq_len. Available options are 'tail', 'head' and 'random'.
            f_augmentations (list):
                post-slice augmentations list (callables, applied to feature dict).
                Defaults to None, for no augmentations
            collate_fn (callable):
                collate_fn argument for dataloader, defaults to None for collate_feature_dict
        """

        assert strategy in ["tail", "head", 'random']
        if add_seq_len_limit:
            augmentations = [SeqLenLimit(max_seq_len, strategy)]
            augmentations.extend(f_augmentations or [])
        else:
            augmentations = f_augmentations
        super().__init__(data, augmentations)
        self.collate_fn = collate_fn or collate_feature_dict