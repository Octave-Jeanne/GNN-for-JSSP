def collate_function(batch):
    """
    Custom collate function to override PyTorch's collate_fn which does 
    not support batches of custom python objects.
    """
    return batch