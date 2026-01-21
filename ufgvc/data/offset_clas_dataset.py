from fastclas import ClasDataset
class OffsetClasDataset(ClasDataset):
    def __init__(self, label_offset, *args,**kws):
        super().__init__(*args,**kws)
        self.label_offset=label_offset
    def __getitem__(self, index):
        ret=super().__getitem__(index)
        ret["targets"]+=self.label_offset
        return ret