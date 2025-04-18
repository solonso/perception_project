import torch.nn as nn
from monai.losses import FocalLoss


class Loss(nn.Module):
    def __init__(self, weight=None, use_focal=False, gamma=2.0, alpha=0.25):
        super(Loss, self).__init__()
        self.use_focal = use_focal
        self.mlsm_loss = nn.MultiLabelSoftMarginLoss(weight=weight)
        self.ce_loss = nn.CrossEntropyLoss(weight=weight)
 
        if self.use_focal:
            self.focal_loss = FocalLoss(
                to_onehot_y=False,
                use_softmax=True,
                gamma=gamma,
                alpha=alpha,
                reduction="mean"
            )

    def forward(self, cls_logits, seg_logits, cls_label, seg_label):
        if self.use_focal:
            cls_loss = self.focal_loss(cls_logits, cls_label)
        else:
            cls_loss = self.mlsm_loss(cls_logits, cls_label)

        seg_loss = self.ce_loss(seg_logits, seg_label) if seg_logits is not None else 0.

        return cls_loss, seg_loss
