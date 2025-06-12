
import torch.nn as nn
from monai.losses import FocalLoss
from utils.lovasz_loss import lovasz_softmax

class Loss(nn.Module):
    
    def __init__(self,
                 cls_loss_name: str = 'mlsm',
                 seg_loss_name: str = 'ce',
                 weight=None,
                 gamma: float = 1.0,
                 alpha: float = 0.25):
        super(Loss, self).__init__()
        # self.cls_loss_name = cls_loss.lower()
        self.seg_loss_name = seg_loss_name

        # --- Classification loss setup --- 
        if cls_loss_name == 'ce':
            self.cls_loss_fn = nn.CrossEntropyLoss(weight=weight) 
        elif cls_loss_name == 'focal':
            self.cls_loss_fn = FocalLoss(
                                        to_onehot_y=False,
                                        use_softmax=True,
                                        gamma=gamma,
                                        alpha=alpha,
                                        reduction='mean'
                                    )
        else:
            self.cls_loss_fn = nn.MultiLabelSoftMarginLoss(weight=weight)
            print("Using MLSM for classification\n")
        # --- Segmentation loss setup ---
        if seg_loss_name == 'ce':
            self.seg_loss_fn = nn.CrossEntropyLoss(weight=weight)
        elif seg_loss_name == 'focal':
            self.seg_loss_fn = FocalLoss(
                                        to_onehot_y=True,
                                        use_softmax=True,
                                        gamma=gamma,
                                        alpha=alpha,
                                        reduction='mean'
                                    )
        elif seg_loss_name == 'lovasz':
            # called lovasz_softmax directly in forward
            self.seg_loss_fn = None
        else:
            raise ValueError(f"Unsupported seg_loss: {seg_loss_name}")

    def forward(self, cls_logits, seg_logits, cls_label, seg_label):
        # --- Classification loss ---
        if isinstance(self.cls_loss_fn, nn.CrossEntropyLoss):
            # Convert one-hot/probabilistic label to integer class index
            if cls_label.ndim > 1 and cls_label.size(1) > 1:
                cls_label = cls_label.argmax(dim=1)
        cls_loss = self.cls_loss_fn(cls_logits, cls_label)

        # --- Segmentation loss ---
        if seg_logits is None:
            seg_loss = 0.0
        else:
            if self.seg_loss_name == 'lovasz':
                # lovasz_softmax expects logits [B,C,H,W] and labels [B,H,W]
                seg_label = seg_label.unsqueeze(1)
                # print(seg_label.shape)
                seg_loss = lovasz_softmax(seg_logits, seg_label)
            elif self.seg_loss_name == 'focal':
                seg_label = seg_label.unsqueeze(1)
                seg_loss = self.seg_loss_fn(seg_logits, seg_label)
            else:
                seg_loss = self.seg_loss_fn(seg_logits, seg_label.squeeze(1))


        return cls_loss, seg_loss
