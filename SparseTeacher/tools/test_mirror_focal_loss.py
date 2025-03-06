import torch
import torch.nn.functional as F

def mirror_sigmoid_focal_loss(pred,
                               target,
                               weight=None,
                               gamma_1=2.0,
                               gamma_2=2.0,
                               alpha=0.25,
                               thresh=0.5,
                               beta=1.0,
                               reduction='mean',
                               avg_factor=None):
    """Mirror Focal Loss (BRL) with binary cross entropy for hard negatives."""
    pred_sigmoid = pred.sigmoid()
    target = target.type_as(pred)
    
    # 计算原始的 Focal Loss
    px = (1 - pred_sigmoid) * target + pred_sigmoid * (1 - target) # px = 1- pt
    focal_weight = (alpha * target + (1 - alpha) * (1 - target)) * px.pow(gamma_1)
    original_focal_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none') * focal_weight
    
    # pt < thr 表示为 hard negetive，使用 Mirror Focal Loss 计算
    thresh = thresh[0] if isinstance(thresh, tuple) else thresh
    hard_negatives = ((1 - px) < thresh) & (target == 0)
    hard_neg_weight = alpha * (1 - px).pow(gamma_2)
    # Calculate the hard negative term
    hard_neg_term = F.binary_cross_entropy_with_logits(pred, 1 - target, reduction='none') * hard_neg_weight * beta
    
    # Initialize loss as original focal loss and then mask replace with hard neg term
    loss = original_focal_loss.clone()
    loss = torch.where(hard_negatives, hard_neg_term, loss)
    
    print(f'loss:{loss}')
    return loss

def py_sigmoid_focal_loss(pred,
                          target,
                          weight=None,
                          gamma=2.0,
                          alpha=0.25,
                          reduction='mean',
                          avg_factor=None):
    """PyTorch version of `Focal Loss <https://arxiv.org/abs/1708.02002>`_.

    Args:
        pred (torch.Tensor): The prediction with shape (N, C), C is the
            number of classes
        target (torch.Tensor): The learning label of the prediction.
        weight (torch.Tensor, optional): Sample-wise loss weight.
        gamma (float, optional): The gamma for calculating the modulating
            factor. Defaults to 2.0.
        alpha (float, optional): A balanced form for Focal Loss.
            Defaults to 0.25.
        reduction (str, optional): The method used to reduce the loss into
            a scalar. Defaults to 'mean'.
        avg_factor (int, optional): Average factor that is used to average
            the loss. Defaults to None.
    """
    # pred、target、pt、focal_weight、loss 的大小都为 torch.Size([1024,16])
    pred_sigmoid = pred.sigmoid()
    print(f'pred_sigmoid:{pred_sigmoid}')
    target = target.type_as(pred) # 由0和1组成
    pt = (1 - pred_sigmoid) * target + pred_sigmoid * (1 - target)
    print(f'px:{pt}')
    focal_weight = (alpha * target + (1 - alpha) *
                    (1 - target)) * pt.pow(gamma)
    loss = F.binary_cross_entropy_with_logits(
        pred, target, reduction='none') * focal_weight
    loss_c = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
    print(f'cross entropy:{loss_c}')
    print(f'loss:{loss}')
    return loss


if __name__ == '__main__':
    pred=[0.1, 0.3, 0.8, -0.5, 0.7]
    target=[0, 0, 1, 0, 0]
    gamma1=2
    gamma2=2
    alpha=0.25
    pred = pred if isinstance(pred, torch.Tensor) else torch.tensor(pred)
    target = target if isinstance(target, torch.Tensor) else torch.tensor(target)
    loss1=mirror_sigmoid_focal_loss(pred=pred,target=target,gamma_1=gamma1,gamma_2=gamma2,alpha=alpha)
    print("=================")
    loss2=py_sigmoid_focal_loss(pred,target)

