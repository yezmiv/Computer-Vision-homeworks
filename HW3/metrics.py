import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from skimage.morphology import dilation, disk

TOLERANCE =2 #tollerance in pixels 

def compute_miou(pred, gt): #calcolate the intersection over union between the predicted segmentation and the ground truth segmentation 
    _, p = np.unique(pred, return_inverse=True)
    _, g = np.unique(gt, return_inverse=True)
    n_p, n_g = p.max() + 1, g.max() + 1
    
    inter = np.bincount(p.ravel() * n_g + g.ravel(), minlength=n_p * n_g).reshape(n_p, n_g)
    union = inter.sum(1, keepdims=True) + inter.sum(0, keepdims=True) - inter
    iou = inter / union
    
    rows, cols = linear_sum_assignment(iou, maximize=True) #match predicted labels to ground truth labels to maximize the total IoU
    return iou[rows, cols].sum() / n_g #penalize the humanregions that are not matched

def compute_ari(pred, gt):
    return adjusted_rand_score(gt.ravel(), pred.ravel())

def _boundary(seg):
    b = np.zeros(seg.shape, bool)
    b[:, :-1] |= seg[:, :-1] != seg[:, 1:] #compare each pixel with the pixel on the right
    b[:-1]  |= seg[:-1] != seg[1:] #compare each pixel with pixel below it 
    return b

def compute_boundary_f_score(pred, gt, tolerance=TOLERANCE):
    #extract the boundaries from the predicted segmentation and the ground truth segmentation
    pred_boundaries = _boundary(pred)
    gt_boundaries = _boundary(gt)

    #dilate the boundaries to create a tolerance area
    gt_boundaries_dilated = dilation(gt_boundaries, disk(tolerance))
    pred_boundaries_dilated = dilation(pred_boundaries, disk(tolerance))
    
    precision = np.sum(pred_boundaries & gt_boundaries_dilated) / (np.sum(pred_boundaries) + 1e-10)
    recall = np.sum(gt_boundaries & pred_boundaries_dilated) / (np.sum(gt_boundaries) + 1e-10)

    #calculate the F-score as the harmonic mean of precision and recall
    if precision + recall > 0:
        f_score = 2 * (precision * recall) / (precision + recall)
    else:
        f_score = 0.0
    return f_score

def evaluate(pred, gts): #average overr all the human annotations 
    return {
        "mIoU": np.mean([compute_miou(pred, g) for g in gts]),
        "ARI": np.mean([compute_ari(pred, g) for g in gts]),
        "Boundary F-score": np.mean([compute_boundary_f_score(pred, g) for g in gts]),
    }

if __name__ == "__main__": ###toglilo 
    gt = np.zeros((40, 60), int)
    gt[:, 30:] = 1
    perfect = evaluate(1 - gt, [gt])  # stesse regioni, ID scambiati
    assert all(np.isclose(v, 1) for v in perfect.values()), perfect
    empty = evaluate(np.zeros_like(gt), [gt])
    assert np.isclose(empty["mIoU"], 0.25) and empty["Boundary F-score"] == 0, empty
    print("Test delle metriche superati")
