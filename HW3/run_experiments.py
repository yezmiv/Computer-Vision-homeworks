import os
import time
import json
import argparse
import numpy as np
import pandas as pd
import warnings
import random
from dataset_utils import list_images, load_image, load_ground_truths
from clustering import METHODS, get_features, run_clustering, to_k_regions
from metrics import evaluate
from skimage.measure import label

warnings.filterwarnings("ignore") #ignore the warning
SEED = 42
def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)

def segment_image(img, method, k, lambda_weight): #execute the segmentation and return the label map and the time taken
    start_time = time.perf_counter() #star measure the time
    features, lab_img = get_features(img, lambda_weight=lambda_weight) #extract the feature
    raw_labels = run_clustering(features, method, k, seed=SEED)
    
    #post-processing merge regions to obtain exactly k regions 
    cluster_map = raw_labels.reshape(img.shape[:2])
    final_labels = to_k_regions(cluster_map, lab_img, k)
    
    runtime = time.perf_counter() - start_time #the total time
    return final_labels, runtime

def tune_parameters(split="val"): #find the best hyperparameters on the validation set
    print("start the tuning for validation set")
    img_names = list_images(split)[:20] #use only 20 for faster tuning
    k_values = [5, 10, 15]
    lambdas = [0.25, 0.5, 1.0]
    results = []

    for name in img_names:
        img = load_image(split, name)
        gts = load_ground_truths(split, name)
        
        for method in METHODS:
            for k in k_values:
                for lw in [None] + lambdas:#if lw is none then its color-only 
                    f_type = "Color-Only" if lw is None else "Color+Spatial"
                    seg, _ = segment_image(img, method, k, lw)
                    metrics = evaluate(seg, gts)
                    results.append({'Method': method,
                                    'K': k,
                                    'Lambda': lw,
                                    'Features': f_type, **metrics})
                    
    df = pd.DataFrame(results) #convert the result into a dataframe 

    #find the best parameters based on the average score of the metrics
    df['Score'] = df[['mIoU', 'ARI', 'Boundary F-score']].mean(axis=1)
    best = df.groupby(['Method', 'Features', 'K', 'Lambda'], dropna=False)['Score'].mean().idxmax()
    
    #extract the best parameters
    best_method, best_feat, best_k, best_lw = best
    print(f"best params: K={best_k}, Lambda={best_lw} and method= {best_method}")
    
    #save the best param in a json file
    params = {"k": int(best_k), "lambda": float(best_lw) if best_lw else 0.5}
    with open("best_params.json", "w") as f:
        json.dump(params, f)
        print("Best parameters are saved in best_params.json")
    return params
    

def evaluate_test(split="test", limit=None): #valuate the test using the best pasameters just found
    print("\n start the evaluation for test set")

    with open("best_params.json") as f: #load the params 
        params = json.load(f)
        
    img_names = list_images(split)
    if limit:
        img_names = img_names[:limit]
        
    results = []
    for name in img_names:
        img = load_image(split, name)
        gts = load_ground_truths(split, name)
        
        for method in METHODS:
            #Color-Only
            seg, rt = segment_image(img, method, params['k'], None)
            results.append({"Image": name, "Method": method, "Features": "Color-Only", 
                **evaluate(seg, gts), "Runtime (s)": rt,
                "Num_Regions": len(np.unique(label(seg, connectivity=1, background=-1)))})
            
            # Color+Spatial
            seg, rt = segment_image(img, method, params['k'], params['lambda'])
            results.append({"Image": name, "Method": method, "Features": "Color+Spatial", 
                **evaluate(seg, gts), "Runtime (s)": rt,
                "Num_Regions": len(np.unique(label(seg, connectivity=1, background=-1)))})

            
    df = pd.DataFrame(results)
    df.to_csv(f"results_{split}.csv", index=False)
    
    summary = df.groupby(['Method', 'Features'])[['mIoU', 'ARI', 'Boundary F-score', 'Runtime (s)', 'Num_Regions']].mean().round(4)
    print(f"\nSummary of results for {split} set:")
    print(summary)

def main():
    parser = argparse.ArgumentParser(description="Image Segmentation Homework")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit the number of test images (quick test)")
    args = parser.parse_args()
    set_seeds()

    tune_parameters("val")  #find the best parameters on the validation set
    evaluate_test("test", limit=args.limit)  #evaluate all methods on the test set

if __name__ == "__main__":
    main()