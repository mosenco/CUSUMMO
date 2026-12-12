from claspy.window_size import dominant_fourier_frequency, highest_autocorrelation, suss
from sklearn.model_selection import ParameterGrid
from global_data import *
import statistics
import numpy as np



def ScoreLOVO(f1_models, TIMESERIES):
    scores = []
    chosen = []
    for video_idx in range(len(TIMESERIES)):
        train_set = [i for i in range(len(TIMESERIES)) if i != video_idx]

        best_model = None
        best_param= None
        best_f1 = -1
        for model_id,params in enumerate(f1_models):
            for param_id, videos in enumerate(params):
                # videos = [0.1, 0.6, 0.5, etc..]
                media_f1 = statistics.mean(videos[i] for i in train_set)
                if media_f1 > best_f1:
                    best_f1 = media_f1
                    best_model = model_id
                    best_param = param_id
        scores.append(f1_models[best_model][best_param][video_idx])
        chosen.append((best_model, best_param))

    return statistics.mean(scores), statistics.stdev(scores), scores, chosen

def ScoreLODO(f1_models, TIMESERIES):
    groups = {
        "CORA": [0, 1, 2, 3, 4],
        "MARIANNE": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        "MURIEL": [17, 18, 19, 20],
    }

    scores = {}      # F1 medio per gruppo escluso
    chosen = {}      # configurazione scelta per ogni fold

    for name, test_set in groups.items():
        train_set = [i for i in range(len(TIMESERIES)) if i not in test_set]

        best_model = None
        best_param = None
        best_f1 = -1
        for model_id, params in enumerate(f1_models):
            for param_id, videos in enumerate(params):
                media_f1 = statistics.mean(videos[i] for i in train_set)
                if media_f1 > best_f1:
                    best_f1 = media_f1
                    best_model = model_id
                    best_param = param_id

        # F1 medio della config scelta sui video del gruppo escluso
        scores[name] = statistics.mean(
            f1_models[best_model][best_param][i] for i in test_set
        )
        chosen[name] = (best_model, best_param)

    values = list(scores.values())
    return statistics.mean(values), statistics.stdev(values), scores, chosen

def ComputeBestModel(f1_models):
    model_settings = list(ParameterGrid(MODEL_GRID))
    param_settings = list(ParameterGrid(PARAM_GRID))

    best_f1, best_model_idx, best_param_idx = -1, None, None
    for model_id, params in enumerate(f1_models):
        for param_id, videos in enumerate(params):
            if  statistics.mean(videos) > best_f1:
                best_f1 = statistics.mean(videos)
                best_model_idx = model_id
                best_param_idx = param_id

    return best_f1, model_settings[best_model_idx], param_settings[best_param_idx]
    

def ComputeF1Margin(dfl, TIMESERIES):
    # Compute the f1 margin
    # se il suss mi individua quella sezione dove ha proprietà statiche
    # allora il prossimo changepoint non può essere minore di quello?
    res=[]
    for i in range(len(TIMESERIES)):
        df=dfl[i]
        for j in range(0,98):
            res.append(suss(df.iloc[:,j].values))
    f1_margin=statistics.mean(res)

    return f1_margin

def f1scoremarginTogether(gtl,pdl,indexes,margin):
    tp=0
    fp=0
    fn=0
    for idx in indexes:
        groundtruth = np.array(gtl[idx])
        predictions = np.array(pdl[idx])

        # used in PlotResult to distinguish TP to FP
        corrected_pred = []
        false_pred = []

        matched_groundtruth = np.zeros(len(groundtruth), dtype=bool)
        matched_predictions = np.zeros(len(predictions), dtype=bool)

        closer = predictions[0]
        c_idx = 0 #closer index

        for i,gt_point in enumerate(groundtruth):
            for j in range(c_idx,len(predictions)):
                pred_point = predictions[j]

                if pred_point > gt_point and abs(gt_point - pred_point) > margin:
                    break
                
                if abs(gt_point - pred_point) < abs(gt_point - closer):
                    closer = pred_point
                    c_idx = j
            
            if not matched_predictions[c_idx] and abs(gt_point - closer ) <= margin:
                tp += 1
                matched_groundtruth[i] = True
                matched_predictions[c_idx] = True
                corrected_pred.append(closer)

        for i, pred in enumerate(predictions):
            if not matched_predictions[i]:
                false_pred.append(pred)

        fp += np.sum(~matched_predictions)

        fn += np.sum(~matched_groundtruth)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0 
    return precision, recall, f1, {"tp":tp, "fp":fp, "fn":fn}

def EvaluateF1ScoreMargin(gt,df,margin):
    tp=0
    fp=0
    fn=0

    groundtruth = np.array(gt)
    predictions = np.array(df)

    # used in PlotResult to distinguish TP to FP
    corrected_pred = []
    false_pred = []

    matched_groundtruth = np.zeros(len(groundtruth), dtype=bool)
    matched_predictions = np.zeros(len(predictions), dtype=bool)

    closer = predictions[0]
    c_idx = 0 #closer index

    for i,gt_point in enumerate(groundtruth):
        for j in range(c_idx,len(predictions)):
            pred_point = predictions[j]

            if pred_point > gt_point and abs(gt_point - pred_point) > margin:
                break
            
            if abs(gt_point - pred_point) < abs(gt_point - closer):
                closer = pred_point
                c_idx = j
        
        if not matched_predictions[c_idx] and abs(gt_point - closer ) <= margin:
            tp += 1
            matched_groundtruth[i] = True
            matched_predictions[c_idx] = True
            corrected_pred.append(closer)

    for i, pred in enumerate(predictions):
        if not matched_predictions[i]:
            false_pred.append(pred)

    fp += np.sum(~matched_predictions)

    fn += np.sum(~matched_groundtruth)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0 
    return precision, recall, f1, {"tp":tp, "fp":fp, "fn":fn}

def CreateF1Table(models,gtl,TIMESERIES,margin):
    f1_models = []
    for model_id,params in enumerate(models):
        f1_param = []
        for param_id, videos in enumerate(params):
            f1_videos = []
            for video_idx in range(len(TIMESERIES)):
                gt = gtl[video_idx]
                df = videos[video_idx]
                precision, recall, f1, counts = EvaluateF1ScoreMargin(gt, df, margin)
                f1_videos.append(f1)
            f1_param.append(f1_videos)
        f1_models.append(f1_param)
    return f1_models

def ComputeF1Specific(dfl, gtl, TIMESERIES, margin):
    f1_videos = []
    for video_idx in range(len(TIMESERIES)):
        df = dfl[video_idx]
        gt = gtl[video_idx]
        precision, recall, f1, counts = EvaluateF1ScoreMargin(gt, df, margin)
        f1_videos.append(f1)
    return f1_videos  