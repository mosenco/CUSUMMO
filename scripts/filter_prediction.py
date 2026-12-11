import numpy as np
from dtaidistance import dtw
from sklearn.model_selection import ParameterGrid
from global_data import *
import pickle

def FilterPredictionSpecific(videos, dfl, gtl, TIMESERIES, **settings):


    video_filtered=[]
    for i in range(len(TIMESERIES)): #21 videos
        df = dfl[i]
        gt = gtl[i]
        res=FilterPipeline(-1,i,-1,-1,df.iloc[:,3],np.array(videos[i],dtype="object"),gt,settings["maj_margin"],settings["maj_thre"],settings["zone_margin"],settings["del_margin"],settings["dtw_threshold"])
        video_filtered.append(res)
    
    with open("../collection_models_prediction_filtered.pkl", "wb") as f:
        pickle.dump(video_filtered, f)


def FilterPrediction(modelpred, dfl, gtl, TIMESERIES):
    #Filtering part for all prediction from all 20 models
    #gridsearch params for our filtering part

    #for each model, for each params,
    # compute for each video the filtering
    # each leaf would be a prediction with a specific model and specific filter_param
    model_res=[]
    for model_id,model in enumerate(modelpred): #20 models predictions
        param_value=[]
        for p_idx,params in enumerate(ParameterGrid(PARAM_GRID)): #243 param_grid combination
            video=[]
            for i in range(len(TIMESERIES)): #21 videos
                df = dfl[i]
                gt = gtl[i]
                res=FilterPipeline(model_id,i,p_idx,len(ParameterGrid(PARAM_GRID)),df.iloc[:,3],np.array(model[i],dtype="object"),gt,params["maj_margin"],params["maj_thre"],params["zone_margin"],params["del_margin"],params["dtw_threshold"])
                video.append(res)
        
            param_value.append(video)
        model_res.append(param_value)

    # COMMENTED TO AVOID OVERWRITE LOCAL FILES
    # save the filtered prediction in local
    with open("../collection_models_prediction_filtered.pkl", "wb") as f:
        pickle.dump(model_res, f)
    


def FilterPipeline(model_id,video_id,param_id,param_len,density,pred,gt, maj_margin, maj_thre, zone_margin, del_margin, dtw_threshold):
    """
        pred: 98 predictions of a single video
    """
    
    print(f"model:{model_id}/20 - video:{video_id}/21 - param:{param_id}/{param_len} - Start                                               ", end='\r')

    saliencies_raw = SplitSaliency(pred)
    print(f"model:{model_id}/20 - video:{video_id}/21 - param:{param_id}/{param_len} - Split Saliency completed                            ", end='\r')

    pred_united = CombineSingleSaliency(saliencies_raw,maj_margin,maj_thre)
    print(f"model:{model_id}/20 - video:{video_id}/21 - param:{param_id}/{param_len} - Combine Saliency completed                          ", end='\r')

    pred_ignored = IgnoreZone(video_id,pred_united,gt,zone_margin)
    print(f"model:{model_id}/20 - video:{video_id}/21 - param:{param_id}/{param_len} - Ignore Zone completed                               ", end='\r')

    pred_del = DelNear(pred_ignored,del_margin)
    print(f"model:{model_id}/20 - video:{video_id}/21 - param:{param_id}/{param_len} - delnear completed                                   ", end='\r')

    pred_final = FPremoverDTW(density,pred_del,dtw_threshold)
    print(f"model:{model_id}/20 - param:{param_id}/{param_len} - video:{video_id}/21 - DTW completed                                       ", end='\r')

    return pred_final





#2. from 98 predictions, divide it into 6 groups
# Some prediction could be repeated in the groups
def SplitSaliency(pred):
    # 2. split features in 6 saliency groups
    # vel,acc,jerk,specific,generic
    # specific: other type of feature specific for that saliency
    # generic: other type of feature that describe the whole body movement
    ## generic features: 0,3

    ariel = UnionCPS(*pred[ARIEL_EL])
    strn = UnionCPS(*pred[STRN_EL])
    rhel = UnionCPS(*pred[RHEL_EL])
    lhel = UnionCPS(*pred[LHEL_EL])
    rplm = UnionCPS(*pred[RPLM_EL])
    lplm = UnionCPS(*pred[LPLM_EL])

    return [ariel,strn,rhel,lhel,rplm,lplm]

# 3. given one list, determine the mean value in the group if it's within maj_margin
#    and decide if to compute the mean if the number of el in the group is over maj_thre
def CombineSingleSaliency(saliencies, maj_margin, maj_thre):
    res=[]
    for sal in saliencies:
        res.append(MajorityVoteCP(sal, maj_margin, maj_thre))

    return UnionCPS(*res)

def IgnoreZone(idx, cpraw, gt, margin):
    rules = IGNORE_ZONES.get(idx, [])
    cp = np.asarray(cpraw, dtype=float)
    if not rules or cp.size == 0:
        return cp

    remove = np.zeros(cp.shape, dtype=bool)
    for start, end in rules:
        m = np.ones(cp.shape, dtype=bool)
        if start is not None:
            m &= cp > gt[start] + margin
        if end is not None:
            m &= cp < gt[end] - margin
        remove |= m

    return cp[~remove]

def IgnoreZoneOld(idx,cpraw,gt,margin):
    cp = cpraw.tolist()
    if idx == 0: #cora1
        for i in range(len(cp)-1, -1, -1):
            #if cp[i] > 3944.7118557910376+100 and cp[i] < 5911.693516853054-100 or cp[i] > 12845.0+100:
            if cp[i] > gt[18]+margin and cp[i] < gt[19]-margin or cp[i]> gt[-1]+margin:
                cp.pop(i)
        
    elif idx == 1: #cora4_05
        for i in range(len(cp)-1, -1, -1):
            #if cp[i]< 969.6180827886711-100 and cp[i] > 13125.469063180826+100:
            if cp[i] < gt[0]-margin or cp[i] > gt[-1]+margin:
                cp.pop(i)

    elif idx == 2: #cora4_08
        for i in range(len(cp)-1, -1, -1):
            #if cp[i] > 2874.607407407407+100 and cp[i] < 4016.935849056604-100:
            if cp[i] > gt[-2]+margin and cp[i] < gt[-1]-margin or cp[i] < gt[0]-margin:
                cp.pop(i)

    elif idx == 4: #cora14
        for i in range(len(cp)-1,-1,-1):
            if cp[i] < gt[0] - margin:
                cp.pop(i)

    elif idx == 5: #marianne7
        for i in range(len(cp)-1, -1, -1):
            if cp[i] < gt[0] - margin:
                cp.pop(i)

    elif idx == 17: #muriel18
        for i in range(len(cp)-1, -1, -1):
            #if cp[i] > 180.03455207940698+100 and cp[i] < 1227.051137077522-100 or cp[i] > 5865.505591154668+100:
            if cp[i] > gt[0]+margin and cp[i] < gt[1]-margin or cp[i] > gt[-1]+margin:
                cp.pop(i)

    elif idx == 18: #muriel26
        for i in range(len(cp)-1, -1, -1):
            #if cp[i] > 138.33224102186853+100 and cp[i] < 3677.231833076974-100:
            if cp[i] > gt[0]+margin and cp[i] < gt[1]-margin:
                cp.pop(i)

    elif idx == 21: #muriel30
        for i in range(len(cp)-1, -1, -1):
            #if cp[i] > 8187.634803581529+100:
            if cp[i] > gt[26]+margin and cp[i] < gt[27]-margin or cp[i] > gt[-1]+margin:
                cp.pop(i)

    else:
        pass
        #print("error IgnoreZone()")
    return np.array(cp)

def DelNear(arr,range):
    i = 0
    while i < len(arr) - 1:
        # Iniziamo con il primo elemento di un potenziale gruppo
        gruppo_inizio = i
        gruppo_fine = i

        # Cerca gli elementi che fanno parte dello stesso gruppo
        while gruppo_fine < len(arr) - 1 and arr[gruppo_fine + 1] - arr[gruppo_fine] < range:
            gruppo_fine += 1

        # Se esiste un gruppo di più elementi
        if gruppo_fine > gruppo_inizio:
            # Se la distanza tra l'inizio e la fine è minore di 50, elimina l'elemento maggiore (gruppo_fine)
            if arr[gruppo_fine] - arr[gruppo_inizio] < range:
                arr = np.delete(arr, gruppo_fine)
            
            # Elimina tutti gli elementi interni al gruppo
            arr = np.concatenate((arr[:gruppo_inizio + 1], arr[gruppo_fine:]))

        # Procedi con il prossimo gruppo
        i = gruppo_inizio + 1

    return arr

def FPremoverDTW(featureTS,res,threshold):
     # controlla quale segmento piu lungo o corto
    # si fa una finestra grande quanto corto e slitta su lungo
    # si fa un dtw per ogni finestra e si prende lo score piu basso
    # se entro un certo limite si unisce, senno si continua
    if len(res) < 3:
        return res
    to_color=[]
    filtered=[res[0]]
    lo = 0
    hi = 1
    while hi < len(res)-1:
       # print(f'hi:{hi} max:{len(res)}')
        a = featureTS[int(res[lo]):int(res[hi])]
        b = featureTS[int(res[hi]):int(res[hi+1])]
        # controllo quale segmento piu lungo o corto
        # halflo = segmento piu corto è una timeseries
        # halfhi = segmento piu lungo è una timeseries
        if len(a) < len(b):
            halflo=featureTS[int(res[lo]):int(res[hi])]
            halfhi=featureTS[int(res[hi]):int(res[hi+1])]
        else:
            halfhi=featureTS[int(res[lo]):int(res[hi])]
            halflo=featureTS[int(res[hi]):int(res[hi+1])]

        # faccio sliding window e trovo la distance piu piccola
        st = 0
        en = len(halflo) # possibile bug
        smallestdist=-1
        smalllo=[]
        highlo=[]
      
       # print(f'en:{en} whilelim:{len(halfhi)}')
        while en < len(halfhi):
            
            slidewin = halfhi[st:en]
            halflo_d = np.array(halflo, dtype=np.double)
            slidewin_d = np.array(slidewin, dtype=np.double)
            distance = dtw.distance_fast(halflo_d, slidewin_d, use_pruning=True)
            if smallestdist == -1:
                smallestdist = distance
                smalllo=halflo
                highlo=slidewin
            elif smallestdist > distance:
                smallestdist = distance
                smalllo=halflo
                highlo=slidewin

            st+=1
            en+=1
            #print(f'en:{en} lim:{len(halfhi)} dist:{distance}')
        
        #plt.figure(figsize=(18,9))
        #plt.plot(np.arange(len(smalllo)),smalllo,"blue")
       # plt.figure(figsize=(18,9))
       # plt.plot(np.arange(len(highlo)),highlo,"green")
        #plt.xlabel(f'smallest:{smallestdist}')
        if smallestdist <= threshold:
            #print("removed")
            #print(f'smallest:{smallestdist}')
            to_color.append(hi)
            hi+=1
        else:
            filtered.append(res[hi])
            lo=hi
            hi=lo+1
    filtered.append(res[-1])
    return filtered

def MajorityVoteCP(arr,margin,amount):
    if len(arr)==0:
        return np.array([])
    # se vicino continua ad aggiungere

    # se lontano e bucket presente, generare medio

    # se lontano e bucket vuoto aggiornare start
    bucket=[]
    answer=[]

    for i in range(len(arr)-1,-1,-1):
        if bucket == []:
            bucket.append(arr[i])
        elif abs(arr[i]-bucket[-1]) <= margin:
            bucket.append(arr[i])
        elif abs(arr[i]-bucket[-1]) > margin:
            if len(bucket) < amount:
                bucket=[arr[i]]
            else:
                summ=0
                for j in bucket:
                    summ+=j
                answer.append(summ/len(bucket))
                bucket=[arr[i]]
    if len(bucket) < amount:
        bucket=[]
    else:
        summ=0
        for j in bucket:
            summ+=j
        answer.append(summ/len(bucket))
        bucket=[]
    return np.array(answer)

def UnionCPS(*val):
    res=np.array([])
    for i in val:
        res = np.append(res,i).flatten()
    return np.sort(res)