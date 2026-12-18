import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import copy

from scipy.stats import ttest_ind,ttest_1samp
from scipy.stats import wilcoxon


#     # #######    #    #     #    ######  #######  #####  ######  
##   ## #         # #   ##    #    #     # #       #     # #     # 
# # # # #        #   #  # #   #    #     # #       #       #     # 
#  #  # #####   #     # #  #  #    ######  #####    #####  ######  
#     # #       ####### #   # #    #   #   #             # #       
#     # #       #     # #    ##    #    #  #       #     # #       
#     # ####### #     # #     #    #     # #######  #####  #       

def mean_resp_image(ses):
    nNeurons = np.shape(ses.respmat)[0]
    imageids = np.unique(ses.trialdata['ImageNumber'])
    respmean = np.empty((nNeurons,len(imageids)))
    for im,imid in enumerate(imageids):
        respmean[:,im] = np.mean(ses.respmat[:,ses.trialdata['ImageNumber']==imid],axis=1)
    return respmean,imageids

def mean_resp_gr(ses,trialfilter=None):

    data        = copy.deepcopy(ses.respmat)
    trial_ori   = ses.trialdata['Orientation']

    if trialfilter is not None:
        data        = data[:,trialfilter]
        trial_ori   = trial_ori[trialfilter]

    # get signal correlations:
    [N,K]           = np.shape(data) #get dimensions of response matrix

    oris            = np.sort(trial_ori.unique())
    ori_counts      = ses.trialdata.groupby(['Orientation'])['Orientation'].count().to_numpy()
    assert(len(ori_counts) == 16 or len(ori_counts) == 8)
    resp_meanori    = np.empty([N,len(oris)])

    for i,ori in enumerate(oris):
        resp_meanori[:,i] = np.nanmean(data[:,trial_ori==ori],axis=1)
    
    respmat_res                     = data.copy()

    ## Compute residuals:
    for ori in oris:
        ori_idx     = np.where(trial_ori==ori)[0]
        temp        = np.mean(respmat_res[:,ori_idx],axis=1)
        respmat_res[:,ori_idx] = respmat_res[:,ori_idx] - np.repeat(temp[:, np.newaxis], len(ori_idx), axis=1)

    return resp_meanori,respmat_res

def mean_resp_gn(ses,trialfilter=None):

    data        = copy.deepcopy(ses.respmat)
    trial_ori   = ses.trialdata['centerOrientation']
    trial_spd   = ses.trialdata['centerSpeed']

    if trialfilter is not None:
        data        = data[:,trialfilter]
        trial_ori   = trial_ori[trialfilter]
        trial_spd   = trial_spd[trialfilter]

    # get signal correlations:
    [N,K]           = np.shape(data) #get dimensions of response matrix

    oris            = np.sort(pd.Series.unique(trial_ori)).astype('int')
    speeds          = np.sort(pd.Series.unique(trial_spd)).astype('int')
    noris           = len(oris) 
    nspeeds         = len(speeds)

    ### Mean response per condition:
    resp_mean       = np.empty([N,noris,nspeeds])

    for iO,ori in enumerate(oris):
        for iS,speed in enumerate(speeds):
            
            idx_trial = np.logical_and(trial_ori==ori,trial_spd==speed)
            resp_mean[:,iO,iS] = np.nanmean(data[:,idx_trial],axis=1)

    ## Compute residual response:
    respmat_res = data.copy()
    for iO,ori in enumerate(oris):
        for iS,speed in enumerate(speeds):
            
            idx_trial = np.logical_and(trial_ori==ori,trial_spd==speed)
            tempmean = np.nanmean(data[:,idx_trial],axis=1)
            respmat_res[:,idx_trial] -= tempmean[:,np.newaxis]

    return resp_mean,respmat_res

 #####  ######     #    ####### ### #     #  #####     ####### #     # #     # ### #     #  #####  
#     # #     #   # #      #     #  ##    # #     #       #    #     # ##    #  #  ##    # #     # 
#       #     #  #   #     #     #  # #   # #             #    #     # # #   #  #  # #   # #       
#  #### ######  #     #    #     #  #  #  # #  ####       #    #     # #  #  #  #  #  #  # #  #### 
#     # #   #   #######    #     #  #   # # #     #       #    #     # #   # #  #  #   # # #     # 
#     # #    #  #     #    #     #  #    ## #     #       #    #     # #    ##  #  #    ## #     # 
 #####  #     # #     #    #    ### #     #  #####        #     #####  #     # ### #     #  #####  


def ori_remapping(sessions):
    for ises in range(len(sessions)):
        if not 'Orientation_orig' in sessions[ises].trialdata.keys():
            if sessions[ises].sessiondata['protocol'][0]  in 'GR':
                sessions[ises].trialdata['Orientation_orig']    = sessions[ises].trialdata['Orientation']
                sessions[ises].trialdata['Orientation']         = np.mod(270 - sessions[ises].trialdata['Orientation'],360)
            elif sessions[ises].sessiondata['protocol'][0]  in 'GN':
                sessions[ises].trialdata['Orientation_orig']    = sessions[ises].trialdata['Orientation']
                sessions[ises].trialdata['Orientation']         = np.mod(270 - sessions[ises].trialdata['Orientation'],360)
                sessions[ises].trialdata['centerOrientation_orig']      = sessions[ises].trialdata['centerOrientation']
                sessions[ises].trialdata['centerOrientation']         = np.mod(270 - sessions[ises].trialdata['centerOrientation'],360)
        else: 
            print('Orientation_orig already present')
    # for ori in [0,90,180,270]:
    #     print('Original: %s, Remapped: %s' % (ori, np.mod(270 - ori,360)))
    return sessions

# def ori_remapping(sessions):
#     for ises in range(len(sessions)):
#         if sessions[ises].sessiondata['protocol'][0] == 'GR':
#             if not 'Orientation_orig' in sessions[ises].trialdata.keys():
#                 sessions[ises].trialdata['Orientation_orig']    = sessions[ises].trialdata['Orientation']
#                 sessions[ises].trialdata['Orientation']         = np.mod(270 - sessions[ises].trialdata['Orientation'],360)
#     return sessions

def get_pref_orispeed(resp_mean,oris,speeds,asindex=True):
    
    #Find preferred orientation and speed for each cell
    pref_ori,pref_speed = np.unravel_index(np.argmax(resp_mean.reshape([np.shape(resp_mean)[0],-1]),axis=1), (len(oris), len(speeds)))
    
    if not asindex:
        pref_ori = oris[pref_ori] #find preferred orientation for each
        pref_speed = speeds[pref_speed] #find preferred orientation for each 
        
    return pref_ori,pref_speed

def comp_grating_responsive(sessions,pthr = 0.001):
    
    for ises in tqdm(range(len(sessions)),desc= 'Identifying significant responsive neurons for each session'):
        if sessions[ises].sessiondata['protocol'][0]=='GR':
            [N,K]                           = np.shape(sessions[ises].respmat) #get dimensions of response matrix
            oris                            = np.sort(sessions[ises].trialdata['Orientation'].unique())
            sessions[ises].celldata['vis_resp'] = False
            
            for iN in range(N):
                for iOri,Ori in enumerate(oris):
                    # pval = ttest_1samp(sessions[ises].respmat[iN,sessions[ises].trialdata['Orientation']==Ori],popmean=0)[1]
                    pval = wilcoxon(sessions[ises].respmat[iN,sessions[ises].trialdata['Orientation']==Ori])[1]
                    if pval < pthr:
                        sessions[ises].celldata.loc[iN,'vis_resp'] = True

        elif sessions[ises].sessiondata['protocol'][0]=='GN':
            [N,K]                           = np.shape(sessions[ises].respmat) #get dimensions of response matrix
            oris                            = np.sort(pd.Series.unique(sessions[ises].trialdata['centerOrientation']))
            speeds                          = np.sort(pd.Series.unique(sessions[ises].trialdata['centerSpeed']))
            sessions[ises].celldata['vis_resp'] = False
            
            for iN in range(N):
                for iOri,Ori in enumerate(oris):
                    for iS,Speed in enumerate(speeds):
                        idx_trial = np.logical_and(sessions[ises].trialdata['centerOrientation']==Ori,sessions[ises].trialdata['centerSpeed']==Speed)
                        # pval = ttest_1samp(sessions[ises].respmat[iN,idx_trial],popmean=0)[1]
                        pval = wilcoxon(sessions[ises].respmat[iN,idx_trial])[1]
                        if pval < pthr:
                            sessions[ises].celldata.loc[iN,'vis_resp'] = True

    return sessions

def compute_prefori(response_matrix,conditions_vector):
    """
    Compute preferred orientation for multiple neurons across trials
    Parameters:
    - response_matrix: 2D array or list where each row corresponds to responses of a single neuron across trials
    - conditions: 1D array or list with the condition for each trial (e.g. orientation)
    
    Returns:
    - preferred orientation for each neuron
    """

    # Convert response_matrix and orientations_vector to numpy arrays
    response_matrix         = np.array(response_matrix)
    conditions_vector       = np.array(conditions_vector)

    conditions              = np.sort(np.unique(conditions_vector))
    C                       = len(conditions)

    # Ensure the dimensions match
    if np.shape(response_matrix)[1] != len(conditions_vector):
        raise ValueError("Number of trials in response_matrix should match the length of orientations_vector.")

    [N,K]           = np.shape(response_matrix) #get dimensions of response matrix

    resp_mean       = np.empty((N,C))

    for iC,cond in enumerate(conditions):
        tempmean                            = np.nanmean(response_matrix[:,conditions_vector==cond],axis=1)
        # tempmean                            = np.nanmedian(response_matrix[:,conditions_vector==cond],axis=1)
        resp_mean[:,iC]                     = tempmean
    
    pref_cond             = conditions[np.argmax(resp_mean,axis=1)]

    return pref_cond

def compute_tuning(response_matrix,conditions_vector,tuning_metric='OSI'):

    """
    Compute Orientation Selectivity Index (OSI) for multiple neurons across trials

    Parameters:
    - response_matrix: 2D array or list where each row corresponds to responses of a single neuron across trials
    - conditions: 1D array or list with the condition for each trial (e.g. orientation)
    
    Returns:
    - metric values: e.g. List of Orientation Selectivity Indices for each neuron
    """

    # Convert response_matrix and orientations_vector to numpy arrays
    response_matrix         = np.array(response_matrix)
    conditions_vector       = np.array(conditions_vector)

    conditions              = np.sort(np.unique(conditions_vector))
    C                       = len(conditions)

    # Ensure the dimensions match
    if np.shape(response_matrix)[1] != len(conditions_vector):
        raise ValueError("Number of trials in response_matrix should match the length of orientations_vector.")

    [N,K]           = np.shape(response_matrix) #get dimensions of response matrix

    resp_mean       = np.empty((N,C))
    resp_res        = response_matrix.copy()

    for iC,cond in enumerate(conditions):
        tempmean                            = np.nanmean(response_matrix[:,conditions_vector==cond],axis=1)
        resp_mean[:,iC]                     = tempmean
        resp_res[:,conditions_vector==cond] -= tempmean[:,np.newaxis]

    if tuning_metric=='OSI':
        tuning_values = compute_OSI(resp_mean)
    elif tuning_metric=='DSI':
        tuning_values = compute_DSI(resp_mean)
    elif tuning_metric=='gOSI':
        tuning_values = compute_gOSI(resp_mean)
    elif tuning_metric=='tuning_var':
        tuning_values = compute_tuning_var(response_matrix,resp_res)
    else: 
        print('unknown tuning metric requested')

    return tuning_values

def compute_gOSI(response_matrix):
    """
    Compute Global Orientation Selectivity Index (gOSI) for multiple neurons across trials

    Parameters:
    - response_matrix: 2D array or list where each row corresponds to the average
        responses of a single neuron across trials of the same condition (e.g. orientation)

    Returns:
    - gOSI_values: List of Global Orientation Selectivity Indices for each neuron
    """

    # Convert response_matrix and orientations_vector to numpy arrays
    response_matrix     = np.array(response_matrix)

    # Min-max normalize each row independently
    response_matrix = (response_matrix - np.min(response_matrix, axis=1, keepdims=True)) / (np.max(response_matrix, axis=1, keepdims=True) - np.min(response_matrix, axis=1, keepdims=True))

    # Initialize a list to store gOSI values for each neuron
    gOSI_values = []

    # Iterate over each neuron
    for neuron_responses in response_matrix:
        # Compute the vector components (real and imaginary parts)
        vector_components = neuron_responses * np.exp(2j * np.deg2rad(np.arange(0, 360, 360 / len(neuron_responses))))

        # Sum the vector components
        vector_sum = np.sum(vector_components)

        # Calculate the gOSI
        gOSI = np.abs(vector_sum) / np.sum(neuron_responses)

        gOSI_values.append(gOSI)

    return gOSI_values

def compute_OSI(response_matrix):
    """
    Compute Orientation Selectivity Index (OSI) for multiple neurons

    Parameters:
    - response_matrix: 2D array or list where each row corresponds to responses of a single neuron to different orientations

    Returns:
    - OSI_values: List of Orientation Selectivity Indices for each neuron
    """

    # Convert response_matrix to a numpy array
    response_matrix = np.array(response_matrix)

     # Min-max normalize each row independently
    response_matrix = (response_matrix - np.min(response_matrix, axis=1, keepdims=True)) / (np.max(response_matrix, axis=1, keepdims=True) - np.min(response_matrix, axis=1, keepdims=True))

    # Initialize a list to store OSI values for each neuron
    OSI_values = []

    # Iterate over each neuron
    for neuron_responses in response_matrix:
        # Find the preferred orientation (angle with maximum response)
        pref_orientation_index = np.argmax(neuron_responses)
        pref_orientation_response = neuron_responses[pref_orientation_index]

        # Find the orthogonal orientation (angle 90 degrees away from preferred)
        orthogonal_orientation_index = (pref_orientation_index + len(neuron_responses) // 2) % len(neuron_responses)
        orthogonal_orientation_response = neuron_responses[orthogonal_orientation_index]

        # Compute OSI for the current neuron
        if pref_orientation_response == 0:
            # Handle the case where the response to the preferred orientation is zero
            OSI = 0.0
        else:
            OSI = (pref_orientation_response - orthogonal_orientation_response) / pref_orientation_response

        OSI_values.append(OSI)

    return OSI_values

def compute_DSI(response_matrix):
    """
    Compute Direction Selectivity Index (DSI) for multiple neurons

    Parameters:
    - response_matrix: 2D array or list where each row corresponds to responses of a single neuron to different orientations

    Returns:
    - DSI_values: List of Direction Selectivity Indices for each neuron
    """

    # Convert response_matrix to a numpy array
    response_matrix = np.array(response_matrix)

    # Initialize a list to store DSI values for each neuron
    DSI_values = []

    # Iterate over each neuron
    for neuron_responses in response_matrix:
        # Find the preferred direction (angle with maximum response)
        pref_direction_index = np.argmax(neuron_responses)
        pref_direction_response = neuron_responses[pref_direction_index]

        # Find the opposite direction (angle 180 degrees away from preferred)
        opposite_direction_index = (pref_direction_index + len(neuron_responses) // 2) % len(neuron_responses)
        opposite_direction_response = neuron_responses[opposite_direction_index]

        # Compute DSI for the current neuron
        if pref_direction_response == 0:
            # Handle the case where the response to the preferred direction is zero
            DSI = 0.0
        else:
            DSI = (pref_direction_response - opposite_direction_response) / pref_direction_response

        DSI_values.append(DSI)

    return DSI_values

def compute_tuning_var(resp_mat,resp_res):
    """
    Compute variance explained by conditions for multiple single trial responses

    Parameters:
    - resp_mat: responses across all trials for a number of neurons
    - resp_res: residuals to different conditions

    Returns:
    - Tuning Variance: 0-1 (1: all variance across trials is explained by conditions)
    """
    assert np.shape(resp_mat) == np.shape(resp_res), "shape mismatch"
    tuning_var = 1 - np.var(resp_res,axis=1) / np.var(resp_mat,axis=1)

    return tuning_var

######################  Double von Mises fit of direction tuning (GR) ######################

def double_vonmises(x, a1, a2, mu, s, b):
    """Two von Mises peaks 180 deg apart with a shared width: peak a1 at direction mu, peak a2 at mu + pi, offset b.
    Gaussian-like parametrization: exp((cos(x - mu) - 1) / (2 s^2)), s in radians (as in the affine-modulation repo,
    Supp_prefori_tuningwidth.py). Works on arrays: x (..., D), parameters (..., 1)."""
    e1 = np.exp((np.cos(x - mu) - 1) / (2 * s**2))
    e2 = np.exp((-np.cos(x - mu) - 1) / (2 * s**2))
    return a1 * e1 + a2 * e2 + b

def _dvm_residual_jacobian(x, P, Y):
    """Residuals (M,D) and Jacobian (M,D,5) of double_vonmises for parameter rows P (M,5) and data Y (M,D)."""
    a1, a2, mu, s, b = [P[:, i:i + 1] for i in range(5)]
    c, sn = np.cos(x - mu), np.sin(x - mu)
    e1 = np.exp((c - 1) / (2 * s**2))
    e2 = np.exp((-c - 1) / (2 * s**2))
    r = a1 * e1 + a2 * e2 + b - Y
    J = np.empty(Y.shape + (5,))
    J[..., 0] = e1
    J[..., 1] = e2
    J[..., 2] = (a1 * e1 - a2 * e2) * sn / s**2 / 2
    J[..., 3] = -(a1 * e1 * (c - 1) + a2 * e2 * (-c - 1)) / s**3
    J[..., 4] = 1
    return r, J

def _fit_dvm_batch(x, Y, P0, lb, ub, niter=200, tol=1e-10):
    """Vectorized Levenberg-Marquardt fit of double_vonmises to many tuning curves at once.
    x (D,) radians, Y (M,D), P0/lb/ub (M,5). Box bounds are enforced by clipping (mu is not bounded and is wrapped
    afterwards). Returns parameters (M,5) and the sum of squared errors (M,)."""
    P   = np.clip(P0, lb, ub)
    lam = np.full(len(Y), 1e-2)
    r, J = _dvm_residual_jacobian(x, P, Y)
    sse = np.sum(r**2, axis=1)
    for _ in range(niter):
        JTJ = np.einsum('mdi,mdj->mij', J, J)
        g   = np.einsum('mdi,md->mi', J, r)
        A   = JTJ + lam[:, None, None] * (np.eye(5)[None] * np.maximum(np.diagonal(JTJ, axis1=1, axis2=2), 1e-12)[:, :, None])
        try:
            step = -np.linalg.solve(A, g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = -np.einsum('mij,mj->mi', np.linalg.pinv(A), g)
        Pn  = np.clip(P + step, lb, ub)
        rn, Jn = _dvm_residual_jacobian(x, Pn, Y)
        ssen = np.sum(rn**2, axis=1)
        better = ssen < sse
        P[better], r[better], J[better] = Pn[better], rn[better], Jn[better]
        rel = np.where(better, (sse - ssen) / np.maximum(sse, 1e-30), 0)
        sse[better] = ssen[better]
        lam = np.where(better, lam / 3, lam * 3)
        lam = np.clip(lam, 1e-9, 1e9)
        if np.all((rel < tol) & (better | (lam >= 1e9))):
            break
    return P, sse

def _dvm_bounds_start(x, Y, width0):
    """Bounds and starting values per tuning curve (rows of Y): amplitudes 0 - 1.5 x range, width 7.5 deg - 180 deg,
    offset between min - range and max; start at the direction with the largest response."""
    ymin, ymax = Y.min(axis=1), Y.max(axis=1)
    rng = np.maximum(ymax - ymin, 1e-12)
    D   = Y.shape[1]
    imax = np.argmax(Y, axis=1)
    yopp = Y[np.arange(len(Y)), (imax + D // 2) % D]
    lb  = np.stack([np.zeros_like(rng), np.zeros_like(rng), np.full_like(rng, -np.inf), np.full_like(rng, 2 * np.pi / 48), ymin - rng], 1)
    ub  = np.stack([1.5 * rng, 1.5 * rng, np.full_like(rng, np.inf), np.full_like(rng, np.pi), ymax], 1)
    P0  = np.stack([rng, np.maximum(yopp - ymin, 0.05 * rng), x[imax], np.full_like(rng, width0), ymin], 1)
    return lb, ub, P0

def fit_double_vonmises(x, Y, widths0=(np.pi / 8, np.pi / 4), P0=None, niter=200):
    """Fit double_vonmises to each row of Y (M,D) at directions x (D, radians). Several starts (one per starting
    width in widths0, plus P0 if given); the best fit per row is kept. Rows without any variation give NaN.
    Returns parameters (M,5) [a1, a2, mu, s, b] with mu wrapped to [0, 2pi), and r2 (M,)."""
    Y   = np.asarray(Y, dtype=float)
    ok  = np.all(np.isfinite(Y), axis=1) & (np.ptp(Y, axis=1) > 0)
    P   = np.full((len(Y), 5), np.nan)
    r2  = np.full(len(Y), np.nan)
    if not ok.any():
        return P, r2
    Yo  = Y[ok]
    best_P, best_sse = None, None
    starts = []
    lb, ub, pdefault = _dvm_bounds_start(x, Yo, widths0[0] if len(widths0) else np.pi / 8)
    for w0 in widths0:
        starts.append(_dvm_bounds_start(x, Yo, w0)[2])
    if P0 is not None:
        starts.append(np.where(np.isfinite(P0[ok]), P0[ok], pdefault))
    for p0 in starts:
        Pf, sse = _fit_dvm_batch(x, Yo, p0, lb, ub, niter=niter)
        if best_P is None:
            best_P, best_sse = Pf, sse
        else:
            b = sse < best_sse
            best_P[b], best_sse[b] = Pf[b], sse[b]
    best_P[:, 2] = np.mod(best_P[:, 2], 2 * np.pi)
    P[ok]  = best_P
    sst    = np.sum((Yo - Yo.mean(axis=1, keepdims=True))**2, axis=1)
    r2[ok] = 1 - best_sse / sst
    return P, r2

def _vm_pref_dir_dsi(P):
    """Preferred direction (deg, 0-360) = location of the larger peak, and the direction index from the two peak
    amplitudes, (a_pref - a_null) / (a_pref + a_null)."""
    a1, a2, mu = P[:, 0], P[:, 1], P[:, 2]
    pref_dir = np.degrees(np.where(a1 >= a2, mu, mu + np.pi)) % 360
    apref, anull = np.maximum(a1, a2), np.minimum(a1, a2)
    with np.errstate(invalid='ignore', divide='ignore'):
        dsi = (apref - anull) / (apref + anull)
    return pref_dir, dsi, apref, anull

def fit_vonmises_tuning(respmat, directions, nboot=100, seed=0, boot_chunk=20):
    """Double von Mises fit of the direction tuning of each neuron (GR: 16 directions) plus a bootstrap over trials.

    The trial-averaged response per direction is fitted with double_vonmises (two peaks 180 deg apart, shared width).
    Returns a DataFrame (one row per neuron) with:
        vm_pref_dir      preferred direction (deg, 0-360): location of the larger of the two peaks
        vm_pref_ori      preferred orientation (deg, 0-180) = vm_pref_dir mod 180
        vm_amp_pref, vm_amp_null   amplitudes of the preferred and the opposite peak
        vm_DSI           direction index from the amplitudes, (a_pref - a_null) / (a_pref + a_null), 0-1
        vm_width         half width at half maximum of one peak (deg); NaN if the peak is broader than 180 deg
        vm_offset        baseline
        vm_scale         width parameter s of double_vonmises (radians)
        vm_r2            r2 of the fit to the 16 trial-averaged responses
        vm_r2_cv         cross-validated r2: fit to the mean of even trials, evaluated on the mean of odd trials
        vm_pref_ori_sd   bootstrap circular SD of the preferred orientation (deg; axial statistic on 2 x angle, so a
                         180 deg flip of the preferred direction between bootstraps does not count)
        vm_pref_dir_sd   bootstrap circular SD of the preferred direction (deg; flips do count)
        vm_dir_consistency  fraction of bootstraps whose preferred direction is within 90 deg of vm_pref_dir
        vm_DSI_sd        bootstrap SD of vm_DSI
    Bootstrap: trials are resampled with replacement within each direction (nboot times) and refitted, starting from
    the full fit. Responses (respmat) are neurons x trials; directions is the direction of each trial (deg)."""
    respmat     = np.asarray(respmat, dtype=float)
    directions  = np.asarray(directions, dtype=float)
    udirs       = np.unique(directions)
    x           = np.radians(udirs)
    idx         = [np.where(directions == d)[0] for d in udirs]
    N           = respmat.shape[0]

    Y           = np.stack([np.nanmean(respmat[:, ix], axis=1) for ix in idx], axis=1)
    P, r2       = fit_double_vonmises(x, Y)
    pref_dir, dsi, apref, anull = _vm_pref_dir_dsi(P)
    s           = P[:, 3]
    with np.errstate(invalid='ignore'):
        cos_hw  = 1 - 2 * s**2 * np.log(2)
        width   = np.where(cos_hw >= -1, np.degrees(np.arccos(np.clip(cos_hw, -1, 1))), np.nan)

    # cross-validated r2: fit even trials, test on odd trials
    Ye          = np.stack([np.nanmean(respmat[:, ix[0::2]], axis=1) for ix in idx], axis=1)
    Yo          = np.stack([np.nanmean(respmat[:, ix[1::2]], axis=1) for ix in idx], axis=1)
    Pe, _       = fit_double_vonmises(x, Ye, P0=P)
    pred        = double_vonmises(x[None, :], *[Pe[:, i:i + 1] for i in range(5)])
    with np.errstate(invalid='ignore', divide='ignore'):
        r2_cv   = 1 - np.sum((Yo - pred)**2, axis=1) / np.sum((Yo - Yo.mean(axis=1, keepdims=True))**2, axis=1)

    # bootstrap over trials within each direction
    rng         = np.random.default_rng(seed)
    boot_dir    = np.full((N, nboot), np.nan)
    boot_dsi    = np.full((N, nboot), np.nan)
    for b0 in range(0, nboot, boot_chunk):
        nb      = min(boot_chunk, nboot - b0)
        Yb      = np.empty((nb, N, len(udirs)))
        for ib in range(nb):
            for k, ix in enumerate(idx):
                Yb[ib, :, k] = np.nanmean(respmat[:, rng.choice(ix, len(ix))], axis=1)
        # one start, from the full fit (the model is symmetric: a flip of the preferred direction is reached by
        # the amplitudes, a change of orientation by mu)
        Pb, _   = fit_double_vonmises(x, Yb.reshape(nb * N, -1), widths0=(), P0=np.tile(P, (nb, 1)), niter=60)
        bdir, bdsi, _, _ = _vm_pref_dir_dsi(Pb)
        boot_dir[:, b0:b0 + nb] = bdir.reshape(nb, N).T
        boot_dsi[:, b0:b0 + nb] = bdsi.reshape(nb, N).T

    th          = np.radians(boot_dir)
    with np.errstate(invalid='ignore', divide='ignore'):
        R1      = np.abs(np.nanmean(np.exp(1j * th), axis=1))
        R2      = np.abs(np.nanmean(np.exp(2j * th), axis=1))
        dir_sd  = np.degrees(np.sqrt(-2 * np.log(np.clip(R1, 1e-12, 1))))
        ori_sd  = np.degrees(np.sqrt(-2 * np.log(np.clip(R2, 1e-12, 1)))) / 2
        dd      = np.abs((boot_dir - pref_dir[:, None] + 180) % 360 - 180)
        consist = np.nanmean(dd < 90, axis=1)
    consist[np.isnan(pref_dir)] = np.nan

    return pd.DataFrame({'vm_pref_dir': pref_dir, 'vm_pref_ori': pref_dir % 180, 'vm_amp_pref': apref,
                         'vm_amp_null': anull, 'vm_DSI': dsi, 'vm_width': width, 'vm_offset': P[:, 4], 'vm_scale': s,
                         'vm_r2': r2, 'vm_r2_cv': r2_cv, 'vm_pref_ori_sd': ori_sd, 'vm_pref_dir_sd': dir_sd,
                         'vm_dir_consistency': consist, 'vm_DSI_sd': np.nanstd(boot_dsi, axis=1)})

VM_FIELDS = ['vm_pref_dir', 'vm_pref_ori', 'vm_amp_pref', 'vm_amp_null', 'vm_DSI', 'vm_width', 'vm_offset', 'vm_scale', 'vm_r2',
             'vm_r2_cv', 'vm_pref_ori_sd', 'vm_pref_dir_sd', 'vm_dir_consistency', 'vm_DSI_sd']

def compute_tuning_wrapper(sessions, fit_vonmises=False, vm_nboot=None):
    """
    Wrapper function to compute several tuning metrics for GR and GN protocols
    Currently computes OSI, DSI, gOSI, and Tuning Variance, plus preferred orientation for GR
    For GN tuning variance and preferred orientation and speed
    fit_vonmises: for GR also fit a double von Mises to the direction tuning with a bootstrap over trials
    (fit_vonmises_tuning; columns VM_FIELDS; vm_nboot defaults to params['vm_nboot'])
    """
    # for ises in tqdm(range(len(sessions)),desc= 'Computing tuning metrics: '):
    for ises in range(len(sessions)):
        if sessions[ises].sessiondata['protocol'].isin(['GR'])[0]:
            sessions[ises].celldata['OSI'] = compute_tuning(sessions[ises].respmat,
                                                        sessions[ises].trialdata['Orientation'],
                                                        tuning_metric='OSI')
            sessions[ises].celldata['gOSI'] = compute_tuning(sessions[ises].respmat,
                                                            sessions[ises].trialdata['Orientation'],
                                                            tuning_metric='gOSI')
            sessions[ises].celldata['tuning_var'] = compute_tuning(sessions[ises].respmat,
                                                            sessions[ises].trialdata['Orientation'],
                                                            tuning_metric='tuning_var')
            sessions[ises].celldata['pref_ori'] = compute_prefori(sessions[ises].respmat,
                                                            sessions[ises].trialdata['Orientation'])
            sessions[ises].celldata['DSI'] = compute_tuning(sessions[ises].respmat,
                                                    sessions[ises].trialdata['Orientation'],
                                                    tuning_metric='DSI')
            if fit_vonmises:
                from rfgeometry.utils.params import params
                nboot   = params['vm_nboot'] if vm_nboot is None else vm_nboot
                vm      = fit_vonmises_tuning(sessions[ises].respmat, sessions[ises].trialdata['Orientation'],
                                              nboot=nboot, seed=ises)
                for col in VM_FIELDS:
                    sessions[ises].celldata[col] = vm[col].to_numpy()

        elif sessions[ises].sessiondata['protocol'].isin(['GN'])[0]:

            resp_mean,resp_res      = mean_resp_gn(sessions[ises])
            sessions[ises].celldata['tuning_var'] = compute_tuning_var(resp_mat=sessions[ises].respmat,resp_res=resp_res)
            oris, speeds    = [np.unique(sessions[ises].trialdata[col]).astype('int') for col in ('centerOrientation', 'centerSpeed')]
            sessions[ises].celldata['pref_ori'],sessions[ises].celldata['pref_speed'] = get_pref_orispeed(resp_mean,oris,speeds,asindex=False)


    return sessions


#     #    #    ####### #     # ######     #    #          ### #     #    #     #####  #######  #####  
##    #   # #      #    #     # #     #   # #   #           #  ##   ##   # #   #     # #       #     # 
# #   #  #   #     #    #     # #     #  #   #  #           #  # # # #  #   #  #       #       #       
#  #  # #     #    #    #     # ######  #     # #           #  #  #  # #     # #  #### #####    #####  
#   # # #######    #    #     # #   #   ####### #           #  #     # ####### #     # #             # 
#    ## #     #    #    #     # #    #  #     # #           #  #     # #     # #     # #       #     # 
#     # #     #    #     #####  #     # #     # #######    ### #     # #     #  #####  #######  #####  

def compute_tuning_SNR(ses):
    """
    #From stringer et al. 2019
    To compute the tuning-related SNR (Fig. 1f), we first estimated the signal variance of each neuron 
    as the covariance of its response to all stimuli across two repeats
    # The noise variance was defined as the difference between the within-repeat variance (reflecting both signal and noise)
    # and this signal variance estimate, and the SNR was defined as their ratio. The SNR estimate is positive when a neuron 
    # has responses to stimuli above its noise baseline; note that as is an unbiased estimate, it can take negative values 
    # when the true signal variance is zero.
    """
    nNeurons = np.shape(ses.respmat)[0]

    if 'repetition' not in ses.trialdata:
        ses.trialdata['repetition'] = np.empty(np.shape(ses.trialdata)[0])
        for iT in range(len(ses.trialdata)):
            ses.trialdata.loc[iT,'repetition'] = np.sum(ses.trialdata['ImageNumber'][:iT] == ses.trialdata['ImageNumber'][iT])
    
    # Compute the covariance between the first and the second presentation of each image
    cov_signal = np.zeros(nNeurons)
    for iN in range(nNeurons):
        resp1 = ses.respmat[iN,ses.trialdata['ImageNumber'][ses.trialdata['repetition']==0].index[np.argsort(ses.trialdata['ImageNumber'][ses.trialdata['repetition']==0])]]
        resp2 = ses.respmat[iN,ses.trialdata['ImageNumber'][ses.trialdata['repetition']==1].index[np.argsort(ses.trialdata['ImageNumber'][ses.trialdata['repetition']==1])]]
        cov_signal[iN] = np.cov(resp1,resp2)[0,1]
        
        # cov_signal[iN] = np.cov(ses.respmat[iN,ses.trialdata['ImageNumber'][ses.trialdata['repetition']==0].index],
        #                   ses.respmat[iN,ses.trialdata['ImageNumber'][ses.trialdata['repetition']==1].index])[0,1]
    cov_noise = np.var(ses.respmat,axis=1) - cov_signal
    SNR = cov_signal / cov_noise

    return SNR

def compute_splithalf_reliability(ses):
    """
    #From Tong et al. 2023
    Spearman-Brown corrected correlation coefficient across half-splits of repeated presentation

    """
    nNeurons = np.shape(ses.respmat)[0]

    if 'repetition' not in ses.trialdata:
        ses.trialdata['repetition'] = np.empty(np.shape(ses.trialdata)[0])
        for iT in range(len(ses.trialdata)):
            ses.trialdata.loc[iT,'repetition'] = np.sum(ses.trialdata['ImageNumber'][:iT] == ses.trialdata['ImageNumber'][iT])
    
    # Compute the covariance between the first and the second presentation of each image
    corr = np.zeros(nNeurons)
    for iN in range(nNeurons):
        resp1 = ses.respmat[iN,ses.trialdata['ImageNumber'][ses.trialdata['repetition']==0].index[np.argsort(ses.trialdata['ImageNumber'][ses.trialdata['repetition']==0])]]
        resp2 = ses.respmat[iN,ses.trialdata['ImageNumber'][ses.trialdata['repetition']==1].index[np.argsort(ses.trialdata['ImageNumber'][ses.trialdata['repetition']==1])]]
     
        corr[iN] = np.corrcoef(resp1,resp2)[0,1]
    
    rel = (2 * corr) / (1 + corr)

    return corr,rel


def compute_sparseness(responses):
    """Computes the sparseness of average neuronal responses to natural images. 
    Input is a 2D numpy array where axis=0 are the different neurons 
    and axis=1 are the responses across the different natural images.
    Returns a 1D numpy array with the sparseness for each neuron."""
    mean_response = np.mean(responses,axis=1)
    mean_square_response = np.mean(np.square(responses),axis=1)
    sparseness = (mean_response ** 2) / mean_square_response
    return sparseness

def compute_selectivity_index(responses):
    """Computes the selectivity index of average neuronal responses to natural images. 
    Input is a 2D numpy array where axis=0 are the different neurons 
    and axis=1 are the responses across the different natural images.
    Returns a 1D numpy array with the selectivity index for each neuron."""
    max_responses = np.max(responses,axis=1)
    mean_responses = np.mean(responses,axis=1)
    selectivity_index = (max_responses - mean_responses) / (max_responses + mean_responses)
    return selectivity_index

def compute_fano_factor(responses):
    """Computes the Fano Factor of average neuronal responses to natural images. 
    Input is a 2D numpy array where axis=0 are the different neurons 
    and axis=1 are the responses across the different natural images.
    Returns a 1D numpy array with the Fano Factor for each neuron."""
    mean_response = np.mean(responses,axis=1)
    variance = np.var(responses,axis=1)
    fano_factor = variance / mean_response
    return fano_factor

def compute_gini_coefficient(responses):
    """Computes the Gini coefficient of average neuronal responses to natural images. 
    Input is a 2D numpy array where axis=0 are the different neurons 
    and axis=1 are the responses across the different natural images.
    Returns a 1D numpy array with the Gini coefficient for each neuron."""
    nNeurons = responses.shape[0]
    gini_coefficient = np.zeros(nNeurons)
    for iN in range(nNeurons):
        sorted_responses = np.sort(responses[iN,:])
        N = len(sorted_responses)
        cumulative_responses = np.cumsum(sorted_responses)
        gini_numerator = np.sum((2 * np.arange(1, N + 1) - N - 1) * sorted_responses)
        gini_denominator = N * np.sum(sorted_responses)
        gini_coefficient[iN] = gini_numerator / gini_denominator
    return gini_coefficient


