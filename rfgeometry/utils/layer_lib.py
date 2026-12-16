"""
Assignment of neurons to cortical layers by imaging depth.
Used in preprocessing (assign_layer, stored in celldata) and in the analyses (assign_layer2 with
params['layer_splitdepth']). Moved here from preprocessing/preprocesslib.py so analyses do not need the
preprocessing dependencies.
"""
import numpy as np

def assign_layer(celldata):
    celldata['layer'] = ''

    layers = {
        'V1': {
            'L2/3': (0, 200),
            'L4': (200, 275),
            'L5': (275, np.inf)
        },
        'PM': {
            'L2/3': (0, 200),
            'L4': (200, 275),
            'L5': (275, np.inf)
        },
        'AL': {
            'L2/3': (0, 200),
            'L4': (200, 275),
            'L5': (275, np.inf)
        },
        'RSP': {
            'L2/3': (0, 300),
            'L5': (300, np.inf)
        }
    }

    # layers = {
    #     'V1': {
    #         'L2/3': (0, 250),
    #         'L4': (250, 350),
    #         'L5': (350, np.inf)
    #     },
    #     'PM': {
    #         'L2/3': (0, 250),
    #         'L4': (250, 325),
    #         'L5': (325, np.inf)
    #     },
    #     'AL': {
    #         'L2/3': (0, 250),
    #         'L4': (250, 325),
    #         'L5': (325, np.inf)
    #     },
    #     'RSP': {
    #         'L2/3': (0, 300),
    #         'L5': (300, np.inf)
    #     }
    # }

    for roi, layerdict in layers.items():
        for layer, (mindepth, maxdepth) in layerdict.items():
            idx = celldata[(celldata['roi_name'] == roi) & (mindepth <= celldata['depth']) & (celldata['depth'] < maxdepth)].index
            celldata.loc[idx, 'layer'] = layer
    
    assert(celldata['layer'].notnull().all()), 'problematic assignment of layer based on ROI and depth'
    
    #References: 
    # V1: 
    # Niell & Stryker, 2008 Journal of Neuroscience
    # Gilman, et al. 2017 eNeuro
    # RSC/PM:
    # Zilles 1995 Rat cortex areal and laminar structure

    return celldata


def assign_layer2(celldata,splitdepth=300):
    celldata['layer'] = ''

    layers = {
        'V1': {
            'L2/3': (0, splitdepth),
            'L5': (splitdepth, np.inf)
        },
        'PM': {
            'L2/3': (0, splitdepth),
            'L5': (splitdepth, np.inf)
        },
        'AL': {
            'L2/3': (0, splitdepth),
            'L5': (splitdepth, np.inf)
        },
        'RSP': {
            'L2/3': (0, splitdepth),
            'L5': (splitdepth, np.inf)
        }
    }

    # layers = {
    #     'V1': {
    #         'L2/3': (0, 250),
    #         'L4': (250, 350),
    #         'L5': (350, np.inf)
    #     },
    #     'PM': {
    #         'L2/3': (0, 250),
    #         'L4': (250, 325),
    #         'L5': (325, np.inf)
    #     },
    #     'AL': {
    #         'L2/3': (0, 250),
    #         'L4': (250, 325),
    #         'L5': (325, np.inf)
    #     },
    #     'RSP': {
    #         'L2/3': (0, 300),
    #         'L5': (300, np.inf)
    #     }
    # }

    for roi, layerdict in layers.items():
        for layer, (mindepth, maxdepth) in layerdict.items():
            idx = celldata[(celldata['roi_name'] == roi) & (mindepth <= celldata['depth']) & (celldata['depth'] < maxdepth)].index
            celldata.loc[idx, 'layer'] = layer
    
    assert(celldata['layer'].notnull().all()), 'problematic assignment of layer based on ROI and depth'
    
    #References: 
    # V1: 
    # Niell & Stryker, 2008 Journal of Neuroscience
    # Gilman, et al. 2017 eNeuro
    # RSC/PM:
    # Zilles 1995 Rat cortex areal and laminar structure

    return celldata


