# -*- coding: utf-8 -*-
"""
Runs receptive field mapping (sparse noise, RF protocol) for the selected animals and sessions with
rfgeometry.preprocessing.locate_rf. Set animal ids and dates at the top; an empty list processes all animals with
RF sessions.
"""

import os
from rfgeometry.loaddata.get_data_folder import *

from rfgeometry.preprocessing.locate_rf import locate_rf_session
from rfgeometry.preprocessing.locate_rf_v2 import locate_rf_session_v2, update_celldata_rf_v2

# animal_ids          = ['LPE12223'] #If empty than all animals in folder will be processed
# animal_ids          = ['LPE12013'] #If empty than all animals in folder will be processed
# animal_ids          = [ 'LPE11086',
#  'LPE10919',
#  'LPE12223',
#  'LPE12385']
animal_ids          = [] #If empty than all animals in folder will be processed
date_filter         = []
# date_filter         = ['2023_04_12']
# date_filter         = ['2024_05_07']
# date_filter        = ['2023_10_12']
# animal_ids          = ['LPE09665', 'LPE11495', 'LPE11998', 'LPE12013'] #If empty than all animals in folder will be processed
animal_ids          = ['LPE11997'] #If empty than all animals in folder will be processed

protocols           = ['RF']

## Loop over all selected animals and folders
if len(animal_ids) == 0:
    animal_ids =  get_animals_protocol(protocols)

for animal_id in animal_ids: #for each animal

    # rawdatadir = get_rawdata_drive([animal_id],protocols=protocols)
    rawdatadir = 'L:\\RawData\\'

    sessiondates = os.listdir(os.path.join(rawdatadir,animal_id)) 
    
    if 'DN' in protocols:
        date_filter = [date for date in sessiondates if os.path.exists(os.path.join(rawdatadir,animal_id,date,'DN','Imaging'))]

    if any(date_filter): #If dates specified, then process only those:
        sessiondates = [x for x in sessiondates if x in date_filter]

    for sessiondate in sessiondates: #for each of the sessions for this animal
        print('')
        ###################  Run one of these functions for all selected sessions:  ################
        # gen_red_images(rawdatadir,animal_id,sessiondate)
        # proc_labeling_session(rawdatadir,animal_id,sessiondate,saveoverlay=True,showcells=False,overlap_threshold=0.5,gcamp_proj='max_proj')

        # locate_rf_session(rawdatadir,animal_id,sessiondate,signals=['F','Fneu'],savemaps=False,method='2dgauss')  # v1
        # RF v2 (robust fit, block-center coordinates, shuffle-null significance, split halves; see locate_rf_v2):
        thr = locate_rf_session_v2(rawdatadir,animal_id,sessiondate,signals=['F','Fneu'])
        if thr is not None:  # then into celldata.csv of all protocols of this session, with Fsmooth
            update_celldata_rf_v2(rawdatadir,animal_id,sessiondate)
        # locate_rf_session(rawdatadir,animal_id,sessiondate,signals=['F','Fneu','Favg','Fblock'],savemaps=False,method='ttest')
        # preprocess_smoothRF(rawdatadir,animal_id,sessiondate,rf_type='Fneu')
