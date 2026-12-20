"""
Composes Main Figure 1 (V1-PM imaging with labeled feedforward and feedback neurons, RF mapping and the delta RF
framework) from panel PDFs in 2_pipeline/<script>/out. Panel files marked TODO are placeholders.
"""

#%%
import os
from rfgeometry.figlib import compose_pdf_panels
from rfgeometry.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_02a = pipeline_dir('02a_quantification_RF', 'out')
dir_02b = pipeline_dir('02b_cortical_mag', 'out')
dir_05d = pipeline_dir('06c_validation_collinear', 'out')

rows = [
    [('a', os.path.join(dir_02a, 'TODO_schematic_setup_labeling.pdf')),
     ('b', os.path.join(dir_02a, 'TODO_example_FOV_V1_PM.pdf')),
     ('c', os.path.join(dir_02a, 'TODO_RF_maps_example_session.pdf'))],
    [('d', os.path.join(dir_02a, 'TODO_deltaRF_distribution_areapairs.pdf')),
     ('e', os.path.join(dir_02b, 'TODO_cortical_magnification.pdf')),
     ('f', os.path.join(dir_05d, 'TODO_schematic_rotated_deltaRF.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_1.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
