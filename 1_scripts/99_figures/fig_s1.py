"""
Composes Supplementary Figure 1 (RF mapping: fit quality, RF size, delta RF distributions) from panel PDFs in
2_pipeline/<script>/out. Panel files marked TODO are placeholders.
"""

#%%
import os
from rfgeometry.figlib import compose_pdf_panels
from rfgeometry.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_02a = pipeline_dir('02a_quantification_RF', 'out')
dir_02b = pipeline_dir('02b_cortical_mag', 'out')

rows = [
    [('a', os.path.join(dir_02a, 'TODO_RF_r2_distribution.pdf')),
     ('b', os.path.join(dir_02a, 'TODO_frac_RF_V1_PM.pdf')),
     ('c', os.path.join(dir_02a, 'TODO_RF_size_V1_PM.pdf'))],
    [('d', os.path.join(dir_02a, 'TODO_RF_smoothing_outliers.pdf')),
     ('e', os.path.join(dir_02a, 'TODO_deltaRF_per_session.pdf')),
     ('f', os.path.join(dir_02b, 'TODO_cortical_mag_per_session.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S1.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
