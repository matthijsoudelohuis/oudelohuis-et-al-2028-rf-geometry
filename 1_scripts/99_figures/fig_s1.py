"""
Supplementary Figure 1: RF mapping in V1 and PM: fit quality, fraction of neurons with an RF, RF size,
RF smoothing/outlier exclusion, delta RF distributions per area pair and per session.

Composes the panel PDFs made by the numbered scripts (2_pipeline/<script>/out) at their native print size.
To update a panel, re-run that script (or its promoted rfgeometry.plots function), then this one.
Panel file names marked TODO are placeholders: replace them once the panel is final. The layout follows
analysis_plan.md section 9 and will change with the manuscript.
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
