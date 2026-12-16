"""
Supplementary Figure 2: noise-correlation controls: stability across halves of the session, dependence on
single-cell properties (skew, depth, noise level), dF vs deconvolved (meanF-normalized) datasets.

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

dir_03b = pipeline_dir('03b_NC_stability', 'out')
dir_03c = pipeline_dir('03c_GR_noisecorr_cellprops', 'out')
dir_03d = pipeline_dir('03d_GR_tracecorr_cellprops', 'out')

rows = [
    [('a', os.path.join(dir_03b, 'TODO_NC_stability.pdf')),
     ('b', os.path.join(dir_03c, 'TODO_NC_vs_cellprops.pdf')),
     ('c', os.path.join(dir_03d, 'TODO_tracecorr_vs_cellprops.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S2.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
