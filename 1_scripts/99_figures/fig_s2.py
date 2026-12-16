"""
Composes Supplementary Figure 2 (noise-correlation controls: stability, single-cell properties, dF vs deconv) from
panel PDFs in 2_pipeline/<script>/out. Panel files marked TODO are placeholders.
"""

#%%
import os
from rfgeometry.figlib import compose_pdf_panels
from rfgeometry.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_04a = pipeline_dir('04a_NC_stability', 'out')
dir_04b = pipeline_dir('04b_corr_cellprops', 'out')

rows = [
    [('a', os.path.join(dir_04a, 'TODO_NC_stability.pdf')),
     ('b', os.path.join(dir_04b, 'TODO_NC_vs_cellprops.pdf')),
     ('c', os.path.join(dir_04b, 'TODO_tracecorr_vs_cellprops.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S2.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
