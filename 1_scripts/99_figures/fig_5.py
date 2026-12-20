"""
Composes Main Figure 5 (laminar and projection-specific interareal motifs and the multivariate view) from panel
PDFs in 2_pipeline/<script>/out. Panel files marked TODO are placeholders.
"""

#%%
import os
from rfgeometry.figlib import compose_pdf_panels
from rfgeometry.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_07d = pipeline_dir('07d_GR_geometry_labeled', 'out')
dir_08a = pipeline_dir('09a_RRR_match_mismatch_RF', 'out')
dir_08b = pipeline_dir('09b_collinear_covariance_dims', 'out')

rows = [
    [('a', os.path.join(dir_07d, 'TODO_maps_projpairs_FF.pdf')),
     ('b', os.path.join(dir_07d, 'TODO_maps_projpairs_FB_L23.pdf')),
     ('c', os.path.join(dir_07d, 'TODO_maps_projpairs_FB_L5.pdf'))],
    [('d', os.path.join(dir_08a, 'TODO_RRR_match_mismatch.pdf')),
     ('e', os.path.join(dir_08b, 'TODO_CSI_cumulative_modes.pdf')),
     ('f', os.path.join(dir_07d, 'TODO_summary_motifs.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_5.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
