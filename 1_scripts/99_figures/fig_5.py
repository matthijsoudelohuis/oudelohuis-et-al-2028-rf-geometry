"""
Main Figure 5: laminar and projection-specific interareal motifs (V1 L2/3 feedforward, PM L2/3 and L5
feedback) and the multivariate view: matched-RF communication and the covariance dimensions carrying the
collinear structure; summary of motifs.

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

dir_06c = pipeline_dir('06c_GR_collinear', 'out')
dir_07a = pipeline_dir('07a_RRR_match_mismatch_RF', 'out')
dir_07b = pipeline_dir('07b_collinear_covariance_dims', 'out')

rows = [
    [('a', os.path.join(dir_06c, 'TODO_maps_projpairs_FF.pdf')),
     ('b', os.path.join(dir_06c, 'TODO_maps_projpairs_FB_L23.pdf')),
     ('c', os.path.join(dir_06c, 'TODO_maps_projpairs_FB_L5.pdf'))],
    [('d', os.path.join(dir_07a, 'TODO_RRR_match_mismatch.pdf')),
     ('e', os.path.join(dir_07b, 'TODO_CSI_cumulative_modes.pdf')),
     ('f', os.path.join(dir_06c, 'TODO_summary_motifs.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_5.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
