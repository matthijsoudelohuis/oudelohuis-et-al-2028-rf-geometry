"""
Main Figure 2: noise correlations within and across areas decay with retinotopic distance, are carried by
activity unrelated to behavior, and are increased between labeled neurons (tuning-independent structure).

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

dir_05a = pipeline_dir('05a_GRGN_spatial_corr', 'out')
dir_05b = pipeline_dir('05b_spatial_cov_radial', 'out')
dir_05c = pipeline_dir('05c_corr_stats_areapairs', 'out')

rows = [
    [('a', os.path.join(dir_05b, 'TODO_corr_vs_deltaRF_behavior_vs_residual.pdf')),
     ('b', os.path.join(dir_05a, 'TODO_corr_vs_deltaRF_areapairs.pdf')),
     ('c', os.path.join(dir_05a, 'TODO_decay_fits_areapairs.pdf'))],
    [('d', os.path.join(dir_05c, 'TODO_corr_stats_areapairs.pdf')),
     ('e', os.path.join(dir_05c, 'TODO_corr_labeled_vs_unlabeled.pdf')),
     ('f', os.path.join(dir_05b, 'TODO_radial_profiles.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_2.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
