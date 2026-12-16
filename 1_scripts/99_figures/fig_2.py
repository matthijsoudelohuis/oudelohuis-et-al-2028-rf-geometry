"""
Composes Main Figure 2 (noise correlations within and across areas versus retinotopic distance, behavior-related vs
unrelated activity, labeled neurons) from panel PDFs in 2_pipeline/<script>/out. Panel files marked TODO are
placeholders.
"""

#%%
import os
from rfgeometry.figlib import compose_pdf_panels
from rfgeometry.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_05a = pipeline_dir('05a_GRGN_distance_deltaRF', 'out')
dir_06a = pipeline_dir('06a_GRGN_deltaRF_across', 'out')
dir_05b = pipeline_dir('05b_SP_distance_deltaRF', 'out')
dir_06c = pipeline_dir('06c_corr_stats_areas_layers', 'out')
dir_07a = pipeline_dir('07a_corr_stats_labeled', 'out')

rows = [
    [('a', os.path.join(dir_05b, 'TODO_corr_vs_deltaRF_behavior_vs_residual.pdf')),
     ('b', os.path.join(dir_05a, 'TODO_corr_vs_deltaRF_areapairs.pdf')),
     ('c', os.path.join(dir_05a, 'TODO_decay_fits_areapairs.pdf'))],
    [('d', os.path.join(dir_06c, 'TODO_corr_stats_areapairs.pdf')),
     ('e', os.path.join(dir_07a, 'TODO_corr_labeled_vs_unlabeled.pdf')),
     ('f', os.path.join(dir_06a, 'TODO_radial_profiles.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_2.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
