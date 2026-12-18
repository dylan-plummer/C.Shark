"""Measured KO-arm tracks (``--ko-bigwig``).

Each named track is read from its own bigwig in the KO arm only; the WT arm (and
the WT copies the hierarchical delta uses) keeps its ``--bigwigs`` track. Both
scopes that support it share this module:

``open_ko_bigwigs``   validates the request and opens each bigwig, once per run.
``apply_ko_bigwigs``  rebinds the KO-arm arrays, after the ``--ko`` edits and
                      before the hierarchical RAD21 update.

The rebind never modifies an array in place, so the WT copies taken before the
perturbations stay untouched.
"""
from cshark.data.data_feature import GenomicFeature

__all__ = ['open_ko_bigwigs', 'apply_ko_bigwigs']


def open_ko_bigwigs(ko_bigwigs, input_track_names, input_track_paths, ko_data, chr_name,
                    alt_seq_active=False, norm='log'):
    """Validate ``--ko-bigwig`` and open every track. Returns ``{name: GenomicFeature}``.

    ``norm`` must match the transform the WT tracks were loaded with, since the
    measured track replaces one of them in the model input.
    """
    feats = {}
    for name, path in (ko_bigwigs or {}).items():
        if name not in input_track_names:
            raise SystemExit(f'--ko-bigwig {name}: not a model input track {input_track_names}.')
        if name in ko_data:
            raise SystemExit(f'--ko-bigwig {name}: also given in --ko; knock it out or replace it, not both.')
        if alt_seq_active:
            raise SystemExit('--ko-bigwig cannot be combined with --alt-fasta.')
        feat = GenomicFeature(path, norm)
        if not feat.track_present:
            raise SystemExit(f'--ko-bigwig {name}: cannot open {path}.')
        if feat.length(chr_name) is None:
            raise SystemExit(f'--ko-bigwig {name}: {chr_name} not in {path}.')
        feats[name] = feat
        print(f'[ko-bigwig] KO-arm {name} read from {path} (WT arm keeps '
              f'{input_track_paths[input_track_names.index(name)]}).')
    return feats


def apply_ko_bigwigs(feats, chr_name, start, window, ctcf_region, atac_region, other_regions,
                     input_track_names, channel_offset):
    """Replace the KO-arm arrays by the measured tracks over ``[start, start + window)``.

    Returns the (possibly rebound) ``(ctcf_region, atac_region, other_regions)``.
    """
    for name, feat in feats.items():
        measured = feat.get(chr_name, start, start + window)
        if name == 'ctcf':
            ctcf_region = measured
        elif name == 'atac':
            atac_region = measured
        else:
            other_regions[input_track_names.index(name) - channel_offset] = measured
    return ctcf_region, atac_region, other_regions
