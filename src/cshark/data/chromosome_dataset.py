import sys 
import os
import random
import pickle
import re
import pandas as pd
import numpy as np

from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.transform import resize
from torch.utils.data import Dataset

import cshark.data.data_feature as data_feature

def _f32(x):
    """float32 view/copy of an array (None and non-arrays pass through)."""
    return x.astype(np.float32, copy=False) if isinstance(x, np.ndarray) else x


def aligned_hic(source, start, end, res, image_scale):
    """Sample the native map at output bin centers, including the partial final bin."""
    origin = start - start % res
    n = (end - origin + res - 1) // res
    mat = source.get(origin, window=n * res, res=res).astype(np.float32, copy=False)
    step = (end - start) / (image_scale * res)
    if step > 1:
        mat = gaussian_filter(mat, sigma=(step - 1) / 2)
    centers = (start - origin) / res + (np.arange(image_scale) + 0.5) * step - 0.5
    return map_coordinates(mat, np.meshgrid(centers, centers, indexing='ij'), order=1, mode='nearest')


class ChromosomeDataset(Dataset):
    '''
    Dataloader that provide sequence, features, and HiC data. Assume input
    folder strcuture.

    Args:
        data_root (str): Directory including sequence features, and HiC matrix 
            as subdirectories.
        chr_name (str): Name of the represented chromosome (e.g. chr1)
            as ``root/DNA/chr1/DNA`` for DNA as an example.
        omit_regions (list of tuples): start and end of excluded regions
    '''
    def __init__(self, celltype_root, chr_name, omit_regions, 
                 feature_list, target_track_list,
                 predict_hic=True, predict_1d=False, 
                 celltype_root2=None,
                 alt_assembly=None,
                 target_res=10000,
                 target_mat_size=256,
                 target_1d_size=512,
                 hic_log_transform=True,
                 use_aug = True,
                 ctcf_ko=False,
                 allow_missing_hic=False,
                 noise_free_idx=(),
                 hierarchical_targets=False):
        self.hierarchical_targets = hierarchical_targets
        self.use_aug = use_aug
        self.noise_free_idx = set(noise_free_idx)   # input tracks kept noise-free
        self.ctcf_ko = ctcf_ko
        self.res = target_res # 10kb resolution
        self.target_1d_len = target_1d_size
        self.bins = 2097152 / self.res # 2M bins
        self.image_scale = target_mat_size # IMPORTANT, scale output to image scale (e.g 210 to 256)
        self.sample_bins = 500
        self.stride = 150 # bins
        self.chr_name = chr_name
        self.predict_hic = predict_hic
        self.predict_1d = predict_1d
        self.target_1d_len = target_1d_size
        self.hic_log_transform = hic_log_transform

        # print(f'Loading chromosome {chr_name}...')
        # print(f'Predicting Hi-C: {self.predict_hic}, Predicting 1D Tracks: {self.predict_1d}')
        # print(f'Using {self.res} resolution, {self.bins} bins, {self.image_scale} image scale')

        # Get the parent directory of celltype_root
        parent_dir = os.path.dirname(celltype_root)
        dna_sequence_path = os.path.join(parent_dir, 'dna_sequence', f'{chr_name}.fa.gz')
        if alt_assembly:
            celltype_parent_dir = os.path.dirname(parent_dir)
            dna_sequence_path = os.path.join(celltype_parent_dir, alt_assembly, 'dna_sequence', f'{chr_name}.fa.gz')

        self.seq = data_feature.SequenceFeature(path=dna_sequence_path)
        print(dna_sequence_path)

        if celltype_root2:
            parent_dir2 = os.path.dirname(celltype_root2)
            dna_sequence_path2 = os.path.join(parent_dir2, 'dna_sequence', f'{chr_name}.fa.gz')
            print(dna_sequence_path2)
            self.seq2 = data_feature.SequenceFeature(path=dna_sequence_path2)
        else:
            self.seq2 = None
        self.genomic_features = feature_list
        self.feature_strand_pairs = self.build_strand_pair_map(self.genomic_features)
        # Hi-C is only opened when it is actually used.  With predict_hic=False
        # (the trainers' --no-hic) the celltype directory does not need to contain
        # a hic_matrix/ at all -- loading it unconditionally made --no-hic crash on
        # 1D-only celltypes.
        #
        # With allow_missing_hic a celltype (or chromosome) without a Hi-C matrix
        # is still usable for its 1D tracks: get_data_at_interval returns an
        # all-zero matrix and ``hic_present`` tells the trainer to mask its loss.
        hic_path = f'{celltype_root}/hic_matrix/{chr_name}.npz'
        self.hic_present = self.predict_hic and os.path.isfile(hic_path)
        if self.predict_hic and not self.hic_present and not allow_missing_hic:
            raise FileNotFoundError(f'Hi-C matrix not found: {hic_path}')
        if self.hic_present:
            self.mat = data_feature.HiCFeature(path = hic_path)
        else:
            self.mat = None

        if self.predict_1d:
            self.target_tracks = target_track_list # Target 1D features
            if not self.target_tracks:
                 raise ValueError("predict_1d is True, but target_track_list is empty.")
        else:
            self.target_tracks = []
        self.target_track_strand_pairs = self.build_strand_pair_map(self.target_tracks)

        self.omit_regions = omit_regions
        self.check_length() # Check data length

        self.all_intervals = self.get_active_intervals()
        self.intervals = self.filter(self.all_intervals, omit_regions)

    def __getitem__(self, idx):
        start, end = self.intervals[idx]
        target_size = int(self.bins * self.res)

        # Shift Augmentations
        if self.use_aug: 
            start, end = self.shift_aug(target_size, start, end)
        else:
            start, end = self.shift_fix(target_size, start, end)

        seq, features, mat, target_1d_tracks = self.get_data_at_interval(start, end)
        # float32 throughout: the trainer casts inputs with .float() anyway, and a
        # 2 Mb window in float64 is ~200 MB per sample to push through the
        # DataLoader's shared memory (plus the augmentation arithmetic on it).
        seq = _f32(seq)
        features = [_f32(item) for item in features]
        if target_1d_tracks is not None:
            target_1d_tracks = [_f32(item) for item in target_1d_tracks]
        if self.seq2:
            seq2 = _f32(self.seq2.get(start, end))

        if self.use_aug:
            # Extra on sequence
            seq = self.gaussian_noise(seq, 0.1)
            # Genomic features
            features = [item if i in self.noise_free_idx else self.gaussian_noise(item, 0.1)
                        for i, item in enumerate(features)]
            if self.predict_1d and not self.hierarchical_targets:
                target_1d_tracks = [self.gaussian_noise(item, 0.1) for item in target_1d_tracks]
            # Reverse complement all data
            if self.seq2:
                seq2 = self.gaussian_noise(seq2, 0.1)
                chance = np.random.rand(1)
                if chance < 0.5:
                    seq, features, mat, target_1d_tracks = self.reverse(seq, features, mat, target_1d_tracks, chance=1.0)
                    seq2 = self.reverse_sequence(seq2)
            else:
                seq, features, mat, target_1d_tracks = self.reverse(seq, features, mat, target_1d_tracks)
        if self.seq2:
            seq = np.concatenate([seq, seq2], axis = 1)
        return seq, features, mat, target_1d_tracks, start, end

    def __len__(self):
        return len(self.intervals)

    def gaussian_noise(self, inputs, std = 1):
        # float32 normals from a generator seeded off numpy's global state, so
        # per-worker seeding (Lightning's seed_everything(workers=True)) still
        # makes runs reproducible; ~4x faster than float64 np.random.randn.
        rng = np.random.default_rng(np.random.randint(2 ** 31))
        noise = rng.standard_normal(np.shape(inputs), dtype=np.float32)
        noise *= std
        return inputs + noise

    def build_strand_pair_map(self, feature_list):
        strand_groups = {}
        strand_pairs = {}
        for idx, feature in enumerate(feature_list):
            track_name = os.path.splitext(os.path.basename(feature.path))[0]
            parsed_name = self.parse_strand_track_name(track_name)
            if parsed_name is None:
                continue
            base_name, strand = parsed_name
            strand_groups.setdefault(base_name, {})[strand] = idx

        for group in strand_groups.values():
            if 'plus' in group and 'minus' in group:
                plus_idx = group['plus']
                minus_idx = group['minus']
                strand_pairs[plus_idx] = minus_idx
                strand_pairs[minus_idx] = plus_idx
        return strand_pairs

    def parse_strand_track_name(self, track_name):
        match = re.match(r'^(.*?)[._-](plus|minus|pos|neg|forward|reverse|fwd|rev|sense|antisense)$', track_name, re.IGNORECASE)
        if match is None:
            return None

        strand_aliases = {
            'plus': 'plus',
            'pos': 'plus',
            'forward': 'plus',
            'fwd': 'plus',
            'sense': 'plus',
            'minus': 'minus',
            'neg': 'minus',
            'reverse': 'minus',
            'rev': 'minus',
            'antisense': 'minus',
        }
        base_name = match.group(1)
        strand = strand_aliases[match.group(2).lower()]
        return base_name, strand

    def swap_strand_specific_tracks(self, track_values, strand_pairs):
        if not track_values or not strand_pairs:
            return track_values

        swapped_tracks = list(track_values)
        for idx, paired_idx in strand_pairs.items():
            swapped_tracks[idx] = track_values[paired_idx]
        return swapped_tracks

    def reverse_sequence(self, seq):
        return self.complement(np.flip(seq, 0).copy())

    def reverse(self, seq, features, mat, target_1d_tracks, chance = 0.5):
        '''
        Reverse sequence and matrix
        '''
        r_bool = np.random.rand(1)
        if r_bool < chance:
            seq_r = np.flip(seq, 0).copy() # n x 5 shape
            features_r = [np.flip(item, 0).copy() for item in features] # n
            target_1d_tracks_r = [np.flip(item, 0).copy() for item in target_1d_tracks] # n
            mat_r = np.flip(mat, [0, 1]).copy() if mat is not None else None # n x n

            features_r = self.swap_strand_specific_tracks(features_r, self.feature_strand_pairs)
            target_1d_tracks_r = self.swap_strand_specific_tracks(target_1d_tracks_r, self.target_track_strand_pairs)

            # Complementary sequence
            seq_r = self.complement(seq_r)
        else:
            seq_r = seq
            features_r = features
            mat_r = mat
            target_1d_tracks_r = target_1d_tracks
        return seq_r, features_r, mat_r, target_1d_tracks_r

    def complement(self, seq, chance = 1.0):
        '''
        Complimentary sequence
        '''
        r_bool = np.random.rand(1)
        if r_bool < chance:
            seq_comp = seq[:, [1, 0, 3, 2, 4]]     # a<->t, c<->g, n stays (one copy, not five)
        else:
            seq_comp = seq
        return seq_comp

    def get_data_at_interval(self, start, end):
        '''
        Slice data from arrays with transformations
        '''
        # Sequence processing
        seq = self.seq.get(start, end)
        
        # Features processing
        features = [item.get(self.chr_name, start, end) for item in self.genomic_features]
        # Hi-C matrix processing (skipped entirely when predict_hic is False)
        mat = None
        if self.predict_hic and not self.hic_present:
            # Placeholder so the batch still collates; the trainer masks it out.
            mat = np.zeros((self.image_scale, self.image_scale))
        elif self.predict_hic:
            if self.hierarchical_targets:
                mat = aligned_hic(self.mat, start, end, self.res, self.image_scale)
            else:
                mat = self.mat.get(start, res=self.res)
                mat = resize(mat, (self.image_scale, self.image_scale), anti_aliasing=True, preserve_range=True)
            if self.hic_log_transform:
                mat = np.log(mat + 1)
        # Target 1D track processing
        loaded_paths = [item.path for item in self.genomic_features]
        target_1d_tracks_out = []
        if self.predict_1d:
            for item in self.target_tracks:
                if item.path in loaded_paths:
                    track = features[loaded_paths.index(item.path)]
                else:
                    track = item.get(self.chr_name, start, end)
                # Average linear signal within the exact genomic bins. Leave
                # missing-track placeholders and the shared input array intact.
                logged = self.hierarchical_targets and item.track_present and item.norm == 'log'
                if logged:
                    track = np.expm1(track)
                pooled = track.reshape(self.target_1d_len, -1).mean(axis=1)
                target_1d_tracks_out.append(np.log1p(pooled) if logged else pooled)
        return seq, features, mat, target_1d_tracks_out

    def get_active_intervals(self):
        '''
        Get intervals for sample data: [[start, end]]
        '''
        chr_bins = len(self.seq) / self.res
        data_size = (chr_bins - self.sample_bins) / self.stride
        starts = np.arange(0, data_size).reshape(-1, 1) * self.stride
        intervals_bin = np.append(starts, starts + self.sample_bins, axis=1)
        intervals = intervals_bin * self.res
        return intervals.astype(int)

    def filter(self, intervals, omit_regions):
        valid_intervals = []
        for start, end in intervals: 
            # Way smaller than omit or way larger than omit
            start_cond = start <= omit_regions[:, 1]
            end_cond = omit_regions[:, 0] <= end
            #import pdb; pdb.set_trace()
            if sum(start_cond * end_cond) == 0:
                valid_intervals.append([start, end])
        return valid_intervals

    def encode_seq(self, seq):
        ''' 
        encode dna to onehot (n x 5)
        '''
        seq_emb = np.zeros((len(seq), 5))
        seq_emb[np.arange(len(seq)), seq] = 1
        return seq_emb

    def shift_aug(self, target_size, start, end):
        '''
        All unit are in basepairs
        '''
        step = self.res if self.hierarchical_targets and self.predict_hic else 1
        offset = random.choice(range(0, end - start - target_size, step))
        return start + offset , start + offset + target_size

    def shift_fix(self, target_size, start, end):
        offset = 0
        return start + offset , start + offset + target_size

    def check_length(self):
        # Compare against the first track that actually exists: a missing bigwig
        # reports length 0, so checking track [0] blindly fails whenever the
        # first-listed track is the one a celltype lacks.
        present_inputs = [f for f in self.genomic_features if f.track_present]
        present_targets = [f for f in self.target_tracks if f.track_present]
        # Check sequence vs first *input* feature
        if present_inputs:
             assert len(self.seq.seq) == present_inputs[0].length(self.chr_name), f'Sequence {len(self.seq)} and First feature {present_inputs[0].length(self.chr_name)} have different length.'
        # Check sequence vs first *target* 1D track (if applicable)
        if self.predict_1d and present_targets:
             assert len(self.seq.seq) == present_targets[0].length(self.chr_name), f'Sequence {len(self.seq)} and First target track {present_targets[0].length(self.chr_name)} have different length.'
        # Check Hi-C length consistency (if applicable)
        if self.predict_hic and self.mat:
             assert abs(len(self.seq) / self.res -  len(self.mat)) < 2, f'Sequence {len(self.seq) / self.res} and Hi-C {len(self.mat)} have different length.' 

def get_feature_list(root_dir, feat_dicts, ctcf_ko=False):
    '''
    Args:
        features: a list of dicts with 
            1. file name
            2. norm status
    Returns:
        feature_list: a list of genomic features (bigwig files)
    '''
    feat_list = []
    for feat_item in feat_dicts:
        file_name = feat_item['file_name']
        file_path = f'{root_dir}/{file_name}'
        norm = feat_item['norm']
        feat_list.append(data_feature.GenomicFeature(file_path, norm, knockout=ctcf_ko))
    return feat_list

def proc_centrotelo(bed_dir):
    ''' Take a bed file indicating location, output a dictionary of items 
    by chromosome which contains a list of 2 value lists (range of loc)
    '''
    df = pd.read_csv(bed_dir , sep = '\t', names = ['chr', 'start', 'end'], usecols = [0, 1, 2])
    chrs = df['chr'].unique()
    centrotelo_dict = {}
    for chr_name in chrs:
        sub_df = df[df['chr'] == chr_name]
        regions = sub_df.drop('chr', axis = 1).to_numpy()
        centrotelo_dict[chr_name] = regions
    return centrotelo_dict
