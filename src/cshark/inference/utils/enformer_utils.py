"""
Enformer-based perturbation utilities for C.Shark.

Provides functions to:
  1. Load an Enformer model (pre-trained or fine-tuned checkpoint)
  2. Predict 1D tracks from DNA sequence using a sliding-window approach
  3. Compute the delta between WT and ALT Enformer predictions
  4. Apply that delta to experimental 1D tracks (the "enformer_seq" KO mode)

This allows perturb.py to support an ``enformer_seq`` knockout mode where
sequence variants are evaluated through Enformer and the predicted
fold-change is transferred onto actual experimental bigwig data.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F

# Enformer constants (matching hierarchical_predict_with_enformer.py)
ENFORMER_CONTEXT_LENGTH = 196_608
ENFORMER_TARGET_LEN = 896 * 128  # 114,688 bp
ENFORMER_TRIM = (ENFORMER_CONTEXT_LENGTH - ENFORMER_TARGET_LEN) // 2  # 40,960 bp
ENFORMER_DOWNSAMPLE_FACTOR = 128
ENFORMER_OUTPUT_BINS = 896

# Sequence encoding used in perturb.py (ATCGN)
EN_DICT = {'a': 0, 't': 1, 'c': 2, 'g': 3, 'n': 4}

# Default mapping from short track names to Enformer target descriptions.
# Matches the target_map used in TrainModule (hierarchical_predict_with_enformer.py).
# Species-specific mappings are keyed as ``(species, track_name)``.
DEFAULT_TARGET_MAP = {
    'ctcf':     {'human': 'CTCF:H1-hESC',             'mouse': 'CHIP:CTCF:C57BL/6 ES-Bruce4'},
    'atac':     {'human': 'DNASE:H1-hESC',            'mouse': 'DNASE:129 ES-E14'},
    'rad21':    {'human': 'CHIP:RAD21:H1-hESC',       'mouse': 'CHIP:RAD21:DBA/2 MEL cell line'},
    'h3k27ac':  {'human': 'CHIP:H3K27ac:H1-hESC',     'mouse': 'CHIP:H3K27ac:C57BL/6 ES-Bruce4'},
    'h3k4me3':  {'human': 'CHIP:H3K4me3:H1-hESC',     'mouse': 'CHIP:H3K4me3:129 ES-E14'},
    'h3k9me3':  {'human': 'CHIP:H3K9me3:H1-hESC',     'mouse': 'CHIP:H3K9me3:C57BL/6 ES-Bruce4'},
    'h3k36me3': {'human': 'CHIP:H3K36me3:H1-hESC',    'mouse': 'CHIP:H3K36me3:129 ES-E14'},
    'h3k27me3': {'human': 'CHIP:H3K27me3:H1-hESC',    'mouse': 'CHIP:H3K27me3:C57BL/6 ES-Bruce4'},
}

GM12878_TARGET_MAP = {
    'ctcf':     'CTCF:GM12878',
    'atac':     'DNASE:GM12878',
    'rad21':    'CHIP:RAD21:GM12878',
    'h3k27ac':  'CHIP:H3K27ac:GM12878',
    'h3k4me3':  'CHIP:H3K4me3:GM12878',
    'h3k36me3': 'CHIP:H3K36me3:GM12878',
    'h3k27me3': 'CHIP:H3K27me3:GM12878',
}


# ---------------------------------------------------------------------------
# Enformer target index resolution
# ---------------------------------------------------------------------------

def get_target_indices(species: str, target: str) -> np.ndarray:
    """Fetch numerical indices for a target description from the Basenji
    targets file.

    Mirrors ``TrainModule.get_target_indices`` but is usable standalone.

    Parameters
    ----------
    species : str
        ``'human'`` or ``'mouse'``.
    target : str
        Substring to match in the ``description`` column (case-insensitive).

    Returns
    -------
    indices : np.ndarray of int
        Zero-based indices into the selected Enformer species head.
    """
    import pandas as pd
    targets_file = (
        f"https://raw.githubusercontent.com/calico/basenji/master/"
        f"manuscripts/cross2020/targets_{species}.txt"
    )
    targets_df = pd.read_csv(targets_file, sep='\t')
    idx_offset = targets_df['index'].min()
    mask = targets_df['description'].str.contains(target, case=False)
    indices = targets_df[mask]['index'].values - idx_offset
    if len(indices) == 0:
        raise ValueError(
            f"No Enformer tracks found for target '{target}' in species "
            f"'{species}'.  Check DEFAULT_TARGET_MAP or pass custom "
            f"target descriptions."
        )
    return indices


# ---------------------------------------------------------------------------
# Adapter wrapper  (standalone version of HESCHeadAdapterWrapper)
# ---------------------------------------------------------------------------

class EnformerHeadAdapterWrapper(torch.nn.Module):
    """Lightweight adapter that sits on top of the Enformer trunk and projects
    its embeddings to a small set of user-specified tracks.

    This is a standalone version of the ``HESCHeadAdapterWrapper`` defined
    inside ``TrainModule.get_hESC_wrapper``.  It can optionally copy the
    pre-trained Enformer head weights for the selected track indices so that
    predictions are immediately meaningful without fine-tuning.

    Parameters
    ----------
    enformer : torch.nn.Module
        A loaded ``enformer_pytorch`` model instance.
    track_indices : list[int]
        Numerical indices into the Enformer output head for the tracks of
        interest (one per desired output track).
    species : str
        ``'human'`` or ``'mouse'`` — selects which Enformer head to
        initialise from.
    load_pretrained : bool
        If *True*, copy weights/biases from the original Enformer head for
        the selected indices.  Recommended for zero-shot usage.
    """

    def __init__(self, enformer, track_indices, species='human',
                 load_pretrained=True, num_head_groups=1, head_group_names=None):
        super().__init__()
        self.enformer = enformer
        self.track_indices = track_indices
        self.species = species
        self.num_head_groups = max(1, int(num_head_groups))
        self.split_heads = self.num_head_groups > 1
        self.head_group_names = list(head_group_names) if head_group_names else None
        #: Which head set ``forward`` uses when no ``head_group`` is passed.  Inference
        #: is per-celltype, so callers set this once instead of threading it through.
        self.default_head_group = 0

        # Enformer trunk output dim is dim * 2 (e.g. 1536 * 2 = 3072)
        embedding_dim = enformer.dim * 2

        if self.split_heads:
            # Per-celltype-group head sets: to_tracks[group][track].  Mirrors the
            # training-time layout so checkpoints load with strict=True.
            self.to_tracks = torch.nn.ModuleList([
                torch.nn.ModuleList([
                    torch.nn.Linear(in_features=embedding_dim, out_features=1)
                    for _ in track_indices
                ])
                for _ in range(self.num_head_groups)
            ])
            self.scale = torch.nn.Parameter(torch.ones(self.num_head_groups, len(track_indices)))
            self.bias = torch.nn.Parameter(torch.zeros(self.num_head_groups, len(track_indices)))
        else:
            # Per-track linear projections
            self.to_tracks = torch.nn.ModuleList([
                torch.nn.Linear(in_features=embedding_dim, out_features=1)
                for _ in track_indices
            ])

            # Learnable per-track scale and bias
            self.scale = torch.nn.Parameter(torch.ones(len(track_indices)))
            self.bias = torch.nn.Parameter(torch.zeros(len(track_indices)))

        if load_pretrained:
            # _heads['human'] is Sequential(Linear, Softplus)
            original_linear = enformer._heads[self.species][0]
            with torch.no_grad():
                for i, original_idx in enumerate(track_indices):
                    w = original_linear.weight.data[original_idx].unsqueeze(0).clone()
                    b = original_linear.bias.data[original_idx].unsqueeze(0).clone()
                    heads = ([self.to_tracks[g][i] for g in range(self.num_head_groups)]
                             if self.split_heads else [self.to_tracks[i]])
                    for head in heads:
                        head.weight.data = w.clone()
                        head.bias.data = b.clone()

        self.activation = torch.nn.Softplus()

    def set_head_group(self, group):
        """Select the head set used by subsequent ``forward`` calls.

        ``group`` may be an int index or one of ``head_group_names`` (typically the
        celltype name used at training time).  No-op for shared-head checkpoints.
        """
        if not self.split_heads:
            if group not in (None, 0):
                print(f'[enformer_utils] Checkpoint has a single shared head set; '
                      f'ignoring head group {group!r}.')
            return self
        if isinstance(group, str):
            if not self.head_group_names or group not in self.head_group_names:
                raise ValueError(f'Unknown head group {group!r}; checkpoint has '
                                 f'{self.head_group_names}.')
            group = self.head_group_names.index(group)
        group = int(group)
        if not 0 <= group < self.num_head_groups:
            raise ValueError(f'head group {group} out of range for '
                             f'{self.num_head_groups} groups.')
        self.default_head_group = group
        return self

    def _project(self, embeddings, group):
        heads = self.to_tracks[group] if self.split_heads else self.to_tracks
        track_preds = []
        for track_i, linear_layer in enumerate(heads):
            track_output = linear_layer(embeddings)
            if self.split_heads:
                scale, bias = self.scale[group, track_i], self.bias[group, track_i]
            else:
                scale, bias = self.scale[track_i], self.bias[track_i]
            track_preds.append(track_output * scale + bias)

        # (batch, 896, num_selected_tracks)
        return torch.cat(track_preds, dim=-1)

    def predict_all_head_groups(self, x):
        """Every head group's prediction from ONE trunk pass -> (B, 896, K, G).

        Celltype-split heads sit on a shared trunk, and for a celltype comparison
        the input sequence is identical across celltypes -- only the head differs.
        Running ``forward`` once per celltype would repeat the expensive trunk
        forward G times for identical input; this computes the embedding once and
        projects it through every group.  For a shared-head checkpoint G == 1.
        """
        embeddings = self.enformer(x, return_only_embeddings=True)
        if not self.split_heads:
            return self.activation(self._project(embeddings, None)).unsqueeze(-1)
        outs = [self.activation(self._project(embeddings, g))
                for g in range(self.num_head_groups)]
        return torch.stack(outs, dim=-1)

    def forward(self, x, head_group=None):
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, seq_len, 4)
            One-hot encoded sequence in ACGT order.
        head_group : int or str or None
            Head set to use for split-head checkpoints.  Defaults to
            ``default_head_group`` (see :meth:`set_head_group`).  Ignored when the
            checkpoint has a single shared head set.

        Returns
        -------
        preds : torch.Tensor, shape (batch, 896, num_tracks)
        """
        embeddings = self.enformer(x, return_only_embeddings=True)

        if not self.split_heads:
            return self.activation(self._project(embeddings, None))

        group = self.default_head_group if head_group is None else head_group
        if isinstance(group, str):
            group = self.head_group_names.index(group)
        return self.activation(self._project(embeddings, int(group)))


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_enformer_pretrained(target_tracks=None, species='human', celltype=None,
                             load_pretrained_heads=True, device=None):
    """Load the pre-trained Enformer and wrap it for a specific set of tracks.

    The returned model directly outputs ``(batch, 896, len(target_tracks))``
    — no need to slice into the full 5 313-track head.

    Parameters
    ----------
    target_tracks : list[str] or None
        Short track names (keys of ``DEFAULT_TARGET_MAP``), e.g.
        ``['ctcf', 'atac', 'rad21']``.  If *None*, defaults to
        ``['ctcf', 'atac']``.
    species : str
        ``'human'`` or ``'mouse'``.
    load_pretrained_heads : bool
        If *True* (default), copy the original Enformer head weights for
        the selected tracks so predictions are usable without fine-tuning.
    device : torch.device or None

    Returns
    -------
    model : EnformerHeadAdapterWrapper
        Wrapped model in eval mode.
    track_names : list[str]
        Ordered track names matching the model's output columns.
    device : torch.device
    """
    from enformer_pytorch import from_pretrained

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if target_tracks is None:
        target_tracks = ['ctcf', 'atac']

    # Resolve short names → Enformer target indices
    track_indices = []
    resolved_names = []
    for track_name in target_tracks:
        if track_name in DEFAULT_TARGET_MAP:
            desc = DEFAULT_TARGET_MAP[track_name].get(species)
            if desc is None:
                raise ValueError(
                    f"No target description for track '{track_name}' in "
                    f"species '{species}'.  Add it to DEFAULT_TARGET_MAP or "
                    f"use load_enformer_from_checkpoint instead."
                )
            if celltype is not None:
                if 'GM12878' in celltype:
                    if track_name in GM12878_TARGET_MAP:
                        desc = GM12878_TARGET_MAP.get(track_name)
        else:
            # Treat the name itself as a target description for flexibility
            desc = track_name
        indices = get_target_indices(species, desc)
        if len(indices) > 1:
            print(
                f"[enformer_utils] Found {len(indices)} Enformer heads for "
                f"'{desc}'. Using index {int(indices[0])}."
            )
        track_indices.append(int(indices[0]))
        resolved_names.append(track_name)

    print(f"[enformer_utils] Loading pre-trained Enformer for species='{species}'")
    print(f"[enformer_utils] Target tracks: {resolved_names}")
    print(f"[enformer_utils] Enformer head indices: {track_indices}")

    enformer = from_pretrained('EleutherAI/enformer-official-rough',
                               use_tf_gamma=True)
    # Freeze all parameters — we are not fine-tuning, just predicting
    for param in enformer.parameters():
        param.requires_grad = False

    wrapper = EnformerHeadAdapterWrapper(
        enformer,
        track_indices,
        species=species,
        load_pretrained=load_pretrained_heads,
    )
    wrapper.eval()
    wrapper.to(device)
    return wrapper, resolved_names, device


def load_enformer_from_checkpoint(checkpoint_path, device=None, enformer_tracks=None,
                                  head_celltype=None):
    """Load a fine-tuned Enformer wrapper from a hierarchical training checkpoint.

    The checkpoint is expected to contain a ``TrainModule`` with an ``enformer``
    attribute (the ``HESCHeadAdapterWrapper``).

    Returns
    -------
    enformer_wrapper : torch.nn.Module
        The fine-tuned adapter wrapper in eval mode.
    track_names : list[str]
        Names of the output tracks (e.g. ``['ctcf', 'atac', 'h3k27ac', ...]``).
    device : torch.device
    """
    import argparse

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    hparams = argparse.Namespace(**checkpoint['hyper_parameters'])
    state_dict = checkpoint.get('state_dict', {})

    requested_track_names = list(enformer_tracks) if enformer_tracks is not None else None

    is_hierarchical = any(key.startswith('input_pred_model.') for key in state_dict)
    has_enformer_weights = any(key.startswith('enformer.') for key in state_dict)

    # ------------------------------------------------------------------
    # Preferred robust path: any checkpoint that carries a fine-tuned Enformer
    # adapter under ``enformer.*`` (both the end-to-end hierarchical trainer AND
    # the standard Enformer fine-tuner store one). Rebuild the standalone wrapper
    # directly from those weights instead of reconstructing the whole TrainModule.
    # This decouples inference from the training module's internals and, crucially,
    # works even when there is NO layer-2 RAD21 predictor (rad21-free datasets ->
    # ``input_pred_model`` is absent, so ``is_hierarchical`` is False), and lets a
    # SINGLE unified checkpoint serve as --model, --hierarchical-model AND
    # --enformer-model simultaneously.
    # ------------------------------------------------------------------
    if has_enformer_weights:
        enformer_state = {k[len('enformer.'):]: v for k, v in state_dict.items()
                          if k.startswith('enformer.')}
        # Head layout. Shared heads are 'to_tracks.<track>.weight' (3 dot-parts);
        # celltype-split heads (--enformer-split-heads-by-celltype) are
        # 'to_tracks.<group>.<track>.weight' (4 parts).
        head_keys = [k for k in enformer_state
                     if k.startswith('to_tracks.') and k.endswith('.weight')]
        split_layout = any(len(k.split('.')) == 4 for k in head_keys)
        if split_layout:
            num_head_groups = len({k.split('.')[1] for k in head_keys})
            num_heads = sum(1 for k in head_keys if k.split('.')[1] == '0')
        else:
            num_head_groups = 1
            num_heads = len(head_keys)

        head_group_names = getattr(hparams, 'enformer_head_group_names', None)
        head_group_names = list(head_group_names) if head_group_names else None

        # Hierarchical checkpoints name the Enformer heads via ``enformer_tracks``;
        # standard Enformer fine-tuning checkpoints via ``output_features``.
        track_names = getattr(hparams, 'enformer_tracks', None) or getattr(hparams, 'output_features', None)
        track_names = list(track_names) if track_names else None
        if not track_names:
            fallback = ['ctcf', 'atac', 'h3k27ac', 'h3k4me3', 'h3k9me3', 'h3k36me3', 'h3k27me3']
            track_names = fallback[:num_heads]
            print(f"[enformer_utils] Warning: neither 'enformer_tracks' nor 'output_features' "
                  f"in hparams; defaulting to first {num_heads} tracks {track_names}.")
        elif len(track_names) != num_heads:
            # e.g. output_features carried extra non-Enformer targets; keep the
            # first num_heads (adapter head order matches track order at train time).
            print(f"[enformer_utils] Warning: {len(track_names)} hparam track names but "
                  f"{num_heads} adapter heads; using the first {num_heads}: {track_names[:num_heads]}.")
            track_names = track_names[:num_heads]

        if requested_track_names is not None:
            missing_tracks = [t for t in requested_track_names if t not in track_names]
            if missing_tracks:
                raise ValueError(
                    f"Requested --enformer-tracks {missing_tracks} are not present in "
                    f"checkpoint outputs {track_names}."
                )

        assembly = str(getattr(hparams, 'dataset_assembly', 'hg38'))
        species = 'human' if assembly.startswith('hg') else 'mouse'

        from enformer_pytorch import from_pretrained
        enformer = from_pretrained('EleutherAI/enformer-official-rough', use_tf_gamma=True)
        for param in enformer.parameters():
            param.requires_grad = False
        # Indices are only used for the (skipped) pretrained-head copy; their
        # count is what defines the number of heads to rebuild.
        wrapper = EnformerHeadAdapterWrapper(
            enformer, list(range(num_heads)), species=species, load_pretrained=False,
            num_head_groups=num_head_groups, head_group_names=head_group_names,
        )
        wrapper.load_state_dict(enformer_state, strict=True)
        if split_layout:
            # Inference runs one celltype at a time, so pin the head set now.  Without
            # an explicit choice fall back to group 0 and say so -- silently using
            # another celltype's head would look like a bad model, not a wrong flag.
            if head_celltype is not None:
                wrapper.set_head_group(head_celltype)
            else:
                print(f'[enformer_utils] Checkpoint has {num_head_groups} celltype-split '
                      f'head sets {head_group_names or list(range(num_head_groups))}; no '
                      f'head_celltype given, defaulting to '
                      f'{(head_group_names or [0])[0]!r}.')
            chosen = wrapper.default_head_group
            print(f'[enformer_utils] Using layer-1 head group {chosen}'
                  + (f" ({head_group_names[chosen]})" if head_group_names else ''))
        wrapper.eval()
        wrapper.to(device)
        # Stash the training hparams so callers can recover how the 1D targets
        # were normalised (``bigwig_log_transform``) without re-reading the ckpt.
        wrapper.checkpoint_hparams = hparams
        print(f"[enformer_utils] Loaded fine-tuned Enformer adapter directly from "
              f"`enformer.*` weights ({num_heads} heads). Tracks: {track_names}")
        if requested_track_names is not None:
            print(f"[enformer_utils] Restricting perturbation to requested tracks: {requested_track_names}")
        return wrapper, track_names, device

    if is_hierarchical:
        # Fallback: hierarchical checkpoint without `enformer.*` weights — rebuild
        # the full TrainModule and pull out its (untrained) Enformer.
        from cshark.inference.hierarchical_predict_with_enformer import TrainModule

        if not hasattr(hparams, 'enformer_tracks') or hparams.enformer_tracks is None:
            print(f"[enformer_utils] Warning: 'enformer_tracks' not found in checkpoint hparams. "
                  f"Setting to default ['ctcf', 'atac'].")
            hparams.enformer_tracks = ['ctcf', 'atac']
        track_names = hparams.enformer_tracks
        checkpoint_kind = 'hierarchical'
    else:
        # Standard Enformer fine-tuning checkpoint produced by train_with_enformer.py.
        from cshark.training.train_with_enformer import TrainModule

        if not hasattr(hparams, 'output_features') or hparams.output_features is None:
            raise ValueError(
                f"Checkpoint {checkpoint_path} does not define output_features; "
                "cannot infer Enformer head outputs."
            )
        track_names = list(hparams.output_features)
        checkpoint_kind = 'fine_tuned'

    if requested_track_names is not None:
        missing_tracks = [track for track in requested_track_names if track not in track_names]
        if missing_tracks:
            raise ValueError(
                f"Requested --enformer-tracks {missing_tracks} are not present in checkpoint outputs {track_names}."
            )

    module = TrainModule.load_from_checkpoint(checkpoint_path, args=hparams,
                                              map_location=device)
    module.eval()
    module.to(device)

    enformer_wrapper = module.enformer
    enformer_wrapper.eval()
    enformer_wrapper.checkpoint_hparams = hparams

    print(f"[enformer_utils] Loaded {checkpoint_kind} Enformer checkpoint with tracks: {track_names}")
    if requested_track_names is not None:
        print(f"[enformer_utils] Restricting perturbation to requested tracks: {requested_track_names}")

    return enformer_wrapper, track_names, device


# ---------------------------------------------------------------------------
# Sliding-window Enformer prediction  (standalone, no TrainModule needed)
# ---------------------------------------------------------------------------

def enformer_predict_1d(model, seq_onehot, num_tracks, device=None,
                        step_fraction=0.5):
    """Predict 1D tracks from a one-hot sequence using Enformer with overlapping
    sliding windows.

    This is a standalone version of ``TrainModule.enformer_predict_1d`` that
    works directly with numpy arrays and a wrapped Enformer model.

    Parameters
    ----------
    model : torch.nn.Module
        An ``EnformerHeadAdapterWrapper`` (or compatible) that accepts a
        tensor of shape ``(batch, seq_len, 4)`` in **ACGT** order and returns
        a tensor of shape ``(batch, 896, num_tracks)``.
    seq_onehot : np.ndarray, shape (seq_len, 5) or (seq_len, 4)
        One-hot encoded sequence.  If 5 columns the last (N) is ignored.
        Expected column order: **A T C G [N]** (the perturb.py convention).
    num_tracks : int
        Number of output tracks the model produces.
    device : torch.device or None
    step_fraction : float
        Fraction of ``ENFORMER_CONTEXT_LENGTH`` to advance per window (controls
        overlap). Default 0.5 → 50% overlap.

    Returns
    -------
    preds : np.ndarray, shape (seq_len, num_tracks)
        Predicted 1D signal at base-pair resolution (averaged across
        overlapping windows).
    """
    if device is None:
        device = next(model.parameters()).device

    # Use only ATCG columns (drop N if present)
    seq_4 = seq_onehot[:, :4].astype(np.float32)
    seq_len = seq_4.shape[0]

    preds = np.zeros((seq_len, num_tracks), dtype=np.float64)
    counts = np.zeros((seq_len, num_tracks), dtype=np.float64)

    step_size = int(ENFORMER_CONTEXT_LENGTH * step_fraction)

    with torch.no_grad():
        for start in range(-ENFORMER_TRIM, seq_len, step_size):
            end = start + ENFORMER_CONTEXT_LENGTH

            if start + ENFORMER_TRIM >= seq_len:
                break

            # Extract window, pad if needed
            input_start = max(start, 0)
            input_end = min(end, seq_len)
            window_seq = seq_4[input_start:input_end]

            # Pad left
            if start < 0:
                left_pad = -start
                window_seq = np.concatenate(
                    [np.full((left_pad, 4), 0.25, dtype=np.float32), window_seq],
                    axis=0,
                )

            # Pad right
            if window_seq.shape[0] < ENFORMER_CONTEXT_LENGTH:
                right_pad = ENFORMER_CONTEXT_LENGTH - window_seq.shape[0]
                window_seq = np.concatenate(
                    [window_seq, np.full((right_pad, 4), 0.25, dtype=np.float32)],
                    axis=0,
                )

            # Reorder ATCG → ACGT (Enformer convention)
            window_seq = window_seq[:, [0, 2, 3, 1]]

            input_tensor = (torch.tensor(window_seq, dtype=torch.float32)
                            .unsqueeze(0).to(device))

            # Model forward — shape (1, 896, num_tracks)
            outputs = model(input_tensor)
            outputs_np = outputs.cpu().numpy()[0]  # (896, num_tracks)

            global_out_start = start + ENFORMER_TRIM

            for bin_idx in range(ENFORMER_OUTPUT_BINS):
                bin_start = global_out_start + bin_idx * ENFORMER_DOWNSAMPLE_FACTOR
                bin_end = bin_start + ENFORMER_DOWNSAMPLE_FACTOR

                if bin_start >= seq_len:
                    break
                bin_end = min(bin_end, seq_len)

                preds[bin_start:bin_end, :] += outputs_np[bin_idx]
                counts[bin_start:bin_end, :] += 1.0

    # Average overlapping predictions
    preds = preds / np.clip(counts, 1.0, None)
    return preds


# ---------------------------------------------------------------------------
# Sequence manipulation helpers
# ---------------------------------------------------------------------------

def apply_variant_to_seq(seq_onehot, position, alt_base):
    """Apply a single base substitution to a one-hot encoded sequence.

    Parameters
    ----------
    seq_onehot : np.ndarray, shape (seq_len, 5)
        Original sequence (A T C G N).
    position : int
        0-based position within the sequence to mutate.
    alt_base : str
        Alternate base (single character: a/t/c/g).

    Returns
    -------
    alt_seq : np.ndarray
        Copy of *seq_onehot* with the variant applied.
    """
    alt_seq = seq_onehot.copy()
    new_entry = np.zeros(alt_seq.shape[1])
    alt_idx = EN_DICT[alt_base.lower()]
    new_entry[alt_idx] = 1
    alt_seq[position, :] = new_entry
    return alt_seq


def apply_alt_sequence(seq_onehot, start, end, alt_bases):
    """Replace a stretch of bases in the one-hot sequence.

    Parameters
    ----------
    seq_onehot : np.ndarray, shape (seq_len, 5)
    start, end : int
        0-based half-open interval ``[start, end)`` to replace.
    alt_bases : str
        Replacement bases (must have length ``end - start``).

    Returns
    -------
    alt_seq : np.ndarray
        Copy with the replacement applied.
    """
    alt_seq = seq_onehot.copy()
    if len(alt_bases) != (end - start):
        raise ValueError(
            f"Alt sequence length {len(alt_bases)} does not match region "
            f"length {end - start}."
        )
    for i, base in enumerate(alt_bases.lower()):
        new_entry = np.zeros(alt_seq.shape[1])
        new_entry[EN_DICT[base]] = 1
        alt_seq[start + i, :] = new_entry
    return alt_seq


# ---------------------------------------------------------------------------
# Delta computation & application  (core of the "enformer_seq" KO mode)
# ---------------------------------------------------------------------------

def compute_enformer_delta(model, wt_seq, alt_seq, num_tracks, device=None,
                           step_fraction=0.5, epsilon=1e-6):
    """Compute the per-base-pair fold-change (ALT / WT) predicted by Enformer.

    Parameters
    ----------
    model : torch.nn.Module
        Enformer (or adapter wrapper).
    wt_seq : np.ndarray, shape (seq_len, 4 or 5)
        Wild-type one-hot sequence.
    alt_seq : np.ndarray, shape (seq_len, 4 or 5)
        Alternate one-hot sequence (with variant(s) applied).
    num_tracks : int
        Number of output tracks.
    device : torch.device or None
    step_fraction : float
    epsilon : float
        Small constant to avoid division by zero.

    Returns
    -------
    fold_change : np.ndarray, shape (seq_len, num_tracks)
        Per-bp ratio ALT / WT.  Values > 1 indicate increase, < 1 decrease.
    delta : np.ndarray, shape (seq_len, num_tracks)
        Per-bp additive difference ALT − WT.
    fold_change_log1p : np.ndarray, shape (seq_len, num_tracks)
        Per-bp multiplicative effect in log1p space, i.e. ``(1 + ALT) / (1 + WT)``.
    log1p_delta : np.ndarray, shape (seq_len, num_tracks)
        Per-bp additive difference in log1p space, i.e. ``log1p(ALT) - log1p(WT)``.
    wt_pred : np.ndarray
    alt_pred : np.ndarray
    """
    wt_pred = enformer_predict_1d(model, wt_seq, num_tracks, device=device,
                                  step_fraction=step_fraction)
    alt_pred = enformer_predict_1d(model, alt_seq, num_tracks, device=device,
                                   step_fraction=step_fraction)

    delta = alt_pred - wt_pred
    fold_change = alt_pred / np.clip(wt_pred, epsilon, None)
    log1p_wt_pred = np.log1p(np.clip(wt_pred, 0, None))
    log1p_alt_pred = np.log1p(np.clip(alt_pred, 0, None))
    log1p_delta = log1p_alt_pred - log1p_wt_pred
    fold_change_log1p = np.exp(log1p_delta)

    return fold_change, delta, fold_change_log1p, log1p_delta, wt_pred, alt_pred


def apply_enformer_delta_to_track(track, fold_change_1d, mode='multiplicative',
                                  cap=10.0, track_is_log1p=True, out_cap=None):
    """Apply the Enformer-predicted delta to an experimental 1D track.

    Parameters
    ----------
    track : np.ndarray, shape (L,)
        Experimental signal (e.g. CTCF ChIP-seq values for the region).
    fold_change_1d : np.ndarray, shape (L,)
        Per-bp fold-change (ALT / WT) from Enformer for the matching track.
        Must already be resampled / aligned to the track's resolution.
    mode : str
        ``'multiplicative'`` — multiply track by fold_change.
        ``'additive'``       — add the raw delta to track.
    cap : float
        Upper bound on fold-change to prevent extreme outliers.  Note this
        bounds the *multiplier*, not the result: without ``out_cap`` a track
        that is already at its ceiling can still be pushed ``cap`` times past
        it, far outside the range the Hi-C model was trained on.
    track_is_log1p : bool
        If True, ``track`` is treated as log1p-transformed input-space signal,
        so perturbations are applied in linear space and converted back.
    out_cap : float or None
        Upper bound on the *result*, in linear space.  ``None`` (default) uses
        this track's own WT maximum over the region, which keeps the perturbed
        signal inside the value range the model has seen for that track (the
        bigwigs are themselves clipped, e.g. the ``norm_10`` tracks at 10).
        Pass a number to override, or ``np.inf`` for the old unbounded
        behaviour.  Mirrors the ``cap`` of ``redistribute_by_allele_ratio``.

    Returns
    -------
    perturbed : np.ndarray, shape (L,)
    """
    track = track.copy()
    # Ceiling for the perturbed signal, in linear space. Default: this track's own WT
    # maximum here, so the result stays within the range the model was trained on.
    track_lin_wt = np.expm1(track) if track_is_log1p else track
    ceiling = float(np.nanmax(track_lin_wt)) if out_cap is None else out_cap
    if mode == 'multiplicative':
        fc = np.clip(fold_change_1d, 1.0 / cap, cap)
        if track_is_log1p:
            track = np.log1p(np.clip(track_lin_wt * fc, 0, ceiling))
        else:
            track = np.clip(track * fc, 0, ceiling)
    elif mode == 'additive':
        if track_is_log1p:
            track = np.log1p(np.clip(track_lin_wt + fold_change_1d, 0, ceiling))
        else:
            track = np.clip(track + fold_change_1d, 0, ceiling)
    else:
        raise ValueError(f"Unknown delta mode: '{mode}'. Use 'multiplicative' or 'additive'.")
    # Ensure non-negative signal
    track = np.clip(track, 0, None)
    return track


def downsample_to_track_resolution(signal, target_length):
    """Resample a base-pair resolution signal to a coarser track resolution
    using simple averaging.

    Parameters
    ----------
    signal : np.ndarray, shape (bp_length,)
    target_length : int

    Returns
    -------
    resampled : np.ndarray, shape (target_length,)
    """
    bp_length = len(signal)
    bin_size = bp_length / target_length
    resampled = np.zeros(target_length)
    for i in range(target_length):
        s = int(round(i * bin_size))
        e = int(round((i + 1) * bin_size))
        e = min(e, bp_length)
        if s < e:
            resampled[i] = np.mean(signal[s:e])
    return resampled


# ---------------------------------------------------------------------------
# High-level "enformer_seq" knockout function for perturb.py
# ---------------------------------------------------------------------------

def enformer_seq_knockout(seq_region, ctcf_region, atac_region, other_regions,
                          input_track_names,
                          enformer_model, enformer_track_names,
                          perturb_track_names=None,
                          variant_positions=None, alt_bases=None,
                          ko_start=None, ko_end=None, alt_sequence=None,
                          alt_seq_region=None,
                          window=2097152,
                          delta_mode='multiplicative', cap=10.0,
                          track_is_log1p=True,
                          device=None,
                          left_flank=None, right_flank=None):
    """Perform the **enformer_seq** knockout.

    1. Build an ALT sequence from variant(s) or a replacement stretch.
    2. Run Enformer on WT and ALT to get per-track fold-change.
    3. Apply that fold-change to the matching experimental 1D tracks.

    Parameters
    ----------
    seq_region : np.ndarray, shape (seq_len, 5)
        One-hot WT sequence (ATCGN).
    ctcf_region : np.ndarray or None
    atac_region : np.ndarray or None
    other_regions : list[np.ndarray] or None
    input_track_names : list[str]
        Names of input tracks in order, e.g. ``['ctcf', 'atac', 'rad21', ...]``.
    enformer_model : torch.nn.Module
    enformer_track_names : list[str]
        Names of tracks the Enformer model outputs, e.g. ``['ctcf', 'atac', 'h3k27ac', ...]``.
    perturb_track_names : list[str] or None
        Subset of ``enformer_track_names`` to apply back onto the experimental
        tracks. If *None*, apply all Enformer outputs that match input tracks.
    variant_positions : list[int] or None
        0-based positions within *seq_region* for single-base variants.
    alt_bases : list[str] or None
        Alternate bases corresponding to *variant_positions*.
    ko_start, ko_end : int or None
        Region to replace with *alt_sequence* (0-based within seq_region).
    alt_sequence : str or None
        Replacement bases for ``[ko_start, ko_end)``.
    alt_seq_region : np.ndarray or None
        Fully materialized ALT sequence to compare against *seq_region*.
        When provided, it takes precedence over the variant / replacement
        arguments above.
    window : int
    delta_mode : str
        ``'multiplicative'`` or ``'additive'``.
    cap : float
    track_is_log1p : bool
        Whether experimental tracks are in log1p space.
    device : torch.device or None
    left_flank, right_flank : np.ndarray or None
        Unperturbed genome sequence just outside the window. When given, it is
        added to both the WT and ALT sequences for prediction and the results
        are cropped back to the window, so edge bins see real context.

    Returns
    -------
    ctcf_region, atac_region, other_regions : perturbed tracks
    enformer_results : dict
        Contains ``'fold_change'``, ``'delta'``, ``'wt_pred'``, ``'alt_pred'``
        for diagnostics / plotting.
    """
    num_tracks = len(enformer_track_names)
    perturb_track_names = (set(perturb_track_names)
                           if perturb_track_names is not None else None)

    # --- 1. Build ALT sequence ---
    if alt_seq_region is not None:
        alt_seq = alt_seq_region.copy()
        print('[enformer_seq] Using precomputed cumulative ALT sequence')
    else:
        alt_seq = seq_region.copy()
        if variant_positions is not None and alt_bases is not None:
            for pos, alt in zip(variant_positions, alt_bases):
                alt_seq = apply_variant_to_seq(alt_seq, pos, alt)
                ref_idx = seq_region[pos, :4].argmax()
                ref_base = 'ATCG'[ref_idx]
                print(f"[enformer_seq] Variant at bp {pos}: {ref_base} -> {alt.upper()}")
                # print surrounding context for debugging
                context_start = max(0, pos - 5)
                context_end = min(len(seq_region), pos + 6)
                context_seq = ''.join(
                    'ATCGN'[seq_region[i, :5].argmax()] for i in range(context_start, context_end)
                )
                print(f"  Context: {context_seq} (variant at position {pos - context_start})")
        if ko_start is not None and ko_end is not None and alt_sequence is not None:
            alt_seq = apply_alt_sequence(alt_seq, ko_start, ko_end, alt_sequence)
            print(f"[enformer_seq] Replaced region [{ko_start}, {ko_end}) with alt sequence "
                  f"(length {len(alt_sequence)})")

    # --- 2. Compute Enformer delta ---
    wt_seq = seq_region
    n_left = 0
    if left_flank is not None or right_flank is not None:
        n_cols = seq_region.shape[1]
        left = left_flank if left_flank is not None else np.zeros((0, n_cols))
        right = right_flank if right_flank is not None else np.zeros((0, n_cols))
        n_left = len(left)
        wt_seq = np.concatenate([left, seq_region, right], axis=0)
        alt_seq = np.concatenate([left, alt_seq, right], axis=0)
    fold_change, delta, fold_change_log1p, log1p_delta, wt_pred, alt_pred = compute_enformer_delta(
        enformer_model, wt_seq, alt_seq, num_tracks,
        device=device, epsilon=1e-6,
    )
    if wt_seq is not seq_region:
        crop = slice(n_left, n_left + len(seq_region))
        fold_change, delta, fold_change_log1p, log1p_delta, wt_pred, alt_pred = (
            a[crop] for a in (fold_change, delta, fold_change_log1p, log1p_delta, wt_pred, alt_pred))

    # --- 3. Apply delta to each matching experimental track ---
    def _apply_to_track(track, enformer_track_idx):
        """Resample enformer delta to track resolution and apply."""
        if track is None:
            return track
        track_len = len(track)
        if delta_mode == 'multiplicative':
            fc_1d = fold_change[:, enformer_track_idx]
            fc_resampled = downsample_to_track_resolution(fc_1d, track_len)
            return apply_enformer_delta_to_track(track, fc_resampled,
                                                 mode='multiplicative', cap=cap,
                                                 track_is_log1p=track_is_log1p)
        elif delta_mode == 'additive':
            d_1d = delta[:, enformer_track_idx]
            d_resampled = downsample_to_track_resolution(d_1d, track_len)
            return apply_enformer_delta_to_track(track, d_resampled,
                                                 mode='additive', cap=cap,
                                                 track_is_log1p=track_is_log1p)
        else:  # use raw predictions without fold-change or delta transformation
            pred_1d = alt_pred[:, enformer_track_idx]
            pred_resampled = downsample_to_track_resolution(pred_1d, track_len)
            if track_is_log1p:
                pred_resampled = np.log1p(np.clip(pred_resampled, 0, None))
            return pred_resampled
            
            

    for enf_idx, enf_name in enumerate(enformer_track_names):
        if perturb_track_names is not None and enf_name not in perturb_track_names:
            continue
        if enf_name == 'ctcf' and ctcf_region is not None:
            ctcf_region = _apply_to_track(ctcf_region, enf_idx)
            print(f"[enformer_seq] Applied delta to CTCF track")
        elif enf_name == 'atac' and atac_region is not None:
            atac_region = _apply_to_track(atac_region, enf_idx)
            print(f"[enformer_seq] Applied delta to ATAC track")
        elif other_regions is not None and enf_name in input_track_names:
            # Find position in other_regions (offset by ctcf/atac)
            other_offset = 0
            if 'ctcf' in input_track_names:
                other_offset += 1
            if 'atac' in input_track_names:
                other_offset += 1
            other_track_names = input_track_names[other_offset:]
            if enf_name in other_track_names:
                other_idx = other_track_names.index(enf_name)
                other_regions[other_idx] = _apply_to_track(
                    other_regions[other_idx], enf_idx
                )
                print(f"[enformer_seq] Applied delta to {enf_name} track")

    enformer_results = {
        'fold_change': fold_change,
        'fold_change_log1p': fold_change_log1p,
        'delta': delta,
        'log1p_delta': log1p_delta,
        'wt_pred': wt_pred,
        'alt_pred': alt_pred,
        'enformer_track_names': enformer_track_names,
        'perturbed_track_names': list(perturb_track_names) if perturb_track_names is not None else list(enformer_track_names),
    }

    return ctcf_region, atac_region, other_regions, enformer_results


# ---------------------------------------------------------------------------
# BigWig writing for enformer-modified tracks
# ---------------------------------------------------------------------------

def write_tmp_enformer_ko_bigwig(bigwig_path, fold_change, delta,
                                  fold_change_log1p,
                                  log1p_delta,
                                  enformer_track_idx, track_name,
                                  chr_name, start, window=2_097_152,
                                  delta_mode='multiplicative', cap=10.0,
                                  track_is_log1p=True, tool='enformer'):
    """Read an experimental bigwig and write a sequence-model-perturbed version.

    The original signal is read at bp resolution, the model-predicted
    fold-change (or additive delta) is applied, and the result is written
    to ``tmp/{track_name}_{tool}_ko.bw`` (``tool`` is 'enformer' or
    'alphagenome' depending on the backbone that produced the delta).

    Parameters
    ----------
    bigwig_path : str
        Path to the original experimental bigwig file.
    fold_change : np.ndarray, shape (bp_length, num_tracks)
        Per-bp fold-change (ALT / WT) from Enformer.
    delta : np.ndarray, shape (bp_length, num_tracks)
        Per-bp additive delta from Enformer.
    fold_change_log1p : np.ndarray, shape (bp_length, num_tracks)
        Per-bp multiplicative effect in log1p space.
    log1p_delta : np.ndarray, shape (bp_length, num_tracks)
        Per-bp additive delta in log1p space.
    enformer_track_idx : int
        Column index into *fold_change* / *delta* for this track.
    track_name : str
        Short name (e.g. ``'ctcf'``), used for the output filename.
    chr_name : str
    start : int
    window : int
    delta_mode : str
        ``'multiplicative'`` or ``'additive'``.
    cap : float
    """
    import pyBigWig

    bw = pyBigWig.open(bigwig_path)
    original = np.array(bw.values(chr_name, start, start + window))
    original = np.nan_to_num(original, nan=0.0)
    header_list = list(bw.chroms().items())
    bw.close()

    if delta_mode == 'multiplicative':
        fc = fold_change[:, enformer_track_idx]
        # Resample if lengths differ
        if len(fc) != len(original):
            fc = downsample_to_track_resolution(fc, len(original))
        fc = np.clip(fc, 1.0 / cap, cap)
        modified = original * fc
    else:
        d = delta[:, enformer_track_idx]
        if len(d) != len(original):
            d = downsample_to_track_resolution(d, len(original))
        modified = original + d
    modified = np.clip(modified, 0, None)

    out_path = f'tmp/{track_name}_{tool}_ko.bw'
    out_bw = pyBigWig.open(out_path, 'w')
    out_bw.addHeader(header_list)

    positions = list(range(start, start + window))
    values = list(modified)

    # Merge intervals for efficient writing
    merged_intervals = []
    prev_pos = positions[0]
    prev_val = values[0]
    for i in range(1, len(positions)):
        if values[i] != prev_val:
            merged_intervals.append((prev_pos, positions[i], prev_val))
            prev_pos = positions[i]
            prev_val = values[i]
    merged_intervals.append((prev_pos, positions[-1] + 1, prev_val))

    for s, e, v in merged_intervals:
        out_bw.addEntries([chr_name], [s], [e], [float(v)])

    out_bw.close()
    print(f"[{tool}_seq] Wrote {tool} KO bigwig: {out_path}")


def write_tmp_enformer_delta_bigwig(bigwig_path, fold_change, delta,
                                     fold_change_log1p,
                                     log1p_delta,
                                     enformer_track_idx, track_name,
                                     chr_name, start, window=2_097_152,
                                     delta_mode='multiplicative',
                                     track_is_log1p=True, tool='enformer'):
    """Write the raw Enformer delta (or log2 fold-change) as a bigwig.

    This produces a track centred around zero that is suitable for a
    diverging colour map (e.g. red/blue) in a diff plot.

    * **multiplicative** mode: writes ``log2(fold_change)`` so that gains
      are positive and losses negative.
    * **additive** mode: writes the raw additive delta.

    Output file: ``tmp/{track_name}_enformer_delta.bw``

    Parameters
    ----------
    bigwig_path : str
        Path to an original experimental bigwig (used only for the
        chromosome header).
    fold_change : np.ndarray, shape (bp_length, num_tracks)
    delta : np.ndarray, shape (bp_length, num_tracks)
    fold_change_log1p : np.ndarray, shape (bp_length, num_tracks)
    log1p_delta : np.ndarray, shape (bp_length, num_tracks)
    enformer_track_idx : int
    track_name : str
    chr_name : str
    start : int
    window : int
    delta_mode : str
    """
    import pyBigWig

    bw = pyBigWig.open(bigwig_path)
    header_list = list(bw.chroms().items())
    bw.close()

    if delta_mode == 'multiplicative':
        fc = fold_change[:, enformer_track_idx].copy()
        fc = np.clip(fc, 1e-6, None)  # avoid log(0)
        signal = np.log2(fc)
    else:
        signal = delta[:, enformer_track_idx].copy()

    # Resample to window length if needed
    if len(signal) != window:
        signal = downsample_to_track_resolution(signal, window)

    out_path = f'tmp/{track_name}_{tool}_delta.bw'
    out_bw = pyBigWig.open(out_path, 'w')
    out_bw.addHeader(header_list)

    positions = list(range(start, start + window))
    values = list(signal)

    merged_intervals = []
    prev_pos = positions[0]
    prev_val = values[0]
    for i in range(1, len(positions)):
        if values[i] != prev_val:
            merged_intervals.append((prev_pos, positions[i], prev_val))
            prev_pos = positions[i]
            prev_val = values[i]
    merged_intervals.append((prev_pos, positions[-1] + 1, prev_val))

    for s, e, v in merged_intervals:
        out_bw.addEntries([chr_name], [s], [e], [float(v)])

    out_bw.close()
    print(f"[{tool}_seq] Wrote {tool} delta bigwig: {out_path}")

    # also write fc bigwig for reference
    fc_out_path = f'tmp/{track_name}_{tool}_fold_change.bw'
    fc_signal = fold_change[:, enformer_track_idx].copy()
    if len(fc_signal) != window:
        fc_signal = downsample_to_track_resolution(fc_signal, window)
    fc_values = list(fc_signal.astype(float))
    fc_merged_intervals = []
    prev_pos = positions[0]
    prev_val = fc_values[0]
    for i in range(1, len(positions)):
        if fc_values[i] != prev_val:
            fc_merged_intervals.append((prev_pos, positions[i], prev_val))
            prev_pos = positions[i]
            prev_val = fc_values[i]
    fc_merged_intervals.append((prev_pos, positions[-1] + 1, prev_val))

    out_bw = pyBigWig.open(fc_out_path, 'w')
    out_bw.addHeader(header_list)   
    for s, e, v in fc_merged_intervals:
        out_bw.addEntries([chr_name], [s], [e], [float(v)])
    out_bw.close()
    print(f"[{tool}_seq] Wrote {tool} fold-change bigwig: {fc_out_path}")
