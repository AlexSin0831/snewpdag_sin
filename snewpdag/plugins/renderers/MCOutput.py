"""Write one mergeable NPZ after all watched accumulators have reported.

This terminal node is for a single burst/MC job. Attach the probability-sum,
best-pixel, scalar-CL/trial-ID, and any configured histogram branches.
Alerts and resets are consumed; reports are collected once per direct parent.
No event payloads or per-trial sky maps are saved. The scalar array has one
slot per requested trial, with NaN for trials that produced no pointing.

Required: filename, config_file. SEED and TRIALS environment variables supply
the job identity and size (overridable by seed and requested_trials kwargs).
Optional field names: probability_field, count_field, cl_field, trial_field,
histogram_fields (mapping archive prefix to Hist1D payload field; defaults to
the six lag pulls, or use an empty mapping for a map/CL-only archive).
"""
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from snewpdag.dag import Node
from snewpdag.dag.lib import fetch_field
from snewpdag.values import Hist1D


ANALYSIS_SETTINGS = (
    'MODEL', 'SPECIES', 'CHANNEL', 'RA', 'DEC', 'EPOCH_BASE',
    'YIELD_IC', 'YIELD_SK', 'YIELD_SNOPLUS', 'YIELD_JUNO',
    'BG_IC', 'BG_SK', 'BG_SNOPLUS', 'BG_JUNO',
    'SEN_IC', 'SEN_SK', 'SEN_SNOPLUS', 'SEN_JUNO',
    'DISTANCE', 'BIN_WIDTH', 'WINDOW_START', 'WINDOW_STOP', 'WINDOW_SIZE', 'WINDOW_NBINS',
    'SIGMA_GND', 'IMPACT_RANGE', 'CACHE_HIST1',
)
HIST_SCALARS = ('count', 'underflow', 'overflow', 'sum', 'sum2', 'sum3')


class MCOutput(Node):
    def __init__(self, filename, config_file, **kwargs):
        self.filename = Path(filename)
        self.seed = int(kwargs.pop('seed', os.environ.get('SEED', '-1')))
        self.requested = int(kwargs.pop('requested_trials', os.environ.get('TRIALS', '0')))
        if not 0 <= self.seed <= np.iinfo(np.int64).max or self.requested < 1:
            raise ValueError('MCOutput requires SEED >= 0 and TRIALS >= 1')
        self.metadata = {
            'schema_version': 1,
            'seed': self.seed,
            'requested_trials': self.requested,
            'run_tag': os.environ.get('TAG', self.filename.parent.name or 'mc'),
            'config_sha256': hashlib.sha256(Path(config_file).read_bytes()).hexdigest(),
            'analysis': {key: os.environ[key] for key in ANALYSIS_SETTINGS if key in os.environ},
            'ordering': 'NESTED', 'frame': 'icrs',
        }
        self.fields = {
            'probability_sum': kwargs.pop('probability_field', 'probsum'),
            'best_pixel_counts': kwargs.pop('count_field', 'best_pixel_counts'),
            'true_cl': kwargs.pop('cl_field', ('true_cl_values', 'series')),
            'trial_id': kwargs.pop('trial_field', ('true_cl_trials', 'series')),
        }
        self.histogram_fields = kwargs.pop('histogram_fields', {
            f'{kind}{pair}': f'{kind}{pair}_hist'
            for kind in ('rawpull', 'normalisedpull') for pair in (1, 2, 3)
        })
        if not self.histogram_fields:
            self.metadata['pull_histograms'] = False
        self.pending = {}
        self.sources = set()
        self.count = 0
        super().__init__(**kwargs)

    def alert(self, data):
        return False

    def reset(self, data):
        return False

    def revoke(self, data):
        return False

    def report(self, data):
        expected = {node.name for node in self.watch_list}
        if self.last_source not in expected:
            raise ValueError(f'{self.name}: report from unknown source {self.last_source}')
        if self.last_source in self.sources:
            raise ValueError(f'{self.name}: duplicate report from {self.last_source}')
        for name, field in self.fields.items():
            value, found = fetch_field(data, field)
            if found:
                self.pending[name] = np.array(value, copy=True)
        for name, field in self.histogram_fields.items():
            value, found = fetch_field(data, field)
            if found:
                if not isinstance(value, Hist1D):
                    raise ValueError(f'{self.name}: {field} must contain a Hist1D')
                self.pending[name] = value.copy()
        truth = data.get('truth', {})
        for key in ('true_sn_nside', 'true_sn_ra', 'true_sn_dec'):
            if key in truth:
                self.pending[key] = truth[key]
        self.sources.add(self.last_source)
        if self.sources == expected:
            arrays = self._arrays()
            self.filename.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.filename.parent, suffix='.npz', delete=False) as stream:
                    temporary = Path(stream.name)
                    np.savez_compressed(stream, **arrays)
                os.replace(temporary, self.filename)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
            self.count += 1
            logging.info('%s: saved %s', self.name, self.filename)
            self.pending.clear()
            self.sources.clear()
        return False

    @staticmethod
    def _numbers(value, name, shape=None, nonnegative=False):
        array = np.asarray(value)
        if array.dtype.kind not in 'iuf' or not np.all(np.isfinite(array)):
            raise ValueError(f'{name} must contain finite real numbers')
        if shape is not None and array.shape != shape:
            raise ValueError(f'{name} has incorrect shape {array.shape}; expected {shape}')
        if nonnegative and np.any(array < 0):
            raise ValueError(f'{name} must be nonnegative')
        return array

    def _arrays(self):
        required = {*self.fields, *self.histogram_fields,
                    'true_sn_nside', 'true_sn_ra', 'true_sn_dec'}
        missing = required - self.pending.keys()
        if missing:
            raise ValueError(f'{self.name}: completed reports missing {sorted(missing)}')
        values = self.pending
        nside = values['true_sn_nside']
        if isinstance(nside, (bool, np.bool_)) or not isinstance(nside, (int, np.integer)) or nside < 1 or nside & (nside - 1):
            raise ValueError('truth nside must be a positive power of two')
        shape = (12 * int(nside) ** 2,)
        cls = self._numbers(values['true_cl'], 'true_cl')
        if cls.ndim != 1 or np.any((cls < 0) | (cls > 1)):
            raise ValueError('true_cl must be a vector with values in [0, 1]')
        ids = self._numbers(values['trial_id'], 'trial_id', cls.shape)
        # An empty Accumulator reports float64 rather than int64.
        if ids.size and (ids.dtype.kind not in 'iu' or np.any((ids < 0) | (ids >= self.requested))):
            raise ValueError('trial_id must contain integer IDs within the requested trials')
        if np.unique(ids).size != ids.size:
            raise ValueError('duplicate trial_id in accumulated CL values')
        result = {}
        for key in ('probability_sum', 'best_pixel_counts'):
            array = self._numbers(values[key], key, shape, nonnegative=True)
            if not np.isclose(array.sum(), cls.size, rtol=1e-7, atol=1e-9):
                raise ValueError(f'{key} total does not equal successful CL count')
            result[key] = array
        result['trial_id'] = np.arange(self.requested, dtype=np.int64)
        result['true_cl'] = np.full(self.requested, np.nan)
        result['true_cl'][ids.astype(np.int64)] = cls
        for prefix in self.histogram_fields:
            hist = values[prefix]
            bins = self._numbers(hist.bins, prefix, (hist.nbins,), nonnegative=True)
            edges = np.linspace(hist.xlow, hist.xhigh, hist.nbins + 1)
            if hist.nbins < 1 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
                raise ValueError(f'{prefix}: invalid histogram edges')
            result[f'{prefix}_bins'] = bins
            result[f'{prefix}_edges'] = edges
            for key in HIST_SCALARS:
                result[f'{prefix}_{key}'] = self._numbers(
                    getattr(hist, key), f'{prefix}_{key}', (),
                    nonnegative=key in ('count', 'underflow', 'overflow', 'sum2'))
            if hist.count != int(hist.count) or hist.count > self.requested:
                raise ValueError(f'{prefix}: count must be an integer <= requested trials')
            if bins.sum() > hist.count or max(hist.underflow, hist.overflow) > hist.count:
                raise ValueError(f'{prefix}: bin/flow counts exceed total entries')
        ra, dec = (float(np.degrees(values[key])) for key in ('true_sn_ra', 'true_sn_dec'))
        if not math.isfinite(ra) or not math.isfinite(dec) or not -90 <= dec <= 90:
            raise ValueError('invalid true direction')
        metadata = dict(self.metadata, nside=int(nside), true_ra_deg=ra, true_dec_deg=dec,
                        successful_trials=int(cls.size))
        result['metadata'] = np.array(json.dumps(metadata, sort_keys=True, allow_nan=False))
        # Linux longdouble may be '<f16', which Apple Silicon NumPy cannot
        # read. Keep IDs integral and export floating-point data as float64.
        for key, array in result.items():
            if array.dtype.kind == 'f':
                with np.errstate(over='ignore'):
                    result[key] = array.astype(np.float64)
                if np.any(np.isinf(result[key])):
                    raise ValueError(f'{key}: value exceeds portable float64 range')
        return result
