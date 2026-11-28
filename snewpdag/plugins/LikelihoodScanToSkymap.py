"""
LikelihoodScanToSkymap - place log likelihoods at their NESTED HEALPix pixels

configuration:
    in_field       : field name of the likelihood summary from GeneralisedPoisson4
    out_field      : field name of the skymap for Mollview
    in_nside_field : field name of nside (default: trials/sn_nside)
    nside          : fallback resolution when the payload has no nside
    mode           : rescaled (default), delta_log_likelihood, relative_likelihood,
                     or likelihood_ratio

The map rescales finite log likelihoods from 0 (lowest) to 100 (highest).
When all finite log likelihoods are equal, their pixels get 100.
Missing pixels and non-finite log likelihoods are marked with healpy.UNSEEN.

relative_likelihood = exp(logL - max(logL)); it is not a normalized probability.

For likelihood_ratio, require a complete, finite scan and return the statistic
2 * (max(logL) - logL) and the tied best-fit pixels in map_zeroes.
"""

import logging

import healpy as hp
import numpy as np

from snewpdag.dag import Node
from snewpdag.dag.lib import fetch_field, store_field


class LikelihoodScanToSkymap(Node):
    def __init__(self, in_field, out_field, **kwargs):
        self.in_field = in_field
        self.out_field = out_field
        self.in_nside_field = kwargs.pop('in_nside_field', 'trials/sn_nside')
        self.nside = kwargs.pop('nside', None)
        self.mode = kwargs.pop('mode', 'rescaled')
        if self.mode not in ('rescaled', 'delta_log_likelihood', 'relative_likelihood',
                            'likelihood_ratio'):
            raise ValueError('Unknown likelihood map mode.')
        super().__init__(**kwargs)

    def alert(self, data):
        scan, valid = fetch_field(data, self.in_field)
        if not valid:
            return False

        if 'pixel_list' in scan and 'log_likelihood_list' in scan:
            pixels = np.asarray(scan['pixel_list'])
            log_likelihoods = np.asarray(scan['log_likelihood_list'], dtype=np.float64)
        elif 'pixel' in scan and 'log_likelihood' in scan:
            pixels = np.asarray([scan['pixel']])
            log_likelihoods = np.asarray([scan['log_likelihood']], dtype=np.float64)
        else:
            logging.error('%s: Expected pixels and log likelihoods.', self.name)
            return False

        if (pixels.ndim != 1 or pixels.shape != log_likelihoods.shape
                or not np.issubdtype(pixels.dtype, np.integer)):
            logging.error('%s: Expected one log likelihood per integer pixel.', self.name)
            return False

        nside, valid = fetch_field(data, self.in_nside_field)
        if not valid:
            nside = self.nside
        if not isinstance(nside, (int, np.integer)) or not hp.isnsideok(nside, nest=True):
            logging.error('%s: Expected a valid NESTED HEALPix nside.', self.name)
            return False

        npix = hp.nside2npix(nside)
        if np.any(pixels < 0) or np.any(pixels >= npix) or np.unique(pixels).size != pixels.size:
            logging.error('%s: Pixel numbers must be unique and within the skymap.', self.name)
            return False

        finite = np.isfinite(log_likelihoods)
        if self.mode == 'likelihood_ratio':
            if pixels.size != npix or not finite.all():
                logging.warning('%s: Confidence calibration requires a complete, finite scan.', self.name)
                return False
            statistic = 2 * (log_likelihoods.max() - log_likelihoods)
            if not np.isfinite(statistic).all():
                logging.warning('%s: Non-finite likelihood-ratio statistic.', self.name)
                return False
            skymap = np.empty(npix)
            skymap[pixels] = statistic
            store_field(data, self.out_field, skymap)
            data['map_zeroes'] = np.flatnonzero(skymap == 0)
            return True

        if not finite.any():
            logging.warning('%s: No finite log likelihoods to plot.', self.name)
            return False

        skymap = np.full(npix, hp.UNSEEN)
        finite_likelihoods = log_likelihoods[finite]
        if self.mode == 'delta_log_likelihood':
            skymap[pixels[finite]] = finite_likelihoods - np.max(finite_likelihoods)
        elif self.mode == 'relative_likelihood':
            skymap[pixels[finite]] = np.exp(finite_likelihoods - np.max(finite_likelihoods))
        else:
            shifted_likelihoods = finite_likelihoods - np.min(finite_likelihoods)
            likelihood_span = np.max(shifted_likelihoods)
            if likelihood_span > 0:
                skymap[pixels[finite]] = shifted_likelihoods / likelihood_span * 100
            else:
                skymap[pixels[finite]] = 100.0
        store_field(data, self.out_field, skymap)
        return True
