"""
Similar purpose of TimeLagGenerator
As we are evaluating the likelihood of a pixel of the skymap directly, but the likelihood function works with lags.
We need to correlate the pixel with the relative lags between detectors and a reference detector. 

configuration: 
    detector_location   : filename of detector database for DetectorDB
    detectors           : list of detectors that we use, e.g. =['SNOP','SK','IC','JUNO']
    nside               : healpix nside 
    time                : time string, e.g., '2021-11-01 05:22:36.328'
    epoch_base          : e.g. 1635744156.328
    reference_det       : e.g. 'IC'

Explicit output payload example:
data['trials'] = {
    'sn_nside': 8,
    'guess_sn_pixel': array([0, 1, 2, ..., 767]),
    'guess_sn_ra':    array([0.785398, 0.883573, 0.687223, ...]),
    'guess_sn_dec':   array([0.083430, 0.167448, 0.167448, ...]),
    'lags': {
        'SK':   {'lag': array([-0.011396, -0.009281, -0.007447, ...])},
        'SNOP': {'lag': array([+0.017664, +0.020353, +0.020616, ...])},
        'JUNO': {'lag': array([-0.016956, -0.014516, -0.013937, ...])},
    },
}
"""

import healpy as hp
import numpy as np
from astropy import constants as const
from astropy import units as u
from astropy.coordinates import GCRS, SkyCoord
from astropy.time import Time

from snewpdag.dag import DetectorDB, Node


class TimeLagArray(Node):
    """Scan all pixel centers at nside. Output arrays use NESTED pixel order."""

    def __init__(self, detector_location, detectors, time, **kwargs):
        self.time = Time(time)
        self.nside = kwargs.pop('nside', 8)
        self.frame = kwargs.pop('frame', 'icrs')
        self.reference_det = kwargs.pop('reference_det', 'IC')
        super().__init__(**kwargs)

        # All possible pixels and corresponding (ra, dec)
        self.pixel_list = np.arange(hp.nside2npix(self.nside))
        self.ra_d_list , self.dec_d_list = hp.pix2ang(self.nside, self.pixel_list, nest=True, lonlat=True)

        self.ra_list = np.radians(self.ra_d_list )
        self.dec_list = np.radians(self.dec_d_list)

        sc_list = SkyCoord(ra=self.ra_d_list , dec=self.dec_d_list, unit=u.deg, frame=self.frame,
                           representation_type='unitspherical', obstime=self.time)
            
        direction_list  = sc_list.transform_to(GCRS(obstime=self.time)).cartesian.xyz.value

        db = DetectorDB(detector_location)
        positions = {}
        for name in dict.fromkeys([self.reference_det, *detectors]):
            detector = db.get(name)
            if detector is None:
                raise ValueError(f'Unknown detector: {name}')
            positions[name] = detector.get_xyz(self.time)

        reference_position = positions.pop(self.reference_det)
        self.lags = {
            name: ((position - reference_position) @ direction_list  / const.c).to_value(u.s)
            for name, position in positions.items()
        }

    def alert(self, data):
        trials = data.get('trials', {}).copy()
        trials.update(
            guess_sn_ra=self.ra_list.copy(),
            guess_sn_dec=self.dec_list.copy(),
            sn_nside=self.nside,
            reference_det=self.reference_det,
            lag_convention='t_reference - t_detector; add to detector timestamps',
            guess_sn_pixel=self.pixel_list.copy(),
            lags={name: {'lag': lag.copy()} for name, lag in self.lags.items()},
        )
        data['trials'] = trials
        return data
