"""Calculate the confidence-map value only at the simulated true direction.

The input is a NESTED HEALPix delta-chi-square map, as emitted by DiffPointing.
This node adds one scalar, ``chi2.sf(map[true_pixel], ndof)``, without creating
a full confidence map.  The survival-function convention matches Chi2CL:
the best-fit pixel has value 1, and a 90% confidence region has values >= 0.1.

Arguments (all optional):
  in_field:       delta-chi-square map field (default: 'map').
  in_ndof_field:  degrees-of-freedom field (default: 'ndof').
  index_field:    true-pixel field (default: ('truth', 'true_sn_pixel')).
  out_field:      scalar output field (default: 'true_cl').

When truth/true_sn_nside is present, its resolution must match the input map.
The pixel-center approximation is inherited from the input map.  Alerts with
invalid inputs are consumed; reset, revoke, and report pass through normally.

true_cl = chi2.sf(T_true, df=2) = 1 - F(T_true)
e.g. T_true = 4.605, then F(T_true) = 0.9, then the confidence level is 0.1
"""

import logging
import math
import numbers

import numpy as np
from scipy.stats import chi2

from snewpdag.dag import Node
from snewpdag.dag.lib import fetch_field, store_field


class TrueDirectionCL(Node):
  def __init__(self, in_field='map', in_ndof_field='ndof',
               index_field=('truth', 'true_sn_pixel'), out_field='true_cl',
               **kwargs):
    self.in_field = in_field
    self.in_ndof_field = in_ndof_field
    self.index_field = index_field
    self.out_field = out_field
    super().__init__(**kwargs)

  @staticmethod
  def _required(data, field):
    value, found = fetch_field(data, field)
    if not found:
      raise ValueError('missing field {}'.format(field))
    return value

  def alert(self, data):
    try:
      sky = np.asarray(self._required(data, self.in_field))
      if sky.ndim != 1:
        raise ValueError('delta-chi-square map must be one-dimensional')
      nside = math.isqrt(sky.size // 12)
      if (nside == 0 or sky.size != 12 * nside * nside
          or nside & (nside - 1)):
        raise ValueError('map length is not a valid NESTED HEALPix resolution')

      pixel = self._required(data, self.index_field)
      if (isinstance(pixel, (bool, np.bool_))
          or not isinstance(pixel, numbers.Integral)
          or not 0 <= pixel < sky.size):
        raise ValueError('true pixel must be an integer within the input map')

      truth_nside, found = fetch_field(data, ('truth', 'true_sn_nside'))
      if found and (isinstance(truth_nside, (bool, np.bool_))
                    or not isinstance(truth_nside, numbers.Integral)
                    or truth_nside != nside):
        raise ValueError('truth/true_sn_nside does not match the input map')

      ndof = self._required(data, self.in_ndof_field)
      value = sky[pixel]
      for label, number in (('ndof', ndof), ('true-pixel delta chi-square', value)):
        if (isinstance(number, (bool, np.bool_))
            or not isinstance(number, numbers.Real)
            or not math.isfinite(number)):
          raise ValueError('{} must be a finite real scalar'.format(label))
      if ndof <= 0 or value < 0:
        raise ValueError('ndof must be positive and delta chi-square nonnegative')

      confidence = float(chi2.sf(float(value), df=float(ndof)))
      if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError('chi-square survival function returned an invalid value')
      store_field(data, self.out_field, confidence)
    except (TypeError, ValueError, IndexError, KeyError, AttributeError, OverflowError) as error:
      logging.error('%s: %s', self.name, error)
      return False
    return data
