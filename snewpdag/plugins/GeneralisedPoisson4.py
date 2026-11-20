"""
GeneralisedPoisson4               : Calculate the Poisson likelihood for a 4-detector system (with one referecne detector)
                                    Expect to have FLOAT values in the histograms due to the smoothing. 
                                    Therefore, we used interpolation to estimate the values of lnJ(n,m), where n and m are floats

configuration: 
    in_field                      : field name of the dictionary containing all the useful data 
                                    (e.g. all shifted histgorams vs corresponding pixel of the skymap)
    out_field                     : field name of the likelihood summary (pixel vs log_likelihood)

    (Optional)
    sen_1                         : sensitivity of det1 (per second)
    sen_2                         : sensitivity of det2 (per second)
    sen_3                         : sensitivity of det3 (per second)
    sen_4                         : sensitivity of det4 (per second)
    bg_1                          : background rate of det1 (per second)
    bg_2                          : background rate of det2 (per second)
    bg_3                          : background rate of det3 (per second)
    bg_4                          : background rate of det4 (per second)
"""

import logging 

import numpy as np 
import scipy.special as sc 
from scipy.interpolate import RegularGridInterpolator

from snewpdag.dag import Node 
from snewpdag.dag.lib import fetch_field, store_field

def axis_logs(nmax, a, b, A):
    # boundary[n] = log(b**n)
    # weight[n]   = log(n*a/A)
    boundary = np.full(nmax + 1, -np.inf)
    weight = np.full(nmax + 1, -np.inf)

    boundary[0] = 0.0  # b**0 = 1, including b = 0

    for n in range(1, nmax + 1):
        if b > 0.0:
            boundary[n] = n * np.log(b)

        if a > 0.0:
            weight[n] = np.log(n) + np.log(a) - np.log(A)

    return boundary, weight

def lnJ_table_4d(nmax, a, b):
    """Log of integral_0^inf exp(-sum(a)*x) prod_r(a_r*x+b_r)**n_r dx.

    Integration by parts gives the boundary term plus FOUR neighbours.
    This is exact for integer counts. Interpolating it at fractional counts
    is an approximation and does not restore Poisson statistics after smoothing.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    maxima = np.asarray(nmax)
    if (a.shape != (4,) or b.shape != (4,) or not np.all(np.isfinite(a))
            or not np.all(np.isfinite(b)) or np.any(a < 0) or np.any(b < 0)):
        raise ValueError("a and b must each contain four finite nonnegative values")
    if (maxima.shape != (4,) or not np.issubdtype(maxima.dtype, np.integer)
            or np.any(maxima < 0)):
        raise ValueError('nmax must contain four nonnegative integers')

    A = np.sum(a)
    if A <= 0.0:
        raise ValueError("sum(a) must be positive")

    lnA = np.log(A)

    B0, W0 = axis_logs(nmax[0], a[0], b[0], A)
    B1, W1 = axis_logs(nmax[1], a[1], b[1], A)
    B2, W2 = axis_logs(nmax[2], a[2], b[2], A)
    B3, W3 = axis_logs(nmax[3], a[3], b[3], A)

    T = np.empty((
        nmax[0] + 1,
        nmax[1] + 1,
        nmax[2] + 1,
        nmax[3] + 1,
    ))

    for i in range(nmax[0] + 1):
        for j in range(nmax[1] + 1):
            for k in range(nmax[2] + 1):
                for l in range(nmax[3] + 1):

                    # Boundary contribution: product(b_r**n_r) / A
                    v = B0[i] + B1[j] + B2[k] + B3[l] - lnA

                    # Contributions from the four neighbours
                    if i > 0:
                        v = np.logaddexp(v, W0[i] + T[i-1, j, k, l])

                    if j > 0:
                        v = np.logaddexp( v, W1[j] + T[i, j-1, k, l])
                           
                    if k > 0:
                        v = np.logaddexp(v, W2[k] + T[i, j, k-1, l])
                        
                    if l > 0:
                        v = np.logaddexp(v, W3[l] + T[i, j, k, l-1])
                            
                    T[i, j, k, l] = v

    return T 

class GenerlisedPoisson4(Node): 
    def __init__(self, in_field, out_field,  **kwargs):
        self.in_field = in_field 
        self.out_field = out_field
        self.sen_1 = kwargs.pop('sen_1', 1.0)
        self.sen_2 = kwargs.pop('sen_2', 1.0)
        self.sen_3 = kwargs.pop('sen_3', 1.0)
        self.sen_4 = kwargs.pop('sen_4', 1.0)
        self.bg_1 = kwargs.pop('bg_1', 0.0)
        self.bg_2 = kwargs.pop('bg_2', 0.0)
        self.bg_3 = kwargs.pop('bg_3', 0.0)
        self.bg_4 = kwargs.pop('bg_4', 0.0)
        sensitivities = np.asarray([self.sen_1, self.sen_2, self.sen_3, self.sen_4], dtype=float)
        backgrounds = np.asarray([self.bg_1, self.bg_2, self.bg_3, self.bg_4], dtype=float)
        if (not np.all(np.isfinite(sensitivities)) or np.any(sensitivities < 0)
                or sensitivities.sum() <= 0 or not np.all(np.isfinite(backgrounds))
                or np.any(backgrounds < 0)):
            raise ValueError('Sensitivities and backgrounds must be finite and nonnegative; sum(sen)>0.')
        self.lnJ_table_cache = {}
        self._warned_fractional = False
        super().__init__(**kwargs)
    
    def retrieve_lnJ_table(self, n1max, n2max, n3max, n4max, a1, a2, a3, a4, b1, b2, b3, b4):
        key = (float(a1), float(a2), float(a3), float(a4), float(b1), float(b2), float(b3), float(b4))
        table = self.lnJ_table_cache.get(key)

        if (table is not None and table.shape[0] > n1max and table.shape[1] > n2max 
            and table.shape[2] > n3max and table.shape[3] > n4max):
            return table 
        
        if table is not None: 
            n1max = max(n1max, table.shape[0]-1)
            n2max = max(n2max, table.shape[1]-1)
            n3max = max(n3max, table.shape[2]-1)
            n4max = max(n4max, table.shape[3]-1)
        
        nmax = [n1max, n2max, n3max, n4max]
        a = np.asarray([a1, a2, a3, a4])
        b = np.asarray([b1, b2, b3, b4])
        table = lnJ_table_4d(nmax, a, b)
        table.flags.writeable = False

        self.lnJ_table_cache[key] = table 
        return table 
    
    # n is an array. 
    def table_interpolation_calculator(self, lnJ_table, n) -> float:
        count_axes = tuple(np.arange(size) for size in lnJ_table.shape)

        interp_lnJ_table = RegularGridInterpolator(count_axes, 
                                                   lnJ_table,
                                                   method="linear",
                                                   bounds_error=True)
        
        value = interp_lnJ_table([n])[0]

        return float(value)

    def total_sum_lnJ_gammaln_calculator(self, histograms):
        bin_width = float(histograms.get('bin_width', 0.002))
        if not np.isfinite(bin_width) or bin_width <= 0:
            raise ValueError('bin_width must be finite and positive.')

        a1 = self.sen_1 * bin_width 
        a2 = self.sen_2 * bin_width 
        a3 = self.sen_3 * bin_width 
        a4 = self.sen_4 * bin_width 

        b1 = self.bg_1 * bin_width
        b2 = self.bg_2 * bin_width
        b3 = self.bg_3 * bin_width
        b4 = self.bg_4 * bin_width

        h1 = np.asarray(histograms['hist1'], dtype=np.float64)
        h2 = np.asarray(histograms['hist2'], dtype=np.float64)
        h3 = np.asarray(histograms['hist3'], dtype=np.float64)
        h4 = np.asarray(histograms['hist4'], dtype=np.float64)
        histograms_array = (h1, h2, h3, h4)
        if (h1.ndim != 1 or not h1.size
                or any(h.shape != h1.shape or not np.all(np.isfinite(h)) or np.any(h < 0)
                       for h in histograms_array)):
            raise ValueError('All four histograms must have the same nonempty 1D shape and finite nonnegative counts.')
        counts = np.column_stack(histograms_array)

        n1max = int(np.ceil(np.max(h1)))
        n2max = int(np.ceil(np.max(h2)))
        n3max = int(np.ceil(np.max(h3)))
        n4max = int(np.ceil(np.max(h4)))

        lnJ_table = self.retrieve_lnJ_table(n1max, n2max, n3max, n4max,
                                            a1, a2, a3, a4, b1, b2, b3, b4)
        
        if np.all(counts == np.floor(counts)):
            values = lnJ_table[tuple(counts.astype(np.int64).T)]
        else:
            if not self._warned_fractional:
                logging.warning('%s: Fractional counts use interpolated log J; smoothed bins are not independent Poisson observations.', self.name)
                self._warned_fractional = True
            # Construct one interpolator per histogram set, rather than rebuilding
            # it for every bin (millions of constructions in a full-sky scan).
            axes = tuple(np.arange(size) for size in lnJ_table.shape)
            values = RegularGridInterpolator(axes, lnJ_table, bounds_error=True)(counts)
        factorials = np.sum(sc.gammaln(counts + 1), axis=0)
        return (float(np.sum(values)), *(float(value) for value in factorials))

    def evaluate_histograms(self, histograms):
        terms = self.total_sum_lnJ_gammaln_calculator(histograms)
        # The exp(-sum(b)) factor is outside J, once per common time bin.
        # It is constant across pixels for a fixed window, so restoring it
        # changes absolute log likelihoods, not the localization.
        bin_width = float(histograms.get('bin_width', 0.002))
        background = bin_width * (self.bg_1 + self.bg_2 + self.bg_3 + self.bg_4)
        return terms[0] - sum(terms[1:]) - len(histograms['hist1']) * background
    
    def alert(self, data):
        hist_data, valid = fetch_field(data, self.in_field)
        if not valid: 
            return False 
        
        if 'hist1' in hist_data and 'hist2' in hist_data and 'hist3' in hist_data and 'hist4' in hist_data: 
            histograms = hist_data
            total_log_likelihood = self.evaluate_histograms(histograms)

            if not np.isfinite(total_log_likelihood):
                return False 
            
            result = {'pixel': histograms['pixel'],
                      'log_likelihood': float(total_log_likelihood)}
            
            store_field(data, self.out_field, result)
            return True
        
        elif 'histograms' in hist_data and len(hist_data['histograms']) > 0:
            histogram_sets = hist_data['histograms']

            pixels = []
            like = []
            
            for histograms in histogram_sets:
                total_log_likelihood = self.evaluate_histograms(histograms)

                pixels.append(histograms['pixel'])
                if not np.isfinite(total_log_likelihood):
                    like.append(np.nan)
                else:
                    like.append(total_log_likelihood)

            result = {
                'pixel_list': np.asarray(pixels, dtype=np.int64),
                'log_likelihood_list': np.asarray(like, dtype=np.float64)
            }
            store_field(data, self.out_field, result)
            return True
