"""Export the actual lag arrays, and optionally the histograms and scan, to CSV.

``lag`` from TimeLagArray is t_reference - t_detector: it is the shift ADDED
to detector timestamps. The CSV also gives the opposite, arrival-time
difference convention. Truth columns are optional simulation diagnostics;
these geometric delays are predictions, not fitted delays from the data.

Arguments: filename (supports fill_filename patterns), reference_det ('IC'),
detectors (histogram order, default IC/SK/SNOP/JUNO), histograms_field (optional
output of FourTimeSeriesTo4Hist_Smoothing_Toy), likelihood_field (optional
output of GeneralisedPoisson4). One row is written per NESTED HEALPix pixel.
"""

import csv
import logging
from pathlib import Path

import numpy as np

from snewpdag.dag import Node
from snewpdag.dag.lib import fetch_field, fill_filename


class TimeLagDiagnostics(Node):
    def __init__(self, filename, **kwargs):
        self.filename = filename
        self.reference_det = kwargs.pop('reference_det', 'IC')
        self.detectors = tuple(kwargs.pop('detectors', ('IC', 'SK', 'SNOP', 'JUNO')))
        self.histograms_field = kwargs.pop('histograms_field', None)
        self.likelihood_field = kwargs.pop('likelihood_field', None)
        self.count = 0
        if (len(self.detectors) != 4 or len(set(self.detectors)) != 4
                or self.detectors[0] != self.reference_det):
            raise ValueError('List four distinct detectors in histogram order, reference first.')
        super().__init__(**kwargs)

    @staticmethod
    def indexed_rows(rows, pixels):
        if any(not isinstance(row['pixel'], (int, np.integer))
               or isinstance(row['pixel'], (bool, np.bool_)) for row in rows):
            raise ValueError('Diagnostic pixel numbers must be integers.')
        indexed = {int(row['pixel']): row for row in rows}
        if len(indexed) != len(rows) or set(indexed) != set(pixels.tolist()):
            raise ValueError('Diagnostic inputs must contain exactly the same unique pixels.')
        return indexed

    def alert(self, data):
        trials = data['trials']
        pixels = np.asarray(trials['guess_sn_pixel'])
        ra = np.asarray(trials['guess_sn_ra'], dtype=float)
        dec = np.asarray(trials['guess_sn_dec'], dtype=float)
        if (pixels.ndim != 1 or pixels.size == 0
                or not np.issubdtype(pixels.dtype, np.integer)
                or np.unique(pixels).size != pixels.size
                or ra.shape != pixels.shape or dec.shape != pixels.shape
                or not np.all(np.isfinite(ra)) or not np.all(np.isfinite(dec))):
            raise ValueError('Expected unique integer pixels with one finite RA/Dec per pixel.')
        others = self.detectors[1:]
        if trials.get('reference_det', self.reference_det) != self.reference_det:
            raise ValueError('Diagnostic reference differs from the reference used to generate lags.')
        if set(trials['lags']) != set(others):
            raise ValueError('Expected lags for all three non-reference detectors, and only those.')
        lags = {det: np.asarray(trials['lags'][det]['lag'], dtype=float) for det in others}
        if any(lag.shape != pixels.shape or not np.all(np.isfinite(lag))
               for lag in lags.values()):
            raise ValueError('Expected one finite lag per pixel for each detector.')

        histograms = None
        if self.histograms_field is not None:
            payload, valid = fetch_field(data, self.histograms_field)
            if not valid:
                raise ValueError('Histogram diagnostic field is missing.')
            if tuple(payload['detectors']) != self.detectors:
                raise ValueError('Diagnostic detector order differs from the histogram detector order.')
            histograms = self.indexed_rows(payload['histograms'], pixels)
        logl = None
        if self.likelihood_field is not None:
            scan, valid = fetch_field(data, self.likelihood_field)
            if not valid:
                raise ValueError('Likelihood diagnostic field is missing.')
            scan_pixels = np.asarray(scan['pixel_list'])
            values = np.asarray(scan['log_likelihood_list'], dtype=float)
            if values.shape != scan_pixels.shape or values.ndim != 1:
                raise ValueError('Expected one log likelihood per scan pixel.')
            logl = self.indexed_rows([
                {'pixel': pixel, 'logl': value} for pixel, value in zip(scan_pixels, values)
            ], pixels)
            finite = values[np.isfinite(values)]
            best = float(np.max(finite)) if finite.size else np.nan

        truth = data.get('truth', {}).get('dets', {})
        truth_lags = {}
        for det in others:
            if det in truth and self.reference_det in truth:
                truth_lags[det] = float(truth[det]['true_t'] - truth[self.reference_det]['true_t'])

        rows = []
        for index, pixel in enumerate(pixels):
            row = {'pixel_nested': int(pixel), 'nside': trials['sn_nside'],
                   'ra_deg': float(np.degrees(ra[index]) % 360.0),
                   'dec_deg': float(np.degrees(dec[index])), 'reference': self.reference_det}
            for det in others:
                shift = float(lags[det][index])
                row[f'{det}_minus_{self.reference_det}_arrival_s'] = -shift
                row[f'{det}_shift_added_s'] = shift
                row[f'{det}_true_arrival_difference_s'] = truth_lags.get(det, '')
                row[f'{det}_arrival_residual_s'] = (
                    -shift - truth_lags[det] if det in truth_lags else '')
            if histograms is not None:
                for number, det in enumerate(self.detectors, 1):
                    h = np.asarray(histograms[int(pixel)][f'hist{number}'], dtype=float)
                    if h.ndim != 1 or not h.size or not np.all(np.isfinite(h)) or np.any(h < 0):
                        raise ValueError(f'Invalid histogram for {det} at pixel {pixel}.')
                    row[f'{det}_histogram'] = f'hist{number}'
                    row[f'{det}_sum_counts'] = float(h.sum())
                    row[f'{det}_max_bin_count'] = float(h.max())
            if logl is not None:
                value = float(logl[int(pixel)]['logl'])
                row['log_likelihood'] = value
                row['delta_log_likelihood'] = value - best
                row['relative_likelihood'] = float(np.exp(value - best)) if np.isfinite(value) else 0.0
            rows.append(row)

        filename = fill_filename(self.filename, self.name, self.count, data)
        if filename is None:
            raise ValueError('Cannot resolve diagnostic CSV filename.')
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        logging.info('%s: wrote %s: %d pixels, reference=%s, other detectors=%s',
                     self.name, path, pixels.size, self.reference_det, ','.join(others))
        self.count += 1
        return True
